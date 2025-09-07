# coverage_runner.py — cells-first runner (viewer draws exactly what planner walks)
from __future__ import annotations
from typing import List, Optional, Tuple
import math
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose

from coverage_costmap_planner.essentials_probe import (
    CostmapReader,
    Pose2D,
    MapGrid,
)
from coverage_costmap_planner.stc_class import GridCell, EdgeType, CoverageMemory
from coverage_costmap_planner.bcd_class import GridBCD
from coverage_costmap_planner.viewer_class import debug_show_planner, RegionSelector
from coverage_costmap_planner.trail_class import FootprintTrail

class CoverageRunner:
    def __init__(
        self,
        node: Node,
        *,
        map_frame: str = "map",
        base_frame: str = "base_link",
        costmap_service: str = "/global_costmap/get_costmap",
        footprint_topic: str = "/global_costmap/published_footprint",
        block_threshold: int = 253,
        block_unknown: bool = True,
        robot_side_m_fallback: float = 0.50,
    ):
        self.node = node
        self.reader = CostmapReader(
            node,
            service_name=costmap_service,
            map_frame=map_frame,
            base_frame=base_frame,
            footprint_topic=footprint_topic,
            block_threshold=block_threshold,
            block_unknown=block_unknown,
        )
        self.robot_side_m_fallback = float(robot_side_m_fallback)

        # cache
        self._grid: Optional[MapGrid] = None
        self._cells: List[GridCell] = []
        self._path_cells: List[GridCell] = []
        self._t = 0
        self._g0x = 0
        self._g0y = 0
        self._ny_nx: Tuple[int, int] = (0, 0)

        # viewer buffers
        self._occ_inf = None           # inflated/unsafe pixels (yellow)
        self._cells_mask = None        # ny×nx uint8 derived from self._cells
        self._last_dense_px_path: Optional[List[Tuple[int, int]]] = None
        self._last_sparse_px_path: Optional[List[Tuple[int, int]]] = None

        self._bcd = GridBCD()
        self._mem = CoverageMemory([])

        # Nav2 action client
        self._nav_client = ActionClient(self.node, NavigateToPose, "navigate_to_pose")

    # ---------------- main ----------------
    def run_once(self) -> None:
        # --- fetch map + robot state ---
        self._grid = self.reader.fetch_costmap(call_timeout_sec=20.0)
        pose = self.reader.get_robot_pose()
        footprint = self.reader.get_robot_footprint(timeout_sec=2.0)

        # --- build subgrid tiles ---
        free_u8 = np.where(self._grid.free_mask, 255, 0).astype(np.uint8)



        # --- region pick step (drag rectangles; OK=confirm, Clear, Cancel) ---
        H, W = free_u8.shape
        view_bgr = np.zeros((H, W, 3), dtype=np.uint8)
        view_bgr[:] = (30, 30, 30)                 # occupied bg
        view_bgr[free_u8 > 0] = (230, 230, 230)    # free = light

        try:
            if not hasattr(self, "_regsel") or self._regsel is None:
                self._regsel = RegionSelector()

            # flip for display so it matches your other viewer
            view_for_gui = cv2.flip(view_bgr, 0)        # <--- flip vertically for UI
            _ = self._regsel.ask(view_for_gui, scale=3) # draw rects, OK/Clear/Cancel

            # if user confirmed, get union mask from GUI and flip back to grid coords
            if self._regsel.has_selection():
                mask_gui = self._regsel.pixel_mask()            # same size as view_for_gui
                if mask_gui is not None:
                    mask_grid = cv2.flip(mask_gui, 0)           # <--- unflip back
                    free_u8 = cv2.bitwise_and(free_u8, mask_grid)
        except Exception as e:
            self.node.get_logger().warn(f"[region] selector failed ({e}); using full map")



        # --- proceed as usual ---


        t = self._robot_side_px(self._grid, footprint)
        sub01, tile_frac = self._build_subgrid(free_u8, t)
        ny, nx = sub01.shape
        ox, oy, oyaw, res = (
            self._grid.origin_x,
            self._grid.origin_y,
            self._grid.origin_yaw,
            self._grid.resolution,
        )


        try:
            cells = GridBCD.cells_from_subgrid(
                sub01, t, self._g0x, self._g0y, ox, oy, oyaw, res, tile_frac
            )
        except TypeError:
            cells = GridBCD.cells_from_subgrid(
                sub01, t, self._g0x, self._g0y, ox, oy, oyaw, res
            )
            for sj in range(ny):
                for si in range(nx):
                    c = cells[sj * nx + si]
                    if not hasattr(c, "frac"):
                        setattr(c, "frac", float(tile_frac[sj, si]))



            # # --- apply ROI at tile level if the user confirmed a selection ---
            if getattr(self, "_regsel", None) and self._regsel.has_selection():
                keep = self._regsel.tile_mask(ny, nx, t, self._g0x, self._g0y, mode="intersect")
                # Safety if anything is off-size
                if keep.shape != (ny, nx):
                    keep = keep[:ny, :nx]
                # Mark cells outside selection as blocked/not-free
                for c in cells:
                    if not keep[c.sj, c.si]:
                        setattr(c, "free", False)
                        try:
                            # Enum with .value
                            c.status = int(EdgeType.BLOCKED.value)
                        except Exception:
                            try:
                                # Plain enum/int
                                c.status = int(EdgeType.BLOCKED)
                            except Exception:
                                c.status = 0





        self._cells = cells
        self._mem.set_cells(self._cells)

        # --- viewer mask: exactly what planner will consider free ---
        self._cells_mask = np.zeros((ny, nx), dtype=np.uint8)
        for c in self._cells:
            if getattr(c, "free", False):
                self._cells_mask[c.sj, c.si] = 1

        # --- configure slab/MST BCD ---
        self._bcd.set_cells(self._cells, ny, nx)
        self._bcd.allow_diagonal = True        # 8-connected BFS stitching
        self._bcd.diag_connectivity = True     # 8-connected room selection
        if hasattr(self._bcd, "use_ga"):
            self._bcd.use_ga = False

        # --- plan (slab → MST → stitch) ---
        start_cell = self._pick_start_cell(pose)
        self._path_cells = self._bcd.plan(start=start_cell)

        # --- viewer overlays ---
        self._last_dense_px_path = [c.center_px for c in self._path_cells]
        self._last_sparse_px_path = self._compress_corners_px(self._last_dense_px_path)

        self.node.get_logger().info(
            f"[cells/slab] grid={ny}x{nx} tile={t}px free={sum(1 for c in self._cells if getattr(c,'free',False))} "
            f"path_len={len(self._path_cells)} sparse={len(self._last_sparse_px_path)}"
        )

    # ---------------- build subgrid (binary + fraction) ----------------
    def _build_subgrid(
        self,
        free_u8: np.ndarray,
        t: int,                                  # tile size in pixels
        *,
        safe_fraction: float = 0.70,             # unused here (judging happens later)
        use_distance: bool = False,              # unused (no extra buffer)
        margin_px: Optional[int] = None,         # unused (no extra buffer)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pixel → tile encoder (no labeling).
        - Builds the tile lattice with side t (px) and origin (g0x,g0y).
        - Computes per-tile free fraction: tile_frac[sj,si] ∈ [0,1].
        - Returns:
            sub_status_dummy[ny,nx]: uint8 ones (placeholder; NOT a decision)
            tile_frac[ny,nx]: float32 fraction of free pixels per tile
        Notes:
        - No clearance/inflation is applied here; 'free' is (free_u8 > 0).
        - Any labeling (FREE/PARTIAL/BLOCKED) should be done in cells_from_subgrid().
        """
        H, W = free_u8.shape
        free01 = (free_u8 > 0).astype(np.uint8)          # 1 = free, 0 = not-free (raw)

        # viewer overlay: just show non-free pixels; no safety rim
        self._occ_inf = (free01 == 0).astype(np.uint8) * 255

        # tile geometry / encoding scaffold
        self._g0x = 0
        self._g0y = 0
        nx = max(1, (W - self._g0x + t - 1) // t)
        ny = max(1, (H - self._g0y + t - 1) // t)
        self._ny_nx = (ny, nx)
        self._t = t

        # outputs
        tile_frac = np.zeros((ny, nx), dtype=np.float32)
        sub_status_dummy = np.ones((ny, nx), dtype=np.uint8)  # placeholder, not a label

        # per-tile fractions
        for sj in range(ny):
            y0 = self._g0y + sj * t
            y1 = min(H, y0 + t)
            if y0 >= H:
                break
            for si in range(nx):
                x0 = self._g0x + si * t
                x1 = min(W, x0 + t)
                if x0 >= W:
                    break
                tile = free01[y0:y1, x0:x1]
                if tile.size == 0:
                    continue
                tile_frac[sj, si] = float(tile.mean())   # mean over 0/1 → fraction free

        return sub_status_dummy, tile_frac



    # ---------------- start cell ----------------
    def _pick_start_cell(self, pose: Optional[Pose2D]) -> Optional[GridCell]:
        free_cells = [c for c in self._cells if self._cell_is_free(c)]
        if not free_cells:
            return None
        if pose is None:
            return free_cells[0]
        px = (pose.x - self._grid.origin_x) / self._grid.resolution
        py = (pose.y - self._grid.origin_y) / self._grid.resolution
        si = int(round((px - self._g0x) / float(self._t)))
        sj = int(round((py - self._g0y) / float(self._t)))

        def d2(c: GridCell) -> int:
            return (c.sj - sj) ** 2 + (c.si - si) ** 2

        return min(free_cells, key=d2)

    # ---------------- utils ----------------
    @staticmethod
    def _cell_is_free(c: GridCell) -> bool:
        if hasattr(c, "free"):
            return bool(c.free)
        if hasattr(c, "is_free"):
            try:
                return bool(c.is_free())
            except Exception:
                pass
        try:
            if hasattr(EdgeType.FREE, "value"):
                return int(c.status) == int(EdgeType.FREE.value)
            return int(c.status) == int(EdgeType.FREE)
        except Exception:
            return False

    def get_all_cells(self) -> List[GridCell]:
        return list(self._cells)

    def get_cell_path(self) -> List[GridCell]:
        return list(self._path_cells)

    def _robot_side_px(self, grid: MapGrid, footprint_xy: Optional[List[tuple]]) -> int:
        source = "fallback"
        side_px = 0
        try:
            if footprint_xy and len(footprint_xy) >= 3:
                xs, ys = [], []
                res = float(grid.resolution if getattr(grid, "resolution", None) else 0.0)
                for (x, y) in footprint_xy:
                    i = int(round((x - grid.origin_x) / res)) if res > 0 else 0
                    j = int(round((y - grid.origin_y) / res)) if res > 0 else 0
                    xs.append(i)
                    ys.append(j)
                w = max(xs) - min(xs) if xs else 0
                h = max(ys) - min(ys) if ys else 0
                side_px = max(w, h)
                source = "footprint"
        except Exception as e:
            self.node.get_logger().warn(f"[robot] footprint parse failed ({e}); using fallback")

        if side_px <= 0:
            res = float(grid.resolution if getattr(grid, "resolution", None) else 0.0)
            if res <= 0:
                res = 0.05
            side_px = int(round(self.robot_side_m_fallback / res))
            source = "fallback"

        if side_px % 2 == 1:
            side_px += 1
        side_px = max(2, side_px)

        side_m = side_px * float(grid.resolution if getattr(grid, "resolution", None) else 0.0)
        self.node.get_logger().info(f"[robot] tile side = {side_px} px  (~{side_m:.3f} m)  source={source}")
        return side_px

    @staticmethod
    def _compress_corners_px(pts: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        n = len(pts)
        if n <= 2:
            return pts[:]
        out: List[Tuple[int, int]] = [pts[0]]
        px, py = pts[0]
        qx, qy = pts[1]
        vx, vy = (qx - px, qy - py)
        for k in range(2, n):
            rx, ry = pts[k]
            wx, wy = (rx - qx, ry - qy)
            if vx == 0 and vy == 0:
                out.append((qx, qy))
                vx, vy = wx, wy
                qx, qy = rx, ry
                continue
            cross = vx * wy - vy * wx
            dot   = vx * wx + vy * wy
            if cross != 0:
                out.append((qx, qy))
                vx, vy = wx, wy
            else:
                if dot <= 0:
                    out.append((qx, qy))
                    vx, vy = wx, wy
                else:
                    vx, vy = (vx + wx, vy + wy)
            qx, qy = rx, ry
        if out[-1] != pts[-1]:
            out.append(pts[-1])
        return out

    # -------- Nav2 helpers --------
    @staticmethod
    def _yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        return (0.0, 0.0, sy, cy)  # x, y, z, w

    def _pose2d_to_ps(self, p: Pose2D) -> PoseStamped:
        ps = PoseStamped()
        ps.header.stamp = self.node.get_clock().now().to_msg()
        frame_id = getattr(self.reader, "map_frame", None) or "map"
        ps.header.frame_id = frame_id
        ps.pose.position.x = float(p.x)
        ps.pose.position.y = float(p.y)
        q = self._yaw_to_quat(p.yaw)
        ps.pose.orientation.z = q[2]
        ps.pose.orientation.w = q[3]
        return ps

    def _send_nav_goal_blocking(self, ps: PoseStamped) -> bool:
        if not self._nav_client.wait_for_server(timeout_sec=2.0):
            self.node.get_logger().error("[nav] navigate_to_pose action server not available")
            return False
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = ps
        send_future = self._nav_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self.node, send_future)
        goal_handle = send_future.result()
        if not goal_handle or not goal_handle.accepted:
            self.node.get_logger().warn("[nav] goal rejected")
            return False
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self.node, result_future)
        result = result_future.result()
        ok = bool(result and result.status == 4)  # 4 = SUCCEEDED
        self.node.get_logger().info(f"[nav] status={getattr(result, 'status', None)} (4=SUCCEEDED)")
        return ok

    # ---------------- execution ----------------
    def execute(self, *, compress: bool = True, send_nav: bool = True, stop_on_failure: bool = True) -> List[Pose2D]:
        """
        Build Pose2D waypoints (sparse if compress=True). If send_nav is True,
        sequentially send each as NavigateToPose and wait for result.
        Returns the Pose2D list (what was attempted).
        """
        if not self._path_cells:
            return []
        path_px = [c.center_px for c in self._path_cells]
        if compress:
            path_px = self._compress_corners_px(path_px)

        out: List[Pose2D] = []
        last_xy = None
        for k, (ix, iy) in enumerate(path_px):
            x, y = self._px_to_world(ix, iy, self._grid)
            yaw = 0.0
            nxt = path_px[k + 1] if k + 1 < len(path_px) else None
            if nxt is not None:
                nx, ny = self._px_to_world(nxt[0], nxt[1], self._grid)
                dx, dy = (nx - x), (ny - y)
                if abs(dx) + abs(dy) > 1e-9:
                    yaw = math.atan2(dy, dx)
            elif last_xy is not None:
                dx, dy = (x - last_xy[0]), (y - last_xy[1])
                if abs(dx) + abs(dy) > 1e-9:
                    yaw = math.atan2(dy, dx)

            p = Pose2D(x, y, yaw)
            out.append(p)
            last_xy = (x, y)

            if send_nav:
                ps = self._pose2d_to_ps(p)
                self.node.get_logger().info(f"[nav] sending {k+1}/{len(path_px)}: ({p.x:.2f},{p.y:.2f})")
                ok = self._send_nav_goal_blocking(ps)
                if not ok and stop_on_failure:
                    self.node.get_logger().warn("[nav] goal failed/cancelled; stopping execution")
                    break

        return out

    @staticmethod
    def _px_to_world(i: int, j: int, grid) -> tuple[float, float]:
        xr = i * grid.resolution
        yr = j * grid.resolution
        th = grid.origin_yaw
        c, s = math.cos(th), math.sin(th)
        dx = c * xr - s * yr
        dy = s * xr + c * yr
        return (grid.origin_x + dx, grid.origin_y + dy)

    @staticmethod
    def _world_to_px(x: float, y: float, grid) -> tuple[int, int]:
        dx = x - grid.origin_x
        dy = y - grid.origin_y
        th = grid.origin_yaw
        c, s = math.cos(th), math.sin(th)
        xr = c * dx + s * dy
        yr = -s * dx + c * dy
        return (int(round(xr / grid.resolution)), int(round(yr / grid.resolution)))

    # ---- viewer shim: draw from cells (so green == planned) ----
    @property
    def _last_bcd(self):
        class _Shim:
            pass
        s = _Shim()
        s.occ_inf = self._occ_inf
        s.sub_free = self._cells_mask if self._cells_mask is not None else None
        s.subcellSize = self._t
        s.g0x = self._g0x
        s.g0y = self._g0y
        s.MegacellSize = self._t
        s.mega_type = None
        s.bcd_labels = getattr(self._bcd, "bcd_labels", None)
        s.bcd_regions = getattr(self._bcd, "bcd_regions", None)
        return s


CoverageRunner.debug_show_planner = debug_show_planner


def main(args=None):
    rclpy.init(args=args)
    node = Node("coverage_cells_runner")


    trail = FootprintTrail(node)



    try:
        runner = CoverageRunner(node)
        runner.run_once()

                # viewer (optional)
        pose = runner.reader.get_robot_pose()
        fp = runner.reader.get_robot_footprint(timeout_sec=2.0)
        runner.debug_show_planner(
            runner._grid,
            pose,
            footprint_xy=fp,
            scale=3,
            wait_sec=5.0,
            show_cost=True,
            show_subgrid=True,
            show_partitions=True,
            show_stripes=False,
            show_path_sparse=True,
            show_path_dense=False,
            show_subgrid_fill=False,
        )

        trail.start()

        # Execute: send sparse goals to Nav2
        waypoints = runner.execute(compress=True, send_nav=True, stop_on_failure=True)
        node.get_logger().info(f"[exec] attempted waypoints={len(waypoints)}")
        if waypoints[:5]:
            node.get_logger().info(
                "[exec] first 5 waypoints: "
                + ", ".join([f"({p.x:.2f},{p.y:.2f},yaw={math.degrees(p.yaw):.1f}°)" for p in waypoints[:5]])
            )



    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
