import math
from typing import List, Optional
from enum import IntEnum

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time

from geometry_msgs.msg import PoseStamped, Quaternion
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from nav_msgs.msg import Path
from nav2_msgs.action import FollowWaypoints

from nav2_msgs.srv import GetCostmap
from nav2_msgs.msg import Costmap as CostmapMsg
from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import PolygonStamped  # footprint topic
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from rclpy.duration import Duration

from coverage_costmap_planner.stc_class import SmoothSTC
from coverage_costmap_planner.bcd_class import GridBCD
from coverage_costmap_planner.trail_class import FootprintTrail


# ------------------------------ tiny types (no dataclass) ------------------------------
class Pose2D:
    def __init__(self, x: float, y: float, yaw: float):
        self.x = float(x)
        self.y = float(y)
        self.yaw = float(yaw)


class CellType(IntEnum):
    BLOCKED = 0
    PARTIAL = 1
    FREE    = 2



# --- replace/extend your MapGrid class with the version below ---
class MapGrid:
    """
    Raw costmap + boolean masks, plus optional *typed* subgrid (BLOCKED/PARTIAL/FREE).
    The typed subgrid is a coarse tiling over the raw grid and is filled on demand by
    build_typed_subgrid().
    """
    def __init__(self, width: int, height: int, resolution: float,
                 origin_x: float, origin_y: float, origin_yaw: float,
                 cost: np.ndarray, occ_mask: np.ndarray, free_mask: np.ndarray):
        self.width = int(width)
        self.height = int(height)
        self.resolution = float(resolution)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.origin_yaw = float(origin_yaw)
        self.cost = cost            # HxW uint8
        self.occ_mask = occ_mask    # HxW bool
        self.free_mask = free_mask  # HxW bool


    # ------------------------------------------------------------------
    def build_typed_subgrid(self, subcell_size: int, *, g0x: int = 0, g0y: int = 0) -> np.ndarray:
        """
        Downsample (tile) the raw boolean masks into a grid of CellType:
          - BLOCKED (0): the tile has no free pixel (all blocked)
          - FREE    (2): the tile has no blocked pixel (all free)
          - PARTIAL (1): mixture of free and blocked
        Stores results in self.typed_subgrid and returns it.

        Args
        ----
        subcell_size : int
            Tile size in *raw* pixels (e.g., 4, 6, 8 ...).
        g0x, g0y : int
            Optional tiling origin in raw pixel coordinates. Defaults to 0,0.
            (If you want to align to a specific robot-size multiple, adjust here.)
        """
        t = int(subcell_size)
        if t <= 0:
            raise ValueError("subcell_size must be >= 1")

        H, W = int(self.height), int(self.width)
        g0x = int(max(0, min(g0x, W - 1)))
        g0y = int(max(0, min(g0y, H - 1)))

        # number of tiles that *start* within the image
        nx = (W - g0x + t - 1) // t
        ny = (H - g0y + t - 1) // t
        typed = np.zeros((ny, nx), dtype=np.uint8)

        free = self.free_mask
        occ  = self.occ_mask

        for sj in range(ny):
            y0 = g0y + sj * t
            y1 = min(H, y0 + t)
            for si in range(nx):
                x0 = g0x + si * t
                x1 = min(W, x0 + t)

                if y0 >= H or x0 >= W:
                    typed[sj, si] = CellType.BLOCKED
                    continue

                tile_free = free[y0:y1, x0:x1]
                tile_occ  = occ[y0:y1, x0:x1]

                any_free = bool(tile_free.any())
                any_occ  = bool(tile_occ.any())

                if any_free and not any_occ:
                    typed[sj, si] = CellType.FREE
                elif any_occ and not any_free:
                    typed[sj, si] = CellType.BLOCKED
                else:
                    # mixture (or empty window at image edge) → PARTIAL
                    typed[sj, si] = CellType.PARTIAL

        # stash
        self.typed_subgrid = typed
        self.subcell_size  = t
        self.g0x, self.g0y = g0x, g0y
        return typed

    # ------------------------------------------------------------------
    def typed_shape(self) -> tuple[int, int]:
        """Returns (ny, nx) for the typed_subgrid; (0,0) if missing."""
        if self.typed_subgrid is None:
            return (0, 0)
        ny, nx = self.typed_subgrid.shape
        return int(ny), int(nx)

    def typed_free_cells(self) -> list[tuple[int, int]]:
        """List of (sj, si) where typed_subgrid == FREE."""
        if self.typed_subgrid is None:
            return []
        ys, xs = np.where(self.typed_subgrid == CellType.FREE)
        return list(zip(map(int, ys), map(int, xs)))

    def typed_cell_center_px(self, sj: int, si: int) -> tuple[int, int]:
        """
        Center of a typed cell in *raw pixel* coordinates (i, j).
        Requires build_typed_subgrid() to have been called.
        """
        if self.typed_subgrid is None or self.subcell_size is None:
            raise RuntimeError("typed_subgrid not built yet.")
        x0 = int(self.g0x + si * self.subcell_size)
        y0 = int(self.g0y + sj * self.subcell_size)
        return (int(x0 + self.subcell_size // 2), int(y0 + self.subcell_size // 2))

    def typed_cell_center_world(self, sj: int, si: int) -> tuple[float, float]:
        """
        Center of a typed cell in *world meters* (x, y).
        """
        i, j = self.typed_cell_center_px(sj, si)
        xr = i * self.resolution
        yr = j * self.resolution
        th = self.origin_yaw
        c, s = math.cos(th), math.sin(th)
        dx =  c * xr - s * yr
        dy =  s * xr + c * yr
        return (self.origin_x + dx, self.origin_y + dy)



# ---------------------------------- helpers ----------------------------------
def yaw_from_zw(z: float, w: float) -> float:
    # yaw-only quaternion (x=y=0)
    return 2.0 * math.atan2(z, w)


# ------------------------------- costmap reader -------------------------------
class CostmapReader:
    """Minimal reader for Nav2 costmaps + TF pose + footprint."""
    def __init__(self, node: Node, *,
                 service_name: str = "/global_costmap/get_costmap",
                 map_frame: str = "map",
                 base_frame: str = "base_link",
                 footprint_topic: str = "/global_costmap/published_footprint",
                 block_threshold: int = 253,
                 block_unknown: bool = True):
        self.node = node
        self.service_name = service_name
        self.map_frame = map_frame
        self.base_frame = base_frame
        self.footprint_topic = footprint_topic
        self.block_threshold = int(block_threshold)
        self.block_unknown = bool(block_unknown)

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self.node)
        self.cli = self.node.create_client(GetCostmap, self.service_name)

        # footprint sub (lazy-created on first request)
        self._foot_sub = None
        self._footprint_msg: Optional[PolygonStamped] = None

    def fetch_costmap(self, timeout_sec: float = 5.0, call_timeout_sec: float = 20.0) -> MapGrid:
        if not self.cli.wait_for_service(timeout_sec=timeout_sec):
            raise RuntimeError(f"Service {self.service_name} not available")

        self.node.get_logger().info(f"Calling {self.service_name} …")
        fut = self.cli.call_async(GetCostmap.Request())

        import time
        t0 = time.time()
        while rclpy.ok() and not fut.done():
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if (time.time() - t0) > call_timeout_sec:
                raise TimeoutError(f"{self.service_name} took > {call_timeout_sec}s; check Nav2/namespace.")

        if fut.exception() is not None:
            raise RuntimeError(f"GetCostmap failed: {fut.exception()}")

        cm = fut.result().map
        if not isinstance(cm, CostmapMsg):
            raise RuntimeError("Unexpected costmap message type")

        md = cm.metadata
        W, H = md.size_x, md.size_y
        res = md.resolution
        ox = md.origin.position.x
        oy = md.origin.position.y
        oyaw = yaw_from_zw(md.origin.orientation.z, md.origin.orientation.w)

        grid = np.array(cm.data, dtype=np.uint8).reshape((H, W))
        occ = (grid >= self.block_threshold)
        if self.block_unknown:
            occ |= (grid == 255)
        free = ~occ

        return MapGrid(W, H, res, ox, oy, oyaw, grid, occ, free)

    # def get_robot_pose(self, timeout_sec: float = 2.0) -> Optional[Pose2D]:
    #     # pump events so TransformListener receives /tf
    #     for _ in range(int(timeout_sec * 10)):
    #         rclpy.spin_once(self.node, timeout_sec=0.1)
    #     try:
    #         t = self.tf_buffer.lookup_transform(
    #             self.map_frame, self.base_frame, Time(), timeout=Duration(seconds=timeout_sec)
    #         )
    #     except Exception:
    #         return None
    #     x = t.transform.translation.x
    #     y = t.transform.translation.y
    #     yaw = yaw_from_zw(t.transform.rotation.z, t.transform.rotation.w)
    #     return Pose2D(x, y, yaw)

    def get_robot_pose(self, timeout_sec: float = 2.0) -> Optional[Pose2D]:
        """
        Keep spinning until a TF transform (map -> base_link) is available,
        or until timeout_sec is exceeded.
        """
        from rclpy.time import Time
        from rclpy.duration import Duration

        deadline = self.node.get_clock().now() + Duration(seconds=timeout_sec)
        last_err = None

        while self.node.get_clock().now() < deadline:
            # let TF listener receive messages
            rclpy.spin_once(self.node, timeout_sec=0.1)
            try:
                if self.tf_buffer.can_transform(
                    self.map_frame, self.base_frame, Time(), timeout=Duration(seconds=0.0)
                ):
                    t = self.tf_buffer.lookup_transform(
                        self.map_frame, self.base_frame, Time(), timeout=Duration(seconds=0.2)
                    )
                    x = t.transform.translation.x
                    y = t.transform.translation.y
                    yaw = yaw_from_zw(t.transform.rotation.z, t.transform.rotation.w)
                    return Pose2D(x, y, yaw)
            except Exception as e:
                last_err = e
                # keep looping until deadline

        # timed out → log frames for debugging
        try:
            frames_yaml = self.tf_buffer.all_frames_as_yaml()
        except Exception:
            frames_yaml = "<could not fetch frame list>"
        self.node.get_logger().warn(
            f"TF pose not available ({self.map_frame} -> {self.base_frame}) after {timeout_sec:.1f}s.\n"
            f"Known frames:\n{frames_yaml}"
            + (f"\nLast TF error: {last_err}" if last_err else "")
        )
        return None

    # ---------------------------- footprint (polygon) ----------------------------
    def _foot_cb(self, msg: PolygonStamped):
        self._footprint_msg = msg



    # def get_robot_footprint(self, timeout_sec: float = 3.0) -> Optional[List[tuple]]:
    #     """
    #     Returns polygon vertices [(x,y), ...] in self.map_frame if available.
    #     Tries multiple QoS profiles and common topic names; keeps the first that works.
    #     """
    #     from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    #     import time as _time

    #     # Try likely topic names (dedup while preserving order)
    #     topic_candidates = [
    #         self.footprint_topic,
    #         "/global_costmap/published_footprint",
    #         "/global_costmap/global_costmap/published_footprint",
    #         "/published_footprint",
    #     ]
    #     seen = set(); topic_candidates = [t for t in topic_candidates if t and not (t in seen or seen.add(t))]

    #     # Try QoS profiles in this order:
    #     qos_profiles = [
    #         QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,     durability=DurabilityPolicy.VOLATILE),
    #         QoSProfile(depth=1,  reliability=ReliabilityPolicy.RELIABLE,     durability=DurabilityPolicy.TRANSIENT_LOCAL),
    #         QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,  durability=DurabilityPolicy.VOLATILE),
    #     ]

    #     # Helper: attempt subscribe+receive once
    #     def _attempt_sub(topic, qos) -> bool:
    #         # reset holder for this attempt
    #         self._footprint_msg = None
    #         sub = self.node.create_subscription(PolygonStamped, topic, self._foot_cb, qos)
    #         # tiny discovery delay
    #         _time.sleep(0.05)
    #         t0 = _time.time()
    #         got = False
    #         while rclpy.ok() and (_time.time() - t0) < timeout_sec:
    #             rclpy.spin_once(self.node, timeout_sec=0.1)
    #             if self._footprint_msg is not None:
    #                 got = True
    #                 break
    #         if got:
    #             # keep this subscription; remember resolved topic
    #             self._foot_sub = sub
    #             self.footprint_topic = topic
    #             return True
    #         # no message → drop this sub
    #         try:
    #             self.node.destroy_subscription(sub)
    #         except Exception:
    #             pass
    #         return False

    #     # If we already have a sub, try to receive quickly on it first
    #     if self._foot_sub is not None:
    #         t0 = _time.time()
    #         while rclpy.ok() and (_time.time() - t0) < 0.5:
    #             rclpy.spin_once(self.node, timeout_sec=0.1)
    #             if self._footprint_msg is not None:
    #                 break

    #     # If still no msg, probe topics/QoS combinations
    #     if self._footprint_msg is None:
    #         for topic in topic_candidates:
    #             for qos in qos_profiles:
    #                 if _attempt_sub(topic, qos):
    #                     break
    #             if self._footprint_msg is not None:
    #                 break

    #     msg = self._footprint_msg
    #     if msg is None or len(msg.polygon.points) == 0:
    #         return None

    #     # Transform to map_frame if needed
    #     src_frame = msg.header.frame_id or self.map_frame
    #     if src_frame != self.map_frame:
    #         try:
    #             tf = self.tf_buffer.lookup_transform(
    #                 self.map_frame, src_frame, Time(), timeout=Duration(seconds=timeout_sec)
    #             )
    #             tx = tf.transform.translation.x
    #             ty = tf.transform.translation.y
    #             yaw = yaw_from_zw(tf.transform.rotation.z, tf.transform.rotation.w)
    #             cy, sy = math.cos(yaw), math.sin(yaw)
    #             return [(cy * p.x - sy * p.y + tx, sy * p.x + cy * p.y + ty)
    #                     for p in msg.polygon.points]
    #         except Exception:
    #             pass  # fall through

    #     # Already in map frame
    #     return [(p.x, p.y) for p in msg.polygon.points]


    def get_robot_footprint(self, timeout_sec: float = 2.0) -> Optional[List[tuple]]:
        """
        Returns polygon vertices [(x,y), ...] in self.map_frame if available.
        Subscribes to /global_costmap/published_footprint by default.
        """
        if self._foot_sub is None:
            self._foot_sub = self.node.create_subscription(
                PolygonStamped, self.footprint_topic, self._foot_cb, 1
            )

        # wait for a message
        for _ in range(int(timeout_sec * 10)):
            if self._footprint_msg is not None:
                break
            rclpy.spin_once(self.node, timeout_sec=0.1)

        msg = self._footprint_msg
        if msg is None or len(msg.polygon.points) == 0:
            return None

        # transform to map_frame if needed
        src_frame = msg.header.frame_id if msg.header.frame_id else self.map_frame
        if src_frame != self.map_frame:
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.map_frame, src_frame, Time(), timeout=Duration(seconds=timeout_sec)
                )
                tx = tf.transform.translation.x
                ty = tf.transform.translation.y
                yaw = yaw_from_zw(tf.transform.rotation.z, tf.transform.rotation.w)
                cy, sy = math.cos(yaw), math.sin(yaw)
                pts = []
                for p in msg.polygon.points:
                    # rotate+translate 2D
                    x = cy * p.x - sy * p.y + tx
                    y = sy * p.x + cy * p.y + ty
                    pts.append((x, y))
                return pts
            except Exception:
                # fall back: assume already in map frame
                pass

        # already in map frame
        return [(p.x, p.y) for p in msg.polygon.points]

    # ------------------------------ debug visualize ------------------------------
    def debug_show(     self,
                        grid: "MapGrid",
                        pose: "Pose2D|tuple|None" = None,
                        *,
                        footprint_xy: Optional[List[tuple]] = None,
                        scale: int = 3,
                        wait_sec: float = 3.0,
                        # toggles
                        show_cost: bool = True,
                        show_occ_inf: bool = False,
                        show_subgrid: bool = False,
                        show_megagrid: bool = False,
                        show_seams: bool = False,
                        show_tree: bool = False,
                        show_path_dense: bool = False,
                        show_path_sparse: bool = False) -> None:
        """
        Visualize costmap + STC internals with independent toggles.
        Requires that a plan has been run (so self._last_stc, path caches exist).
        """
        import numpy as _np
        import math

        H, W = grid.height, grid.width
        # --- base canvas ---
        img = _np.zeros((H, W, 3), dtype=_np.uint8)

        # 1) base costmap (grayscale + special colors)
        if show_cost:
            cost = grid.cost  # uint8 HxW
            gray = 255 - _np.clip(cost, 0, 252) * 255 // 252
            img[:, :, 0] = gray; img[:, :, 1] = gray; img[:, :, 2] = gray
            # unknown 255 -> magenta
            img[cost == 255] = _np.array([255, 0, 255], dtype=_np.uint8)
            # inflated 253 -> red; lethal 254 -> dark red
            img[cost == 253] = _np.array([255, 0, 0], dtype=_np.uint8)
            img[cost == 254] = _np.array([128, 0, 0], dtype=_np.uint8)
        else:
            img[:, :, :] = 40  # dark background

        # helpers
        def draw_point(i, j, rgb):
            if 0 <= j < H and 0 <= i < W:
                img[j, i] = _np.array(rgb, dtype=_np.uint8)

        def draw_line(i0, j0, i1, j1, rgb):
            di = abs(i1 - i0); dj = abs(j1 - j0)
            si = 1 if i0 < i1 else -1
            sj = 1 if j0 < j1 else -1
            err = di - dj
            ci, cj = i0, j0
            while True:
                draw_point(ci, cj, rgb)
                if ci == i1 and cj == j1:
                    break
                e2 = 2 * err
                if e2 > -dj:
                    err -= dj; ci += si
                if e2 < di:
                    err += di; cj += sj

        # 2) overlay robot pose (optional)
        if pose is not None:
            rx, ry, ryaw = (pose if isinstance(pose, tuple) else (pose.x, pose.y, pose.yaw))
            i = int((rx - grid.origin_x) / grid.resolution)
            j = int((ry - grid.origin_y) / grid.resolution)
            if 0 <= i < W and 0 <= j < H:
                # robot marker = magenta square (thicker than before)
                r = 3
                j0, j1 = max(0, j - r), min(H, j + r + 1)
                i0, i1 = max(0, i - r), min(W, i + r + 1)
                img[j0:j1, i0:i1] = _np.array([255, 0, 255], dtype=_np.uint8)
                # heading arrow = white
                L = 15
                ie = int(i + L * math.cos(ryaw))
                je = int(j + L * math.sin(ryaw))
                draw_line(i, j, ie, je, (255, 255, 255))

        # 3) footprint polygon (cyan)
        if footprint_xy:
            poly_px = []
            for (x, y) in footprint_xy:
                i = int((x - grid.origin_x) / grid.resolution)
                j = int((y - grid.origin_y) / grid.resolution)
                if 0 <= i < W and 0 <= j < H:
                    poly_px.append((i, j))
            for k in range(len(poly_px)):
                (i0, j0) = poly_px[k]
                (i1, j1) = poly_px[(k + 1) % len(poly_px)]
                draw_line(i0, j0, i1, j1, (0, 255, 255))

        # --- STC overlays (if available) ---
        stc = getattr(self, "_last_stc", None)
        if stc is not None:
            # 4) inflated occupancy from STC (yellow tint)
            if show_occ_inf and getattr(stc, "occ_inf", None) is not None:
                occ = stc.occ_inf  # 0/255
                mask = occ == 255
                img[mask] = _np.array([255, 255, 0], dtype=_np.uint8)  # yellow

            # 5) subgrid centers (white dots) and/or megagrid classification boxes
            if show_subgrid and getattr(stc, "sub_free", None) is not None:
                sub = stc.sub_free  # 0/1
                t = stc.subcellSize
                ny, nx = sub.shape
                cx = (stc.g0x + t // 2) + t * _np.arange(nx)
                cy = (stc.g0y + t // 2) + t * _np.arange(ny)
                for sj in range(ny):
                    for si in range(nx):
                        if sub[sj, si] == 1:
                            i = int(_np.clip(cx[si], 0, W-1))
                            j = int(_np.clip(cy[sj], 0, H-1))
                            draw_point(i, j, (240, 240, 240))  # white dots

            if show_megagrid and getattr(stc, "mega_type", None) is not None:
                mega = stc.mega_type  # 0 blocked,1 partial,2 free
                M = stc.MegacellSize
                Ny, Nx = mega.shape
                for J in range(Ny):
                    for I in range(Nx):
                        mt = int(mega[J, I])
                        if mt == 0:
                            col = (60, 0, 0)       # dark red box
                        elif mt == 1:
                            col = (255, 140, 0)    # orange box
                        else:
                            col = (0, 160, 0)      # green box
                        # rectangle bounds
                        x0 = stc.g0x + I * M; y0 = stc.g0y + J * M
                        x1 = x0 + M;          y1 = y0 + M
                        # rectangle outline
                        draw_line(x0, y0, x1, y0, col)
                        draw_line(x1, y0, x1, y1, col)
                        draw_line(x1, y1, x0, y1, col)
                        draw_line(x0, y1, x0, y0, col)

            # 6) seams (edges between megacells)
            if show_seams and getattr(stc, "seam_info", None) is not None:
                C_FREE = (0, 255, 0)
                C_PART = (255, 165, 0)
                C_BLOCK = (255, 0, 0)
                for ((aJI, side), rec) in stc.seam_info.items():
                    et = rec.get("etype", "BLOCKED")
                    s = tuple(rec.get("start_px", (0, 0)))
                    e = tuple(rec.get("end_px", (0, 0)))
                    if et == "FREE":
                        col = C_FREE
                    elif et == "PARTIAL":
                        col = C_PART
                    else:
                        col = C_BLOCK
                    draw_line(s[0], s[1], e[0], e[1], col)
                    if et == "PARTIAL" and rec.get("bias", "") == "+":
                        mx = (s[0] + e[0]) // 2
                        my = (s[1] + e[1]) // 2
                        draw_point(mx, my, (255, 220, 120))

            # 7) spanning tree over FREE seams (cyan lines between mega centers)
            if show_tree and hasattr(stc, "tree_children"):
                M = stc.MegacellSize
                def mega_center_px(J, I):
                    x0 = stc.g0x + I * M; y0 = stc.g0y + J * M
                    return (x0 + M // 2, y0 + M // 2)
                for u, kids in stc.tree_children.items():
                    (J, I) = u
                    cu = mega_center_px(J, I)
                    for v in kids:
                        (JJ, II) = v
                        cv = mega_center_px(JJ, II)
                        draw_line(cu[0], cu[1], cv[0], cv[1], (0, 255, 255))  # cyan

        # 8) paths (dense &/or sparse)
        if show_path_dense:
            dense = getattr(self, "_last_dense_px_path", None)
            if dense and len(dense) > 1:
                for k in range(1, len(dense)):
                    i0, j0 = dense[k-1]; i1, j1 = dense[k]
                    draw_line(i0, j0, i1, j1, (255, 255, 0))  # yellow (dense)

        if show_path_sparse:
            sparse = getattr(self, "_last_sparse_px_path", None)
            if sparse and len(sparse) > 1:
                # draw path line in blue
                for k in range(1, len(sparse)):
                    i0, j0 = sparse[k-1]; i1, j1 = sparse[k]
                    draw_line(i0, j0, i1, j1, (0, 0, 255))  # blue (sparse path)
                # mark start (green) and end (red)
                si, sj = sparse[0]
                ei, ej = sparse[-1]
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        draw_point(si+di, sj+dj, (0, 255, 0))   # start = green
                        draw_point(ei+di, ej+dj, (255, 0, 0))   # end   = red

        # --- display window (pygame) with same fallback strategy ---
        try:
            import pygame
            pygame.init()
            surf = pygame.surfarray.make_surface(_np.flipud(img).swapaxes(0, 1))
            if scale != 1:
                surf = pygame.transform.scale(surf, (W * scale, H * scale))
            screen = pygame.display.set_mode(surf.get_size())
            pygame.display.set_caption("CoveragePlannerSTC Debug")
            screen.blit(surf, (0, 0))
            pygame.display.flip()

            import time
            t0 = time.time()
            running = True
            while running and (time.time() - t0) < wait_sec:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                pygame.time.wait(20)
            pygame.quit()
        except Exception:
            try:
                import cv2 as _cv2
                _cv2.imwrite("/tmp/coverage_planner_debug.png",
                            _cv2.cvtColor(img, _cv2.COLOR_RGB2BGR))
            except Exception:
                try:
                    from PIL import Image as _Image
                    _Image.fromarray(img).save("/tmp/coverage_planner_debug.png")
                except Exception:
                    pass


# ------------------------------- planner (STC glue) -------------------------------
class CoveragePlannerSTC:
    def __init__(self, robot_side_m_fallback: float = 0.50):
        """
        robot_side_m_fallback: used only if footprint is missing.
        """
        self.robot_side_m_fallback = float(robot_side_m_fallback)
        # for debug_show overlay
        self._last_dense_px_path = None
        self._last_sparse_px_path = None

    # ---------- px/world mapping (handles rotated costmap origins) ----------
    def _world_to_px(self, x: float, y: float, grid: MapGrid) -> tuple[int, int]:
        dx = x - grid.origin_x
        dy = y - grid.origin_y
        th = grid.origin_yaw
        c, s = math.cos(th), math.sin(th)
        xr =  c * dx + s * dy
        yr = -s * dx + c * dy
        i = int(round(xr / grid.resolution))
        j = int(round(yr / grid.resolution))
        return (i, j)

    def _px_to_world(self, i: int, j: int, grid: MapGrid) -> tuple[float, float]:
        xr = i * grid.resolution
        yr = j * grid.resolution
        th = grid.origin_yaw
        c, s = math.cos(th), math.sin(th)
        dx =  c * xr - s * yr
        dy =  s * xr + c * yr
        return (grid.origin_x + dx, grid.origin_y + dy)

    # ---------- masks for STC ----------
    def _make_masks(self, grid: MapGrid) -> tuple[np.ndarray, np.ndarray]:
        # Use the reader’s masks directly (already respect block_threshold & unknown policy)
        free_u8 = np.where(grid.free_mask, 255, 0).astype(np.uint8)
        obs_u8  = np.where(grid.occ_mask,  255, 0).astype(np.uint8)
        return free_u8, obs_u8

    # ---------- robot square side in pixels ----------
    def _robot_side_px(self, grid: MapGrid, footprint_xy: Optional[List[tuple]]) -> int:
        if footprint_xy and len(footprint_xy) >= 3:
            xs, ys = [], []
            for (x, y) in footprint_xy:
                i, j = self._world_to_px(x, y, grid)
                xs.append(i); ys.append(j)
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
            side = max(w, h)
        else:
            side = int(round(self.robot_side_m_fallback / grid.resolution))
        # even and at least 2 px
        if side % 2 == 1:
            side += 1
        return max(2, side)

    # ---------- simple corner compression on a pixel polyline ----------
    def _compress_corners_px(self, pts: List[tuple[int,int]]) -> List[tuple[int,int]]:
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        (px, py) = pts[0]
        (qx, qy) = pts[1]
        vx, vy = (qx - px, qy - py)
        for k in range(2, len(pts)):
            rx, ry = pts[k]
            wx, wy = (rx - qx, ry - qy)
            # keep q if direction changes
            if vx * wy - vy * wx != 0:
                out.append((qx, qy))
                vx, vy = wx, wy
            else:
                vx, vy = (vx + wx, vy + wy)
            qx, qy = rx, ry
        if out[-1] != pts[-1]:
            out.append(pts[-1])
        return out
    

    def plan(self, grid: MapGrid, *,
             start_pose: Optional[Pose2D] = None,
             roi: Optional[np.ndarray] = None,                # HxW uint8 (255=in, 0=out)
             footprint_xy: Optional[List[tuple]] = None       # [(x,y), ...] in map frame
             ) -> List[Pose2D]:
        """
        Returns sparse world-frame Pose2D waypoints suitable for Nav2.
        """
        # 1) Build masks
        free_u8, obs_u8 = self._make_masks(grid)

        # 2) Start point in pixels
        if start_pose is not None:
            sx, sy = self._world_to_px(start_pose.x, start_pose.y, grid)
            print(f"[Start] from TF: world=({start_pose.x:.3f},{start_pose.y:.3f}), "
                f"px=({sx},{sy}), yaw={math.degrees(start_pose.yaw):.1f}°")
        else:
            sx, sy = (grid.width // 2, grid.height // 2)
            wx, wy = self._px_to_world(sx, sy, grid)
            print(f"[Start] TF missing → default center: world=({wx:.3f},{wy:.3f}), "
                f"px=({sx},{sy}), yaw=0.0°")


        # 3) Robot square size in pixels
        side_px = self._robot_side_px(grid, footprint_xy)
        print(f"[Robot] using {side_px}px (~{side_px * grid.resolution:.3f} m)")


        # 4) Run STC

        stc = SmoothSTC(
            free_space_mask=free_u8,
            obstacle_mask=obs_u8,
            robot_side_px=int(side_px),
            start_px=(sx, sy),
            roi_mask=roi,
            debug_mode=False
        )


        try:
            stc.build_grid()
            # optional visibility:
            ny, nx = stc.subgrid_shape()
            Ny, Nx = stc.megagrid_shape()
            print(f"[STC] subgrid={ny}x{nx} subcell={stc.subcellSize}px  megagrid={Ny}x{Nx} mega={stc.MegacellSize}px")

            stc.build_seams(band_px=2)
            
            info = stc.build_tree_from_start()
            stc.start_px = stc._mega_center_px(*info["root"])   # <<< do this
            out = stc.build_sweep_path(decimate_px=1)
            dense_px: List[tuple[int,int]] = out.get("path_px", [])
            print(f"[DBG] sweep_path pxpoints={len(dense_px)}")
            print(f"[DBG] path_meta keys: {list(out.keys())}")

            dense_px: List[tuple[int,int]] = out.get("path_px", [])
        except Exception as e:
            print(f"[Planner] STC pipeline error: {e}")
            dense_px = []  # keep _last_stc so the Stage 1/2 overlays can still render

        self._last_stc = stc   # <-- add this line

        if not dense_px:
            self._last_dense_px_path = None
            self._last_sparse_px_path = None
            return []

        # 5) Compress corners for execution
        sparse_px = self._compress_corners_px(dense_px)

        # 6) Convert to world + compute yaw from local tangent
        waypoints: List[Pose2D] = []
        last_xy = None
        for (i, j) in sparse_px:
            x, y = self._px_to_world(i, j, grid)
            yaw = 0.0
            if last_xy is not None:
                dx = x - last_xy[0]; dy = y - last_xy[1]
                if abs(dx) + abs(dy) > 1e-9:
                    yaw = math.atan2(dy, dx)
            waypoints.append(Pose2D(x, y, yaw))
            last_xy = (x, y)

        # stash for debug overlay
        self._last_dense_px_path = dense_px
        self._last_sparse_px_path = sparse_px

        return waypoints

    def debug_show_planner(self,
                        grid: "MapGrid",
                        pose: "Pose2D|tuple|None" = None,
                        *,
                        footprint_xy: Optional[List[tuple]] = None,
                        scale: int = 3,
                        wait_sec: float = 10.0,
                        # toggles
                        show_cost: bool = True,
                        show_occ_inf: bool = False,
                        show_subgrid: bool = False,
                        show_megagrid: bool = False,
                        show_seams: bool = False,
                        show_tree: bool = False,
                        show_path_dense: bool = False,
                        show_subgrid_fill: bool = False,   # NEW
                        show_megagrid_fill: bool = False,  # NEW
                        show_path_sparse: bool = True) -> None:
        """
        Visualize costmap + STC internals with independent toggles.
        Requires that a plan has been run (so self._last_stc, path caches exist).
        """
        import numpy as _np

        H, W = grid.height, grid.width
        # --- base canvas ---
        img = _np.zeros((H, W, 3), dtype=_np.uint8)

        # 1) base costmap (grayscale + special colors)
        if show_cost:
            cost = grid.cost  # uint8 HxW
            gray = 255 - _np.clip(cost, 0, 252) * 255 // 252
            img[:, :, 0] = gray; img[:, :, 1] = gray; img[:, :, 2] = gray
            # unknown 255 -> magenta
            img[cost == 255] = _np.array([255, 0, 255], dtype=_np.uint8)
            # inflated 253 -> red; lethal 254 -> dark red
            img[cost == 253] = _np.array([255, 0, 0], dtype=_np.uint8)
            img[cost == 254] = _np.array([128, 0, 0], dtype=_np.uint8)
        else:
            img[:, :, :] = 40  # dark background

        # helpers
        def draw_point(i, j, rgb):
            if 0 <= j < H and 0 <= i < W:
                img[j, i] = _np.array(rgb, dtype=_np.uint8)

        def draw_line(i0, j0, i1, j1, rgb):
            di = abs(i1 - i0); dj = abs(j1 - j0)
            si = 1 if i0 < i1 else -1
            sj = 1 if j0 < j1 else -1
            err = di - dj
            ci, cj = i0, j0
            while True:
                draw_point(ci, cj, rgb)
                if ci == i1 and cj == j1:
                    break
                e2 = 2 * err
                if e2 > -dj:
                    err -= dj; ci += si
                if e2 < di:
                    err += di; cj += sj

        # 2) overlay robot pose (optional)
        if pose is not None:
            rx, ry, ryaw = (pose if isinstance(pose, tuple) else (pose.x, pose.y, pose.yaw))
            i = int((rx - grid.origin_x) / grid.resolution)
            j = int((ry - grid.origin_y) / grid.resolution)
            if 0 <= i < W and 0 <= j < H:
                # marker
                r = 2
                j0, j1 = max(0, j - r), min(H, j + r + 1)
                i0, i1 = max(0, i - r), min(W, i + r + 1)
                img[j0:j1, i0:i1] = _np.array([0, 255, 0], dtype=_np.uint8)
                # heading (blue)
                L = 12
                ie = int(i + L * math.cos(ryaw))
                je = int(j + L * math.sin(ryaw))
                draw_line(i, j, ie, je, (0, 128, 255))

        # 3) footprint polygon (cyan)
        if footprint_xy:
            poly_px = []
            for (x, y) in footprint_xy:
                i = int((x - grid.origin_x) / grid.resolution)
                j = int((y - grid.origin_y) / grid.resolution)
                if 0 <= i < W and 0 <= j < H:
                    poly_px.append((i, j))
            for k in range(len(poly_px)):
                (i0, j0) = poly_px[k]
                (i1, j1) = poly_px[(k + 1) % len(poly_px)]
                draw_line(i0, j0, i1, j1, (0, 255, 255))

        # --- STC overlays (if available) ---
        stc = getattr(self, "_last_stc", None)
        if stc is not None:
            # 4) inflated occupancy from STC (yellow tint)
            if show_occ_inf and getattr(stc, "occ_inf", None) is not None:
                occ = stc.occ_inf  # 0/255
                # blend: where occ==255, paint yellow-ish
                mask = occ == 255
                img[mask] = _np.array([255, 255, 0], dtype=_np.uint8)  # yellow

            # 5) subgrid centers (white dots) and/or megagrid classification boxes
            if show_subgrid and getattr(stc, "sub_free", None) is not None:
                sub = stc.sub_free  # 0/1
                t = stc.subcellSize
                ny, nx = sub.shape
                cx = (stc.g0x + t // 2) + t * _np.arange(nx)
                cy = (stc.g0y + t // 2) + t * _np.arange(ny)
                for sj in range(ny):
                    for si in range(nx):
                        if sub[sj, si] == 1:
                            i = int(_np.clip(cx[si], 0, W-1))
                            j = int(_np.clip(cy[sj], 0, H-1))
                            draw_point(i, j, (240, 240, 240))  # white dots

            if show_megagrid and getattr(stc, "mega_type", None) is not None:
                mega = stc.mega_type  # 0 blocked,1 partial,2 free
                M = stc.MegacellSize
                Ny, Nx = mega.shape
                for J in range(Ny):
                    for I in range(Nx):
                        mt = int(mega[J, I])
                        if mt == 0:
                            col = (60, 0, 0)       # dark red box
                        elif mt == 1:
                            col = (255, 140, 0)    # orange box
                        else:
                            col = (0, 160, 0)      # green box
                        # rectangle bounds
                        x0 = stc.g0x + I * M; y0 = stc.g0y + J * M
                        x1 = x0 + M;          y1 = y0 + M
                        # rectangle outline
                        draw_line(x0, y0, x1, y0, col)
                        draw_line(x1, y0, x1, y1, col)
                        draw_line(x1, y1, x0, y1, col)
                        draw_line(x0, y1, x0, y0, col)

            # 6) seams (edges between megacells)
            if show_seams and getattr(stc, "seam_info", None) is not None:
                # color scheme
                C_FREE = (0, 255, 0)
                C_PART = (255, 165, 0)
                C_BLOCK = (255, 0, 0)
                for ((aJI, side), rec) in stc.seam_info.items():
                    et = rec.get("etype", "BLOCKED")
                    s = tuple(rec.get("start_px", (0, 0)))
                    e = tuple(rec.get("end_px", (0, 0)))
                    if et == "FREE":
                        col = C_FREE
                    elif et == "PARTIAL":
                        col = C_PART
                    else:
                        col = C_BLOCK
                    draw_line(s[0], s[1], e[0], e[1], col)
                    # draw a tiny direction tick for PARTIAL allowed direction
                    if et == "PARTIAL" and rec.get("bias", "") == "+":
                        # place a small arrow mark near the middle
                        mx = (s[0] + e[0]) // 2
                        my = (s[1] + e[1]) // 2
                        draw_point(mx, my, (255, 220, 120))

            # 7) spanning tree over FREE seams (cyan lines between mega centers)
            if show_tree and hasattr(stc, "tree_children"):
                M = stc.MegacellSize
                def mega_center_px(J, I):
                    x0 = stc.g0x + I * M; y0 = stc.g0y + J * M
                    return (x0 + M // 2, y0 + M // 2)
                for u, kids in stc.tree_children.items():
                    (J, I) = u
                    cu = mega_center_px(J, I)
                    for v in kids:
                        (JJ, II) = v
                        cv = mega_center_px(JJ, II)
                        draw_line(cu[0], cu[1], cv[0], cv[1], (0, 255, 255))  # cyan

        # 8) paths (dense &/or sparse)
        if show_path_dense:
            dense = getattr(self, "_last_dense_px_path", None)
            if dense and len(dense) > 1:
                for k in range(1, len(dense)):
                    i0, j0 = dense[k-1]; i1, j1 = dense[k]
                    draw_line(i0, j0, i1, j1, (255, 255, 0))  # yellow

        if show_path_sparse:
            sparse = getattr(self, "_last_sparse_px_path", None)
            if sparse and len(sparse) > 1:
                # draw path line in blue
                for k in range(1, len(sparse)):
                    i0, j0 = sparse[k-1]; i1, j1 = sparse[k]
                    draw_line(i0, j0, i1, j1, (0, 0, 255))  # blue

                # draw all intermediate points (light green)
                for (i, j) in sparse[1:-1]:
                    draw_point(i, j, (0, 200, 100))

                # highlight start (bright green) and end (red)
                si, sj = sparse[0]
                ei, ej = sparse[-1]
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        draw_point(si+di, sj+dj, (0, 255, 0))   # START = green block
                        draw_point(ei+di, ej+dj, (255, 0, 0))   # END   = red block

        # --- SUBGRID FILL (green for free, dark red for occ) ---
        if show_subgrid_fill and getattr(stc, "sub_free", None) is not None:
            sub = stc.sub_free.astype(np.uint8)  # 0/1
            t = int(stc.subcellSize)
            ny, nx = sub.shape
            g0x, g0y = int(stc.g0x), int(stc.g0y)

            # fast tile fill by slicing
            for sj in range(ny):
                y0 = g0y + sj * t
                y1 = y0 + t
                if y0 >= H or y1 <= 0: 
                    continue
                y0c, y1c = max(0, y0), min(H, y1)
                # row slice once; then per column
                for si in range(nx):
                    x0 = g0x + si * t
                    x1 = x0 + t
                    if x0 >= W or x1 <= 0:
                        continue
                    x0c, x1c = max(0, x0), min(W, x1)
                    if sub[sj, si] == 1:
                        # free subcell → light green
                        img[y0c:y1c, x0c:x1c] = np.array([40, 190, 90], dtype=np.uint8)
                    else:
                        # occ/blocked subcell → dark red
                        img[y0c:y1c, x0c:x1c] = np.array([80, 15, 15], dtype=np.uint8)

        # --- MEGAGRID FILL (0=blocked,1=partial,2=free) ---
        if show_megagrid_fill and getattr(stc, "mega_type", None) is not None:
            M = int(stc.MegacellSize)
            Ny, Nx = stc.mega_type.shape
            for J in range(Ny):
                y0 = stc.g0y + J * M
                y1 = y0 + M
                if y0 >= H or y1 <= 0:
                    continue
                y0c, y1c = max(0, y0), min(H, y1)
                for I in range(Nx):
                    x0 = stc.g0x + I * M
                    x1 = x0 + M
                    if x0 >= W or x1 <= 0:
                        continue
                    x0c, x1c = max(0, x0), min(W, x1)
                    mt = int(stc.mega_type[J, I])
                    if   mt == 0: col = (60, 0, 0)       # blocked → dark red
                    elif mt == 1: col = (255, 140, 0)    # partial → orange
                    else:         col = (0, 160, 0)      # free → green
                    img[y0c:y1c, x0c:x1c] = np.array(col, dtype=np.uint8)


        # --- display window (pygame) with same fallback strategy ---
        try:
            import pygame
            pygame.init()
            surf = pygame.surfarray.make_surface(_np.flipud(img).swapaxes(0, 1))
            if scale != 1:
                surf = pygame.transform.scale(surf, (W * scale, H * scale))
            screen = pygame.display.set_mode(surf.get_size())
            pygame.display.set_caption("CoveragePlannerSTC Debug")
            screen.blit(surf, (0, 0))
            pygame.display.flip()

            import time
            t0 = time.time()
            running = True
            while running and (time.time() - t0) < wait_sec:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                pygame.time.wait(20)
            pygame.quit()
        except Exception:
            try:
                import cv2 as _cv2
                _cv2.imwrite("/tmp/coverage_planner_debug.png",
                            _cv2.cvtColor(img, _cv2.COLOR_RGB2BGR))
                # if you have a ROS2 node here, you can log:
                # self.node.get_logger().info("Saved /tmp/coverage_planner_debug.png")
            except Exception:
                try:
                    from PIL import Image as _Image
                    _Image.fromarray(img).save("/tmp/coverage_planner_debug.png")
                except Exception as e:
                    try:
                        # self.node.get_logger().warn(f"Could not show or save debug image: {e}")
                        pass
                    except Exception:
                        pass


class CoveragePlannerBCD:
    def __init__(self, robot_side_m_fallback: float = 0.50):
        """
        robot_side_m_fallback: used only if footprint is missing.
        """
        self.robot_side_m_fallback = float(robot_side_m_fallback)
        # for debug_show overlay reuse
        self._last_dense_px_path = None
        self._last_sparse_px_path = None
        self._last_bcd = None  # store the GridBCD instance

    # ---------- px/world mapping (handles rotated costmap origins) ----------
    def _world_to_px(self, x: float, y: float, grid: "MapGrid") -> tuple[int, int]:
        dx = x - grid.origin_x
        dy = y - grid.origin_y
        th = grid.origin_yaw
        c, s = math.cos(th), math.sin(th)
        xr =  c * dx + s * dy
        yr = -s * dx + c * dy
        i = int(round(xr / grid.resolution))
        j = int(round(yr / grid.resolution))
        return (i, j)

    def _px_to_world(self, i: int, j: int, grid: "MapGrid") -> tuple[float, float]:
        xr = i * grid.resolution
        yr = j * grid.resolution
        th = grid.origin_yaw
        c, s = math.cos(th), math.sin(th)
        dx =  c * xr - s * yr
        dy =  s * xr + c * yr
        return (grid.origin_x + dx, grid.origin_y + dy)

    # ---------- masks (reuse reader’s policy) ----------
    def _make_masks(self, grid: "MapGrid") -> tuple[np.ndarray, np.ndarray]:
        # Use the reader’s masks directly (already respect block_threshold & unknown policy)
        free_u8 = np.where(grid.free_mask, 255, 0).astype(np.uint8)
        obs_u8  = np.where(grid.occ_mask,  255, 0).astype(np.uint8)
        return free_u8, obs_u8

    # ---------- robot square side in pixels ----------
    def _robot_side_px(self, grid: "MapGrid", footprint_xy: Optional[List[tuple]]) -> int:
        if footprint_xy and len(footprint_xy) >= 3:
            xs, ys = [], []
            for (x, y) in footprint_xy:
                i, j = self._world_to_px(x, y, grid)
                xs.append(i); ys.append(j)
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
            side = max(w, h)
        else:
            side = int(round(self.robot_side_m_fallback / grid.resolution))
        # even and at least 2 px
        if side % 2 == 1:
            side += 1
        return max(2, side)

    # ---------- simple corner compression on a pixel polyline ----------
    def _compress_corners_px(self, pts: List[tuple[int,int]]) -> List[tuple[int,int]]:
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        (px, py) = pts[0]
        (qx, qy) = pts[1]
        vx, vy = (qx - px, qy - py)
        for k in range(2, len(pts)):
            rx, ry = pts[k]
            wx, wy = (rx - qx, ry - qy)
            # keep q if direction changes (cross != 0)
            if vx * wy - vy * wx != 0:
                out.append((qx, qy))
                vx, vy = wx, wy
            else:
                vx, vy = (vx + wx, vy + wy)
            qx, qy = rx, ry
        if out[-1] != pts[-1]:
            out.append(pts[-1])
        return out

    def plan(self, grid: "MapGrid", *,
             start_pose: Optional["Pose2D"] = None,
             roi: Optional[np.ndarray] = None,                # HxW uint8 (255=in, 0=out)
             footprint_xy: Optional[List[tuple]] = None       # [(x,y), ...] in map frame
             ) -> List["Pose2D"]:
        """
        Returns sparse world-frame Pose2D waypoints suitable for Nav2
        (zig-zag Grid-BCD sweeps instead of STC snake).
        """
        # 1) Build masks
        free_u8, obs_u8 = self._make_masks(grid)

        # 2) Start point in pixels
        if start_pose is not None:
            sx, sy = self._world_to_px(start_pose.x, start_pose.y, grid)
            print(f"[Start] from TF: world=({start_pose.x:.3f},{start_pose.y:.3f}), "
                  f"px=({sx},{sy}), yaw={math.degrees(start_pose.yaw):.1f}°")
        else:
            sx, sy = (grid.width // 2, grid.height // 2)
            wx, wy = self._px_to_world(sx, sy, grid)
            print(f"[Start] TF missing → default center: world=({wx:.3f},{wy:.3f}), "
                  f"px=({sx},{sy}), yaw=0.0°")

        # 3) Robot square size in pixels
        side_px = self._robot_side_px(grid, footprint_xy)
        print(f"[Robot] using {side_px}px (~{side_px * grid.resolution:.3f} m)")

        # 4) Run Grid-BCD pipeline
        bcd = GridBCD(
            free_space_mask=free_u8,
            obstacle_mask=obs_u8,
            robot_side_px=int(side_px),
            start_px=(sx, sy),
            roi_mask=roi,
            debug_mode=False
        )

        try:
            # Stage 1: grid
            grid_out = bcd.build_grid()
            ny, nx = bcd.subgrid_shape()
            Ny, Nx = bcd.megagrid_shape()
            print(f"[BCD] subgrid={ny}x{nx} subcell={bcd.subcellSize}px  megagrid={Ny}x{Nx} mega={bcd.MegacellSize}px")

            # Stage 2: partitions (+ optional 2b split into cells)
            parts = bcd.build_partitions(
                region_min_area=1,
                min_overlap=3,            # merge rows/cols more aggressively → fewer stripes
                dp_inside_large_slab=False,  # <-- turn off the DP for now
            )


            # If your Stage 2b is a separate function, uncomment the next line:
            # bcd.subdivide_regions_into_cells(max_cell_run=16, min_cell_area=2)  # <-- your 2b helper
            print(f"[BCD] cells={len(bcd.bcd_regions)}")

            # Stage 3: order the *cells* (indices into bcd.bcd_regions)
            order = bcd.build_cell_order(method="mst")
            print(f"[BCD] start_cell_idx={order['start_cell_idx']} K={order['num_cells']} order={order['order']}")

            # Stage 4: path synthesis (robust to empty stripes)
            out = bcd.build_sweep_path(decimate_px=1)
            dense_px: List[tuple[int,int]] = out.get("path_px", [])
            print(f"[DBG] cells_path pxpoints={len(dense_px)}")

        except Exception as e:
            print(f"[Planner] BCD pipeline error: {e}")
            dense_px = []

        # stash for debug overlay
        self._last_bcd = bcd

        if not dense_px:
            self._last_dense_px_path = None
            self._last_sparse_px_path = None
            return []

        # 5) Compress corners for execution
        sparse_px = self._compress_corners_px(dense_px)

        # 6) Convert to world + compute yaw from local tangent
        waypoints: List["Pose2D"] = []
        last_xy = None
        for (i, j) in sparse_px:
            x, y = self._px_to_world(i, j, grid)
            yaw = 0.0
            if last_xy is not None:
                dx = x - last_xy[0]; dy = y - last_xy[1]
                if abs(dx) + abs(dy) > 1e-9:
                    yaw = math.atan2(dy, dx)
            waypoints.append(Pose2D(x, y, yaw))
            last_xy = (x, y)


        # stash for overlay
        self._last_dense_px_path = dense_px
        self._last_sparse_px_path = sparse_px
        return waypoints

    def debug_show_planner(self,
                        grid: "MapGrid",
                        pose: "Pose2D|tuple|None" = None,
                        *,
                        footprint_xy: Optional[List[tuple]] = None,
                        scale: int = 3,
                        wait_sec: Optional[float] = None,  # None = no auto-close
                        # toggles
                        show_cost: bool = True,
                        show_occ_inf: bool = False,
                        show_subgrid: bool = False,
                        show_megagrid: bool = False,
                        show_partitions: bool = True,
                        show_stripes: bool = False,
                        show_path_dense: bool = False,
                        show_subgrid_fill: bool = False,
                        show_megagrid_fill: bool = False,
                        show_path_sparse: bool = True) -> None:
        """
        Interactive BCD viewer with pan/zoom (pygame).
        Controls:
        Mouse wheel: zoom    |  Left-drag: pan
        +/-: zoom            |  Arrows: pan by 50 px
        F: fit-to-window     |  R: reset (scale, origin)
        S: save PNG to /tmp/coverage_planner_bcd_debug.png
        Esc / window close: quit
        """
        import numpy as _np
        import pygame, time, math as _math

        # ----------------- render the RGB debug image exactly like before -----------------
        H, W = grid.height, grid.width
        img = _np.zeros((H, W, 3), dtype=_np.uint8)

        if show_cost:
            cost = grid.cost
            gray = 255 - _np.clip(cost, 0, 252) * 255 // 252
            img[:, :, 0] = gray; img[:, :, 1] = gray; img[:, :, 2] = gray
            img[cost == 255] = _np.array([255, 0, 255], dtype=_np.uint8)   # unknown
            img[cost == 253] = _np.array([255, 0, 0], dtype=_np.uint8)     # inflated
            img[cost == 254] = _np.array([128, 0, 0], dtype=_np.uint8)
        else:
            img[:, :, :] = 40

        def draw_point(i, j, rgb):
            if 0 <= j < H and 0 <= i < W:
                img[j, i] = _np.array(rgb, dtype=_np.uint8)

        def draw_line(i0, j0, i1, j1, rgb):
            di = abs(i1 - i0); dj = abs(j1 - j0)
            si = 1 if i0 < i1 else -1
            sj = 1 if j0 < j1 else -1
            err = di - dj
            ci, cj = i0, j0
            while True:
                draw_point(ci, cj, rgb)
                if ci == i1 and cj == j1:
                    break
                e2 = 2 * err
                if e2 > -dj:
                    err -= dj; ci += si
                if e2 < di:
                    err += di; cj += sj

        # Pose overlay
        if pose is not None:
            rx, ry, ryaw = (pose if isinstance(pose, tuple) else (pose.x, pose.y, pose.yaw))
            i = int((rx - grid.origin_x) / grid.resolution)
            j = int((ry - grid.origin_y) / grid.resolution)
            if 0 <= i < W and 0 <= j < H:
                r = 2
                j0, j1 = max(0, j - r), min(H, j + r + 1)
                i0, i1 = max(0, i - r), min(W, i + r + 1)
                img[j0:j1, i0:i1] = _np.array([0, 255, 0], dtype=_np.uint8)
                L = 12
                ie = int(i + L * _math.cos(ryaw))
                je = int(j + L * _math.sin(ryaw))
                draw_line(i, j, ie, je, (0, 128, 255))

        # Footprint overlay
        if footprint_xy:
            poly_px = []
            for (x, y) in footprint_xy:
                i = int((x - grid.origin_x) / grid.resolution)
                j = int((y - grid.origin_y) / grid.resolution)
                if 0 <= i < W and 0 <= j < H:
                    poly_px.append((i, j))
            for k in range(len(poly_px)):
                (i0, j0) = poly_px[k]
                (i1, j1) = poly_px[(k + 1) % len(poly_px)]
                draw_line(i0, j0, i1, j1, (0, 255, 255))

        # BCD overlays
        bcd = getattr(self, "_last_bcd", None)
        if bcd is not None:
            if show_occ_inf and getattr(bcd, "occ_inf", None) is not None:
                mask = bcd.occ_inf == 255
                img[mask] = _np.array([255, 255, 0], dtype=_np.uint8)

            if show_subgrid and getattr(bcd, "sub_free", None) is not None:
                sub = bcd.sub_free
                t = bcd.subcellSize
                ny, nx = sub.shape
                cx = (bcd.g0x + t // 2) + t * _np.arange(nx)
                cy = (bcd.g0y + t // 2) + t * _np.arange(ny)
                for sj in range(ny):
                    for si in range(nx):
                        if sub[sj, si] == 1:
                            i = int(_np.clip(cx[si], 0, W-1))
                            j = int(_np.clip(cy[sj], 0, H-1))
                            draw_point(i, j, (240, 240, 240))

            if show_megagrid and getattr(bcd, "mega_type", None) is not None:
                mega = bcd.mega_type
                M = bcd.MegacellSize
                Ny, Nx = mega.shape
                for J in range(Ny):
                    for I in range(Nx):
                        mt = int(mega[J, I])
                        if   mt == 0: col = (60, 0, 0)
                        elif mt == 1: col = (255, 140, 0)
                        else:         col = (0, 160, 0)
                        x0 = bcd.g0x + I * M; y0 = bcd.g0y + J * M
                        x1 = x0 + M;         y1 = y0 + M
                        draw_line(x0, y0, x1, y0, col)
                        draw_line(x1, y0, x1, y1, col)
                        draw_line(x1, y1, x0, y1, col)
                        draw_line(x0, y1, x0, y0, col)

            if show_subgrid_fill and getattr(bcd, "sub_free", None) is not None:
                sub = bcd.sub_free.astype(_np.uint8)
                t = int(bcd.subcellSize)
                ny, nx = sub.shape
                g0x, g0y = int(bcd.g0x), int(bcd.g0y)
                for sj in range(ny):
                    y0 = g0y + sj * t; y1 = y0 + t
                    if y0 >= H or y1 <= 0: continue
                    y0c, y1c = max(0, y0), min(H, y1)
                    for si in range(nx):
                        x0 = g0x + si * t; x1 = x0 + t
                        if x0 >= W or x1 <= 0: continue
                        x0c, x1c = max(0, x0), min(W, x1)
                        col = (40, 190, 90) if sub[sj, si] == 1 else (80, 15, 15)
                        img[y0c:y1c, x0c:x1c] = _np.array(col, dtype=_np.uint8)

            if show_megagrid_fill and getattr(bcd, "mega_type", None) is not None:
                M = int(bcd.MegacellSize)
                Ny, Nx = bcd.mega_type.shape
                for J in range(Ny):
                    y0 = bcd.g0y + J * M; y1 = y0 + M
                    if y0 >= H or y1 <= 0: continue
                    y0c, y1c = max(0, y0), min(H, y1)
                    for I in range(Nx):
                        x0 = bcd.g0x + I * M; x1 = x0 + M
                        if x0 >= W or x1 <= 0: continue
                        x0c, x1c = max(0, x0), min(W, x1)
                        mt = int(bcd.mega_type[J, I])
                        if   mt == 0: col = (60, 0, 0)
                        elif mt == 1: col = (255, 140, 0)
                        else:         col = (0, 160, 0)
                        img[y0c:y1c, x0c:x1c] = _np.array(col, dtype=_np.uint8)

            if show_partitions and hasattr(bcd, "bcd_labels"):
                labels = bcd.bcd_labels
                if labels.size > 0:
                    ny, nx = labels.shape
                    t = int(bcd.subcellSize)
                    g0x, g0y = int(bcd.g0x), int(bcd.g0y)
                    palette = _np.array([
                        [ 66, 135, 245], [245, 66, 93], [ 66, 245, 161], [245, 207, 66],
                        [163, 66, 245], [ 66, 245, 233], [245, 140, 66], [190, 245, 66]
                    ], dtype=_np.uint8)
                    for sj in range(ny):
                        y0 = g0y + sj * t; y1 = y0 + t
                        if y0 >= H or y1 <= 0: continue
                        y0c, y1c = max(0, y0), min(H, y1)
                        for si in range(nx):
                            lab = int(labels[sj, si])
                            if lab <= 0: continue
                            x0 = g0x + si * t; x1 = x0 + t
                            if x0 >= W or x1 <= 0: continue
                            x0c, x1c = max(0, x0), min(W, x1)
                            col = palette[(lab - 1) % len(palette)]
                            block = img[y0c:y1c, x0c:x1c]
                            img[y0c:y1c, x0c:x1c] = (0.6 * block + 0.4 * col).astype(_np.uint8)

            if show_stripes and hasattr(bcd, "bcd_regions"):
                def sub_center_px(sj, si):
                    t = bcd.subcellSize
                    x0 = bcd.g0x + si * t
                    y0 = bcd.g0y + sj * t
                    return (int(x0 + t // 2), int(y0 + t // 2))
                for r in getattr(bcd, "bcd_regions", []):
                    base_col = (0, 200, 255) if (r["id"] % 2 == 0) else (255, 200, 0)
                    for stripe in r.get("stripes", []):
                        if len(stripe) < 2:
                            if stripe:
                                i, j = sub_center_px(*stripe[0]); draw_point(i, j, base_col)
                            continue
                        for k in range(1, len(stripe)):
                            i0, j0 = sub_center_px(*stripe[k-1])
                            i1, j1 = sub_center_px(*stripe[k])
                            draw_line(i0, j0, i1, j1, base_col)

        # Path overlays
        if show_path_dense:
            dense = getattr(self, "_last_dense_px_path", None)
            if dense and len(dense) > 1:
                for k in range(1, len(dense)):
                    i0, j0 = dense[k-1]; i1, j1 = dense[k]
                    draw_line(i0, j0, i1, j1, (255, 255, 0))

        if show_path_sparse:
            sparse = getattr(self, "_last_sparse_px_path", None)
            if sparse and len(sparse) > 1:
                for k in range(1, len(sparse)):
                    i0, j0 = sparse[k-1]; i1, j1 = sparse[k]
                    draw_line(i0, j0, i1, j1, (0, 0, 255))
                si, sj = sparse[0]; ei, ej = sparse[-1]
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        draw_point(si+di, sj+dj, (0, 255, 0))
                        draw_point(ei+di, ej+dj, (255, 0, 0))

        # ----------------- interactive viewer (pan/zoom) -----------------
        base = _np.flipud(img).swapaxes(0, 1)  # W x H x 3 for pygame
        pygame.init()
        try:
            # Window
            start_w = min(max(640, int(W * scale)), 1920)
            start_h = min(max(480, int(H * scale)), 1200)
            screen = pygame.display.set_mode((start_w, start_h), pygame.RESIZABLE)
            pygame.display.set_caption("CoveragePlannerBCD Debug (interactive)")

            src = pygame.surfarray.make_surface(base)

            zoom = float(scale if scale > 0 else 1.0)
            ox, oy = 0.0, 0.0  # pan offsets in *screen* pixels
            dragging = False
            last_mouse = (0, 0)
            t0 = time.time()

            def get_scaled():
                sw = max(1, int(W * zoom))
                sh = max(1, int(H * zoom))
                return pygame.transform.smoothscale(src, (sw, sh))

            scaled = get_scaled()

            def clamp_pan():
                nonlocal ox, oy
                win_w, win_h = screen.get_size()
                max_x = max(0, scaled.get_width()  - win_w)
                max_y = max(0, scaled.get_height() - win_h)
                ox = float(_np.clip(ox, 0, max_x))
                oy = float(_np.clip(oy, 0, max_y))

            def fit_to_window():
                nonlocal zoom, scaled, ox, oy
                win_w, win_h = screen.get_size()
                if win_w < 1 or win_h < 1: return
                zoom = max(0.1, min(win_w / W, win_h / H))
                scaled = get_scaled()
                ox = max(0.0, (scaled.get_width()  - win_w) / 2.0)
                oy = max(0.0, (scaled.get_height() - win_h) / 2.0)

            def reset_view():
                nonlocal zoom, scaled, ox, oy
                zoom = float(scale if scale > 0 else 1.0)
                scaled = get_scaled()
                ox = oy = 0.0
                clamp_pan()

            def zoom_at(screen_pos, factor):
                nonlocal zoom, scaled, ox, oy
                sx, sy = screen_pos
                wx = ox + sx
                wy = oy + sy
                old = zoom
                zoom = float(_np.clip(zoom * factor, 0.1, 32.0))
                if abs(zoom - old) < 1e-6:
                    return
                scaled = get_scaled()
                ox = max(0.0, wx - sx)
                oy = max(0.0, wy - sy)
                clamp_pan()

            # auto-fit if scale<=0
            if scale <= 0:
                fit_to_window()

            clock = pygame.time.Clock()
            running = True
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.VIDEORESIZE:
                        screen = pygame.display.set_mode(event.size, pygame.RESIZABLE)
                        fit_to_window()
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            running = False
                        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                            zoom_at((screen.get_width()//2, screen.get_height()//2), 1.25)
                        elif event.key in (pygame.K_MINUS, pygame.K_UNDERSCORE):
                            zoom_at((screen.get_width()//2, screen.get_height()//2), 1/1.25)
                        elif event.key == pygame.K_f:
                            fit_to_window()
                        elif event.key == pygame.K_r:
                            reset_view()
                        elif event.key == pygame.K_s:
                            try:
                                import cv2 as _cv2
                                _cv2.imwrite("/tmp/coverage_planner_bcd_debug.png",
                                            _cv2.cvtColor(img, _cv2.COLOR_RGB2BGR))
                            except Exception:
                                from PIL import Image as _Image
                                _Image.fromarray(img).save("/tmp/coverage_planner_bcd_debug.png")
                        elif event.key == pygame.K_LEFT:
                            ox -= 50; clamp_pan()
                        elif event.key == pygame.K_RIGHT:
                            ox += 50; clamp_pan()
                        elif event.key == pygame.K_UP:
                            oy -= 50; clamp_pan()
                        elif event.key == pygame.K_DOWN:
                            oy += 50; clamp_pan()
                    elif event.type == pygame.MOUSEBUTTONDOWN:
                        if event.button == 1:
                            dragging = True
                            last_mouse = event.pos
                        elif event.button == 4:  # wheel up
                            zoom_at(event.pos, 1.25)
                        elif event.button == 5:  # wheel down
                            zoom_at(event.pos, 1/1.25)
                    elif event.type == pygame.MOUSEBUTTONUP:
                        if event.button == 1:
                            dragging = False
                    elif event.type == pygame.MOUSEMOTION and dragging:
                        mx, my = event.pos
                        dx = last_mouse[0] - mx
                        dy = last_mouse[1] - my
                        ox += dx; oy += dy
                        clamp_pan()
                        last_mouse = (mx, my)

                # auto-close, if requested
                if wait_sec is not None and (time.time() - t0) > wait_sec:
                    running = False

                screen.fill((0, 0, 0))
                screen.blit(scaled, (-ox, -oy))
                pygame.display.flip()
                clock.tick(60)

            pygame.quit()
        except Exception:
            # File fallback
            try:
                import cv2 as _cv2
                _cv2.imwrite("/tmp/coverage_planner_bcd_debug.png",
                            _cv2.cvtColor(img, _cv2.COLOR_RGB2BGR))
            except Exception:
                from PIL import Image as _Image
                _Image.fromarray(img).save("/tmp/coverage_planner_bcd_debug.png")


    # Optional: reuse your existing debug_show_planner if you like,
    # by swapping self._last_stc -> self._last_bcd in that function.


# ------------------------------ orchestrator node -----------------------------
# class CoverageNode(Node):
#     """
#     Plans a coverage path with CoveragePlannerSTC and executes it via Nav2's NavigateToPose.
#     All helpers are bundled into this class.
#     """
#     def __init__(self):
#         super().__init__("coverage_executor")

#         # ---- parameters (override with --ros-args -p name:=value) ----
#         self.costmap_service = self.declare_parameter("costmap_service", "/global_costmap/get_costmap").value
#         self.map_frame       = self.declare_parameter("map_frame", "map").value
#         self.base_frame      = self.declare_parameter("base_frame", "base_link").value
#         self.footprint_topic = self.declare_parameter("footprint_topic", "/global_costmap/published_footprint").value
#         self.block_threshold = int(self.declare_parameter("block_threshold", 253).value)
#         self.block_unknown   = bool(self.declare_parameter("block_unknown", True).value)

#         # Nav2 behavior knobs
#         self.nav_action_name = self.declare_parameter("nav_action_name", "/navigate_to_pose").value
#         self.goal_timeout_s  = float(self.declare_parameter("goal_timeout_sec", 120.0).value)
#         self.min_step_m      = float(self.declare_parameter("min_step_m", 0.10).value)   # skip tiny hops

#         # ---- subsystems ----
#         self.reader = CostmapReader(
#             self,
#             service_name=self.costmap_service,
#             map_frame=self.map_frame,
#             base_frame=self.base_frame,
#             footprint_topic=self.footprint_topic,
#             block_threshold=self.block_threshold,
#             block_unknown=self.block_unknown,
#         )
#         self.planner = CoveragePlannerSTC()

#         self.nav_client = ActionClient(self, NavigateToPose, self.nav_action_name)

#         # one-shot demo (plan + execute)
#         self.run_once()
#         self._shutdown()

#     # ------------------------------ high-level flow ------------------------------
#     def run_once(self):
#         # 1) Fetch costmap
#         grid = self.reader.fetch_costmap(call_timeout_sec=20.0)
#         self.get_logger().info(
#             f"[Costmap] {grid.width}x{grid.height} res={grid.resolution:.3f} "
#             f"origin=({grid.origin_x:.3f},{grid.origin_y:.3f}) yaw={math.degrees(grid.origin_yaw):.1f}°"
#         )

#         # 2) Pose
#         pose = self.reader.get_robot_pose()
#         if pose:
#             self.get_logger().info(
#                 f"[Pose] {self.base_frame} in {self.map_frame}: "
#                 f"x={pose.x:.3f}, y={pose.y:.3f}, yaw={math.degrees(pose.yaw):.1f}°"
#             )
#         else:
#             self.get_logger().warn("TF pose not available (map -> base_link). Using planner’s default start.")

#         # 3) Footprint
#         fp = self.reader.get_robot_footprint(timeout_sec=2.0)
#         if fp is None:
#             self.get_logger().warn(f"[Footprint] none on {self.footprint_topic}")
#         else:
#             self.get_logger().info(f"[Footprint] {len(fp)} vertices from {self.footprint_topic}")

#         # 4) Plan
#         path = self.planner.plan(grid, start_pose=pose, footprint_xy=fp)
#         self.get_logger().info(f"[Planner] produced {len(path)} waypoints.")

#         # 5) Visualize
#         self.planner.debug_show_planner(
#             grid, pose,
#             footprint_xy=fp,
#             scale=3, wait_sec=5.0,
#             show_cost=True,
#             show_tree=True,
#             show_path_dense=False,
#             show_path_sparse=True,
#             show_megagrid_fill=False
#         )

#         # 6) Execute
#         self.execute_path(path, self.map_frame)

#     # ------------------------------ helpers bundled inside ------------------------------
#     def _quat_from_yaw(self, yaw: float) -> Quaternion:
#         q = Quaternion()
#         q.z = math.sin(0.5 * yaw)
#         q.w = math.cos(0.5 * yaw)
#         return q

#     def _pose_stamped_from_pose2d(self, p, frame_id: str) -> PoseStamped:
#         msg = PoseStamped()
#         msg.header.stamp = self.get_clock().now().to_msg()
#         msg.header.frame_id = frame_id
#         msg.pose.position.x = float(p.x)
#         msg.pose.position.y = float(p.y)
#         msg.pose.orientation = self._quat_from_yaw(float(p.yaw))
#         return msg

#     def _euclid(self, a, b) -> float:
#         return math.hypot(a.x - b.x, a.y - b.y)

#     # ------------------------------ execution via Nav2 ------------------------------
#     def execute_path(self, path: List['Pose2D'], frame_id: str) -> None:
#         """
#         Streams the coverage waypoints to Nav2's NavigateToPose (one-by-one).
#         """
#         if not path:
#             self.get_logger().warn("[Exec] Empty path; nothing to do.")
#             return

#         # Filter tiny hops
#         filtered = [path[0]]
#         for p in path[1:]:
#             if self._euclid(p, filtered[-1]) >= self.min_step_m:
#                 filtered.append(p)
#         self.get_logger().info(f"[Exec] {len(filtered)} goals after filtering (min_step={self.min_step_m:.2f} m).")

#         # Wait for server
#         self.get_logger().info(f"[Exec] Waiting for action server '{self.nav_action_name}'…")
#         if not self.nav_client.wait_for_server(timeout_sec=10.0):
#             self.get_logger().error(f"[Exec] Nav2 action server '{self.nav_action_name}' not available.")
#             return
#         self.get_logger().info("[Exec] Action server ready.")

#         # Send sequential goals
#         for idx, p in enumerate(filtered, start=1):
#             goal = NavigateToPose.Goal()
#             goal.pose = self._pose_stamped_from_pose2d(p, frame_id)

#             self.get_logger().info(
#                 f"[Exec] ({idx}/{len(filtered)}) Sending goal: x={p.x:.3f}, y={p.y:.3f}, yaw={math.degrees(p.yaw):.1f}°"
#             )

#             send_future = self.nav_client.send_goal_async(goal)
#             rclpy.spin_until_future_complete(self, send_future, timeout_sec=3.0)
#             if not send_future.done() or send_future.result() is None:
#                 self.get_logger().error("[Exec] Failed to send goal (no response). Aborting.")
#                 return

#             goal_handle = send_future.result()
#             if not goal_handle.accepted:
#                 self.get_logger().warn("[Exec] Goal rejected by server; continuing to next.")
#                 continue

#             # Wait for result
#             result_future = goal_handle.get_result_async()
#             rclpy.spin_until_future_complete(self, result_future, timeout_sec=self.goal_timeout_s)
#             if not result_future.done():
#                 self.get_logger().warn("[Exec] Goal timeout; canceling…")
#                 try:
#                     cancel_future = goal_handle.cancel_goal_async()
#                     rclpy.spin_until_future_complete(self, cancel_future, timeout_sec=2.0)
#                 except Exception:
#                     pass
#                 return

#             result = result_future.result()
#             status = getattr(result, "status", 0)
#             if status == 4:  # SUCCEEDED
#                 self.get_logger().info(f"[Exec] Goal {idx} succeeded.")
#             else:
#                 self.get_logger().warn(f"[Exec] Goal {idx} finished with status={status}. Stopping.")
#                 return

#         self.get_logger().info("[Exec] Completed final waypoint.")

#     # ------------------------------ shutdown ------------------------------
#     def _shutdown(self):
#         try:
#             self.destroy_node()
#         finally:
#             rclpy.shutdown()


class CoverageNode(Node):
    """
    Plans a coverage path with SmoothSTC and (optionally) executes it via Nav2.
    Planning (STC) is wrapped in plan_stc_path() which returns the waypoints.
    """
    def __init__(self):
        super().__init__("coverage_executor")

        # ---- parameters ----
        self.costmap_service = self.declare_parameter("costmap_service", "/global_costmap/get_costmap").value
        self.map_frame       = self.declare_parameter("map_frame", "map").value
        self.base_frame      = self.declare_parameter("base_frame", "base_link").value
        self.footprint_topic = self.declare_parameter("footprint_topic", "/global_costmap/published_footprint").value
        self.block_threshold = int(self.declare_parameter("block_threshold", 253).value)
        self.block_unknown   = bool(self.declare_parameter("block_unknown", True).value)

        # Nav2 behavior knobs
        self.nav_action_name = self.declare_parameter("nav_action_name", "/navigate_to_pose").value
        self.goal_timeout_s  = float(self.declare_parameter("goal_timeout_sec", 120.0).value)
        self.min_step_m      = float(self.declare_parameter("min_step_m", 0.10).value)

        # ---- subsystems ----
        self.reader = CostmapReader(
            self,
            service_name=self.costmap_service,
            map_frame=self.map_frame,
            base_frame=self.base_frame,
            footprint_topic=self.footprint_topic,
            block_threshold=self.block_threshold,
            block_unknown=self.block_unknown,
        )

        # after self.reader, before planning/execution:
        self.trail = FootprintTrail(
            self,
            frame_id="odom",                       # since you're using /odom
            base_frame=self.base_frame,            # usually "base_link"
            pose_topic="/odom",
            footprint_topic=self.footprint_topic,  # falls back to square if missing
            output_topic="~/coverage_trail_strip_array",
            rate_hz=8.0,
            min_step_m=0.03,
        )
        self.trail.start()

        self.nav_client = ActionClient(self, NavigateToPose, self.nav_action_name)


        path = self.plan_bcd_path(visualize=True, wait_sec=5.0)

        self.execute_path(path, self.map_frame)
        self._shutdown()

    # ============================== STC API ==============================
    def plan_stc_path(self, *, visualize: bool = False, wait_sec: float = 5.0) -> List["Pose2D"]:
        """
        Fetches map/pose/footprint, runs SmoothSTC end-to-end, and returns Nav2-ready waypoints.
        If visualize=True, shows the standard debug overlay before returning.
        """
        # 1) Fetch costmap

        self.planner = CoveragePlannerSTC()

        grid = self.reader.fetch_costmap(call_timeout_sec=20.0)
        self.get_logger().info(
            f"[Costmap] {grid.width}x{grid.height} res={grid.resolution:.3f} "
            f"origin=({grid.origin_x:.3f},{grid.origin_y:.3f}) yaw={math.degrees(grid.origin_yaw):.1f}°"
        )

        # 2) Robot pose
        pose = self.reader.get_robot_pose()
        if pose:
            self.get_logger().info(
                f"[Pose] {self.base_frame} in {self.map_frame}: "
                f"x={pose.x:.3f}, y={pose.y:.3f}, yaw={math.degrees(pose.yaw):.1f}°"
            )
        else:
            self.get_logger().warn("TF pose not available (map -> base_link). Using planner’s default start.")

        # 3) Footprint
        fp = self.reader.get_robot_footprint(timeout_sec=2.0)
        if fp is None:
            self.get_logger().warn(f"[Footprint] none on {self.footprint_topic}")
        else:
            self.get_logger().info(f"[Footprint] {len(fp)} vertices from {self.footprint_topic}")

        # 4) Plan (pure STC; returns waypoints)
        try:
            path = self.planner.plan(grid, start_pose=pose, footprint_xy=fp)
            self.get_logger().info(f"[Planner] produced {len(path)} waypoints.")
        except Exception as e:
            self.get_logger().error(f"[Planner] STC error: {e}")
            path = []

        # 5) Optional visualization
        if visualize:
            try:
                self.planner.debug_show_planner(
                    grid, pose,
                    footprint_xy=fp,
                    scale=3, wait_sec=wait_sec,
                    show_cost=True,
                    show_tree=True,
                    show_path_dense=False,
                    show_path_sparse=True,
                    show_megagrid_fill=False,
                )
            except Exception as e:
                self.get_logger().warn(f"[Viz] Failed to render overlay: {e}")

        return path
    
    def plan_bcd_path(self, *, visualize: bool = False, wait_sec: float = 5.0) -> list[Pose2D]:

        self.planner = CoveragePlannerBCD()

        grid = self.reader.fetch_costmap(call_timeout_sec=20.0)
        pose = self.reader.get_robot_pose()
        fp   = self.reader.get_robot_footprint(timeout_sec=2.0)

        # Use the planner's own pipeline (sets _last_bcd/_last_* caches)
        path = self.planner.plan(grid, start_pose=pose, footprint_xy=fp)

        if visualize:
            try:
                self.planner.debug_show_planner(
                    grid, pose, footprint_xy=fp, scale=3, wait_sec=wait_sec,
                    show_cost=True,
                    show_partitions=True,
                    show_stripes=False,
                    show_megagrid_fill=False,
                    show_subgrid_fill=False,
                    show_path_dense=False,
                    show_path_sparse=True,
                    show_subgrid = False
                )
            except Exception as e:
                self.get_logger().warn(f"[Viz] Failed to render overlay: {e}")

        return path


    # ============================== EXECUTION ==============================
    def _quat_from_yaw(self, yaw: float) -> Quaternion:
        q = Quaternion()
        q.z = math.sin(0.5 * yaw)
        q.w = math.cos(0.5 * yaw)
        return q

    def _pose_stamped_from_pose2d(self, p, frame_id: str) -> PoseStamped:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.pose.position.x = float(p.x)
        msg.pose.position.y = float(p.y)
        msg.pose.orientation = self._quat_from_yaw(float(p.yaw))
        return msg

    def _euclid(self, a, b) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)


    def execute_path(self, path: List["Pose2D"], frame_id: str) -> None:
        """
        Streams coverage waypoints to Nav2's NavigateToPose (one-by-one).
        """


        if not path:
            self.get_logger().warn("[Exec] Empty path; nothing to do.")
            return

        # Filter tiny hops
        filtered = [path[0]]
        for p in path[1:]:
            if self._euclid(p, filtered[-1]) >= self.min_step_m:
                filtered.append(p)
        self.get_logger().info(f"[Exec] {len(filtered)} goals after filtering (min_step={self.min_step_m:.2f} m).")

        # Wait for server
        self.get_logger().info(f"[Exec] Waiting for action server '{self.nav_action_name}'…")
        if not self.nav_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error(f"[Exec] Nav2 action server '{self.nav_action_name}' not available.")
            return
        self.get_logger().info("[Exec] Action server ready.")

        # Send sequential goals
        for idx, p in enumerate(filtered, start=1):
            goal = NavigateToPose.Goal()
            goal.pose = self._pose_stamped_from_pose2d(p, frame_id)

            self.get_logger().info(
                f"[Exec] ({idx}/{len(filtered)}) goal: x={p.x:.3f}, y={p.y:.3f}, yaw={math.degrees(p.yaw):.1f}°"
            )

            send_future = self.nav_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, send_future, timeout_sec=3.0)
            if not send_future.done() or send_future.result() is None:
                self.get_logger().error("[Exec] Failed to send goal (no response). Aborting.")
                return

            goal_handle = send_future.result()
            if not goal_handle.accepted:
                self.get_logger().warn("[Exec] Goal rejected by server; continuing to next.")
                continue

            # Wait for result
            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future, timeout_sec=self.goal_timeout_s)
            if not result_future.done():
                self.get_logger().warn("[Exec] Goal timeout; canceling…")
                try:
                    cancel_future = goal_handle.cancel_goal_async()
                    rclpy.spin_until_future_complete(self, cancel_future, timeout_sec=2.0)
                except Exception:
                    pass
                return

            result = result_future.result()
            status = getattr(result, "status", 0)
            if status == 4:  # SUCCEEDED
                self.get_logger().info(f"[Exec] Goal {idx} succeeded.")
            else:
                self.get_logger().warn(f"[Exec] Goal {idx} finished with status={status}. Stopping.")
                return

        self.get_logger().info("[Exec] Completed final waypoint.")

    # ============================== shutdown ==============================
    def _shutdown(self):
        try:
            self.destroy_node()
        finally:
            rclpy.shutdown()



# ----------------------------------- main ------------------------------------
def main(args=None):
    rclpy.init(args=args)
    node = CoverageNode()

    try:
        rclpy.spin(node)   # gives time for service clients & TF listener
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
