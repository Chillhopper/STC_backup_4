# stc_planner_px.py  — Stage 1 only (grid build)

from __future__ import annotations
from typing import Tuple, Dict, List, Optional, Iterable
from enum import Enum
import math
import numpy as np
import cv2


class GridCell:
    """
    One robot-sized subcell from the BCD subgrid.
    Coordinates are stored both as indices (sj, si) and derived pixel/world geometry.
    """
    def __init__(self,
                 sj, si,                  # subgrid indices (row, col)
                 status,                  # EdgeType or int (0/1/2)
                 t_px,                    # subcell size in pixels
                 g0x, g0y,                # subgrid pixel origin
                 origin_x, origin_y,      # world origin (m)
                 origin_yaw,              # map yaw (rad)
                 resolution):             # m per pixel
        self.sj = int(sj)
        self.si = int(si)

        # --- accept either EdgeType or int; normalize to EdgeType
        if isinstance(status, EdgeType):
            self.status = status
        else:
            self.status = EdgeType(int(status))

        self.t_px = int(t_px)
        self.g0x = int(g0x)
        self.g0y = int(g0y)

        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.origin_yaw = float(origin_yaw)
        self.resolution = float(resolution)

        # pixel-space bbox (inclusive left/top, exclusive right/bottom)
        x0_px = self.g0x + self.si * self.t_px
        y0_px = self.g0y + self.sj * self.t_px
        x1_px = x0_px + self.t_px
        y1_px = y0_px + self.t_px
        self.bbox_px = (x0_px, y0_px, x1_px, y1_px)

        # pixel-space center
        cx_px = x0_px + self.t_px // 2
        cy_px = y0_px + self.t_px // 2
        self.center_px = (cx_px, cy_px)

        # world-space center (axis-aligned costmap)
        self.center_world = (
            self.origin_x + cx_px * self.resolution,
            self.origin_y + cy_px * self.resolution
        )

        # world-space bbox (meters)
        self.bbox_world = (
            self.origin_x + x0_px * self.resolution,
            self.origin_y + y0_px * self.resolution,
            self.origin_x + x1_px * self.resolution,
            self.origin_y + y1_px * self.resolution,
        )

        self.size_px = (self.t_px, self.t_px)
        self.size_m  = (self.t_px * self.resolution, self.t_px * self.resolution)

    # --- helpers (fix: use self.status, not self.etype)
    def is_free(self):    return self.status == EdgeType.FREE
    def is_blocked(self): return self.status == EdgeType.BLOCKED
    def is_partial(self): return self.status == EdgeType.PARTIAL

class EdgeType(Enum):
    BLOCKED = 0
    PARTIAL = 1
    FREE    = 2


class Side(Enum):
    NORTH = 0
    EAST  = 1
    SOUTH = 2
    WEST  = 3


# ---------------- CoverageMemory (GridCell-native) ----------------
Idx = Tuple[int, int]  # (sj, si)

class CoverageMemory:
    """
    Minimal coverage DB:
      - Stores GridCells indexed by (sj, si)
      - Tracks which cells are marked covered
    """

    def __init__(self, cells: Optional[List["GridCell"]] = None):
        self._cells: Dict[Idx, "GridCell"] = {}
        self._covered: set[Idx] = set()
        if cells:
            self.set_cells(cells)

    # --- cell catalog ---
    def set_cells(self, cells: Iterable["GridCell"]) -> None:
        """Replace the entire catalog; drop coverage for missing cells."""
        self._cells = {(c.sj, c.si): c for c in cells}
        self._covered &= set(self._cells.keys())

    def upsert_cells(self, cells: Iterable["GridCell"]) -> None:
        """Insert or replace cells; preserves coverage flags if present."""
        for c in cells:
            self._cells[(c.sj, c.si)] = c

    def get_cell(self, sj: int, si: int) -> Optional["GridCell"]:
        return self._cells.get((sj, si))

    def all_indices(self) -> List[Idx]:
        return list(self._cells.keys())

    def all_cells(self) -> List["GridCell"]:
        return list(self._cells.values())

    # --- coverage flags ---
    def mark_covered(self, sj: int, si: int) -> None:
        if (sj, si) in self._cells:
            self._covered.add((sj, si))

    def mark_uncovered(self, sj: int, si: int) -> None:
        self._covered.discard((sj, si))

    def mark_many(self, idxs: Iterable[Idx]) -> None:
        for sj, si in idxs:
            if (sj, si) in self._cells:
                self._covered.add((sj, si))

    def reset_coverage(self) -> None:
        self._covered.clear()

    def is_covered(self, sj: int, si: int) -> bool:
        return (sj, si) in self._covered

    # --- queries ---
    def covered_indices(self) -> List[Idx]:
        return [idx for idx in self._covered if idx in self._cells]

    def uncovered_indices(self) -> List[Idx]:
        return [idx for idx in self._cells if idx not in self._covered]

    def covered_count(self) -> int:
        return len(self.covered_indices())

    def total_count(self) -> int:
        return len(self._cells)

    def coverage_ratio(self) -> float:
        t = self.total_count()
        return (self.covered_count() / t) if t else 0.0


class SmoothSTC:
    """
    Pixel-native Smooth-STC planner (Stage 1: grid build).
    Inputs/outputs are in pixels. No traversal yet.
    """

    def __init__(self,
                 free_space_mask: np.ndarray,      # uint8, 0=occ, 255=free
                 obstacle_mask:   np.ndarray,      # uint8, 0/255
                 robot_side_px:   float,           # square robot/tool side (px)
                 start_px:        Tuple[int, int], # (u, v) px (for later stages)
                 *,
                 margin_px: int = 2,               # lane overlap so strips meet
                 right_hand: bool = True,
                 partial_seam_thresh: float = 0.05,
                 turn_radius_px: int = 6,
                 roi_mask: Optional[np.ndarray] = None,
                 debug_mode: bool = False):
        # store
        self.fs_mask  = self._as_u8(free_space_mask, "free_space_mask")
        self.ob_mask  = self._as_u8(obstacle_mask,   "obstacle_mask")
        self.roi_mask = None if roi_mask is None else self._as_u8(roi_mask, "roi_mask")
        self.edge_types: Dict[Tuple[int,int], Dict[Tuple[int,int], Tuple[EdgeType, int]]] = {}
        self.seam_info: Dict[Tuple[Tuple[int,int], Side], Dict] = {}

        self.H, self.W = self.fs_mask.shape
        if self.ob_mask.shape != (self.H, self.W):
            raise ValueError("obstacle_mask shape mismatch with free_space_mask")

        self.robot_side_px = float(robot_side_px)
        self.start_px      = (int(start_px[0]), int(start_px[1]))

        # knobs
        self.margin_px           = int(margin_px)
        self.right_hand          = bool(right_hand)
        self.partial_seam_thresh = float(partial_seam_thresh)
        self.turn_radius_px      = int(turn_radius_px)
        self.debug_mode          = bool(debug_mode)

        # derived (computed once)
        self.subcellSize: int = 0   # sub-cell size (even)
        self.MegacellSize: int = 0   # mega-cell size (= 2 * subcellSize)
        self.robotInflation: int = 0   # inflation radius for square robot (= ceil(s/√2))
        self.params: Dict[str, int | float | str] = {}
        self._compute_params()

        # will be set by build_grid()
        self.occ_inf: Optional[np.ndarray] = None   # inflated occupancy 0/255
        self.sub_free: Optional[np.ndarray] = None  # (ny, nx) 0/1
        self.mega_type: Optional[np.ndarray] = None # (Ny, Nx) 0=BLOCKED,1=PARTIAL,2=FREE

    # ---------- PUBLIC: Stage 1 ----------
    def build_grid(self) -> Dict:
        """
        Stage 1 of SmSTC: build the tiling.
          0) Inflate obstacles in C-space (rotation-safe for square)
          1) Tile into subcellSize sub-cells; center-test for free/occ
          2) Classify 2x2 sub-cells as mega-cells: BLOCKED / PARTIAL / FREE

        Returns a dict with occ_inf, sub_free, mega_type, and params.
        """
        self.occ_inf = self._inflate_cspace_square()
        occ = self._apply_roi(self.occ_inf)

        self.sub_free = self._build_subcell_grid(occ)
        self.mega_type = self._classify_megacells(self.sub_free)

        return {
            "occ_inf":   self.occ_inf,          # uint8 0/255
            "sub_free":  self.sub_free.copy(),  # uint8 0/1
            "mega_type": self.mega_type.copy(), # uint8 {0,1,2}
            "params":    self.params | {
                "image_size": (self.W, self.H),
                "subgrid_shape": self.sub_free.shape if self.sub_free is not None else None,
                "megagrid_shape": self.mega_type.shape if self.mega_type is not None else None,
            }
        }

    # ---------- PARAMS & UTILS ----------
    def _compute_params(self) -> None:
        """
        Derive pixel constants from robot size + margin:
         - subcellSize = round(robot_side_px - 2*margin_px), forced even and >= 2
         - MegacellSize = 2 * subcellSize
         - robotInflation = ceil(robot_side_px / sqrt(2))  (rotation-safe inflation for a square robot)
        """
        t = max(2, int(round(self.robot_side_px - 2*self.margin_px)))
        if t % 2 == 1:
            t += 1
        self.subcellSize = t
        self.MegacellSize = 2 * self.subcellSize
        self.robotInflation = int(math.ceil(self.robot_side_px / math.sqrt(2.0)))

        # self.robotInflation = 1
        
        # center the leftover pixels so grid is centered on the image
        self.g0x = (self.W % self.MegacellSize) // 2
        self.g0y = (self.H % self.MegacellSize) // 2


        self.params = {
            "lane_spacing_px": self.subcellSize,
            "subcell_px":      self.subcellSize,
            "megacell_px":     self.MegacellSize,
            "inflate_px":      self.robotInflation,
            "handedness":      "right" if self.right_hand else "left",
            "partial_seam_thresh": self.partial_seam_thresh,
            "turn_radius_px":  self.turn_radius_px,
        }

    def _as_u8(self, arr: np.ndarray, name: str) -> np.ndarray:
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"{name} must be a numpy array")
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2D (H, W)")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8, copy=False)
        return arr

    # ---------- STAGE 0: C-space inflation & ROI ----------
    def _inflate_cspace_square(self) -> np.ndarray:
        """
        Build an occupancy mask (0=free, 255=occupied) and inflate by robotInflation using a square kernel.
        Safe for a square robot that may rotate (circumradius = s/√2).
        """
        # Base occupancy: anything that's an obstacle OR outside free space is occupied.
        occ = np.zeros((self.H, self.W), dtype=np.uint8)
        occ[self.ob_mask > 0] = 255
        occ[self.fs_mask == 0] = 255

        # Inflate
        k = 2 * max(self.robotInflation, 0) + 1
        if k > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
            occ = cv2.dilate(occ, kernel)
        return occ

    def _apply_roi(self, occ_inf: np.ndarray) -> np.ndarray:
        """
        If ROI is given, mark everything OUTSIDE ROI as occupied.
        """
        if self.roi_mask is None:
            return occ_inf
        out = occ_inf.copy()
        out[self.roi_mask == 0] = 255
        return out

    # ---------- STAGE 1: tiling ----------
    def _build_subcell_grid(self, occ_inf: np.ndarray) -> np.ndarray:
        t = self.subcellSize
        ny = (self.H - self.g0y) // t
        nx = (self.W - self.g0x) // t
        if ny == 0 or nx == 0:
            return np.zeros((0, 0), dtype=np.uint8)

        cx = (self.g0x + t // 2) + t * np.arange(nx)
        cy = (self.g0y + t // 2) + t * np.arange(ny)
        Cx, Cy = np.meshgrid(np.clip(cx, 0, self.W - 1), np.clip(cy, 0, self.H - 1))
        sampled = occ_inf[Cy, Cx]   # 0 free, 255 occ
        return (sampled == 0).astype(np.uint8)


    def _classify_megacells(self, sub_free: np.ndarray) -> np.ndarray:
        """
        mega_type[J,I] from 2x2 sub-cells:
           sum == 0 → BLOCKED(0)
           sum == 4 → FREE(2)
           else     → PARTIAL(1)
        """
        ny, nx = sub_free.shape
        Ny = ny // 2
        Nx = nx // 2
        if Ny == 0 or Nx == 0:
            return np.zeros((0, 0), dtype=np.uint8)

        # reshape to (Ny,2,Nx,2) then sum the 2x2 blocks
        resh = sub_free[:2*Ny, :2*Nx].reshape(Ny, 2, Nx, 2)
        sums = resh.sum(axis=(1, 3))  # (Ny, Nx) values in {0..4}

        mega = np.zeros((Ny, Nx), dtype=np.uint8)
        mega[sums == 0] = 0  # BLOCKED
        mega[(sums > 0) & (sums < 4)] = 1  # PARTIAL
        mega[sums == 4] = 2  # FREE
        return mega

    # ---------- convenience ----------
    def subgrid_shape(self) -> Tuple[int, int]:
        t = self.subcellSize
        return ((self.H - self.g0y) // t, (self.W - self.g0x) // t)

    def megagrid_shape(self) -> Tuple[int, int]:
        M = self.MegacellSize
        return ((self.H - self.g0y) // M, (self.W - self.g0x) // M)


    # =============== STAGE 2: SEAMS (classification + bias) ===================
    def build_seams(self, band_px: int = 2) -> Dict:
        """
        Classify seams (shared boundaries) between neighboring mega-cells.
        Adds a directed adjacency map in self.edge_types.
        - FREE: bidirectional (bias=0)
        - PARTIAL: one allowed direction only (bias=+1 on the allowed arc)
        - BLOCKED: omitted
        Returns a dict with edge_types and seam_info for debugging/inspection.
        """
        if self.mega_type is None or self.occ_inf is None:
            raise RuntimeError("build_grid() must be called before build_seams().")

        Ny, Nx = self.mega_type.shape
        M = self.MegacellSize
        t = self.subcellSize
        b = max(1, int(band_px))
        w_int = max(1, t // 4)  # interior band depth for bias

        self.edge_types = { (J,I): {} for J in range(Ny) for I in range(Nx) }
        self.seam_info = {}

        # Only need to evaluate EAST and SOUTH seams to avoid duplicates; we’ll add reverse arcs as needed
        directions = [(Side.EAST, (0, +1)), (Side.SOUTH, (+1, 0))]

        for J in range(Ny):
            for I in range(Nx):
                a_type = int(self.mega_type[J, I])
                if a_type == 0:  # BLOCKED mega => no outgoing edges
                    continue

                for side, (dJ, dI) in directions:
                    J2, I2 = J + dJ, I + dI
                    if not (0 <= J2 < Ny and 0 <= I2 < Nx):
                        continue
                    b_type = int(self.mega_type[J2, I2])
                    if b_type == 0:
                        # neighbor mega is fully blocked; seam is effectively blocked
                        self._store_seam_info((J,I), side, (J2,I2), EdgeType.BLOCKED, 0, band_px=b)
                        continue

                    # Extract the seam band
                    ys, xs = self._seam_band_coords(J, I, side, band=b)
                    band = self.occ_inf[ys, xs]  # 0=free, 255=occ

                    # Decide orientation: vertical band → long axis is y; horizontal → x
                    vertical = side in (Side.EAST, Side.WEST)
                    # free along long axis if ALL pixels across band width are free at that coordinate
                    free_line = (band == 0).all(axis=1 if vertical else 0)
                    L_free = self._longest_true_run(free_line)

                    # Label by passability
                    if L_free >= t:
                        etype = EdgeType.FREE
                    elif L_free == 0:
                        etype = EdgeType.BLOCKED
                    else:
                        etype = EdgeType.PARTIAL  # can "touch" but not pass a full D width

                    if etype == EdgeType.BLOCKED:
                        self._store_seam_info((J,I), side, (J2,I2), etype, L_free, band_px=b)
                        continue

                    if etype == EdgeType.FREE:
                        # Add both directions
                        self.edge_types[(J,I)][(J2,I2)] = (EdgeType.FREE, 0)
                        self.edge_types[(J2,I2)][(J,I)] = (EdgeType.FREE, 0)
                        self._store_seam_info((J,I), side, (J2,I2), EdgeType.FREE, L_free, band_px=b)
                        # Also store the reciprocal seam info for consistency (opposite side)
                        opp = self._opposite_side(side)
                        self._store_seam_info((J2,I2), opp, (J,I), EdgeType.FREE, L_free, band_px=b)
                        continue

                    # PARTIAL: compute a direction bias via interior bands
                    free_A = self._interior_free_count(J, I, side, w_int)
                    free_B = self._interior_free_count(J2, I2, self._opposite_side(side), w_int)

                    # Allow entering from the side whose neighbor interior is freer
                    # (i.e., move A→B if B has more free space at its boundary)
                    if free_B > free_A:
                        self.edge_types[(J,I)][(J2,I2)] = (EdgeType.PARTIAL, +1)  # allowed
                        # reverse not allowed; omit
                        self._store_seam_info((J,I), side, (J2,I2), EdgeType.PARTIAL, L_free, band_px=b, bias="+")
                        self._store_seam_info((J2,I2), self._opposite_side(side), (J,I), EdgeType.BLOCKED, L_free, band_px=b)
                    else:
                        self.edge_types[(J2,I2)][(J,I)] = (EdgeType.PARTIAL, +1)
                        self._store_seam_info((J2,I2), self._opposite_side(side), (J,I), EdgeType.PARTIAL, L_free, band_px=b, bias="+")
                        self._store_seam_info((J,I), side, (J2,I2), EdgeType.BLOCKED, L_free, band_px=b)

        return {"edge_types": self.edge_types, "seam_info": self.seam_info}

    # ----------------- seam helpers -----------------

    def _mega_rect(self, J: int, I: int) -> Tuple[int,int,int,int]:
        M = self.MegacellSize
        x0 = self.g0x + I * M
        y0 = self.g0y + J * M
        return x0, y0, x0 + M, y0 + M


    def _seam_band_coords(self, J: int, I: int, side: Side, band: int) -> Tuple[slice, slice]:
        """Return (ys, xs) slices for a thin band centered on the seam of mega (J,I) at given side."""
        x0, y0, x1, y1 = self._mega_rect(J, I)
        b = max(1, int(band))
        if side == Side.NORTH:
            ys = slice(max(0, y0 - b), min(self.H, y0 + b))
            xs = slice(x0, x1)
        elif side == Side.SOUTH:
            ys = slice(max(0, y1 - b), min(self.H, y1 + b))
            xs = slice(x0, x1)
        elif side == Side.EAST:
            ys = slice(y0, y1)
            xs = slice(max(0, x1 - b), min(self.W, x1 + b))
        elif side == Side.WEST:
            ys = slice(y0, y1)
            xs = slice(max(0, x0 - b), min(self.W, x0 + b))
        else:
            raise ValueError("bad side")
        return ys, xs

    def _interior_free_count(self, J: int, I: int, side: Side, width: int) -> int:
        """
        Count free pixels in a narrow interior strip just inside mega (J,I) along 'side'.
        Used to decide PARTIAL seam bias.
        """
        x0, y0, x1, y1 = self._mega_rect(J, I)
        w = max(1, int(width))
        if side == Side.NORTH:
            ys = slice(max(0, y0), min(self.H, y0 + w))
            xs = slice(x0, x1)
        elif side == Side.SOUTH:
            ys = slice(max(0, y1 - w), min(self.H, y1))
            xs = slice(x0, x1)
        elif side == Side.EAST:
            ys = slice(y0, y1)
            xs = slice(max(0, x1 - w), min(self.W, x1))
        elif side == Side.WEST:
            ys = slice(y0, y1)
            xs = slice(max(0, x0), min(self.W, x0 + w))
        band = self.occ_inf[ys, xs]
        return int((band == 0).sum())

    def _longest_true_run(self, bool_line: np.ndarray) -> int:
        """Return length of the longest contiguous True run in a 1D boolean array."""
        if bool_line.size == 0:
            return 0
        # pad with a False to flush the last run
        b = np.concatenate([bool_line.view(np.uint8), np.array([0], dtype=np.uint8)])
        # positions where value changes
        diff = np.diff(np.concatenate([[0], b, [0]]))
        # starts where diff==1, ends where diff==-1
        starts = np.flatnonzero(diff == 1)
        ends   = np.flatnonzero(diff == -1)
        if starts.size == 0:
            return 0
        lengths = ends - starts
        return int(lengths.max())

    def _opposite_side(self, side: Side) -> Side:
        return {
            Side.NORTH: Side.SOUTH,
            Side.SOUTH: Side.NORTH,
            Side.EAST:  Side.WEST,
            Side.WEST:  Side.EAST,
        }[side]

    def _seam_start_end(self, J: int, I: int, side: Side) -> Tuple[Tuple[int,int], Tuple[int,int]]:
        """Clockwise-oriented seam endpoints (start→end) on mega (J,I)."""
        x0, y0, x1, y1 = self._mega_rect(J, I)
        if side == Side.NORTH:
            return (x0, y0), (x1, y0)   # move EAST
        if side == Side.EAST:
            return (x1, y0), (x1, y1)   # move SOUTH
        if side == Side.SOUTH:
            return (x1, y1), (x0, y1)   # move WEST
        if side == Side.WEST:
            return (x0, y1), (x0, y0)   # move NORTH
        raise ValueError("bad side")

    def _store_seam_info(self, aJI, side: Side, bJI, etype: EdgeType, L_free: int, band_px: int, bias: str = ""):
        """Keep a small record for inspection / later traversal."""
        s, e = self._seam_start_end(*aJI, side)
        self.seam_info[(aJI, side)] = {
            "neighbor": bJI,
            "etype": etype.name,
            "start_px": s,
            "end_px": e,
            "band_px": int(band_px),
            "L_free": int(L_free),
            "bias": bias,  # "+" if allowed PARTIAL direction from 'aJI' to neighbor
        }


    # --- Stage 3: pick start mega + build a FREE-edges spanning tree ---

    def mega_index_from_px(self, pt_px: Tuple[int, int]) -> Tuple[int, int]:
        """Map pixel (x,y) to mega indices (J,I), honoring g0 offsets and clamping."""
        x, y = int(pt_px[0]), int(pt_px[1])
        M = self.MegacellSize

        # effective grid spans from g0 to (W,H) exclusive
        Nx = (self.W - self.g0x) // M
        Ny = (self.H - self.g0y) // M
        if Nx <= 0 or Ny <= 0:
            return (0, 0)

        I = (x - self.g0x) // M
        J = (y - self.g0y) // M
        I = max(0, min(Nx - 1, I))
        J = max(0, min(Ny - 1, J))
        return (J, I)


    def _is_usable_root(self, ji: Tuple[int,int]) -> bool:
        """Usable if not BLOCKED and has at least one FREE seam (degree>0 over FREE arcs)."""
        if self.mega_type is None or self.edge_types is None:
            return False
        J, I = ji
        if int(self.mega_type[J, I]) == 0:
            return False
        # has any FREE neighbor?
        for (_nbr, (etype, _bias)) in self.edge_types.get(ji, {}).items():
            if etype == EdgeType.FREE:
                return True
        return False

    def choose_start_mega(self) -> Tuple[int,int]:
        """Pick start mega from start_px or nearest usable by BFS."""
        if self.mega_type is None or not self.edge_types:
            raise RuntimeError("build_grid() and build_seams() must run first.")

        Ny, Nx = self.mega_type.shape
        start_ji = self.mega_index_from_px(self.start_px)
        if self._is_usable_root(start_ji):
            return start_ji

        # BFS over mega lattice (4-neighbors) to find nearest usable
        from collections import deque
        q = deque([start_ji])
        seen = set([start_ji])
        while q:
            J, I = q.popleft()
            for dJ, dI in ((-1,0),(0,1),(1,0),(0,-1)):
                JJ, II = J + dJ, I + dI
                if 0 <= JJ < Ny and 0 <= II < Nx:
                    ji2 = (JJ, II)
                    if ji2 in seen:
                        continue
                    seen.add(ji2)
                    if self._is_usable_root(ji2):
                        return ji2
                    q.append(ji2)

        # Fallback: scan for ANY usable cell
        for J in range(Ny):
            for I in range(Nx):
                if self._is_usable_root((J,I)):
                    return (J, I)

        raise RuntimeError("No usable mega found (no FREE corridors in the map).")

    def _side_from_delta(self, a: Tuple[int,int], b: Tuple[int,int]) -> Side:
        """Which side of 'a' leads to neighbor 'b' (4-neighbors only)."""
        J, I = a; JJ, II = b
        dJ, dI = JJ - J, II - I
        if   dJ == 0 and dI == +1: return Side.EAST
        elif dJ == +1 and dI == 0: return Side.SOUTH
        elif dJ == 0 and dI == -1: return Side.WEST
        elif dJ == -1 and dI == 0: return Side.NORTH
        else:
            raise ValueError("Nodes are not 4-neighbors")

    def build_spanning_tree(self, root_ji: Tuple[int,int]):
        """
        DFS over FREE edges only, but with a heuristic neighbor ordering to
        favor longer straight traversals and fewer turns.
        Returns (parent, children, entry_side).
        """
        if not self.edge_types:
            raise RuntimeError("build_seams() must run first.")

        parent: Dict[Tuple[int,int], Optional[Tuple[int,int]]] = {}
        children: Dict[Tuple[int,int], List[Tuple[int,int]]] = {}
        entry_side: Dict[Tuple[int,int], Side] = {}

        for node in self.edge_types.keys():
            children[node] = []
            parent[node] = None

        # Dir indices for turn-costs
        dir_idx = {Side.EAST:0, Side.SOUTH:1, Side.WEST:2, Side.NORTH:3}
        def turn_cost(heading_side: Side, via_side: Side) -> int:
            # heading is the direction we're currently facing INSIDE the node.
            a = dir_idx[heading_side]; b = dir_idx[via_side]
            d = (b - a) % 4
            return 0 if d == 0 else (1 if d in (1,3) else 2)  # straight, 90, 180

        # Weights (tweak as needed; could be exposed as params)
        W_TURN   = 100.0   # penalize turns strongly
        W_RUN    = 1.0    # reward longer FREE-run along the seam
        W_DEG    = 0.5    # prefer neighbors with more FREE options (fewer dead-ends)
        W_ROOM   = 0.1    # prefer neighbor with room at the entry border

        # Cache neighbor FREE degree (saves recompute)
        free_deg: Dict[Tuple[int,int], int] = {}
        for a in self.edge_types:
            free_deg[a] = sum(1 for b,(et,_) in self.edge_types[a].items() if et == EdgeType.FREE)

        def seam_L_free(aJI: Tuple[int,int], side: Side) -> int:
            rec = self.seam_info.get((aJI, side))
            return int(rec.get("L_free", 0)) if rec else 0

        def neighbor_room(bJI: Tuple[int,int], side_into_b: Side) -> int:
            # how many free pixels just inside B along the entering side
            try:
                return self._interior_free_count(bJI[0], bJI[1], side_into_b, max(1, self.subcellSize//4))
            except Exception:
                return 0

        def neighbor_list_free(aJI: Tuple[int,int]):
            """Return FREE neighbors of aJI with their side."""
            J, I = aJI
            cand = []
            for s in (Side.EAST, Side.SOUTH, Side.WEST, Side.NORTH):
                if s == Side.EAST:   b = (J, I+1)
                elif s == Side.SOUTH: b = (J+1, I)
                elif s == Side.WEST:  b = (J, I-1)
                else:                 b = (J-1, I)
                if b in self.edge_types.get(aJI, {}):
                    etype, _ = self.edge_types[aJI][b]
                    if etype == EdgeType.FREE:
                        cand.append((b, s))
            return cand

        visited = set()

        def dfs(u: Tuple[int,int], ent_side: Side):
            visited.add(u)
            entry_side[u] = ent_side

            # Heading inside u = opposite of the entry seam (we entered from ent_side)
            heading = self._opposite_side(ent_side) if ent_side in dir_idx else Side.EAST

            nbrs = neighbor_list_free(u)

            # Score each neighbor to bias: straight > long seam > high degree > room
            scored = []
            for (v, via_side) in nbrs:
                # turn penalty relative to current heading
                tcost = turn_cost(heading, via_side)

                # seam free-run length along the u→v seam
                L = seam_L_free(u, via_side)

                # how branchy the neighbor is (more options = less backtrack)
                deg = free_deg.get(v, 0)

                # how much room just inside v on the entry border
                room = neighbor_room(v, self._opposite_side(via_side))

                # composite: lower is better
                score = (W_TURN * tcost) - (W_RUN * L) - (W_DEG * deg) - (W_ROOM * room)

                scored.append((score, via_side, v))

            # Tie-break by handedness: prefer right-hand order among equals
            # Right-hand priority around current heading
            if self.right_hand:
                # right, straight, left, back relative to heading
                right_order = [
                    (heading, 3),  # placeholder for stable sort shape
                ]
            # Build a local priority list: right -> straight -> left -> opposite
            def priority_key(via_side: Side) -> int:
                h = dir_idx[heading]; v = dir_idx[via_side]
                d = (v - h) % 4
                return {0:1, 1:(0 if self.right_hand else 2), 3:(2 if self.right_hand else 0), 2:3}[d]
                # ranks: we then stable-sort by (score, rank)

            scored.sort(key=lambda x: (round(x[0], 6), priority_key(x[1])))

            for (score, via_side, v) in scored:
                if v in visited:
                    continue
                parent[v] = u
                children[u].append(v)
                entry_side[v] = self._opposite_side(via_side)
                dfs(v, entry_side[v])

        # Start DFS; default entry side can be refined later
        dfs(root_ji, Side.NORTH)
        return parent, children, entry_side


    # def build_spanning_tree(self, root_ji: Tuple[int,int]):
    #     """
    #     DFS over FREE edges only, right-hand (E,S,W,N) order.
    #     Returns (parent, children, entry_side).
    #     """
    #     if not self.edge_types:
    #         raise RuntimeError("build_seams() must run first.")

    #     parent: Dict[Tuple[int,int], Optional[Tuple[int,int]]] = {}
    #     children: Dict[Tuple[int,int], List[Tuple[int,int]]] = {}
    #     entry_side: Dict[Tuple[int,int], Side] = {}

    #     for node in self.edge_types.keys():
    #         children[node] = []
    #         parent[node] = None

    #     # clockwise neighbor priority (image coords: +x right, +y down)
    #     order = (Side.EAST, Side.SOUTH, Side.WEST, Side.NORTH)

    #     visited = set()

    #     def neighbors_free(a):
    #         # return neighbors reachable via FREE arcs only, ordered by 'order'
    #         nbrs = []
    #         for s in order:
    #             # compute which neighbor is on side s (if in bounds)
    #             J, I = a
    #             if s == Side.EAST:  b = (J, I+1)
    #             elif s == Side.SOUTH: b = (J+1, I)
    #             elif s == Side.WEST:  b = (J, I-1)
    #             else:                 b = (J-1, I)
    #             if b in self.edge_types.get(a, {}):
    #                 etype, _ = self.edge_types[a][b]
    #                 if etype == EdgeType.FREE:
    #                     nbrs.append((b, s))
    #         return nbrs

    #     def dfs(u, ent_side: Side):
    #         visited.add(u)
    #         entry_side[u] = ent_side
    #         for (v, via_side) in neighbors_free(u):
    #             if v in visited:
    #                 continue
    #             parent[v] = u
    #             children[u].append(v)
    #             entry_side[v] = self._opposite_side(via_side)
    #             dfs(v, entry_side[v])

    #     # pick a default entry side for the root (can be refined later)
    #     dfs(root_ji, Side.NORTH)
    #     return parent, children, entry_side

    # --- Stage 3b: convenience for tree + geometry helpers ---

    def build_tree_from_start(self):
        """Pick a usable root and build a FREE-edge spanning tree from it."""
        root = self.choose_start_mega()
        parent, children, entry_side = self.build_spanning_tree(root)
        # stash for debugging/visualization
        self.tree_root = root
        self.tree_parent = parent
        self.tree_children = children
        self.tree_entry_side = entry_side
        return {"root": root, "parent": parent, "children": children, "entry_side": entry_side}

    def _mega_center_px(self, J: int, I: int) -> Tuple[int, int]:
        """Center pixel of mega (J,I) accounting for g0 offset."""
        M = self.MegacellSize
        x0 = self.g0x + I * M
        y0 = self.g0y + J * M
        return (x0 + M // 2, y0 + M // 2)

    # --- Stage 4: Path computation ---
    def build_sweep_path(self, *, decimate_px: int = 4):
        """
        STC wall-follow around the spanning tree corridors at SUBCELL resolution.
        - Movement is on the subcell lattice (4-connected).
        - Crossing a megacell boundary is allowed IFF that boundary is a TREE edge.
        Otherwise it is treated as a WALL and we slide along it (right-hand rule).
        Produces: self.sweep_path_px = [(x,y), ...] at subcell centers.
        """
        if self.sub_free is None or self.mega_type is None or self.edge_types is None:
            raise RuntimeError("Run build_grid() and build_seams() before build_sweep_path().")

        # Ensure we have a tree (built from FREE seams as you already do)
        if not hasattr(self, "tree_root"):
            _ = self.build_tree_from_start()

        # ---------- shorthand ----------
        t   = self.subcellSize
        ny, nx = self.sub_free.shape

        # ========== map helpers ==========
        def sub_center_px(sj, si):
            x0 = self.g0x + si * t
            y0 = self.g0y + sj * t
            return (x0 + t // 2, y0 + t // 2)

        def in_bounds_s(sj, si):
            return 0 <= sj < ny and 0 <= si < nx

        def free_s(sj, si):
            return in_bounds_s(sj, si) and self.sub_free[sj, si] == 1

        # Megacell index that a subcell belongs to (each mega is 2x2 subcells)
        def mega_of_sub(sj, si):
            return (sj // 2, si // 2)  # (J,I) in mega grid

        # Which side is (sj2,si2) relative to (sj,si) when they are neighbors?
        # returns one of Side.NORTH/EAST/SOUTH/WEST relative to the MEGA of (sj,si)
        def side_between_subcells(sj, si, sj2, si2):
            if sj2 == sj - 1 and si2 == si:     return Side.NORTH
            if sj2 == sj + 1 and si2 == si:     return Side.SOUTH
            if si2 == si + 1 and sj2 == sj:     return Side.EAST
            if si2 == si - 1 and sj2 == sj:     return Side.WEST
            raise ValueError("Not 4-neighbors")

        # Build the set of "open doors": tree seams you ARE allowed to cross
        # Represent a seam as ((J,I), side) oriented on MEGA (J,I).
        ALLOWED_SEAMS = set()
        for u, kids in self.tree_children.items():
            for v in kids:
                side = self._side_from_delta(u, v)                # side on u leading to v
                ALLOWED_SEAMS.add((u, side))                      # u→v seam allowed
                ALLOWED_SEAMS.add((v, self._opposite_side(side))) # reciprocal on v

        # Can we cross from subcell (sj,si) to (sj2,si2)?
        # If both subcells lie within the SAME megacell → always allowed (no seam).
        # If they lie in DIFFERENT megacells → crossing the shared seam is allowed
        # only if that seam is in ALLOWED_SEAMS (AND the seam was classified FREE).
        def can_step_sub(sj, si, sj2, si2):
            if not (in_bounds_s(sj2, si2) and free_s(sj2, si2)):
                return False

            aJI = mega_of_sub(sj, si)
            bJI = mega_of_sub(sj2, si2)
            if aJI == bJI:
                return True  # interior of the same megacell

            # Crossing a megacell boundary: which side is this seam on 'a'?
            side = side_between_subcells(sj, si, sj2, si2)

            # If this seam was not even evaluated (edge_types lacks neighbor), block
            J, I = aJI
            J2, I2 = bJI
            if (J, I) not in self.edge_types or (J2, I2) not in self.edge_types.get((J, I), {}):
                return False

            etype, _bias = self.edge_types[(J, I)][(J2, I2)]
            if etype != EdgeType.FREE:
                return False  # only FREE seams are traversable physically

            # Finally, enforce the STC corridor rule: door must be a tree seam
            return (aJI, side) in ALLOWED_SEAMS

        # ---------- right-hand rule on subcells ----------
        # Headings as (dSJ, dSI) in subcell indices: E=(0,+1), S=(+1,0), W=(0,-1), N=(-1,0)
        DIRS = [(0, +1), (+1, 0), (0, -1), (-1, 0)]
        def right_of(h): return (h + 3) % 4
        def left_of(h):  return (h + 1) % 4
        def forward(h):  return h

        # Start: snap start_px to nearest FREE subcell center
        sx = max(0, min(self.W - 1, int(self.start_px[0])))
        sy = max(0, min(self.H - 1, int(self.start_px[1])))
        # nearest subcell indices
        si0 = int(round((sx - self.g0x) / float(t)))
        sj0 = int(round((sy - self.g0y) / float(t)))
        si0 = max(0, min(nx - 1, si0))
        sj0 = max(0, min(ny - 1, sj0))
        # if snapped not free, try a small BFS in subcell space to reach a free one
        from collections import deque
        if not free_s(sj0, si0):
            q = deque([(sj0, si0)])
            seen = {(sj0, si0)}
            found = None
            while q:
                sj, si = q.popleft()
                if free_s(sj, si):
                    found = (sj, si); break
                for d in DIRS:
                    sj2, si2 = sj + d[0], si + d[1]
                    if (sj2, si2) in seen or not in_bounds_s(sj2, si2):
                        continue
                    seen.add((sj2, si2)); q.append((sj2, si2))
            if found is None:
                raise RuntimeError("No free subcell near start.")
            sj0, si0 = found

        # Initial heading: try to face into the first allowed door if any; else east
        heading = 0  # 0=E,1=S,2=W,3=N
        aJI0 = mega_of_sub(sj0, si0)
        for h_test in range(4):
            d = DIRS[h_test]
            sj2, si2 = sj0 + d[0], si0 + d[1]
            if in_bounds_s(sj2, si2) and mega_of_sub(sj2, si2) != aJI0:
                side = side_between_subcells(sj0, si0, sj2, si2)
                if (aJI0, side) in ALLOWED_SEAMS and can_step_sub(sj0, si0, sj2, si2):
                    heading = h_test; break

        # Wall-follow loop
        start_s = (sj0, si0)
        cur_s   = (sj0, si0)
        path_s  = [cur_s]
        steps   = 0
        max_steps = ny * nx * 16  # generous cap

        while steps < max_steps:
            steps += 1
            sj, si = cur_s

            # try Right -> Straight -> Left relative to current heading
            order = [right_of(heading), forward(heading), left_of(heading)]
            moved = False
            for h in order:
                d = DIRS[h]
                sj2, si2 = sj + d[0], si + d[1]
                if in_bounds_s(sj2, si2) and free_s(sj2, si2) and can_step_sub(sj, si, sj2, si2):
                    cur_s = (sj2, si2)
                    heading = h
                    path_s.append(cur_s)
                    moved = True
                    break

            if not moved:
                # dead-end relative to walls: try turn-around as last resort
                h = (heading + 2) % 4
                d = DIRS[h]
                sj2, si2 = sj + d[0], si + d[1]
                if in_bounds_s(sj2, si2) and free_s(sj2, si2) and can_step_sub(sj, si, sj2, si2):
                    cur_s = (sj2, si2); heading = h; path_s.append(cur_s)
                else:
                    break  # stuck

            # termination: closed loop back to start and we took some steps
            if cur_s == start_s and steps > 8:
                break

        # Map subcell path to pixel centers
        path_px = [sub_center_px(sj, si) for (sj, si) in path_s]

        # Optional decimation for rendering only
        def decimate(poly, k):
            if k is None or k <= 1 or len(poly) <= 2:
                return poly
            out = [poly[0]]; acc = 0
            for i in range(1, len(poly)):
                ax, ay = out[-1]; bx, by = poly[i]
                acc += max(abs(bx - ax), abs(by - ay))
                if acc >= k:
                    out.append((bx, by)); acc = 0
            if out[-1] != poly[-1]: out.append(poly[-1])
            return out

        self.sweep_path_px = decimate(path_px, decimate_px)
        try:
            print(f"[STC] wall-follow path: substeps={len(path_s)} pxpoints={len(self.sweep_path_px)}")
        except Exception:
            pass
        return {"path_px": self.sweep_path_px}