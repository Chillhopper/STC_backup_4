# bcd_class.py — Whole-room baseline, optional Voronoi partitioning,
# 4/8-connectivity toggles, and optional mop-up pass.

from __future__ import annotations
from typing import List, Tuple, Optional
import numpy as np
import cv2
import random
from collections import deque
import math
from coverage_costmap_planner.stc_class import GridCell, EdgeType


class GridBCD:
    """
    Baseline (default):
      A) Room of start (room_connectivity = 8 by default)
      B) Choose single global axis ('row'|'col')
      C) Whole-room stripes (keep ALL runs per line; parity flips)
      D) GA (or greedy) over stripes
      E) BFS stitch (connector_connectivity = 8 by default)

    Optional partitioning:
      P1) Bottleneck erosion + geodesic Voronoi
      P2) For each partition: pick axis, build stripes, GA locally
      P3) Order partitions (greedy by centroid or GA over centroids)
      P4) BFS stitch across partitions

    Optional mop-up:
      After the main plan, stripe any uncovered "holes" within the start-room.
    """

    # -------------------- init & knobs --------------------
    def __init__(self):
        # grid
        self.cell_grid: Optional[np.ndarray] = None
        self.ny = 0
        self.nx = 0

        # viewer/debug
        self.bcd_labels: Optional[np.ndarray] = None
        self.bcd_regions = None

        # behavior
        self.use_partitioning: bool = False       # False = whole-room baseline
        self.partition_order: str = "greedy"      # "greedy" | "ga"
        self.force_axis: Optional[str] = None     # "row"|"col"|None(auto)

        # connectivity toggles
        self.room_connectivity: int = 4           # 4 or 8 (CC for room extraction)
        self.connector_connectivity: int = 8      # 4 or 8 (BFS stitching)

        # mop-up
        self.mop_up: bool = False                 # False baseline; True = stripe leftover holes

        # partial/tiles semantics (match whole-room baseline)
        self.partial_ok: bool = True
        self.frac_min: float = 0.25

        # stripes
        self.min_run_len: int = 1                 # keep even 1px runs

        # GA knobs (same as whole-room)
        self.use_ga: bool = True
        self.ga_pop: int = 60
        self.ga_gens: int = 120
        self.ga_elite: int = 2
        self.ga_cx_rate: float = 0.90
        self.ga_mut_rate: float = 0.15
        self.ga_lambda_turn: float = 0.0
        self.ga_time_limit_sec: float | None = 5.0
        self.ga_patience: int = 20

        # partitioner knobs
        self.min_slab_area: int = 21
        self.erosion_radius: int = 3
        self.erosion_radius_max: int = 6
        self.try_rowcol_fallback: bool = True

        # RNG seed
        self._seed: Optional[int] = None

    # -------------------- ingestion --------------------
    # def set_cells(self, cells: List[GridCell], ny: int, nx: int) -> None:
    #     g = np.empty((ny, nx), dtype=object); g[:] = None
    #     for c in cells:
    #         if 0 <= c.sj < ny and 0 <= c.si < nx:
    #             if not hasattr(c, "free"):
    #                 setattr(c, "free", self._is_free(c))
    #             g[c.sj, c.si] = c
    #     self.cell_grid = g; self.ny, self.nx = ny, nx
    def set_cells(self, cells: List[GridCell], ny: int, nx: int) -> None:
        g = np.empty((ny, nx), dtype=object); g[:] = None
        for c in cells:
            if 0 <= c.sj < ny and 0 <= c.si < nx:
                # Force a consistent boolean flag based on status-only semantics
                c.free = self._is_free(c)
                g[c.sj, c.si] = c
        self.cell_grid = g; self.ny, self.nx = ny, nx


    # @staticmethod
    # def cells_from_subgrid(sub01: np.ndarray,
    #                        tile_px: int, g0x: int, g0y: int,
    #                        origin_x: float, origin_y: float, origin_yaw: float,
    #                        resolution: float,
    #                        tile_frac: Optional[np.ndarray] = None) -> List[GridCell]:
    #     ny, nx = sub01.shape; out: List[GridCell] = []
    #     for sj in range(ny):
    #         for si in range(nx):
    #             v = int(sub01[sj, si])
    #             status = EdgeType.FREE if v == 1 else EdgeType.BLOCKED
    #             cell = GridCell(
    #                 sj, si,
    #                 int(status.value if hasattr(status, "value") else int(status)),
    #                 int(tile_px), int(g0x), int(g0y),
    #                 float(origin_x), float(origin_y), float(origin_yaw), float(resolution)
    #             )
    #             setattr(cell, "free", (status == EdgeType.FREE))
    #             if tile_frac is not None:
    #                 setattr(cell, "frac", float(tile_frac[sj, si]))
    #             out.append(cell)
    #     return out

    @staticmethod
    def cells_from_subgrid(sub_status: np.ndarray,
                        tile_px: int, g0x: int, g0y: int,
                        origin_x: float, origin_y: float, origin_yaw: float,
                        resolution: float,
                        tile_frac: Optional[np.ndarray] = None,
                        safe01: Optional[np.ndarray] = None) -> List[GridCell]:
        """
        Build GridCell objects from tri-state subgrid.
        - Treat PARTIAL as traversable (free for planning).
        - For PARTIAL, compute a waypoint inside the tile biased to the free region
        (centroid of safe pixels within that tile). For FREE, waypoint = center.
        """
        ny, nx = sub_status.shape
        out: List[GridCell] = []

        BLOCKED_MAX = 0.70   # ≤10% free pixels → BLOCKED
        FREE_MIN    = 0.95   # ≥90% free pixels → FREE

        def px_to_world(ix: int, iy: int) -> Tuple[float, float]:
            xr = ix * resolution
            yr = iy * resolution
            th = float(origin_yaw)
            c, s = math.cos(th), math.sin(th)
            dx = c * xr - s * yr
            dy = s * xr + c * yr
            return (origin_x + dx, origin_y + dy)

        for sj in range(ny):
            for si in range(nx):
                f = float(tile_frac[sj, si]) if tile_frac is not None else 0.0

                if f >= FREE_MIN:
                    status = EdgeType.FREE
                elif f > BLOCKED_MAX:
                    status = EdgeType.PARTIAL
                else:
                    status = EdgeType.BLOCKED

                # robust enum → int
                try:
                    status_code = int(status.value)
                except AttributeError:
                    status_code = int(status)

                cell = GridCell(
                    sj, si,
                    status_code,
                    int(tile_px), int(g0x), int(g0y),
                    float(origin_x), float(origin_y), float(origin_yaw), float(resolution)
                )

                # annotate
                setattr(cell, "frac", f)
                setattr(cell, "free", (status != EdgeType.BLOCKED))  # PARTIAL counts as traversable

                # default waypoint: geometric center
                wp_ix, wp_iy = cell.center_px

                # for PARTIAL: bias toward free region if safe01 is available
                if status == EdgeType.PARTIAL and safe01 is not None:
                    x0 = g0x + si * tile_px
                    y0 = g0y + sj * tile_px
                    x1 = x0 + tile_px
                    y1 = y0 + tile_px
                    tile = safe01[y0:y1, x0:x1]
                    if tile.size > 0 and tile.any():
                        ys, xs = np.where(tile > 0)
                        wp_ix = int(round(x0 + xs.mean()))
                        wp_iy = int(round(y0 + ys.mean()))
                    # else: keep center

                # store waypoint
                setattr(cell, "waypoint_px", (int(wp_ix), int(wp_iy)))
                wx, wy = px_to_world(int(wp_ix), int(wp_iy))
                setattr(cell, "waypoint_world", (float(wx), float(wy)))

                out.append(cell)

        return out

    # -------------------- main entry --------------------
    def plan(self, start: Optional[GridCell] = None) -> List[GridCell]:
        if self.cell_grid is None:
            return []

        if self._seed is not None:
            random.seed(self._seed); np.random.seed(self._seed)

        free01 = self._free_mask()

        # start
        if start is None:
            sj0, si0 = self._first_free(free01)
        else:
            sj0, si0 = int(start.sj), int(start.si)
        sjs, sis = self._nearest_free_from(sj0, si0, free01, use8=True)

        # room (start component)
        comp = self._start_component_mask(
            sjs, sis, free01,
            connectivity=(8 if self.room_connectivity == 8 else 4)
        )
        if comp is None or int(comp.sum()) == 0:
            return []

        # branch
        if not self.use_partitioning:
            path = self._plan_whole_room(comp, free01, (sjs, sis))
        else:
            path = self._plan_partitioned(comp, free01, (sjs, sis))

        if not self.mop_up:
            return path

        # ---- Mop-up pass (optional) ----
        return self._mop_up(comp, free01, path)

    # -------------------- WHOLE-ROOM --------------------
    def _plan_whole_room(self, comp01: np.ndarray, free01: np.ndarray,
                         start_s: Tuple[int, int]) -> List[GridCell]:
        comp_bool = comp01.astype(bool)
        self.bcd_labels = comp01.astype(np.uint8)
        self.bcd_regions = None

        axis = self.force_axis if self.force_axis in ("row", "col") else self._pick_axis_rc(comp_bool)
        stripes = self._sweep_stripes_whole(comp_bool, axis=axis)
        if not stripes: return []

        if self.use_ga and len(stripes) > 1:
            order_dir = self._ga_order_stripes(
                stripes, free01, start_s,
                lambda_turn=self.ga_lambda_turn,
                pop=self.ga_pop, gens=self.ga_gens,
                elite=self.ga_elite, cx_rate=self.ga_cx_rate, mut_rate=self.ga_mut_rate,
                time_limit_sec=self.ga_time_limit_sec, patience=self.ga_patience
            )
        else:
            order_dir = self._greedy_order_stripes(stripes, free01, start_s)

        out: List[GridCell] = []
        last = start_s
        eight = (self.connector_connectivity == 8)
        for idx, dirbit in order_dir:
            stripe = stripes[idx]
            head = (stripe[0].sj, stripe[0].si)
            tail = (stripe[-1].sj, stripe[-1].si)
            entry = head if dirbit == 0 else tail
            seg   = stripe if dirbit == 0 else list(reversed(stripe))
            conn  = self._bfs_cells(last, entry, free01, eight=eight)
            out.extend(conn if not out else conn[1:])
            out.extend(seg)
            last = (seg[-1].sj, seg[-1].si)

        return self._dedup_consecutive(out)

    # -------------------- PARTITIONED --------------------
    def _plan_partitioned(self, comp01: np.ndarray, free01: np.ndarray,
                          start_s: Tuple[int, int]) -> List[GridCell]:
        labels, regions = self._bottleneck_slabs(comp01.astype(np.uint8))
        self.bcd_labels = labels
        self.bcd_regions = regions

        parts = []
        for reg in regions:
            lab = int(reg["id"])
            mask = (labels == lab).astype(np.uint8)
            axis = self.force_axis if self.force_axis in ("row", "col") else self._pick_axis_rc(mask.astype(bool))
            stripes = self._sweep_stripes_masked(mask, axis=axis)
            if not stripes: continue

            # local stripe order (GA/greedy)
            if self.use_ga and len(stripes) > 1:
                order_dir = self._ga_order_stripes(
                    stripes, free01, start_s,
                    lambda_turn=self.ga_lambda_turn,
                    pop=self.ga_pop, gens=self.ga_gens,
                    elite=self.ga_elite, cx_rate=self.ga_cx_rate, mut_rate=self.ga_mut_rate,
                    time_limit_sec=self.ga_time_limit_sec, patience=self.ga_patience
                )
            else:
                order_dir = self._greedy_order_stripes(stripes, free01, start_s)
            cy, cx = reg["centroid_s"]
            parts.append({"id": lab, "centroid": (int(cy), int(cx)),
                          "mask": mask, "axis": axis,
                          "stripes": stripes, "order_dir": order_dir})

        if not parts:
            return []

        # order partitions (between partitions)
        if self.partition_order == "ga" and len(parts) > 1:
            order = self._order_slabs_ga([p["centroid"] for p in parts], start_s)
            parts = [parts[i] for i in order]
        else:
            # greedy nearest centroid
            unused = set(range(len(parts)))
            seq = []
            cur = start_s
            while unused:
                best_i, best_cost = None, 10**9
                for i in unused:
                    cy, cx = parts[i]["centroid"]
                    d = abs(cur[0]-cy) + abs(cur[1]-cx)
                    if d < best_cost: best_cost, best_i = d, i
                seq.append(best_i)
                cur = parts[best_i]["centroid"]
                unused.remove(best_i)
            parts = [parts[i] for i in seq]

        # stitch partitions & internal stripes
        out: List[GridCell] = []
        last = start_s
        eight = (self.connector_connectivity == 8)
        for P in parts:
            stripes = P["stripes"]; order_dir = P["order_dir"]
            for idx, dirbit in order_dir:
                stripe = stripes[idx]
                head = (stripe[0].sj, stripe[0].si)
                tail = (stripe[-1].sj, stripe[-1].si)
                entry = head if dirbit == 0 else tail
                seg   = stripe if dirbit == 0 else list(reversed(stripe))
                conn  = self._bfs_cells(last, entry, free01, eight=eight)
                out.extend(conn if not out else conn[1:])
                out.extend(seg)
                last = (seg[-1].sj, seg[-1].si)

        return self._dedup_consecutive(out)

    # -------------------- Mop-up (optional) --------------------
    def _mop_up(self, comp01: np.ndarray, free01: np.ndarray,
                path: List[GridCell]) -> List[GridCell]:
        """Stripe any remaining uncovered patches inside comp01; append to path."""
        if not path:
            return path
        visited = np.zeros_like(comp01, dtype=np.uint8)
        for c in path:
            visited[c.sj, c.si] = 1
        inside = (comp01 == 1)
        holes = (inside == 1) & (visited == 0)
        if not holes.any():
            return path

        out = list(path)
        last = (path[-1].sj, path[-1].si)
        eight = (self.connector_connectivity == 8)

        def grow_component(holes01: np.ndarray, seed: Tuple[int,int]) -> np.ndarray:
            H, W = holes01.shape; outm = np.zeros((H, W), np.uint8)
            q = deque([seed]); outm[seed[0], seed[1]] = 1
            for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
                pass
            while q:
                y, x = q.popleft()
                for dy, dx in ((0,1),(1,0),(0,-1),(-1,0)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and holes01[yy, xx] and not outm[yy, xx]:
                        outm[yy, xx] = 1; q.append((yy, xx))
            return outm

        while holes.any():
            ys, xs = np.where(holes)
            seed = (int(ys[0]), int(xs[0]))
            patch = grow_component(holes, seed)
            axis = self._pick_axis_rc(patch.astype(bool))
            stripes = self._sweep_stripes_masked(patch, axis=axis)

            if not stripes:
                # just connect to seed to mark it
                conn = self._bfs_cells(last, seed, free01, eight=eight)
                out.extend(conn[1:] if out else conn)
                last = seed
            else:
                # connect & stripe
                first = stripes[0]
                head = (first[0].sj, first[0].si)
                tail = (first[-1].sj, first[-1].si)
                conn_h = self._bfs_cells(last, head, free01, eight=eight)
                conn_t = self._bfs_cells(last, tail, free01, eight=eight)
                use_rev = (len(conn_t) < len(conn_h))
                entry_conn = conn_t if use_rev else conn_h
                entry_stripe = list(reversed(first)) if use_rev else first
                out.extend(entry_conn[1:] if out else entry_conn)
                out.extend(entry_stripe)
                last = (entry_stripe[-1].sj, entry_stripe[-1].si)

                for k in range(1, len(stripes)):
                    s = stripes[k]
                    ch = (s[0].sj, s[0].si)
                    ct = (s[-1].sj, s[-1].si)
                    ch_conn = self._bfs_cells(last, ch, free01, eight=eight)
                    ct_conn = self._bfs_cells(last, ct, free01, eight=eight)
                    rev = (len(ct_conn) < len(ch_conn))
                    conn = ct_conn if rev else ch_conn
                    seg  = list(reversed(s)) if rev else s
                    out.extend(conn[1:])
                    out.extend(seg)
                    last = (seg[-1].sj, seg[-1].si)

            # refresh holes
            visited[ :] = 0
            for c in out:
                visited[c.sj, c.si] = 1
            holes = (inside == 1) & (visited == 0)

        return self._dedup_consecutive(out)

    # -------------------- Partitioning (bottleneck slabs) --------------------
    def _bottleneck_slabs(self, comp: np.ndarray) -> Tuple[np.ndarray, list]:
        inside = (comp == 1)
        r = max(1, int(self.erosion_radius))

        def label_from_eroded(rr: int) -> Tuple[np.ndarray, int]:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*rr+1, 2*rr+1))
            er = cv2.erode(inside.astype(np.uint8), k, iterations=1)
            n, labs = cv2.connectedComponents(er, connectivity=8)
            return labs, n-1

        eroded_labels, ncomp = label_from_eroded(r)
        while ncomp <= 1 and r < self.erosion_radius_max:
            r += 1
            eroded_labels, ncomp = label_from_eroded(r)

        if ncomp <= 1 and self.try_rowcol_fallback:
            Hc, Wc = inside.shape
            if Wc >= Hc:
                x = int(np.round(np.median(np.where(inside)[1])))
                seeds = np.zeros_like(inside, np.uint16)
                seeds[inside & (np.arange(Wc)[None, :] < x)] = 1
                seeds[inside & (np.arange(Wc)[None, :] >= x)] = 2
            else:
                y = int(np.round(np.median(np.where(inside)[0])))
                seeds = np.zeros_like(inside, np.uint16)
                seeds[inside & (np.arange(inside.shape[0])[:, None] < y)] = 1
                seeds[inside & (np.arange(inside.shape[0])[:, None] >= y)] = 2
            labels = self._geodesic_voronoi(inside, seeds)
        else:
            seeds = np.zeros_like(inside, dtype=np.uint16)
            seeds[eroded_labels > 0] = eroded_labels[eroded_labels > 0]
            labels = self._geodesic_voronoi(inside, seeds)

        uniq = np.unique(labels)
        remap = np.zeros_like(labels, dtype=np.uint16)
        nid = 1
        regions = []
        for lab in sorted(int(x) for x in uniq if x != 0):
            area = int((labels == lab).sum())
            if area < self.min_slab_area: continue
            remap[labels == lab] = nid
            mask = (labels == lab).astype(np.uint8)
            axis = self._pick_axis_rc(mask.astype(bool))
            cy, cx = self._mask_centroid(mask)
            regions.append({"id": nid, "axis": axis, "centroid_s": (int(cy), int(cx))})
            nid += 1
        return remap, regions

    def _geodesic_voronoi(self, inside: np.ndarray, seeds_uint16: np.ndarray) -> np.ndarray:
        H, W = inside.shape
        labels = np.zeros((H, W), dtype=np.uint16)
        q = deque()
        sy, sx = np.where((seeds_uint16 > 0) & inside)
        for y, x in zip(sy, sx):
            lab = int(seeds_uint16[y, x])
            labels[y, x] = lab
            q.append((y, x, lab))
        while q:
            y, x, lab = q.popleft()
            for dy, dx in ((0,1),(1,0),(0,-1),(-1,0)):
                yy, xx = y+dy, x+dx
                if 0 <= yy < H and 0 <= xx < W and inside[yy, xx] and labels[yy, xx] == 0:
                    labels[yy, xx] = lab
                    q.append((yy, xx, lab))
        return labels

    # -------------------- stripes --------------------
    def _sweep_stripes_whole(self, comp_bool: np.ndarray, axis: str) -> List[List[GridCell]]:
        H, W = comp_bool.shape
        stripes: List[List[GridCell]] = []
        if axis == "row":
            lr = True
            for r in range(H):
                runs = self._true_runs_1d(comp_bool[r, :].astype(np.uint8))
                if not runs: lr = not lr; continue
                it = runs if lr else list(reversed(runs))
                for k, (L, R) in enumerate(it):
                    fwd = ((lr and (k % 2 == 0)) or ((not lr) and (k % 2 == 1)))
                    rng = range(L, R+1) if fwd else range(R, L-1, -1)
                    stripe = []
                    for c in rng:
                        cell = self.cell_grid[r, c]
                        if cell is not None and self._is_free(cell):
                            stripe.append(cell)
                    if stripe: stripes.append(stripe)
                lr = not lr
        else:
            tb = True
            for c in range(W):
                runs = self._true_runs_1d(comp_bool[:, c].astype(np.uint8))
                if not runs: tb = not tb; continue
                it = runs if tb else list(reversed(runs))
                for k, (T, B) in enumerate(it):
                    fwd = ((tb and (k % 2 == 0)) or ((not tb) and (k % 2 == 1)))
                    rng = range(T, B+1) if fwd else range(B, T-1, -1)
                    stripe = []
                    for r in rng:
                        cell = self.cell_grid[r, c]
                        if cell is not None and self._is_free(cell):
                            stripe.append(cell)
                    if stripe: stripes.append(stripe)
                tb = not tb
        return stripes

    def _sweep_stripes_masked(self, reg01: np.ndarray, axis: str) -> List[List[GridCell]]:
        H, W = reg01.shape; stripes: List[List[GridCell]] = []

        def runs1d(b: np.ndarray):
            pad = np.concatenate([[0], b.astype(np.uint8), [0]])
            d = np.diff(pad.astype(np.int16))
            Ls = np.where(d == +1)[0]; Rs = np.where(d == -1)[0] - 1
            spans = []
            for L, R in zip(Ls, Rs):
                if (R - L + 1) >= max(1, self.min_run_len):
                    spans.append((int(L), int(R)))
            return spans

        if axis == "row":
            lr = True
            for r in range(H):
                runs = runs1d(reg01[r, :] == 1)
                if not runs: lr = not lr; continue
                it = runs if lr else list(reversed(runs))
                for k, (L, R) in enumerate(it):
                    fwd = ((lr and (k % 2 == 0)) or ((not lr) and (k % 2 == 1)))
                    rng = range(L, R+1) if fwd else range(R, L-1, -1)
                    stripe: List[GridCell] = []
                    for c in rng:
                        cell = self.cell_grid[r, c]
                        if cell is not None and self._is_free(cell) and reg01[r, c] == 1:
                            stripe.append(cell)
                    if stripe: stripes.append(stripe)
                lr = not lr
        else:
            tb = True
            for c in range(W):
                runs = runs1d(reg01[:, c] == 1)
                if not runs: tb = not tb; continue
                it = runs if tb else list(reversed(runs))
                for k, (T, B) in enumerate(it):
                    fwd = ((tb and (k % 2 == 0)) or ((not tb) and (k % 2 == 1)))
                    rng = range(T, B+1) if fwd else range(B, T-1, -1)
                    stripe: List[GridCell] = []
                    for r in rng:
                        cell = self.cell_grid[r, c]
                        if cell is not None and self._is_free(cell) and reg01[r, c] == 1:
                            stripe.append(cell)
                    if stripe: stripes.append(stripe)
                tb = not tb
        return stripes

    # -------------------- GA over stripes --------------------
    def _ga_order_stripes(self, stripes, free01, start_s,
                          *, lambda_turn, pop, gens, elite, cx_rate, mut_rate,
                          time_limit_sec: float | None = None, patience: int = 20):
        import time
        rng = random.Random(self._seed)

        ends = []
        for s in stripes:
            h = (s[0].sj, s[0].si); t = (s[-1].sj, s[-1].si)
            ends.append((h, t))

        N = len(stripes)
        H, W = free01.shape
        DIRS8 = ((0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)) if self.connector_connectivity == 8 else ((0,1),(1,0),(0,-1),(-1,0))

        def bfs_dist(a, b):
            if a == b: return 0
            q = deque([a]); seen = {a}; dist = {a: 0}
            while q:
                y, x = q.popleft(); d0 = dist[(y,x)]
                for dy, dx in DIRS8:
                    yy, xx = y+dy, x+dx
                    if not (0 <= yy < H and 0 <= xx < W): continue
                    if free01[yy, xx] != 1: continue
                    if (yy, xx) in seen: continue
                    nd = d0 + 1
                    if (yy, xx) == b: return nd
                    seen.add((yy, xx)); dist[(yy, xx)] = nd; q.append((yy, xx))
            return 10**9

        S_cost = [[0, 0] for _ in range(N)]
        for i in range(N):
            h, t = ends[i]
            S_cost[i][0] = bfs_dist(start_s, h)
            S_cost[i][1] = bfs_dist(start_s, t)

        C = [[[[0, 0] for _ in range(N)] for __ in range(2)] for ___ in range(N)]
        for i in range(N):
            hi, ti = ends[i]
            exit_pt = [ti, hi]  # di=0->exit tail, di=1->exit head
            for di in (0, 1):
                ex = exit_pt[di]
                for j in range(N):
                    if i == j:
                        C[i][di][j][0] = C[i][di][j][1] = 10**9; continue
                    hj, tj = ends[j]
                    C[i][di][j][0] = bfs_dist(ex, hj)
                    C[i][di][j][1] = bfs_dist(ex, tj)

        def new_individual():
            order = list(range(N)); rng.shuffle(order)
            dirs = [rng.randrange(2) for _ in range(N)]
            return (order, dirs)

        def clone(ind): o, d = ind; return (o[:], d[:])

        def fitness(ind) -> int:
            order, dirs = ind
            if not order: return 10**9
            cost = S_cost[order[0]][dirs[0]]
            for k in range(1, N):
                i, di = order[k-1], dirs[k-1]
                j, dj = order[k],   dirs[k]
                cost += C[i][di][j][dj]
            return cost

        def tournament(pop_list, k=3):
            return min((rng.choice(pop_list) for _ in range(k)), key=fitness)

        def ox_crossover(a, b):
            if N < 2: return a[:], b[:]
            i, j = sorted(rng.sample(range(N), 2))
            c1 = [None]*N; c1[i:j+1] = a[i:j+1]
            fill = [x for x in b if x not in c1]; it = iter(fill)
            for idx in range(N):
                if c1[idx] is None: c1[idx] = next(it)
            c2 = [None]*N; c2[i:j+1] = b[i:j+1]
            fill = [x for x in a if x not in c2]; it = iter(fill)
            for idx in range(N):
                if c2[idx] is None: c2[idx] = next(it)
            return c1, c2

        def mutate(order, dirs):
            if N >= 2 and rng.random() < mut_rate:
                i, j = rng.sample(range(N), 2); order[i], order[j] = order[j], order[i]
            for k in range(N):
                if rng.random() < (mut_rate * 0.5): dirs[k] ^= 1

        # init + greedy seed
        pop_list = [new_individual() for _ in range(pop)]
        gseed = self._greedy_order_stripes(stripes, free01, start_s)
        if gseed:
            pop_list[0] = ([i for (i, _) in gseed], [d for (_, d) in gseed])

        # evolve
        t0 = time.monotonic()
        best_ind = min(pop_list, key=fitness); best_fit = fitness(best_ind); stall = 0
        for _ in range(gens):
            scored = sorted(pop_list, key=fitness)
            if fitness(scored[0]) < best_fit:
                best_ind = clone(scored[0]); best_fit = fitness(best_ind); stall = 0
            else:
                stall += 1

            next_pop = [clone(scored[i]) for i in range(min(elite, len(scored)))]
            while len(next_pop) < pop:
                p1 = tournament(scored); p2 = tournament(scored)
                o1, d1 = clone(p1); o2, d2 = clone(p2)
                if rng.random() < cx_rate:
                    o1, o2 = ox_crossover(o1, o2)
                    for k in range(N):
                        if rng.randrange(2): d1[k], d2[k] = d2[k], d1[k]
                mutate(o1, d1); next_pop.append((o1, d1))
                if len(next_pop) < pop:
                    mutate(o2, d2); next_pop.append((o2, d2))
            pop_list = next_pop

            if patience is not None and stall >= patience: break
            if time_limit_sec is not None and (time.monotonic() - t0) >= time_limit_sec: break

        order, dirs = best_ind
        return list(zip(order, dirs))

    def _greedy_order_stripes(self, stripes: List[List[GridCell]], free01: np.ndarray,
                              start_s: Tuple[int, int]) -> List[Tuple[int, int]]:
        H, W = free01.shape
        DIRS = ((0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)) if self.connector_connectivity == 8 else ((0,1),(1,0),(0,-1),(-1,0))

        def bfs_len(a, b):
            if a == b: return 0
            q = deque([a]); seen = {a}; dist = {a: 0}
            while q:
                y, x = q.popleft(); d0 = dist[(y,x)]
                for dy, dx in DIRS:
                    yy, xx = y+dy, x+dx
                    if not (0 <= yy < H and 0 <= xx < W): continue
                    if free01[yy, xx] != 1: continue
                    if (yy, xx) in seen: continue
                    nd = d0 + 1
                    if (yy, xx) == b: return nd
                    seen.add((yy, xx)); dist[(yy, xx)] = nd; q.append((yy, xx))
            return 10**9

        unused = set(range(len(stripes)))
        res: List[Tuple[int, int]] = []
        cur = start_s
        while unused:
            best_i, best_dir, best_cost = None, 0, 10**9
            for i in list(unused):
                s = stripes[i]
                h = (s[0].sj, s[0].si); t = (s[-1].sj, s[-1].si)
                d0 = bfs_len(cur, h); d1 = bfs_len(cur, t)
                if d0 <= d1:
                    if d0 < best_cost: best_cost, best_i, best_dir = d0, i, 0
                else:
                    if d1 < best_cost: best_cost, best_i, best_dir = d1, i, 1
            res.append((best_i, best_dir))
            unused.remove(best_i)
            s = stripes[best_i]
            cur = (s[-1].sj, s[-1].si) if best_dir == 0 else (s[0].sj, s[0].si)
        return res

    # -------------------- GA ordering between partitions --------------------
    def _order_slabs_ga(self, cents: List[Tuple[int,int]], start_s: Tuple[int,int]) -> List[int]:
        n = len(cents); idxs = list(range(n))
        if n <= 1: return idxs
        def l1(a,b): return abs(a[0]-b[0]) + abs(a[1]-b[1])
        def tour_cost(perm):
            cost = l1(start_s, cents[perm[0]])
            for i in range(len(perm)-1):
                cost += l1(cents[perm[i]], cents[perm[i+1]])
            return float(cost)
        rng = random.Random(self._seed)
        pop: List[List[int]] = []
        # greedy seed
        unused = set(idxs); cur = start_s; seed = []
        while unused:
            j = min(unused, key=lambda u: l1(cur, cents[u]))
            seed.append(j); cur = cents[j]; unused.remove(j)
        pop.append(seed)
        for _ in range(max(1, 60-1)):
            p = idxs[:]; rng.shuffle(p); pop.append(p)
        def tournament():
            k = 3
            cand = [rng.choice(pop) for _ in range(k)]
            cand.sort(key=tour_cost); return cand[0][:]
        def ox(a, b):
            if len(a) < 2: return a[:]
            i, j = sorted(rng.sample(range(len(a)), 2))
            child = [-1]*len(a); child[i:j+1] = a[i:j+1]
            fill = [x for x in b if x not in child]; ptr = 0
            for k in range(len(a)):
                if child[k] == -1: child[k] = fill[ptr]; ptr += 1
            return child
        def mutate(p):
            if rng.random() < 0.10:
                i, j = sorted(rng.sample(range(len(p)), 2))
                p[i], p[j] = p[j], p[i]
        best = min(pop, key=tour_cost); best_cost = tour_cost(best)
        for _ in range(120):
            new = [best[:]]
            while len(new) < 60:
                a = tournament(); b = tournament()
                c = ox(a, b); mutate(c); new.append(c)
            pop = new
            cand = min(pop, key=tour_cost); cst = tour_cost(cand)
            if cst < best_cost: best, best_cost = cand, cst
        return best

    # -------------------- BFS connectors --------------------
    def _bfs_cells(self, a: Tuple[int, int], b: Tuple[int, int],
                   free01: np.ndarray, *, eight: bool = True) -> List[GridCell]:
        if a == b:
            c = self.cell_grid[a[0], a[1]]
            return [c] if c is not None else []
        H, W = self.ny, self.nx
        DIRS4 = ((0,1),(1,0),(0,-1),(-1,0))
        DIRS8 = DIRS4 + ((1,1),(1,-1),(-1,1),(-1,-1))
        DIRS = DIRS8 if eight else DIRS4

        q = deque([a]); prev = {a: None}
        while q:
            sj, si = q.popleft()
            for dy, dx in DIRS:
                yy, xx = sj + dy, si + dx
                if not (0 <= yy < H and 0 <= xx < W): continue
                if (yy, xx) in prev: continue
                if free01[yy, xx] != 1: continue
                prev[(yy, xx)] = (sj, si)
                if (yy, xx) == b:
                    path = [(yy, xx)]
                    cur = (yy, xx)
                    while prev[cur] is not None:
                        cur = prev[cur]; path.append(cur)
                    path.append(a); path.reverse()
                    return [self.cell_grid[s, i] for (s, i) in path]
                q.append((yy, xx))
        # unreachable → stay
        c = self.cell_grid[a[0], a[1]]
        return [c] if c is not None else []

    # -------------------- helpers --------------------
    def _dedup_consecutive(self, seq: List[GridCell]) -> List[GridCell]:
        out: List[GridCell] = []
        last = (-1, -1)
        for c in seq:
            if c is None: continue
            cur = (c.sj, c.si)
            if cur != last:
                out.append(c); last = cur
        return out

    def _free_mask(self) -> np.ndarray:
        H, W = self.ny, self.nx; m = np.zeros((H, W), dtype=np.uint8)
        if self.cell_grid is None: return m
        for sj in range(H):
            for si in range(W):
                c = self.cell_grid[sj, si]
                if c is not None and self._is_free(c): m[sj, si] = 1
        return m

    def _first_free(self, free01: np.ndarray) -> Tuple[int, int]:
        ys, xs = np.where(free01 == 1)
        return (int(ys[0]), int(xs[0])) if ys.size else (0, 0)

    def _nearest_free_from(self, sj0: int, si0: int, free01: np.ndarray, *, use8: bool = True) -> Tuple[int, int]:
        H, W = free01.shape
        sj0 = max(0, min(H-1, sj0)); si0 = max(0, min(W-1, si0))
        if free01[sj0, si0] == 1: return (sj0, si0)
        q = deque([(sj0, si0)]); seen = {(sj0, si0)}
        DIRS = ((0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)) if use8 else ((0,1),(1,0),(0,-1),(-1,0))
        while q:
            y, x = q.popleft()
            if 0 <= y < H and 0 <= x < W and free01[y, x] == 1: return (y, x)
            for dy, dx in DIRS:
                yy, xx = y+dy, x+dx
                if 0 <= yy < H and 0 <= xx < W and (yy, xx) not in seen:
                    seen.add((yy, xx)); q.append((yy, xx))
        return (sj0, si0)

    def _start_component_mask(self, sj: int, si: int, free01: np.ndarray, *, connectivity: int = 8) -> Optional[np.ndarray]:
        H, W = free01.shape
        sj = max(0, min(H-1, sj)); si = max(0, min(W-1, si))
        _, labels = cv2.connectedComponents(free01.astype(np.uint8), connectivity=connectivity)
        lab = int(labels[sj, si])
        if lab <= 0: return None
        return (labels == lab).astype(np.uint8)

    @staticmethod
    def _true_runs_1d(b: np.ndarray) -> List[Tuple[int, int]]:
        if b.size == 0: return []
        pad = np.concatenate([[0], b.astype(np.uint8), [0]])
        d = np.diff(pad.astype(np.int16))
        Ls = np.where(d == +1)[0]; Rs = np.where(d == -1)[0] - 1
        return list(zip(Ls, Rs))

    @staticmethod
    def _is_free(c: GridCell) -> bool:
        # If someone already stamped a boolean .free, honor it.
        if hasattr(c, "free"):
            return bool(c.free)

        # Otherwise, derive from the status label only.
        try:
            # Normalize to int even if it's an Enum
            s = int(getattr(c, "status"))
            free_val    = int(getattr(EdgeType.FREE,    "value", EdgeType.FREE))
            partial_val = int(getattr(EdgeType.PARTIAL, "value", EdgeType.PARTIAL))
            return (s == free_val) or (s == partial_val)  # PARTIAL counts as free
        except Exception:
            return False


    def _mask_centroid(self, reg01: np.ndarray) -> Tuple[int, int]:
        ys, xs = np.where(reg01 == 1)
        return (int(np.round(ys.mean())), int(np.round(xs.mean()))) if ys.size else (0, 0)

    def _pick_axis_rc(self, mask: np.ndarray) -> str:
        H, W = mask.shape
        row_total = row_runs = 0
        for r in range(H):
            runs = self._true_runs_1d(mask[r, :].astype(np.uint8))
            row_runs += len(runs)
            for L, R in runs: row_total += (R - L + 1)
        row_avg = row_total / max(1, row_runs)

        col_total = col_runs = 0
        for c in range(W):
            runs = self._true_runs_1d(mask[:, c].astype(np.uint8))
            col_runs += len(runs)
            for T, B in runs: col_total += (B - T + 1)
        col_avg = col_total / max(1, col_runs)

        if (col_avg > row_avg) or (col_avg == row_avg and col_runs < row_runs) or (
            col_avg == row_avg and col_runs == row_runs and W >= H
        ):
            return "col"
        return "row"
