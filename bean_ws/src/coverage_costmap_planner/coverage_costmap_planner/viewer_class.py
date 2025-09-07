from __future__ import annotations
from typing import List, Optional, Tuple
import cv2


def debug_show_planner(self,
                        grid: "MapGrid",
                        pose: "Pose2D|tuple|None" = None,
                        *,
                        footprint_xy: Optional[List[tuple]] = None,
                        scale: int = 3,
                        wait_sec: Optional[float] = None,  # None = no auto-close
                        # toggles (same names as before)
                        show_cost: bool = True,
                        show_occ_inf: bool = False,
                        show_subgrid: bool = False,
                        show_megagrid: bool = False,
                        show_partitions: bool = False,
                        show_stripes: bool = False,
                        show_path_dense: bool = False,
                        show_subgrid_fill: bool = False,
                        show_megagrid_fill: bool = False,
                        show_path_sparse: bool = True) -> None:
    import numpy as _np
    import pygame, time, math as _math

    # --- tweakable thresholds/colors ---
    COL_FREE     = _np.array([ 60, 210, 130], dtype=_np.uint8)  # mint green
    COL_PARTIAL  = _np.array([210, 180,  60], dtype=_np.uint8)  # amber
    COL_BLOCKED  = _np.array([ 90,  30,  30], dtype=_np.uint8)  # dark red
    GRID_EDGE    = (255, 255, 255)                                 # grid box edge

    H, W = grid.height, grid.width
    img = _np.zeros((H, W, 3), dtype=_np.uint8)

    # ---------- color helpers ----------
    def hsv_to_rgb(h, s, v):
        i = int(h * 6.0)
        f = h * 6.0 - i
        p = int(255 * v * (1.0 - s))
        q = int(255 * v * (1.0 - f * s))
        t = int(255 * v * (1.0 - (1.0 - f) * s))
        v = int(255 * v)
        i = i % 6
        if i == 0: return (v, t, p)
        if i == 1: return (q, v, p)
        if i == 2: return (p, v, t)
        if i == 3: return (p, q, v)
        if i == 4: return (t, p, v)
        return (v, p, q)

    def nice_palette(K, s=0.65, v=0.95, h0=0.11):
        PHI = 0.61803398875
        cols = []
        for k in range(K):
            h = (h0 + k * PHI) % 1.0
            cols.append(hsv_to_rgb(h, s, v))
        return _np.array(cols, dtype=_np.uint8)

    def blend(dst, src, alpha):  # alpha in [0..1]
        return (dst*(1.0-alpha) + src*alpha).astype(_np.uint8)

    # ---------- base: costmap ----------
    if show_cost:
        cost = grid.cost  # uint8
        gray = 255 - _np.clip(cost, 0, 252) * 255 // 252
        img[:, :, 0] = gray; img[:, :, 1] = gray; img[:, :, 2] = gray
        img[cost == 255] = _np.array([255, 0, 255], dtype=_np.uint8)   # unknown
        img[cost == 253] = _np.array([255, 0, 0], dtype=_np.uint8)     # lethal/inflated (red)
        img[cost == 254] = _np.array([128, 0, 0], dtype=_np.uint8)     # lethal (dark red)
    else:
        img[:, :, :] = 32

    def draw_point(i, j, rgb):
        if 0 <= j < H and 0 <= i < W:
            img[j, i] = _np.array(rgb, dtype=_np.uint8)

    def draw_line(i0, j0, i1, j1, rgb):
        di = abs(i1 - i0); dj = abs(j1 - j0)
        si = 1 if i0 < i1 else -1
        sj = 1 if j0 < j1 else -1
        err = di - dj
        ci, cj = i0, j0
        col = _np.array(rgb, dtype=_np.uint8)
        while True:
            if 0 <= cj < H and 0 <= ci < W:
                img[cj, ci] = blend(img[cj, ci], col, 0.3)  # 0.3 = 30% opacity
            if ci == i1 and cj == j1:
                break
            e2 = 2 * err
            if e2 > -dj:
                err -= dj; ci += si
            if e2 < di:
                err += di; cj += sj

    # ---------- pose arrow ----------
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

    # ---------- footprint ----------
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

    # ---------- BCD overlays (from runner shim) ----------
    bcd = getattr(self, "_last_bcd", None)
    t   = getattr(bcd, "subcellSize", 0)
    g0x = getattr(bcd, "g0x", 0)
    g0y = getattr(bcd, "g0y", 0)

    # inflated occupancy overlay
    if show_occ_inf and getattr(bcd, "occ_inf", None) is not None:
        mask = bcd.occ_inf == 255
        img[mask] = blend(img[mask], _np.array([255, 255, 0], dtype=_np.uint8), 0.35)

    # ---- NEW: draw subcell fills + gridlines using sub_frac (free/partial/blocked) ----
    # ---- draw subcell fills + gridlines DIRECTLY from cell.status (no thresholds) ----
    if show_subgrid_fill and t > 0:
        # build a tri-state status grid from self._cells
        cells = list(getattr(self, "_cells", []))
        if cells:
            # infer grid size
            ny = max(c.sj for c in cells) + 1
            nx = max(c.si for c in cells) + 1
            sub_status = _np.zeros((ny, nx), dtype=_np.int8)  # 0=BLOCKED, 1=PARTIAL, 2=FREE
            for c in cells:
                try:
                    s = getattr(c, "status", 0)
                    v = int(s.value) if hasattr(s, "value") else int(s)
                except Exception:
                    v = 0
                v = 0 if v < 0 else (2 if v > 2 else v)
                sub_status[c.sj, c.si] = v

            ny, nx = sub_status.shape
            for sj in range(ny):
                y0 = g0y + sj * t; y1 = min(H, y0 + t)
                if y0 >= H: break
                for si in range(nx):
                    x0 = g0x + si * t; x1 = min(W, x0 + t)
                    if x0 >= W: break
                    v = int(sub_status[sj, si])
                    col = COL_BLOCKED if v == 0 else (COL_PARTIAL if v == 1 else COL_FREE)
                    block = img[y0:y1, x0:x1]
                    img[y0:y1, x0:x1] = blend(block, col, 0.40)

                    # grid box outline
                    draw_line(x0, y0, x1, y0, GRID_EDGE)
                    draw_line(x1, y0, x1, y1, GRID_EDGE)
                    draw_line(x1, y1, x0, y1, GRID_EDGE)
                    draw_line(x0, y1, x0, y0, GRID_EDGE)

    # ---- CLIPPED subcell boxes (FREE / PARTIAL / BLOCKED) under show_subgrid ----
    # ---- subcell boxes from cell.status (no thresholds, no frac) under show_subgrid ----
    if show_subgrid and t > 0:
        cells = list(getattr(self, "_cells", []))
        if cells:
            ny = max(c.sj for c in cells) + 1
            nx = max(c.si for c in cells) + 1
            sub_status = _np.zeros((ny, nx), dtype=_np.int8)
            for c in cells:
                try:
                    s = getattr(c, "status", 0)
                    v = int(s.value) if hasattr(s, "value") else int(s)
                except Exception:
                    v = 0
                v = 0 if v < 0 else (2 if v > 2 else v)
                sub_status[c.sj, c.si] = v

            # vivid colors + strong alpha
            COL_FREE    = _np.array([  0, 255,   0], dtype=_np.uint8)  # neon green
            COL_PARTIAL = _np.array([255, 170,   0], dtype=_np.uint8)  # bright orange
            COL_BLOCKED = _np.array([220,   0,   0], dtype=_np.uint8)  # vivid red
            GRID_EDGE   = (255, 255, 255)
            ALPHA = 0.30

            for sj in range(ny):
                y0 = g0y + sj * t; y1 = min(H, y0 + t)
                if y0 >= H: break
                for si in range(nx):
                    x0 = g0x + si * t; x1 = min(W, x0 + t)
                    if x0 >= W: break
                    v = int(sub_status[sj, si])
                    col = COL_BLOCKED if v == 0 else (COL_PARTIAL if v == 1 else COL_FREE)

                    # fill box
                    block = img[y0:y1, x0:x1]
                    img[y0:y1, x0:x1] = blend(block, col, ALPHA)

                    # thick outline
                    draw_line(x0, y0, x1, y0, GRID_EDGE)
                    draw_line(x1, y0, x1, y1, GRID_EDGE)
                    draw_line(x1, y1, x0, y1, GRID_EDGE)
                    draw_line(x0, y1, x0, y0, GRID_EDGE)

                    # center dot
                    ci = int((x0 + x1) // 2); cj = int((y0 + y1) // 2)
                    if 0 <= cj < H and 0 <= ci < W:
                        draw_point(ci, cj, (255, 255, 255))


    # partitions (unchanged)
    if show_partitions and hasattr(bcd, "bcd_labels") and getattr(bcd, "bcd_labels", None) is not None and t > 0:
        labels = bcd.bcd_labels
        ny, nx = labels.shape
        Lmax = int(labels.max(initial=0))
        if Lmax > 0:
            pal = nice_palette(Lmax, s=0.70, v=0.95)
            for sj in range(ny):
                y0 = g0y + sj * t; y1 = min(H, y0 + t)
                if y0 >= H: break
                for si in range(nx):
                    lab = int(labels[sj, si])
                    if lab <= 0: continue
                    x0 = g0x + si * t; x1 = min(W, x0 + t)
                    if x0 >= W: break
                    col = pal[(lab - 1) % len(pal)]
                    block = img[y0:y1, x0:x1]
                    img[y0:y1, x0:x1] = blend(block, col, 0.38)

    # stripes
    if show_stripes and hasattr(bcd, "bcd_regions") and getattr(bcd, "bcd_regions", None):
        regions = bcd.bcd_regions
        def sub_center_px(sj, si):
            x0 = g0x + si * t
            y0 = g0y + sj * t
            return (int(x0 + t // 2), int(y0 + t // 2))
        for ridx, r in enumerate(regions):
            base = _np.array(hsv_to_rgb(((ridx * 0.37) % 1.0), 0.75, 1.0), dtype=_np.uint8)
            cA = tuple((0.85*base).astype(_np.uint8))
            cB = tuple((0.55*base + 90).clip(0,255).astype(_np.uint8))
            for sidx, stripe in enumerate(r.get("stripes", [])):
                if not stripe: continue
                col = cA if (sidx % 2 == 0) else cB
                if len(stripe) == 1:
                    i, j = sub_center_px(*stripe[0]); draw_point(i, j, col); continue
                for k in range(1, len(stripe)):
                    i0, j0 = sub_center_px(*stripe[k-1])
                    i1, j1 = sub_center_px(*stripe[k])
                    draw_line(i0, j0, i1, j1, col)

    # paths
    if show_path_dense and getattr(self, "_last_dense_px_path", None):
        dense = self._last_dense_px_path
        if len(dense) > 1:
            for k in range(1, len(dense)):
                i0, j0 = dense[k-1]; i1, j1 = dense[k]
                draw_line(i0, j0, i1, j1, (255, 21, 0))

    if show_path_sparse and getattr(self, "_last_sparse_px_path", None):
        sparse = self._last_sparse_px_path
        if len(sparse) > 1:
            for k in range(1, len(sparse)):
                i0, j0 = sparse[k-1]; i1, j1 = sparse[k]
                draw_line(i0, j0, i1, j1, (0, 90, 180))
            (si, sj) = sparse[0]; (ei, ej) = sparse[-1]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    draw_point(si+di, sj+dj, (0, 255, 0))
                    draw_point(ei+di, ej+dj, (255, 60, 60))

    # ---------- interactive viewer ----------
    base = _np.flipud(img).swapaxes(0, 1)  # W x H x 3
    pygame.init()
    try:
        start_w = min(max(640, int(W * scale)), 1920)
        start_h = min(max(480, int(H * scale)), 1200)
        screen = pygame.display.set_mode((start_w, start_h), pygame.RESIZABLE)
        pygame.display.set_caption("CoveragePlannerBCD Debug (interactive)")

        src = pygame.surfarray.make_surface(base)

        zoom = float(scale if scale > 0 else 1.0)
        ox, oy = 0.0, 0.0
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
                    elif event.button == 4:
                        zoom_at(event.pos, 1.25)
                    elif event.button == 5:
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

            if wait_sec is not None and (time.time() - t0) > wait_sec:
                running = False

            screen.fill((0, 0, 0))
            screen.blit(scaled, (-ox, -oy))
            pygame.display.flip()
            clock.tick(60)

        pygame.quit()
    except Exception:
        # non-interactive fallback
        try:
            import cv2 as _cv2
            _cv2.imwrite("/tmp/coverage_planner_bcd_debug.png",
                         _cv2.cvtColor(img, _cv2.COLOR_RGB2BGR))
        except Exception:
            from PIL import Image as _Image
            _Image.fromarray(img).save("/tmp/coverage_planner_bcd_debug.png")


##############################################################################################






##############################################################################################

# ---------------------- RegionSelector (OpenCV GUI, zoom/pan + top buttons) ----------------------
import cv2 as _cv2
import numpy as _np
from dataclasses import dataclass

@dataclass
class _Btn:
    name: str
    x0: int; y0: int; x1: int; y1: int
    bg: tuple; fg: tuple

class RegionSelector:
    def __init__(self):
        # image + ROI (union) mask
        self._img0 = None                # BGR (H,W,3), uint8
        self._roi_mask_img = None        # uint8 (H,W), 0/255 union of rectangles
        self._roi_int = None             # integral image of mask (fast tile tests)

        # selection (stored in image coords)
        self._rects = []                 # [(x0,y0,x1,y1), ...]
        self._drag_img_p0 = None         # (x,y) image coords while dragging
        self._drag_img_p1_temp = None
        self._drag = False

        # window, UI & view
        self._win = "Select Region"
        self._ui_h = 56                  # top bar height (px)
        self._win_w = 1200
        self._win_h = 800
        self._window_open = False

        # zoom/pan
        self._zoom = 1.0
        self._ox = 0.0                   # pan in *scaled* pixels (top-left of visible)
        self._oy = 0.0
        self._mid_drag = False
        self._mid_last = (0, 0)

        # state
        self._ok = False
        self._cancel = False
        self._done = False               # close now

        self._buttons = []

    # ---------- public ----------
    def ask(self, img_bgr, scale=2, window_wh=(1200, 800), window_name="Select Region"):
        """Open UI, let user draw rectangles, OK/Clear/Cancel.
           Returns list of rectangles in image coords."""
        self._win = window_name
        self._img0 = img_bgr.copy()
        H, W = self._img0.shape[:2]
        self._win_w, self._win_h = window_wh
        self._zoom = float(scale if scale and scale > 0 else 1.0)
        self._ox, self._oy = 0.0, 0.0

        # reset state
        self._rects.clear()
        self._roi_mask_img = _np.zeros((H, W), dtype=_np.uint8)
        self._roi_int = _cv2.integral(self._roi_mask_img)
        self._ok = self._cancel = self._done = False
        self._drag = False
        self._drag_img_p0 = None
        self._drag_img_p1_temp = None
        self._mid_drag = False

        _cv2.namedWindow(self._win, _cv2.WINDOW_NORMAL)
        _cv2.resizeWindow(self._win, self._win_w, self._win_h)
        _cv2.setMouseCallback(self._win, self._on_mouse)
        self._window_open = True

        while not self._done:
            canvas = self._compose_canvas()
            _cv2.imshow(self._win, canvas)
            key = _cv2.waitKey(16) & 0xFF

            if key == 27:                 # Esc -> cancel
                self._cancel = True
                self._done = True
                self._close_window()
            elif key in (13, 10):         # Enter -> OK
                self._ok_pressed()
            elif key in (ord('c'), ord('C')):
                self._clear()
            elif key in (ord('u'), ord('U')):
                self._undo()
            elif key in (ord('+'), ord('='), ord('x'), ord('X')):
                self._zoom_at((self._win_w//2, self._ui_h + (self._win_h-self._ui_h)//2), 1.2)
            elif key in (ord('-'), ord('_'), ord('z'), ord('Z')):
                self._zoom_at((self._win_w//2, self._ui_h + (self._win_h-self._ui_h)//2), 1/1.2)
            elif key in (ord('f'), ord('F')):
                self._fit()
            elif key == ord('1'):
                self._reset_view()

        # safety close in case loop broke elsewhere
        self._close_window()
        return list(self._rects)

    def has_selection(self) -> bool:
        # OK with empty rects means "select all" → mask is all 255, still True.
        if self._cancel:
            return False
        return self._ok or (self._roi_mask_img is not None and _np.any(self._roi_mask_img > 0))

    def pixel_mask(self) -> _np.ndarray:
        """Return uint8 mask (H,W) with 0/255 of union selection (same size as last ask-image).
           If OK pressed with no rectangles, this is all-255."""
        if self._roi_mask_img is None:
            return None
        return self._roi_mask_img.copy()

    def tile_mask(self, ny, nx, t, g0x, g0y, mode="intersect") -> _np.ndarray:
        """Return boolean tile mask (ny,nx). Fast using integral image."""
        if self._cancel or self._roi_int is None:
            return _np.ones((ny, nx), dtype=_np.bool_)
        keep = _np.zeros((ny, nx), dtype=_np.bool_)
        H, W = self._roi_mask_img.shape[:2]

        def rect_sum(x0, y0, x1, y1):
            # clamp to image
            x0 = max(0, min(W, x0)); x1 = max(0, min(W, x1))
            y0 = max(0, min(H, y0)); y1 = max(0, min(H, y1))
            if x1 <= x0 or y1 <= y0: return 0
            I = self._roi_int  # (H+1, W+1)
            return int(I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0])

        for sj in range(ny):
            y0 = g0y + sj * t
            y1 = y0 + t
            for si in range(nx):
                x0 = g0x + si * t
                x1 = x0 + t
                if mode == "center":
                    cx = int(x0 + t/2); cy = int(y0 + t/2)
                    keep[sj, si] = bool(rect_sum(cx, cy, cx+1, cy+1) > 0)
                else:  # intersect
                    keep[sj, si] = bool(rect_sum(x0, y0, x1, y1) > 0)
        return keep

    # ---------- internals ----------
    def _scaled_size(self):
        H, W = self._img0.shape[:2]
        return max(1, int(W*self._zoom)), max(1, int(H*self._zoom))  # (sw, sh)

    def _clamp_pan(self):
        sw, sh = self._scaled_size()
        vw, vh = self._win_w, self._win_h - self._ui_h
        max_x = max(0, sw - vw)
        max_y = max(0, sh - vh)
        self._ox = float(_np.clip(self._ox, 0, max_x))
        self._oy = float(_np.clip(self._oy, 0, max_y))

    def _ok_pressed(self):
        if not self._rects:               # OK with no rects = select all
            self._roi_mask_img[:] = 255
            self._roi_int = _cv2.integral(self._roi_mask_img)
        self._ok = True
        self._done = True
        self._close_window()

    def _clear(self):
        H, W = self._img0.shape[:2]
        self._rects.clear()
        self._roi_mask_img[:] = 0
        self._roi_int = _cv2.integral(self._roi_mask_img)

    def _undo(self):
        if self._rects:
            self._rects.pop()
            self._roi_mask_img[:] = 0
            for (x0, y0, x1, y1) in self._rects:
                _cv2.rectangle(self._roi_mask_img, (x0, y0), (x1, y1), 255, -1)
            self._roi_int = _cv2.integral(self._roi_mask_img)

    def _fit(self):
        H, W = self._img0.shape[:2]
        vw, vh = self._win_w, self._win_h - self._ui_h
        if vw < 1 or vh < 1: return
        self._zoom = max(0.1, min(vw / W, vh / H))
        sw, sh = self._scaled_size()
        self._ox = max(0.0, (sw - vw) / 2.0)
        self._oy = max(0.0, (sh - vh) / 2.0)
        self._clamp_pan()

    def _reset_view(self):
        self._zoom = 1.0
        self._ox = 0.0
        self._oy = 0.0
        self._clamp_pan()

    def _zoom_at(self, screen_pos, factor):
        sx, sy = screen_pos
        old_zoom = self._zoom if self._zoom > 0 else 1.0
        ix = (self._ox + sx) / old_zoom
        iy = (self._oy + (sy - self._ui_h)) / old_zoom
        self._zoom = float(_np.clip(self._zoom * factor, 0.1, 50.0))
        self._ox = ix * self._zoom - sx
        self._oy = iy * self._zoom - (sy - self._ui_h)
        self._clamp_pan()

    def _screen_to_img(self, x, y):
        """Window coords -> image coords (clamped). Returns (ix,iy) or None if in UI bar."""
        if y < self._ui_h: return None
        H, W = self._img0.shape[:2]
        sx = self._ox + x
        sy = self._oy + (y - self._ui_h)
        ix = int(sx / self._zoom); iy = int(sy / self._zoom)
        ix = max(0, min(W-1, ix)); iy = max(0, min(H-1, iy))
        return (ix, iy)

    def _compose_canvas(self):
        H, W = self._img0.shape[:2]
        vw, vh = self._win_w, self._win_h - self._ui_h

        # scale base + overlay ROI (union)
        sw, sh = self._scaled_size()
        base_scaled = _cv2.resize(self._img0, (sw, sh), interpolation=_cv2.INTER_NEAREST)

        # overlay mask visualization (yellow tint on selected)
        if self._roi_mask_img is not None and _np.any(self._roi_mask_img):
            m_scaled = _cv2.resize(self._roi_mask_img, (sw, sh), interpolation=_cv2.INTER_NEAREST)
            overlay = base_scaled.copy()
            sel = m_scaled > 0
            overlay[sel] = (0.7*overlay[sel] + _np.array([0,255,255])*0.3).astype(_np.uint8)
            base_scaled = overlay

        # crop by pan window
        self._clamp_pan()
        x0 = int(self._ox); y0 = int(self._oy)
        x1 = min(sw, x0 + vw); y1 = min(sh, y0 + vh)
        crop = base_scaled[y0:y1, x0:x1]
        canvas = _np.zeros((self._win_h, self._win_w, 3), dtype=_np.uint8)

        # put crop
        ch, cw = crop.shape[:2]
        canvas[self._ui_h:self._ui_h+ch, 0:cw] = crop

        # draw current dragging rect (in screen space)
        if self._drag and self._drag_img_p0 is not None and self._drag_img_p1_temp is not None:
            def to_screen(ix, iy):
                sx = int(ix*self._zoom - self._ox)
                sy = int(iy*self._zoom - self._oy + self._ui_h)
                return sx, sy
            ix0, iy0 = self._drag_img_p0
            ix1, iy1 = self._drag_img_p1_temp
            rx0, ry0 = to_screen(ix0, iy0)
            rx1, ry1 = to_screen(ix1, iy1)
            _cv2.rectangle(canvas, (rx0, ry0), (rx1, ry1), (0,255,0), 2)

        # top UI bar + buttons + help
        ui = canvas[0:self._ui_h, :, :]
        ui[:] = (22, 22, 22)
        pad = 10; bw = 110; bh = 36
        by0 = (self._ui_h - bh)//2
        self._buttons = [
            _Btn("OK",     pad,               by0, pad+bw,          by0+bh, (60,160,60), (255,255,255)),
            _Btn("Clear",  pad*2 + bw,        by0, pad*2 + bw*2,    by0+bh, (80,80,200), (255,255,255)),
            _Btn("Cancel", pad*3 + bw*2,      by0, pad*3 + bw*3,    by0+bh, (60,60,60),  (255,255,255)),
        ]
        for b in self._buttons:
            _cv2.rectangle(ui, (b.x0, b.y0), (b.x1, b.y1), b.bg, -1)
            _cv2.rectangle(ui, (b.x0, b.y0), (b.x1, b.y1), (240,240,240), 2)
            _cv2.putText(ui, b.name, (b.x0+12, b.y0+24), _cv2.FONT_HERSHEY_SIMPLEX, 0.7, b.fg, 2, _cv2.LINE_AA)

        _cv2.putText(
            ui,
            "L-drag: draw  |  M-drag: pan  |  Wheel/+/- or Z/X: zoom  |  F: fit  |  1: reset  |  Enter/OK: confirm",
            (pad*4 + bw*3, by0+24),
            _cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230,230,230), 1, _cv2.LINE_AA
        )
        return canvas

    def _inside_button(self, x, y):
        if y >= self._ui_h:
            return None
        for b in self._buttons:
            if b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1:
                return b.name
        return None

    def _on_mouse(self, event, x, y, flags, userdata):
        # Buttons (top bar)
        if event == _cv2.EVENT_LBUTTONDOWN and y < self._ui_h:
            btn = self._inside_button(x, y)
            if btn == "OK":
                self._ok_pressed()
            elif btn == "Clear":
                self._clear()
            elif btn == "Cancel":
                self._cancel = True
                self._done = True
                self._close_window()
            return

        # Panning with middle button
        if event == _cv2.EVENT_MBUTTONDOWN:
            self._mid_drag = True
            self._mid_last = (x, y)
            return
        elif event == _cv2.EVENT_MBUTTONUP:
            self._mid_drag = False
            return
        elif event == _cv2.EVENT_MOUSEMOVE and self._mid_drag:
            dx = x - self._mid_last[0]
            dy = y - self._mid_last[1]
            self._ox -= dx
            self._oy -= dy
            self._clamp_pan()
            self._mid_last = (x, y)
            return

        # Zoom with wheel (portable across backends)
        if event in (_cv2.EVENT_MOUSEWHEEL, getattr(_cv2, "EVENT_MOUSEHWHEEL", -999)):
            try:
                delta = _cv2.getMouseWheelDelta(flags)
            except Exception:
                delta = 1 if flags > 0 else -1
            factor = 1.2 if delta > 0 else 1/1.2
            self._zoom_at((x, y), factor)
            return

        # Drawing rectangles (left button on image area)
        if event == _cv2.EVENT_LBUTTONDOWN:
            P = self._screen_to_img(x, y)
            if P is None:
                return
            self._drag = True
            self._drag_img_p0 = P
            self._drag_img_p1_temp = P
        elif event == _cv2.EVENT_MOUSEMOVE and self._drag:
            P = self._screen_to_img(x, y)
            if P is not None:
                self._drag_img_p1_temp = P
        elif event == _cv2.EVENT_LBUTTONUP and self._drag:
            self._drag = False
            P1 = self._screen_to_img(x, y)
            if P1 is None or self._drag_img_p0 is None:
                return
            x0, y0 = self._drag_img_p0
            x1, y1 = P1
            if abs(x1-x0) > 2 and abs(y1-y0) > 2:
                xx0, yy0 = int(min(x0, x1)), int(min(y0, y1))
                xx1, yy1 = int(max(x0, x1)), int(max(y0, y1))
                self._rects.append((xx0, yy0, xx1, yy1))
                _cv2.rectangle(self._roi_mask_img, (xx0, yy0), (xx1, yy1), 255, -1)  # union
                self._roi_int = _cv2.integral(self._roi_mask_img)

    def _close_window(self):
        try:
            if self._window_open:
                _cv2.destroyWindow(self._win)
                self._window_open = False
                _cv2.waitKey(1)  # flush events so it actually disappears
        except Exception:
            pass
# -------------------- end RegionSelector --------------------
