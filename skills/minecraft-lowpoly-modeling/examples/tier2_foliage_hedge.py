#!/usr/bin/env python3
"""Build script for Tier 2: Organic Foliage & Alpha-Cutout Mini-Kit (Iteration 5).

Final refinement addressing all 3 critic defects from Iteration 4:
1. Burgundy/red ornamental shrub
   - Widened & flattened card cluster to ~14-16u visual (opaque) width x ~10-12u
     height (W >= 1.2x H) by shifting upright/splayed pivots outward 1.5-2.5u and
     lowering cap card pitches from 56-60 deg to 25-40 deg (eliminates the pinched
     acorn/onion-ball silhouette).
   - Uses pixelart_lib.alpha_foliage_cluster(..., style="spray") for airy jagged
     multi-lobed leaf sprays reaching card edges inside a 1 px gutter with
     multi-pixel sky gaps and distinct asymmetric shapes per card.
   - Keeps cool burgundy-plum shadows/mids (BURGUNDY_SHRUB_PALETTE low 3 tones:
     #2E1624, #4A1F31, #682F44) and pushes top/outer highlight tips warmer &
     brighter dusty-rose (#A35A5B -> #C48476, V=76.9%), grounded at min_y = 0.0.
2. Circular cast-iron tree grate
   - Calls upgraded pixelart_lib.circular_tree_grate(size=48, base_hex="#6D7680",
     inner_ratio=0.30, slots=12, rust_spots=0.0, seed=42) for symmetric cool-slate
     bevel-only shading (NW-SE delta ~1.17, hue spread ~1.58 deg, continuous
     >= 1.0 px diagonal ribs, zero rust dots, 1 px outer gutter, binary alpha).
3. Boxwood hedge & chamfered cool-white cast-stone planter
   - Expands hedge_base_core flush with hedge_main_core (21.0x9.0u) seated cleanly
     into planter_soil_bed to completely eliminate the 1.0u undercut waist in P4.
   - Culls occluded inner vertical faces of planter_rim_north/south/east/west so
     zero coplanar Z-fighting occurs against the flush hedge_base_core.
   - Squares the top crown with tighter low-angle upward-poking edge tufts
     (rx +-6..14 deg instead of inward-leaning 28-36 deg slabs).
   - Tucks the 8 hedge_relief_tuft_*_plane cards closer (+0.15u outside the shell
     instead of +0.30u) with wider horizontal wrap and subtle overlap so they blend
     seamlessly into the boxwood wall.
4. Atlas hygiene
   - Runs pixelart_lib.bleed_transparent_rgb(atlas, passes=2), profile=cube_only,
     uniform 2.0 px/u (32 px/block), 0 errors, 0 semi-transparent px,
     0 floor_penetration, 0 cutout_border_bleed, 0 Z-fighting.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

SKILL_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from bbmodel_lib import BBCube, BBModelProject, FACE_NAMES, euler_zyx_matrix
from pixelart_lib import (
    BURGUNDY_SHRUB_PALETTE,
    alpha_foliage_cluster,
    bleed_transparent_rgb,
    circular_tree_grate,
    mirror_uvs,
    pack_project_uvs,
    parse_color,
    prune_isolated_alpha_pixels,
    rgb_to_hsv,
)


def _binarize_alpha(arr: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Snap alpha channel strictly to binary {0, 255}."""
    arr[..., 3] = np.where(arr[..., 3] >= threshold, 255, 0).astype(np.uint8)
    return arr

RGBA = Tuple[int, int, int, int]
PaintFn = Callable[[BBCube, str, int, int], Optional[Image.Image]]

# ---------------------------------------------------------------------------
# Curated Hue-Shifted Pixel-Art Palettes (Zero Neutral Gray!)
# ---------------------------------------------------------------------------

# Architectural cool-white chamfered planter (blue-slate cool shadows, warm-cream lip)
PLANTER_AO = parse_color("#6E7884")
PLANTER_SHADE = parse_color("#96A1AB")
PLANTER_MID = parse_color("#BCC4CA")
PLANTER_BASE = parse_color("#D6DDE1")
PLANTER_HI = parse_color("#E8ECEE")

# Recessed dark moist planter soil bed
SOIL_DEEP = parse_color("#241915")
SOIL_DARK = parse_color("#33241D")
SOIL_BASE = parse_color("#443126")
SOIL_PEBBLE = parse_color("#5E5248")

# Boxwood hedge foliage (cool teal-green shadows -> warm olive-lime sunlit tips)
HEDGE_DEEP = parse_color("#17341E")
HEDGE_SHADE = parse_color("#244D27")
HEDGE_MID = parse_color("#376A2D")
HEDGE_LIT = parse_color("#538B36")
HEDGE_TIP = parse_color("#74AA46")

# Muted boxwood relief-tuft palette (~12-16% lower highlight value vs wall shell/tip)
TUFT_DEEP = parse_color("#17341E")
TUFT_SHADE = parse_color("#224824")
TUFT_MID = parse_color("#315F29")
TUFT_LIT = parse_color("#457431")
TUFT_RAMP: Tuple[RGBA, ...] = (TUFT_DEEP, TUFT_SHADE, TUFT_MID, TUFT_LIT)

# Cool burgundy-plum shadows/mids from BURGUNDY_SHRUB_PALETTE[0:3]
# + brighter/warmer dusty-rose highlight tips (#A35A5B -> #C48476, V=76.9%)
SHRUB_AO = parse_color(BURGUNDY_SHRUB_PALETTE[0])    # #2E1624 (H=325.0, V=18.0%)
SHRUB_DEEP = parse_color(BURGUNDY_SHRUB_PALETTE[1])  # #4A1F31 (H=334.9, V=29.0%)
SHRUB_MID = parse_color(BURGUNDY_SHRUB_PALETTE[2])   # #682F44 (H=337.9, V=40.8%)
SHRUB_ROSE = parse_color("#A35A5B")                  # H=359.2, V=63.9%
SHRUB_TIP = parse_color("#C48476")                   # H=10.8,  V=76.9% (in #BE7C72-#CC8E7A)
SHRUB_RAMP: Tuple[RGBA, ...] = (SHRUB_AO, SHRUB_DEEP, SHRUB_MID, SHRUB_ROSE, SHRUB_TIP)
SHRUB_HEX_RAMP: Tuple[str, ...] = (
    BURGUNDY_SHRUB_PALETTE[0],
    BURGUNDY_SHRUB_PALETTE[1],
    BURGUNDY_SHRUB_PALETTE[2],
    "#A35A5B",
    "#C48476",
)

# Harmonized dark cool plum-bark root stems for shrub
BARK_DARK = parse_color("#2A1820")
BARK_BASE = parse_color("#3E252E")
BARK_HI = parse_color("#55353F")

TRANSPARENT: RGBA = (0, 0, 0, 0)
TEXEL_DENSITY = 2.0  # 32 px/block = 2.0 px/u


# ---------------------------------------------------------------------------
# Small Geometry & Image Utilities
# ---------------------------------------------------------------------------

def _new_arr(w: int, h: int, fill: RGBA = TRANSPARENT) -> np.ndarray:
    arr = np.empty((max(1, int(h)), max(1, int(w)), 4), dtype=np.uint8)
    arr[:, :] = fill
    return arr


def _cull_face(cube: BBCube, face_name: str) -> None:
    if face_name in cube.faces:
        cube.faces[face_name] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}


def _cull_faces(cube: BBCube, face_names: Sequence[str]) -> None:
    for fn in face_names:
        _cull_face(cube, fn)


def _clamp_ramp(ramp: Sequence[RGBA], idx: int) -> RGBA:
    return ramp[max(0, min(len(ramp) - 1, idx))]


def _finalize_cutout(img: Image.Image, min_neighbors: int = 1, border_px: int = 1) -> Image.Image:
    """Guarantee binary alpha {0,255}, 1px clear border gutter, and zero detached specks."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    arr = _binarize_alpha(arr)
    b = max(0, int(border_px))
    if b > 0 and arr.shape[0] > 2 * b and arr.shape[1] > 2 * b:
        arr[:b, :, 3] = 0
        arr[-b:, :, 3] = 0
        arr[:, :b, 3] = 0
        arr[:, -b:, 3] = 0
    arr[arr[..., 3] == 0] = (0, 0, 0, 0)
    cleaned = prune_isolated_alpha_pixels(
        Image.fromarray(arr, mode="RGBA"),
        min_neighbors=min_neighbors,
        connectivity=8,
    )
    arr2 = np.asarray(cleaned, dtype=np.uint8).copy()
    arr2 = _binarize_alpha(arr2)
    arr2[arr2[..., 3] == 0] = (0, 0, 0, 0)
    return Image.fromarray(arr2, mode="RGBA")


def _cube_world_corners(cube: BBCube) -> np.ndarray:
    """Return all 8 rotated world-space corners (8, 3) for a cube element."""
    x0, y0, z0 = (float(v) - float(cube.inflate) for v in cube.from_pt)
    x1, y1, z1 = (float(v) + float(cube.inflate) for v in cube.to_pt)
    corners = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x0, y1, z0], [x1, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x0, y1, z1], [x1, y1, z1],
        ],
        dtype=np.float64,
    )
    orig = np.array(cube.origin, dtype=np.float64)
    rot_m = np.array(euler_zyx_matrix(cube.rotation), dtype=np.float64)
    return orig + (corners - orig) @ rot_m.T


def _cube_world_min_max_y(cube: BBCube) -> Tuple[float, float]:
    world = _cube_world_corners(cube)
    return float(world[:, 1].min()), float(world[:, 1].max())


def _lift_cube_to_min_y(cube: BBCube, target_min_y: float = 0.0) -> float:
    """Shift a cube vertically along Y if any rotated corner drops below target_min_y."""
    min_y, _ = _cube_world_min_max_y(cube)
    if min_y < target_min_y:
        dy = target_min_y - min_y
        cube.from_pt = [cube.from_pt[0], cube.from_pt[1] + dy, cube.from_pt[2]]
        cube.to_pt = [cube.to_pt[0], cube.to_pt[1] + dy, cube.to_pt[2]]
        cube.origin = [cube.origin[0], cube.origin[1] + dy, cube.origin[2]]
        return dy
    return 0.0


def _cube_opaque_world_points(cube: BBCube, atlas_img: Image.Image) -> np.ndarray:
    """Project actual opaque pixels of a cutout plane (or corners of solid cubes) into 3D world space."""
    if not cube.alpha_cutout:
        return _cube_world_corners(cube)
    arr = np.asarray(atlas_img)
    x0, y0, z0 = (float(v) for v in cube.from_pt)
    x1, y1, z1 = (float(v) for v in cube.to_pt)
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    orig = np.array(cube.origin, dtype=np.float64)
    rot_m = np.array(euler_zyx_matrix(cube.rotation), dtype=np.float64)

    pts: List[List[float]] = []
    # Pick first active face
    for fn in FACE_NAMES:
        fdata = cube.faces.get(fn)
        if not fdata or fdata.get("texture") is None:
            continue
        u0, v0, u1, v1 = (float(v) for v in fdata["uv"])
        ix0, ix1 = int(round(min(u0, u1))), int(round(max(u0, u1)))
        iy0, iy1 = int(round(min(v0, v1))), int(round(max(v0, v1)))
        w = max(1, ix1 - ix0)
        h = max(1, iy1 - iy0)
        sub = arr[iy0:iy1, ix0:ix1, 3] > 0
        if u1 < u0:
            sub = sub[:, ::-1]
        if v1 < v0:
            sub = sub[::-1, :]
        ys, xs = np.where(sub)
        if len(xs) == 0:
            break
        u_frac = (xs + 0.5) / w
        v_frac = (ys + 0.5) / h
        if dz < 1e-6:  # axis="z"
            px = x0 + u_frac * dx
            py = y1 - v_frac * dy
            pz = np.full_like(px, z0)
        elif dx < 1e-6:  # axis="x"
            pz = z0 + u_frac * dz
            py = y1 - v_frac * dy
            px = np.full_like(pz, x0)
        else:  # axis="y"
            px = x0 + u_frac * dx
            pz = z0 + v_frac * dz
            py = np.full_like(px, y0)
        local = np.stack([px, py, pz], axis=-1)
        world = orig + (local - orig) @ rot_m.T
        return world
    return _cube_world_corners(cube)


def _stamp_leaf_cluster(
    arr: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    col_main: RGBA,
    col_hi: RGBA,
    col_lo: RGBA,
    rng: random.Random,
    allow_notch: bool = True,
    notch_prob: float = 0.16,
    margin: int = 1,
) -> None:
    """Stamp a chunky organic pixel-art leaf cluster strictly inside `margin`."""
    h, w, _ = arr.shape
    x_min_lim = margin
    x_max_lim = w - 1 - margin
    y_min_lim = margin
    y_max_lim = h - 1 - margin
    if x_max_lim < x_min_lim or y_max_lim < y_min_lim:
        return

    x0 = max(x_min_lim, int(math.floor(cx - rx)))
    x1 = min(x_max_lim, int(math.ceil(cx + rx)))
    y0 = max(y_min_lim, int(math.floor(cy - ry)))
    y1 = min(y_max_lim, int(math.ceil(cy + ry)))
    for y in range(y0, y1 + 1):
        dy = (y - cy) / max(0.5, ry)
        for x in range(x0, x1 + 1):
            dx = (x - cx) / max(0.5, rx)
            d2 = dx * dx + dy * dy
            if d2 > 1.0:
                continue
            if allow_notch and d2 > 0.76 and rng.random() < notch_prob:
                continue
            if dy < -0.24 and dx < 0.30:
                col = col_hi
            elif dy > 0.30 or dx > 0.42:
                col = col_lo
            else:
                col = col_main
            arr[y, x] = (col[0], col[1], col[2], 255)


# ---------------------------------------------------------------------------
# Planter & Soil Painters (Clean Matte Cast Stone)
# ---------------------------------------------------------------------------

def _paint_planter_face(w: int, h: int, face_key: str, role: str = "wall", seed: int = 0) -> Image.Image:
    """Clean matte cool-white cast-stone planter with top/bottom lip AO & light mottling."""
    rng = random.Random(seed)
    arr = _new_arr(w, h, PLANTER_BASE)

    if role == "plinth":
        arr[:, :] = PLANTER_MID
        if h >= 2:
            arr[0, :] = PLANTER_SHADE
            arr[-1, :] = PLANTER_AO
        elif h == 1:
            arr[0, :] = PLANTER_SHADE
        if w >= 6:
            arr[:, 0] = PLANTER_SHADE
            arr[:, -1] = PLANTER_SHADE
        return Image.fromarray(arr, mode="RGBA")

    if role == "rim":
        if face_key == "up":
            arr[:, :] = PLANTER_BASE
            if h >= 2:
                arr[0, :] = PLANTER_HI
                arr[-1, :] = PLANTER_MID
            if w >= 4:
                arr[:, 0] = PLANTER_HI
                arr[:, -1] = PLANTER_MID
            for _ in range(max(1, (w * h) // 18)):
                mx = rng.randrange(w)
                my = rng.randrange(h)
                if my != 0 and rng.random() < 0.65:
                    arr[my, mx] = PLANTER_MID
        elif face_key == "down":
            arr[:, :] = PLANTER_SHADE
            if h >= 2:
                arr[-1, :] = PLANTER_AO
                arr[0, :] = PLANTER_MID
        else:
            if h >= 2:
                arr[0, :] = PLANTER_HI
                arr[-1, :] = PLANTER_SHADE
                for mx in range(0, w):
                    if rng.random() < 0.08:
                        arr[0, mx] = PLANTER_BASE
            else:
                arr[0, :] = PLANTER_HI
        return Image.fromarray(arr, mode="RGBA")

    if face_key == "down":
        arr[:, :] = PLANTER_AO
        return Image.fromarray(arr, mode="RGBA")

    if face_key == "up":
        arr[:, :] = PLANTER_MID
        return Image.fromarray(arr, mode="RGBA")

    arr[:, :] = PLANTER_BASE

    if h >= 6:
        arr[0, :] = PLANTER_AO
        arr[1, :] = PLANTER_SHADE
        arr[2, :] = PLANTER_MID
    elif h >= 3:
        arr[0, :] = PLANTER_SHADE

    if h >= 6:
        arr[-1, :] = PLANTER_SHADE
        arr[-2, :] = PLANTER_MID
    elif h >= 3:
        arr[-1, :] = PLANTER_SHADE

    if w >= 6 and h >= 6:
        arr[1:-1, 0] = PLANTER_MID
        arr[1:-1, -1] = PLANTER_MID
        arr[-1, 0] = PLANTER_AO
        arr[-1, -1] = PLANTER_AO

    y_lo = 3 if h >= 7 else 1
    y_hi = h - 2 if h >= 7 else max(y_lo + 1, h - 1)
    x_lo = 1 if w >= 5 else 0
    x_hi = w - 1 if w >= 5 else w
    if y_hi > y_lo and x_hi > x_lo:
        area = (y_hi - y_lo) * (x_hi - x_lo)
        n_patches = max(1, area // 24)
        for _ in range(n_patches):
            px = rng.randrange(x_lo, x_hi)
            py = rng.randrange(y_lo, y_hi)
            pw = rng.randint(1, min(3, x_hi - px))
            ph = rng.randint(1, min(2, y_hi - py))
            col = PLANTER_MID if rng.random() < 0.72 else PLANTER_HI
            arr[py : py + ph, px : px + pw] = col
        if h >= 8 and w >= 12:
            for x in range(2, w - 2):
                if rng.random() < 0.14:
                    arr[3, x] = PLANTER_MID
                if rng.random() < 0.10:
                    arr[h - 3, x] = PLANTER_MID

    return Image.fromarray(arr, mode="RGBA")


def _paint_soil_bed(w: int, h: int, seed: int = 11) -> Image.Image:
    """Rich dark moist soil bed beneath the boxwood hedge."""
    rng = random.Random(seed)
    arr = _new_arr(w, h, SOIL_DARK)
    for y in range(h):
        for x in range(w):
            v = rng.random()
            if v < 0.28:
                arr[y, x] = SOIL_DEEP
            elif v < 0.68:
                arr[y, x] = SOIL_DARK
            elif v < 0.94:
                arr[y, x] = SOIL_BASE
            else:
                arr[y, x] = SOIL_PEBBLE
    if h >= 2:
        arr[0, :] = SOIL_DEEP
    return Image.fromarray(arr, mode="RGBA")


# ---------------------------------------------------------------------------
# Boxwood Hedge Painters (Flush Base, Squared Crown, Muted Blended Relief)
# ---------------------------------------------------------------------------

def _paint_hedge_core(w: int, h: int, face_key: str, seed: int = 21) -> Image.Image:
    """Deep cool-green solid boxwood interior with crisp base AO."""
    rng = random.Random(seed)
    ramp = (HEDGE_DEEP, HEDGE_SHADE, HEDGE_MID, HEDGE_LIT)
    arr = _new_arr(w, h, HEDGE_DEEP)

    step_y, step_x = 3, 4
    for ry in range(0, h + 2, step_y):
        x_off = (step_x // 2) if ((ry // step_y) % 2 == 1) else 0
        for rx in range(-2, w + 2, step_x):
            px = rx + x_off + rng.uniform(-0.5, 0.5)
            py = ry + rng.uniform(-0.4, 0.4)
            yf = max(0.0, min(1.0, py / max(1.0, h - 1)))
            if face_key == "up":
                base_i = 2 if rng.random() < 0.55 else 3
            elif face_key == "down":
                base_i = 0
            else:
                base_i = 2 if yf < 0.35 else (1 if yf < 0.78 else 0)
            if rng.random() < 0.22:
                base_i = max(0, min(3, base_i + rng.choice((-1, 1))))
            _stamp_leaf_cluster(
                arr, px, py,
                rng.uniform(1.8, 2.6), rng.uniform(1.4, 2.2),
                _clamp_ramp(ramp, base_i),
                _clamp_ramp(ramp, base_i + 1),
                _clamp_ramp(ramp, base_i - 1),
                rng,
                allow_notch=False,
                margin=0,
            )

    if face_key not in ("up", "down") and h >= 3:
        for x in range(w):
            arr[-1, x] = HEDGE_DEEP if (x % 3 != 0) else HEDGE_SHADE
    return Image.fromarray(arr, mode="RGBA")


def _paint_hedge_shell_side(w: int, h: int, seed: int = 31, sunlit: bool = True) -> Image.Image:
    """Binary-alpha boxwood outer side leaf shell with 1px clear border & crisp clusters."""
    rng = random.Random(seed)
    ramp = (HEDGE_DEEP, HEDGE_SHADE, HEDGE_MID, HEDGE_LIT, HEDGE_TIP)
    arr = _new_arr(w, h, TRANSPARENT)

    step_y, step_x = 3, 4
    for ry in range(2, h - 1, step_y):
        x_off = (step_x // 2) if ((ry // step_y) % 2 == 1) else 0
        for rx in range(2, w - 1, step_x):
            near_lr = (rx <= 3 or rx >= w - 4)
            near_top = (ry <= 3)
            near_bot = (ry >= h - 4)
            if near_lr and rng.random() < 0.08:
                continue
            if near_top and rng.random() < 0.10:
                continue
            if near_bot and rng.random() < 0.10:
                continue

            px = rx + x_off + rng.uniform(-0.7, 0.7)
            py = ry + rng.uniform(-0.5, 0.5)
            yf = max(0.0, min(1.0, py / max(1.0, h - 1)))

            if yf < 0.20:
                idx = 3 if sunlit else 2
            elif yf < 0.52:
                idx = 2
            else:
                idx = 1

            if rng.random() < 0.24:
                idx = max(0, min(3, idx + rng.choice((-1, 1))))

            _stamp_leaf_cluster(
                arr, px, py,
                rng.uniform(2.0, 2.9), rng.uniform(1.6, 2.5),
                _clamp_ramp(ramp, idx),
                _clamp_ramp(ramp, min(4 if sunlit else 3, idx + 1)),
                _clamp_ramp(ramp, max(0, idx - 1)),
                rng,
                allow_notch=True,
                notch_prob=0.18,
                margin=1,
            )

    hole_budget = max(8, (w * h) // 50)
    for _ in range(hole_budget):
        hx = rng.randint(3, max(3, w - 4))
        hy = rng.randint(3, max(3, h - 4))
        if arr[hy, hx, 3] == 255:
            arr[hy, hx] = TRANSPARENT
            if rng.random() < 0.45 and hx + 1 < w - 2:
                arr[hy, hx + 1] = TRANSPARENT
            if rng.random() < 0.28 and hy + 1 < h - 2:
                arr[hy + 1, hx] = TRANSPARENT

    return _finalize_cutout(Image.fromarray(arr, mode="RGBA"), min_neighbors=2, border_px=1)


def _paint_hedge_shell_top(w: int, h: int, seed: int = 41) -> Image.Image:
    """Binary-alpha boxwood top crown layer (sunlit lime-olive clusters, 1px clear border)."""
    rng = random.Random(seed)
    ramp = (HEDGE_DEEP, HEDGE_SHADE, HEDGE_MID, HEDGE_LIT, HEDGE_TIP)
    arr = _new_arr(w, h, TRANSPARENT)

    for ry in range(2, h - 1, 3):
        x_off = 2 if ((ry // 3) % 2 == 1) else 0
        for rx in range(2, w - 1, 4):
            near_edge = (rx <= 3 or rx >= w - 4 or ry <= 3 or ry >= h - 4)
            if near_edge and rng.random() < 0.16:
                continue
            px = rx + x_off + rng.uniform(-0.6, 0.6)
            py = ry + rng.uniform(-0.6, 0.6)
            cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
            dist_c = math.hypot((px - cx) / max(1.0, cx), (py - cy) / max(1.0, cy))
            if dist_c < 0.55:
                idx = 3 if rng.random() < 0.65 else 2
            elif dist_c < 0.90:
                idx = 2 if rng.random() < 0.65 else 3
            else:
                idx = 2 if rng.random() < 0.55 else 1
            _stamp_leaf_cluster(
                arr, px, py,
                rng.uniform(2.0, 2.9), rng.uniform(1.7, 2.5),
                ramp[idx], ramp[min(4, idx + 1)], ramp[max(0, idx - 1)],
                rng,
                allow_notch=True,
                notch_prob=0.16,
                margin=1,
            )

    for _ in range(max(8, (w * h) // 48)):
        hx = rng.randint(3, max(3, w - 4))
        hy = rng.randint(3, max(3, h - 4))
        if arr[hy, hx, 3] == 255:
            arr[hy, hx] = TRANSPARENT
            if rng.random() < 0.45 and hx + 1 < w - 2:
                arr[hy, hx + 1] = TRANSPARENT

    return _finalize_cutout(Image.fromarray(arr, mode="RGBA"), min_neighbors=2, border_px=1)


def _paint_hedge_tuft_muted(w: int, h: int, seed: int = 51, upper: bool = True) -> Image.Image:
    """Organic scalloped boxwood wall relief tuft with soft feathery edge & muted value.

    Tucked +0.15u off the shell so irregular lobes blend seamlessly across the hedge
    wall instead of reading as detached flat rectangular squares.
    """
    rng = random.Random(seed)
    arr = _new_arr(w, h, TRANSPARENT)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5

    # Horizontal spread of irregular overlapping lobes
    n_lobes = 6
    for i in range(n_lobes):
        ang = (2.0 * math.pi * i / n_lobes) + rng.uniform(-0.35, 0.35)
        dist = rng.uniform(0.24, 0.52)
        px = cx + math.cos(ang) * (w * 0.44) * dist
        py = cy + math.sin(ang) * (h * 0.38) * dist
        rx = max(1.6, w * rng.uniform(0.20, 0.28))
        ry = max(1.4, h * rng.uniform(0.20, 0.28))

        if upper:
            idx = 2 if py < cy + 0.5 else 1
        else:
            idx = 1 if py > cy - 0.5 else 2
        if rng.random() < 0.25:
            idx = min(2, max(1, idx + rng.choice((-1, 0))))

        _stamp_leaf_cluster(
            arr, px, py, rx, ry,
            TUFT_RAMP[idx], TUFT_RAMP[min(3, idx + 1)], TUFT_RAMP[max(0, idx - 1)],
            rng, allow_notch=True, notch_prob=0.24, margin=1,
        )

    c_idx = 2 if upper else 1
    _stamp_leaf_cluster(
        arr, cx + rng.uniform(-0.5, 0.5), cy + rng.uniform(-0.3, 0.3),
        max(1.8, w * 0.24), max(1.5, h * 0.24),
        TUFT_RAMP[c_idx], TUFT_RAMP[min(3, c_idx + 1)], TUFT_RAMP[max(0, c_idx - 1)],
        rng, allow_notch=True, notch_prob=0.18, margin=1,
    )

    return _finalize_cutout(Image.fromarray(arr, mode="RGBA"), min_neighbors=2, border_px=1)


def _paint_rounded_crown_tuft(w: int, h: int, seed: int = 61, sunlit: bool = True) -> Image.Image:
    """Crisp low-profile boxwood crown edge tuft for a squared top silhouette."""
    rng = random.Random(seed)
    ramp = (HEDGE_DEEP, HEDGE_SHADE, HEDGE_MID, HEDGE_LIT, HEDGE_TIP)
    arr = _new_arr(w, h, TRANSPARENT)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.56

    offsets = (
        (-0.24 * w, 0.08 * h, 0.26 * w, 0.32 * h, 2 if sunlit else 1),
        (0.24 * w, 0.06 * h, 0.25 * w, 0.31 * h, 3 if sunlit else 2),
        (0.0, -0.06 * h, 0.28 * w, 0.34 * h, 3 if sunlit else 2),
    )
    for ox, oy, rx, ry, idx in offsets:
        _stamp_leaf_cluster(
            arr,
            cx + ox + rng.uniform(-0.35, 0.35),
            cy + oy + rng.uniform(-0.25, 0.25),
            max(1.3, rx),
            max(1.1, ry),
            ramp[idx],
            ramp[min(4, idx + 1)],
            ramp[max(0, idx - 1)],
            rng,
            allow_notch=True,
            notch_prob=0.22,
            margin=1,
        )
    return _finalize_cutout(Image.fromarray(arr, mode="RGBA"), min_neighbors=2, border_px=1)


def _paint_corner_cluster(w: int, h: int, seed: int = 71, bright: bool = True) -> Image.Image:
    """Compact staggered boxwood leaf cluster tucked cleanly onto hedge corners."""
    rng = random.Random(seed)
    ramp = (TUFT_DEEP, TUFT_SHADE, TUFT_MID, TUFT_LIT)
    arr = _new_arr(w, h, TRANSPARENT)
    cx = (w - 1) * 0.5

    for ry in (h * 0.26, h * 0.51, h * 0.75):
        ox = rng.uniform(-0.45, 0.45)
        idx = (2 if ry < h * 0.55 else 1) if bright else (1 if ry > h * 0.42 else 2)
        _stamp_leaf_cluster(
            arr,
            cx + ox,
            ry,
            max(1.6, w * 0.33),
            max(1.5, h * 0.21),
            ramp[idx],
            ramp[min(3, idx + 1)],
            ramp[max(0, idx - 1)],
            rng,
            allow_notch=True,
            notch_prob=0.18,
            margin=1,
        )
    return _finalize_cutout(Image.fromarray(arr, mode="RGBA"), min_neighbors=2, border_px=1)


# ---------------------------------------------------------------------------
# Burgundy-Plum Ornamental Shrub Painters (Airy Jagged Leaf Sprays!)
# ---------------------------------------------------------------------------

def _paint_bark(w: int, h: int, face_key: str) -> Image.Image:
    arr = _new_arr(w, h, BARK_BASE)
    if face_key == "down" or h >= 3:
        arr[-1, :] = BARK_DARK
    if face_key == "up" or h >= 3:
        arr[0, :] = BARK_HI
    if w >= 2 and h >= 4:
        arr[1:-1, 0] = BARK_DARK
    return Image.fromarray(arr, mode="RGBA")


def _paint_burgundy_shrub_spray_card(
    w: int,
    h: int,
    seed: int = 61,
    variant: str = "upright",
    density: float = 0.62,
) -> Image.Image:
    """Airy, jagged leaf-spray cutout using pixelart_lib.alpha_foliage_cluster(..., style='spray').

    Silhouette reaches 0.86-0.96 of card bounds inside the 1 px gutter with
    multi-pixel sky pockets. Re-shades opaque pixels strictly across our 5-tone
    burgundy-plum -> warm dusty-rose ramp so shadows/mids preserve the cool
    BURGUNDY_SHRUB_PALETTE low 3 tones (#2E1624, #4A1F31, #682F44) while upper
    outer tips sparkle in warm dusty rose (#A35A5B -> #C48476, V=76.9%).
    """
    raw = alpha_foliage_cluster(
        w, h,
        base_color=BURGUNDY_SHRUB_PALETTE[2],
        seed=seed,
        density=density,
        prune_isolated=True,
        style="spray",
    )
    arr = np.asarray(raw.convert("RGBA"), dtype=np.uint8).copy()
    arr = _binarize_alpha(arr)
    # Short wide crown cap cards get a second slightly offset spray pass so they
    # read as lush jagged horizontal leaf sprays without skinny vertical tails.
    if variant == "cap":
        raw2 = alpha_foliage_cluster(
            w, h,
            base_color=BURGUNDY_SHRUB_PALETTE[2],
            seed=seed + 101,
            density=max(0.55, density - 0.08),
            prune_isolated=True,
            style="spray",
        )
        arr2 = _binarize_alpha(np.asarray(raw2.convert("RGBA"), dtype=np.uint8).copy())
        arr = np.where(arr2[..., 3:4] == 255, arr2, arr)
    mask = arr[..., 3] == 255
    if not np.any(mask):
        return _finalize_cutout(raw, min_neighbors=1, border_px=1)

    rng = random.Random(seed + 7919)
    cx = (w - 1) * 0.5
    cy = (h - 1) * (0.50 if variant == "cap" else 0.58)
    rx = max(1.0, (w - 2) * 0.5)
    ry = max(1.0, (h - 2) * 0.5)

    # Identify silhouette-edge pixels (adjacent to transparent) for crisp sunlit tip sparks
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    n4 = (
        padded[:-2, 1:-1].astype(np.int32)
        + padded[2:, 1:-1].astype(np.int32)
        + padded[1:-1, :-2].astype(np.int32)
        + padded[1:-1, 2:].astype(np.int32)
    )
    is_edge = mask & (n4 < 4)

    ys, xs = np.where(mask)
    # Thresholds tuned so ~65-70% stays rich cool burgundy-plum while ~18-22% hits
    # rosewood (#A35A5B) and ~10-14% top/outer tips sparkle in warm dusty-rose (#C48476).
    for y, x in zip(ys, xs):
        nx = (x - cx) / rx
        ny = (y - cy) / ry
        r_dist = min(1.2, math.hypot(nx, ny))
        top_lit = 1.0 - (y / max(1.0, h - 1))
        sun_bias = 0.08 * (1.0 - x / max(1.0, w - 1))
        if variant == "cap":
            # Crown cap sprays catch stronger warm skylight on outer crests
            score = 0.40 * r_dist + 0.42 * top_lit + 0.16 * (1.0 if is_edge[y, x] else 0.0) + sun_bias
        else:
            # Upright & splayed sprays keep rich plum-wine core/base and warm dusty-rose upper tips
            score = 0.56 * top_lit + 0.28 * r_dist + 0.18 * (1.0 if is_edge[y, x] else 0.0) + sun_bias
        score += rng.uniform(-0.07, 0.07)

        if score < 0.28:
            idx = 0  # #2E1624 deep plum-indigo shadow
        elif score < 0.46:
            idx = 1  # #4A1F31 dark wine / burgundy
        elif score < 0.66:
            idx = 2  # #682F44 muted burgundy-plum midtone
        elif score < 0.84:
            idx = 3  # #A35A5B rosewood highlight
        else:
            idx = 4  # #C48476 warm dusty-rose sunlit tip
        col = SHRUB_RAMP[idx]
        arr[y, x] = (col[0], col[1], col[2], 255)

    # Tiny subtle bark fork anchor tucked at bottom center of upright sprays
    if variant == "upright" and w >= 12 and h >= 12:
        bx = int(round(cx))
        for by in (h - 2, h - 3):
            if 1 <= by < h - 1 and arr[by, bx, 3] == 255:
                arr[by, bx] = BARK_DARK if by == h - 2 else BARK_BASE

    return _finalize_cutout(Image.fromarray(arr, mode="RGBA"), min_neighbors=1, border_px=1)


def _print_grate_ascii(img: Image.Image) -> None:
    arr = np.asarray(img)
    print("\nTree grate 48x48 alpha silhouette preview:")
    for y in range(0, arr.shape[0], 2):
        row = []
        for x in range(arr.shape[1]):
            a_top = arr[y, x, 3] > 0
            a_bot = (arr[y + 1, x, 3] > 0) if y + 1 < arr.shape[0] else False
            if a_top and a_bot:
                row.append("#")
            elif a_top:
                row.append("^")
            elif a_bot:
                row.append("_")
            else:
                row.append(".")
        print("  " + "".join(row))


# ---------------------------------------------------------------------------
# Tight Power-of-2 Atlas Packer + Flip-Aware Shared UVs + RGB Edge Bleed
# ---------------------------------------------------------------------------

def _pack_atlas_auto(
    project: BBModelProject,
    px_per_unit: float,
    paint_cbs: Dict[str, PaintFn],
    shared_uv_map: Dict[Tuple[str, str], Tuple[str, str, bool, bool]],
    padding: int = 1,
) -> Tuple[Image.Image, Tuple[int, int]]:
    """Pack active cube faces via public pack_project_uvs() with flip-aware shared UVs."""
    # Resolve transitive shared_uv_map chains to a canonical (master_name, master_face) key
    def resolve_master(el_name: str, fn: str) -> Tuple[str, str]:
        cur = (el_name, fn)
        seen = set()
        while cur in shared_uv_map and cur not in seen:
            seen.add(cur)
            m_name, m_fn, _, _ = shared_uv_map[cur]
            cur = (m_name, m_fn)
        return cur

    def share_key(elem: BBCube, face_key: str) -> Optional[Tuple[str, str]]:
        if not isinstance(elem, BBCube):
            return None
        master = resolve_master(elem.name, face_key)
        if master != (elem.name, face_key):
            return master
        # Also mark masters referenced by any other face so they join the same island
        for src_name, src_fn, _, _ in shared_uv_map.values():
            if (src_name, src_fn) == (elem.name, face_key):
                return (elem.name, face_key)
        return None

    atlas_img, _uv_info = pack_project_uvs(
        project,
        px_per_unit=px_per_unit,
        paint_callbacks=paint_cbs,
        padding=padding,
        min_size=128,
        max_size=512,
        extrude=False,
        share_key_fn=share_key,
        post_bleed_transparent=True,
    )

    # Apply requested horizontal/vertical UV flips on shared references
    for el in project.elements:
        if not isinstance(el, BBCube):
            continue
        for fn in FACE_NAMES:
            ref = shared_uv_map.get((el.name, fn))
            if ref is None:
                continue
            _, _, flip_u, flip_v = ref
            uv = el.faces[fn]["uv"]
            if flip_u:
                uv = mirror_uvs(uv)
            if flip_v:
                uv = [float(uv[0]), float(uv[3]), float(uv[2]), float(uv[1])]
            el.faces[fn]["uv"] = uv

    # Guarantee strict binary {0,255} alpha after RGB edge bleeding
    final_arr = _binarize_alpha(np.asarray(atlas_img.convert("RGBA"), dtype=np.uint8).copy())
    atlas_img = bleed_transparent_rgb(Image.fromarray(final_arr, mode="RGBA"), passes=2)
    atlas_img = Image.fromarray(_binarize_alpha(np.asarray(atlas_img, dtype=np.uint8).copy()), mode="RGBA")
    project.set_texture_atlas(atlas_img, name="atlas.png")
    print(f"Packed atlas {atlas_img.width}x{atlas_img.height} via public pack_project_uvs (pad={padding}, rgb_bleed_passes=2).")
    return atlas_img, atlas_img.size


# ---------------------------------------------------------------------------
# Geometry Builder
# ---------------------------------------------------------------------------

def build_model() -> Tuple[BBModelProject, Image.Image, Image.Image, List[BBCube]]:
    proj = BBModelProject(name="tier2_foliage_hedge", model_identifier="tier2_foliage_hedge")
    paint_cbs: Dict[str, PaintFn] = {}
    shared_uv_map: Dict[Tuple[str, str], Tuple[str, str, bool, bool]] = {}

    def share(el_name: str, fn: str, src_name: str, src_fn: str, flip_u: bool = False, flip_v: bool = False) -> None:
        shared_uv_map[(el_name, fn)] = (src_name, src_fn, flip_u, flip_v)

    def bind(el: BBCube, fn: PaintFn) -> None:
        paint_cbs[el.uuid] = fn

    def add_cutout_plane(
        name: str,
        center: Sequence[float],
        width: float,
        height: float,
        axis: str = "z",
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
        origin: Optional[Sequence[float]] = None,
        parent=None,
        color: int = 2,
        shade: bool = False,
        paint_fn: Optional[PaintFn] = None,
    ) -> BBCube:
        """Create a strictly zero-thickness binary alpha-cutout plane cube."""
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        hw, hh = width * 0.5, height * 0.5
        if axis == "y":
            f_pt = [cx - hw, cy, cz - hh]
            t_pt = [cx + hw, cy, cz + hh]
            faces = {fn: {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None} for fn in FACE_NAMES}
            faces["up"] = {"uv": [0.0, 0.0, width * TEXEL_DENSITY, height * TEXEL_DENSITY], "texture": 0}
            faces["down"] = {"uv": [0.0, 0.0, width * TEXEL_DENSITY, height * TEXEL_DENSITY], "texture": 0}
        elif axis == "x":
            f_pt = [cx, cy - hh, cz - hw]
            t_pt = [cx, cy + hh, cz + hw]
            faces = {fn: {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None} for fn in FACE_NAMES}
            faces["east"] = {"uv": [0.0, 0.0, width * TEXEL_DENSITY, height * TEXEL_DENSITY], "texture": 0}
            faces["west"] = {"uv": [0.0, 0.0, width * TEXEL_DENSITY, height * TEXEL_DENSITY], "texture": 0}
        else:
            f_pt = [cx - hw, cy - hh, cz]
            t_pt = [cx + hw, cy + hh, cz]
            faces = {fn: {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None} for fn in FACE_NAMES}
            faces["north"] = {"uv": [0.0, 0.0, width * TEXEL_DENSITY, height * TEXEL_DENSITY], "texture": 0}
            faces["south"] = {"uv": [0.0, 0.0, width * TEXEL_DENSITY, height * TEXEL_DENSITY], "texture": 0}

        o = [cx, cy, cz] if origin is None else list(origin)
        cube = proj.add_cube(
            name,
            f_pt,
            t_pt,
            origin=o,
            rotation=rotation,
            parent=parent,
            faces=faces,
            shade=shade,
            color=color,
            alpha_cutout=True,
        )
        if paint_fn is not None:
            bind(cube, paint_fn)
        return cube

    # =======================================================================
    # PROP 1: SQUARED BOXWOOD HEDGE IN CHAMFERED PLANTER (cx = -24.0, cz = 0)
    # =======================================================================
    hcx, hcz = -24.0, 0.0
    hedge_prop = proj.add_group("boxwood_hedge_prop", origin=[hcx, 0.0, hcz], color=2)
    planter_grp = proj.add_group("planter", origin=[hcx, 0.0, hcz], parent=hedge_prop, color=0)
    hedge_core_grp = proj.add_group("hedge_core", origin=[hcx, 13.5, hcz], parent=hedge_prop, color=2)
    hedge_shell_grp = proj.add_group("hedge_cutout_shell", origin=[hcx, 14.0, hcz], parent=hedge_prop, color=3)

    # --- 1A. Chamfered Architectural Concrete Planter (Consistent 0.02u Y-insets!) ---
    plinth_center = proj.add_cube(
        "planter_plinth_main",
        [hcx - 9.5, 0.0, hcz - 5.5],
        [hcx + 9.5, 1.0, hcz + 5.5],
        parent=planter_grp,
        color=0,
    )
    _cull_faces(plinth_center, ("up", "down", "east", "west"))
    bind(plinth_center, lambda el, fk, w, h: _paint_planter_face(w, h, fk, role="plinth", seed=1))

    for sgn, tag in ((-1.0, "west"), (1.0, "east")):
        x0 = hcx + sgn * 9.5
        x1 = hcx + sgn * 11.5
        wing = proj.add_cube(
            f"planter_plinth_{tag}",
            [min(x0, x1), 0.0, hcz - 3.5],
            [max(x0, x1), 1.0, hcz + 3.5],
            parent=planter_grp,
            color=0,
        )
        _cull_faces(wing, ("up", "down", "west" if sgn > 0 else "east"))
        bind(wing, lambda el, fk, w, h: _paint_planter_face(w, h, fk, role="plinth", seed=2))
        if tag == "west":
            share(wing.name, "north", "planter_plinth_east", "south")
            share(wing.name, "south", "planter_plinth_east", "south")
            share(wing.name, "west", "planter_plinth_east", "east")
        else:
            share(wing.name, "north", "planter_plinth_east", "south")

    inv_s2 = 1.0 / math.sqrt(2.0)
    for sx, sz, tag, ry in (
        (1.0, 1.0, "se", 45.0),
        (-1.0, 1.0, "sw", -45.0),
        (1.0, -1.0, "ne", -45.0),
        (-1.0, -1.0, "nw", 45.0),
    ):
        px = hcx + sx * (10.5 - 0.75 * inv_s2)
        pz = hcz + sz * (4.5 - 0.75 * inv_s2)
        c_plinth = proj.add_cube(
            f"planter_plinth_chamfer_{tag}",
            [px - 1.5, 0.02, pz - 0.75],
            [px + 1.5, 0.98, pz + 0.75],
            origin=[px, 0.5, pz],
            rotation=[0.0, ry, 0.0],
            parent=planter_grp,
            color=0,
        )
        _cull_faces(c_plinth, ("up", "down", "east", "west"))
        bind(c_plinth, lambda el, fk, w, h: _paint_planter_face(w, h, fk, role="plinth", seed=3))
        if tag != "se":
            share(c_plinth.name, "north", "planter_plinth_chamfer_se", "south")
            share(c_plinth.name, "south", "planter_plinth_chamfer_se", "south")
        else:
            share(c_plinth.name, "north", "planter_plinth_chamfer_se", "south")

    for sgn, tag in ((-1.0, "north"), (1.0, "south")):
        z0 = hcz + sgn * 4.5
        z1 = hcz + sgn * 6.0
        wall = proj.add_cube(
            f"planter_wall_{tag}",
            [hcx - 10.0, 1.0, min(z0, z1)],
            [hcx + 10.0, 6.0, max(z0, z1)],
            parent=planter_grp,
            color=0,
        )
        _cull_faces(wall, ("up", "down", "east", "west", "south" if sgn < 0 else "north"))
        bind(wall, lambda el, fk, w, h, s=(5 if sgn > 0 else 7): _paint_planter_face(w, h, fk, role="wall", seed=s))
    share("planter_wall_north", "north", "planter_wall_south", "south", flip_u=True)

    for sgn, tag in ((-1.0, "west"), (1.0, "east")):
        x0 = hcx + sgn * 10.5
        x1 = hcx + sgn * 12.0
        wall = proj.add_cube(
            f"planter_wall_{tag}",
            [min(x0, x1), 1.0, hcz - 4.0],
            [max(x0, x1), 6.0, hcz + 4.0],
            parent=planter_grp,
            color=0,
        )
        _cull_faces(wall, ("up", "down", "north", "south", "east" if sgn < 0 else "west"))
        bind(wall, lambda el, fk, w, h, s=(8 if sgn > 0 else 9): _paint_planter_face(w, h, fk, role="wall", seed=s))
    share("planter_wall_west", "west", "planter_wall_east", "east", flip_u=True)

    for sx, sz, tag, ry, out_face in (
        (1.0, 1.0, "se", 45.0, "south"),
        (-1.0, 1.0, "sw", -45.0, "south"),
        (1.0, -1.0, "ne", -45.0, "north"),
        (-1.0, -1.0, "nw", 45.0, "north"),
    ):
        px = hcx + sx * (11.0 - 0.75 * inv_s2)
        pz = hcz + sz * (5.0 - 0.75 * inv_s2)
        c_wall = proj.add_cube(
            f"planter_wall_chamfer_{tag}",
            [px - 1.5, 1.02, pz - 0.75],
            [px + 1.5, 5.98, pz + 0.75],
            origin=[px, 3.5, pz],
            rotation=[0.0, ry, 0.0],
            parent=planter_grp,
            color=0,
        )
        in_face = "north" if out_face == "south" else "south"
        _cull_faces(c_wall, ("up", "down", "east", "west", in_face))
        bind(c_wall, lambda el, fk, w, h: _paint_planter_face(w, h, fk, role="wall", seed=12))
        if tag != "se":
            share(c_wall.name, out_face, "planter_wall_chamfer_se", "south", flip_u=(tag in ("sw", "nw")))

    for sgn, tag in ((-1.0, "north"), (1.0, "south")):
        z0 = hcz + sgn * 4.5
        z1 = hcz + sgn * 6.5
        rim = proj.add_cube(
            f"planter_rim_{tag}",
            [hcx - 10.0, 6.0, min(z0, z1)],
            [hcx + 10.0, 7.0, max(z0, z1)],
            parent=planter_grp,
            color=0,
        )
        # Cull hidden inner face meeting flush hedge_base_core (Z=+-4.5) to prevent Z-fighting!
        in_face = "south" if sgn < 0 else "north"
        out_face = "north" if sgn < 0 else "south"
        _cull_faces(rim, ("east", "west", in_face))
        bind(rim, lambda el, fk, w, h, s=(15 if sgn > 0 else 16): _paint_planter_face(w, h, fk, role="rim", seed=s))
        if tag == "north":
            share(rim.name, "up", "planter_rim_south", "up", flip_v=True)
            share(rim.name, "down", "planter_rim_south", "down")
            share(rim.name, out_face, "planter_rim_south", "south")

    for sgn, tag in ((-1.0, "west"), (1.0, "east")):
        x0 = hcx + sgn * 10.5
        x1 = hcx + sgn * 12.5
        rim = proj.add_cube(
            f"planter_rim_{tag}",
            [min(x0, x1), 6.0, hcz - 4.0],
            [max(x0, x1), 7.0, hcz + 4.0],
            parent=planter_grp,
            color=0,
        )
        # Cull hidden inner face meeting flush hedge_base_core (X=+-10.5) to prevent Z-fighting!
        in_face = "east" if sgn < 0 else "west"
        out_face = "west" if sgn < 0 else "east"
        _cull_faces(rim, ("north", "south", in_face))
        bind(rim, lambda el, fk, w, h, s=(17 if sgn > 0 else 18): _paint_planter_face(w, h, fk, role="rim", seed=s))
        if tag == "west":
            share(rim.name, "up", "planter_rim_east", "up", flip_u=True)
            share(rim.name, "down", "planter_rim_east", "down")
            share(rim.name, out_face, "planter_rim_east", "east")

    for sx, sz, tag, ry, out_face in (
        (1.0, 1.0, "se", 45.0, "south"),
        (-1.0, 1.0, "sw", -45.0, "south"),
        (1.0, -1.0, "ne", -45.0, "north"),
        (-1.0, -1.0, "nw", 45.0, "north"),
    ):
        px = hcx + sx * (11.25 - 1.0 * inv_s2)
        pz = hcz + sz * (5.25 - 1.0 * inv_s2)
        c_rim = proj.add_cube(
            f"planter_rim_chamfer_{tag}",
            [px - 2.0, 6.02, pz - 1.0],
            [px + 2.0, 6.98, pz + 1.0],
            origin=[px, 6.5, pz],
            rotation=[0.0, ry, 0.0],
            parent=planter_grp,
            color=0,
        )
        in_face = "north" if out_face == "south" else "south"
        _cull_faces(c_rim, ("east", "west", in_face))
        bind(c_rim, lambda el, fk, w, h: _paint_planter_face(w, h, fk, role="rim", seed=19))
        if tag != "se":
            share(c_rim.name, "up", "planter_rim_chamfer_se", "up")
            share(c_rim.name, "down", "planter_rim_chamfer_se", "down")
            share(c_rim.name, out_face, "planter_rim_chamfer_se", "south")

    # Recessed dark soil bed seated cleanly beneath the flush hedge_base_core
    # Inset 0.05u horizontally from planter inner walls (X=+-10.5, Z=+-4.5) and top at Y=6.05
    soil_bed = proj.add_cube(
        "planter_soil_bed",
        [hcx - 10.45, 5.75, hcz - 4.45],
        [hcx + 10.45, 6.05, hcz + 4.45],
        parent=planter_grp,
        color=1,
    )
    _cull_faces(soil_bed, ("down", "north", "south", "east", "west"))
    bind(soil_bed, lambda el, fk, w, h: _paint_soil_bed(w, h, seed=11))

    # --- 1B. Solid Interior Boxwood Foliage Core (ZERO undercut waist!) ---
    # Expanded flush with hedge_main_core (21.0x9.0u) seated cleanly into planter_soil_bed
    hedge_base_core = proj.add_cube(
        "hedge_base_core",
        [hcx - 10.5, 6.0, hcz - 4.5],
        [hcx + 10.5, 7.5, hcz + 4.5],
        parent=hedge_core_grp,
        color=2,
    )
    _cull_faces(hedge_base_core, ("up", "down"))
    bind(hedge_base_core, lambda el, fk, w, h: _paint_hedge_core(w, h, fk, seed=20))
    share("hedge_base_core", "north", "hedge_base_core", "south", flip_u=True)
    share("hedge_base_core", "west", "hedge_base_core", "east", flip_u=True)

    hedge_main_core = proj.add_cube(
        "hedge_main_core",
        [hcx - 10.5, 7.5, hcz - 4.5],
        [hcx + 10.5, 20.5, hcz + 4.5],
        parent=hedge_core_grp,
        color=2,
    )
    _cull_face(hedge_main_core, "down")
    bind(hedge_main_core, lambda el, fk, w, h: _paint_hedge_core(w, h, fk, seed=22 if fk in ("south", "up") else 24))
    share("hedge_main_core", "north", "hedge_main_core", "south", flip_u=True)
    share("hedge_main_core", "west", "hedge_main_core", "east", flip_u=True)

    # --- 1C. Outer Protruding Shell (0.30u off core + overlapped corners) ---
    shell_south = add_cutout_plane(
        "hedge_shell_south_plane",
        [hcx, 14.0, hcz + 4.80],
        width=22.0, height=14.0, axis="z",
        parent=hedge_shell_grp, color=3,
        paint_fn=lambda el, fk, w, h: _paint_hedge_shell_side(w, h, seed=31, sunlit=True),
    )
    shell_north = add_cutout_plane(
        "hedge_shell_north_plane",
        [hcx, 14.0, hcz - 4.80],
        width=22.0, height=14.0, axis="z",
        parent=hedge_shell_grp, color=3,
        paint_fn=lambda el, fk, w, h: _paint_hedge_shell_side(w, h, seed=32, sunlit=False),
    )
    share(shell_south.name, "north", shell_south.name, "south", flip_u=True)
    share(shell_north.name, "north", shell_south.name, "south", flip_u=True)
    share(shell_north.name, "south", shell_south.name, "south", flip_u=True)

    shell_east = add_cutout_plane(
        "hedge_shell_east_plane",
        [hcx + 10.80, 14.0, hcz],
        width=10.0, height=14.0, axis="x",
        parent=hedge_shell_grp, color=3,
        paint_fn=lambda el, fk, w, h: _paint_hedge_shell_side(w, h, seed=33, sunlit=True),
    )
    shell_west = add_cutout_plane(
        "hedge_shell_west_plane",
        [hcx - 10.80, 14.0, hcz],
        width=10.0, height=14.0, axis="x",
        parent=hedge_shell_grp, color=3,
        paint_fn=lambda el, fk, w, h: _paint_hedge_shell_side(w, h, seed=34, sunlit=False),
    )
    share(shell_east.name, "west", shell_east.name, "east", flip_u=True)
    share(shell_west.name, "west", shell_east.name, "east", flip_u=True)
    share(shell_west.name, "east", shell_east.name, "east", flip_u=True)

    # Top shell recessed strictly inside vertical shells (0.05u inset -> X=+-10.75, Z=+-4.75)
    top_y = 20.80
    shell_up = add_cutout_plane(
        "hedge_shell_top_plane",
        [hcx, top_y, hcz],
        width=21.5, height=9.5, axis="y",
        parent=hedge_shell_grp, color=3,
        paint_fn=lambda el, fk, w, h: _paint_hedge_shell_top(w, h, seed=41),
    )
    share(shell_up.name, "down", shell_up.name, "up")

    # 8 relief leaf tufts tucked CLOSER (+0.15u outside shell: Z=+-4.95, X=+-10.95)
    # with wider horizontal wrap and subtle rotation so they blend seamlessly!
    ns_tuft_specs = [
        # (ox, oy, oz, tw, th, rx, ry, rz, upper, ref_idx, flip_u)
        (hcx - 5.2, 16.0, hcz + 4.95, 6.5, 5.0, 2.0, -4.0, 3.0, True, 0, False),
        (hcx + 4.8, 12.6, hcz + 4.95, 6.5, 5.0, -3.0, 4.0, -2.0, False, 1, False),
        (hcx - 4.2, 12.8, hcz - 4.95, 6.5, 5.0, 3.0, 3.0, 2.0, False, 1, True),
        (hcx + 5.6, 16.1, hcz - 4.95, 6.5, 5.0, -2.0, -4.0, -3.0, True, 0, True),
    ]
    for idx, (ox, oy, oz, tw, th, rx, ry, rz, upper, ref_idx, fu) in enumerate(ns_tuft_specs):
        t_el = add_cutout_plane(
            f"hedge_relief_tuft_{idx}_plane",
            [ox, oy, oz],
            width=tw, height=th, axis="z",
            rotation=[rx, ry, rz],
            parent=hedge_shell_grp, color=3,
            paint_fn=lambda el, fk, w, h, sd=(50 + idx), up=upper: _paint_hedge_tuft_muted(w, h, seed=sd, upper=up),
        )
        if idx in (0, 1):
            share(t_el.name, "north", t_el.name, "south", flip_u=True)
        else:
            src = f"hedge_relief_tuft_{ref_idx}_plane"
            share(t_el.name, "south", src, "south", flip_u=fu)
            share(t_el.name, "north", src, "south", flip_u=(not fu))

    ew_tuft_specs = [
        # (ox, oy, oz, tw, th, rx, ry, rz, upper, ref_name, flip_u)
        (hcx + 10.95, 16.0, hcz - 1.4, 5.5, 4.5, 2.0, 5.0, -3.0, True, None, False),
        (hcx + 10.95, 12.5, hcz + 1.5, 5.5, 4.5, -3.0, -4.0, 2.0, False, None, False),
        (hcx - 10.95, 15.8, hcz + 1.4, 5.5, 4.5, -2.0, -5.0, 3.0, True, "hedge_relief_tuft_4_plane", True),
        (hcx - 10.95, 12.8, hcz - 1.5, 5.5, 4.5, 3.0, 4.0, -2.0, False, "hedge_relief_tuft_5_plane", True),
    ]
    for off, (ox, oy, oz, tw, th, rx, ry, rz, upper, ref_name, fu) in enumerate(ew_tuft_specs):
        idx = 4 + off
        t_el = add_cutout_plane(
            f"hedge_relief_tuft_{idx}_plane",
            [ox, oy, oz],
            width=tw, height=th, axis="x",
            rotation=[rx, ry, rz],
            parent=hedge_shell_grp, color=3,
            paint_fn=lambda el, fk, w, h, sd=(54 + idx), up=upper: _paint_hedge_tuft_muted(w, h, seed=sd, upper=up),
        )
        if ref_name is None:
            share(t_el.name, "west", t_el.name, "east", flip_u=True)
        else:
            share(t_el.name, "east", ref_name, "east", flip_u=fu)
            share(t_el.name, "west", ref_name, "east", flip_u=(not fu))

    # 8 shorter, staggered leaf-cluster planes tucked tightly right onto the 4 hedge corners
    corner_specs = [
        (1.0, 1.0, 11.3, 44.0, 4.0, -3.0, 10.68, 4.68, 0, False),
        (1.0, 1.0, 16.5, 49.0, -4.0, 3.0, 10.72, 4.72, 1, False),
        (-1.0, 1.0, 11.7, -44.0, 3.0, 4.0, 10.68, 4.68, 0, True),
        (-1.0, 1.0, 16.8, -49.0, -4.0, -3.0, 10.72, 4.72, 1, True),
        (1.0, -1.0, 11.4, -43.0, -4.0, 3.0, 10.68, 4.68, 1, True),
        (1.0, -1.0, 16.6, -48.0, 4.0, -3.0, 10.72, 4.72, 0, True),
        (-1.0, -1.0, 11.1, 44.0, -3.0, -4.0, 10.68, 4.68, 1, False),
        (-1.0, -1.0, 16.3, 49.0, 4.0, 3.0, 10.72, 4.72, 0, False),
    ]
    for idx, (sx, sz, cy, ry, rx, rz, ox, oz, var, fu) in enumerate(corner_specs):
        c_tuft = add_cutout_plane(
            f"hedge_corner_cluster_{idx}_plane",
            [hcx + sx * ox, cy, hcz + sz * oz],
            width=3.5, height=5.5, axis="z",
            rotation=[rx, ry, rz],
            parent=hedge_shell_grp, color=3,
            paint_fn=lambda el, fk, w, h, sd=(70 + var), br=(var == 0): _paint_corner_cluster(w, h, seed=sd, bright=br),
        )
        share(c_tuft.name, "north", f"hedge_corner_cluster_{var}_plane", "south", flip_u=(not fu))
        if idx >= 2:
            share(c_tuft.name, "south", f"hedge_corner_cluster_{var}_plane", "south", flip_u=fu)

    # Squared top crown: tight low-angle upward-poking edge tufts (rx +-6..14 deg, NO barrel slabs!)
    crown_perimeter_specs = [
        (hcx - 8.2, 20.68, hcz + 4.48, 6.0, 10.0, -4.0, 0, False),
        (hcx - 2.4, 20.72, hcz + 4.56, -8.0, 8.0, 3.0, 1, False),
        (hcx + 3.8, 20.66, hcz + 4.50, 9.0, 12.0, -3.0, 0, True),
        (hcx + 8.6, 20.65, hcz + 4.42, -12.0, 9.0, 4.0, 1, True),
        (hcx - 8.4, 20.66, hcz - 4.44, 11.0, -10.0, 3.0, 1, False),
        (hcx - 2.8, 20.71, hcz - 4.54, -7.0, -9.0, -3.0, 0, True),
        (hcx + 3.2, 20.68, hcz - 4.52, 8.0, -12.0, 4.0, 1, True),
        (hcx + 8.4, 20.66, hcz - 4.42, -10.0, -8.0, -3.0, 0, False),
        (hcx - 10.48, 20.66, hcz + 0.15, 86.0, 9.0, -3.0, 0, True),
        (hcx + 10.48, 20.68, hcz - 0.25, -84.0, -10.0, 3.0, 1, False),
    ]
    crown_elements: List[BBCube] = []
    for idx, (ox, oy, oz, ry, rx, rz, var, fu) in enumerate(crown_perimeter_specs):
        sp = add_cutout_plane(
            f"hedge_crown_sprig_{idx}_plane",
            [ox, oy, oz],
            width=5.0, height=2.0, axis="z",
            rotation=[rx, ry, rz],
            parent=hedge_shell_grp, color=3,
            paint_fn=lambda el, fk, w, h, sd=(62 + var), br=(var == 0): _paint_rounded_crown_tuft(w, h, seed=sd, sunlit=br),
        )
        crown_elements.append(sp)
        share(sp.name, "north", f"hedge_crown_sprig_{var}_plane", "south", flip_u=(not fu))
        if idx >= 2:
            share(sp.name, "south", f"hedge_crown_sprig_{var}_plane", "south", flip_u=fu)

    # Low-profile flat-topped interior tufts breaking up top shell plane without doming
    interior_tuft_specs = [
        (hcx - 7.0, 20.76, hcz + 1.25, 22.0, 74.0, -4.0, 0, False),
        (hcx - 4.8, 20.80, hcz - 1.55, -36.0, 72.0, 4.0, 1, False),
        (hcx - 2.1, 20.82, hcz + 0.65, 58.0, 76.0, -3.0, 0, True),
        (hcx - 0.2, 20.78, hcz - 1.65, -16.0, 74.0, 3.0, 1, True),
        (hcx + 2.0, 20.82, hcz + 1.45, 104.0, 76.0, 3.0, 0, False),
        (hcx + 4.4, 20.77, hcz - 0.70, -64.0, 74.0, -4.0, 1, False),
        (hcx + 6.7, 20.76, hcz + 1.20, 32.0, 76.0, 3.0, 0, True),
        (hcx + 7.4, 20.75, hcz - 1.70, -122.0, 74.0, -3.0, 1, True),
    ]
    for idx, (ox, oy, oz, ry, rx, rz, var, fu) in enumerate(interior_tuft_specs):
        mt = add_cutout_plane(
            f"hedge_crown_tuft_{idx}_plane",
            [ox, oy, oz],
            width=5.0, height=3.0, axis="z",
            rotation=[rx, ry, rz],
            parent=hedge_shell_grp, color=3,
            paint_fn=lambda el, fk, w, h, sd=(66 + var), br=(var == 0): _paint_rounded_crown_tuft(w, h, seed=sd, sunlit=br),
        )
        crown_elements.append(mt)
        share(mt.name, "north", f"hedge_crown_tuft_{var}_plane", "south", flip_u=(not fu))
        if idx >= 2:
            share(mt.name, "south", f"hedge_crown_tuft_{var}_plane", "south", flip_u=fu)

    # =======================================================================
    # PROP 2: COOL BURGUNDY-PLUM BROAD SPRAY SHRUB (cx = +4.0, cz = 0.0)
    # Target visual (opaque) bbox: ~14-16u W x ~10-12u H (W >= 1.2x H)
    # =======================================================================
    scx, scz = 4.0, 0.0
    shrub_prop = proj.add_group("burgundy_shrub_prop", origin=[scx, 0.0, scz], color=4)
    shrub_stems = proj.add_group("shrub_stems", origin=[scx, 0.0, scz], parent=shrub_prop, color=1)
    shrub_cards = proj.add_group("shrub_foliage_cards", origin=[scx, 4.8, scz], parent=shrub_prop, color=4)

    root_base = proj.add_cube(
        "shrub_stem_root_base",
        [scx - 1.0, 0.0, scz - 0.5],
        [scx + 1.0, 1.5, scz + 0.5],
        parent=shrub_stems,
        color=1,
    )
    _cull_face(root_base, "down")
    bind(root_base, lambda el, fk, w, h: _paint_bark(w, h, fk))
    share(root_base.name, "north", root_base.name, "south", flip_u=True)
    share(root_base.name, "west", root_base.name, "east", flip_u=True)

    # 3 branching plum-bark stems spreading outward to anchor widened spray cluster
    for idx, (ox, oz, rx, rz, ht) in enumerate((
        (0.0, 0.0, 6.0, -8.0, 3.8),
        (-0.8, 0.35, -18.0, 26.0, 3.8),
        (0.85, -0.3, 17.0, -25.0, 3.6),
    )):
        stem = proj.add_cube(
            f"shrub_stem_{idx}",
            [scx + ox - 0.5, 0.6, scz + oz - 0.5],
            [scx + ox + 0.5, 0.6 + ht, scz + oz + 0.5],
            origin=[scx + ox, 0.6, scz + oz],
            rotation=[rx, 0.0, rz],
            parent=shrub_stems,
            color=1,
        )
        _cull_face(stem, "down")
        _lift_cube_to_min_y(stem, target_min_y=0.20)
        bind(stem, lambda el, fk, w, h: _paint_bark(w, h, fk))
        for fk in ("south", "east", "west"):
            share(stem.name, fk, stem.name, "north")

    # 4 upright spray cross-cards shifted outward 1.7-2.2u — ALL 4 distinct spray shapes!
    upright_specs = [
        # (yaw, dx, dz, rx, cy, rz)
        (8.0, -1.9, 0.75, 5.0, 5.6, -4.0),
        (56.0, 2.0, -0.65, -6.0, 5.8, 5.0),
        (104.0, -0.65, -2.0, 6.0, 5.5, 4.0),
        (150.0, 0.95, 1.95, -5.0, 5.9, -5.0),
    ]
    shrub_all_els: List[BBCube] = [root_base]
    for idx, (yaw, dx, dz, rx, cy, rz) in enumerate(upright_specs):
        card = add_cutout_plane(
            f"shrub_upright_card_{idx}_plane",
            [scx + dx, cy, scz + dz],
            width=11.5, height=9.5, axis="z",
            rotation=[rx, yaw, rz],
            parent=shrub_cards, color=4,
            paint_fn=lambda el, fk, w, h, sd=(211 + idx * 17): _paint_burgundy_shrub_spray_card(
                w, h, seed=sd, variant="upright", density=0.72
            ),
        )
        _lift_cube_to_min_y(card, target_min_y=0.25)
        shrub_all_els.append(card)
        share(card.name, "north", card.name, "south", flip_u=True)

    # 5 wide splayed cards shifted outward 2.4-2.8u radially (broad billowing flanks!)
    splayed_specs = [
        # (yaw, dx, dz, tilt_x, cy, rz, src_idx, flip_u)
        (16.0, -0.2, 2.60, 34.0, 4.8, -4.0, None, False),
        (88.0, 2.75, 0.30, 38.0, 4.9, 4.0, None, False),
        (160.0, 0.75, -2.55, 36.0, 4.7, -4.0, None, False),
        (232.0, -2.55, -1.25, 39.0, 5.0, 3.0, 0, True),
        (304.0, -2.40, 1.60, 33.0, 4.8, -3.0, 1, True),
    ]
    for idx, (yaw, dx, dz, tilt_x, cy, rz, src_idx, fu) in enumerate(splayed_specs):
        card = add_cutout_plane(
            f"shrub_splayed_card_{idx}_plane",
            [scx + dx, cy, scz + dz],
            width=11.0, height=8.0, axis="z",
            origin=[scx + dx, 1.6, scz + dz],
            rotation=[tilt_x, yaw, rz],
            parent=shrub_cards, color=4,
            paint_fn=lambda el, fk, w, h, sd=(311 + idx * 23): _paint_burgundy_shrub_spray_card(
                w, h, seed=sd, variant="splayed", density=0.68
            ),
        )
        _lift_cube_to_min_y(card, target_min_y=0.20)
        shrub_all_els.append(card)
        if src_idx is None:
            share(card.name, "north", card.name, "south", flip_u=True)
        else:
            src_name = f"shrub_splayed_card_{src_idx}_plane"
            share(card.name, "south", src_name, "south", flip_u=fu)
            share(card.name, "north", src_name, "south", flip_u=(not fu))

    # 3 wide cap cards with LOWERED pitches (25-40 deg, NO steep 56-60 deg onion peak!)
    cap_specs = [
        # (yaw, dx, dz, rx, cy, rz, src_idx, flip_u)
        (22.0, -2.05, 1.05, 28.0, 7.6, -6.0, None, False),
        (140.0, 2.15, -1.00, 34.0, 7.3, 7.0, None, False),
        (256.0, -0.25, -1.95, 38.0, 7.8, 5.0, 0, True),
    ]
    for idx, (yaw, dx, dz, rx, cy, rz, src_idx, fu) in enumerate(cap_specs):
        card = add_cutout_plane(
            f"shrub_cap_card_{idx}_plane",
            [scx + dx, cy, scz + dz],
            width=10.5, height=6.0, axis="z",
            rotation=[rx, yaw, rz],
            parent=shrub_cards, color=4,
            paint_fn=lambda el, fk, w, h, sd=(421 + idx * 29): _paint_burgundy_shrub_spray_card(
                w, h, seed=sd, variant="cap", density=0.68
            ),
        )
        _lift_cube_to_min_y(card, target_min_y=0.35)
        shrub_all_els.append(card)
        if src_idx is None:
            share(card.name, "north", card.name, "south", flip_u=True)
        else:
            src_name = f"shrub_cap_card_{src_idx}_plane"
            share(card.name, "south", src_name, "south", flip_u=fu)
            share(card.name, "north", src_name, "south", flip_u=(not fu))

    # =======================================================================
    # PROP 3: CIRCULAR CAST-IRON TREE GRATE (cx = +28.0, cz = 0.0)
    # Upgraded symmetric bevel-only cool slate-iron shading (rust_spots=0.0)
    # =======================================================================
    gcx, gcz = 28.0, 0.0
    grate_prop = proj.add_group("tree_grate_prop", origin=[gcx, 0.0, gcz], color=5)

    grate_img_cache: List[Image.Image] = []

    def _grate_cb(el: BBCube, fk: str, w: int, h: int) -> Image.Image:
        img = circular_tree_grate(
            size=min(w, h),
            base_hex="#6D7680",
            inner_ratio=0.30,
            slots=12,
            rust_spots=0.0,
            seed=42,
        )
        if not grate_img_cache:
            grate_img_cache.append(img)
        return img

    grate_plane = add_cutout_plane(
        "tree_grate_cutout_plane",
        [gcx, 0.05, gcz],
        width=24.0, height=24.0, axis="y",
        parent=grate_prop, color=5, shade=True,
        paint_fn=_grate_cb,
    )
    share(grate_plane.name, "down", grate_plane.name, "up")

    atlas_img, _ = _pack_atlas_auto(
        proj,
        px_per_unit=TEXEL_DENSITY,
        paint_cbs=paint_cbs,
        shared_uv_map=shared_uv_map,
        padding=1,
    )

    # Diagnostics
    crown_protrusions = [_cube_world_min_max_y(el)[1] - top_y for el in crown_elements]
    print(
        f"Crown sprigs+tufts ({len(crown_elements)}): protrusion above y={top_y} is "
        f"min={min(crown_protrusions):.2f}u, max={max(crown_protrusions):.2f}u"
    )

    min_world_y = min(_cube_world_min_max_y(el)[0] for el in proj.elements if isinstance(el, BBCube))
    print(f"Verified exact rotated world min_y = {min_world_y:.4f}u")

    return proj, atlas_img, grate_img_cache[0], shrub_all_els


def main() -> None:
    default_out = Path(__file__).resolve().parent / "output" / "tier2_foliage_hedge.bbmodel"
    parser = argparse.ArgumentParser(description="Build Tier 2 foliage, shrub & tree grate mini-kit (.bbmodel).")
    parser.add_argument("--out", type=Path, default=default_out, help="Output .bbmodel path")
    args = parser.parse_args()
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    proj, atlas_img, grate_img, shrub_els = build_model()
    proj.save(out_path)

    arr = np.asarray(atlas_img)
    alphas = arr[..., 3]
    semi = int(np.sum((alphas > 0) & (alphas < 255)))
    opaque_px = arr[alphas == 255, :3]
    unique_rgb = int(len(np.unique(opaque_px.reshape(-1, 3), axis=0))) if len(opaque_px) else 0
    coverage = float(np.mean(alphas > 0)) * 100.0

    # Shrub geometric AND actual opaque-pixel visual bbox
    shrub_geom_pts = np.vstack([_cube_world_corners(el) for el in shrub_els])
    gw = float(shrub_geom_pts[:, 0].max() - shrub_geom_pts[:, 0].min())
    gd = float(shrub_geom_pts[:, 2].max() - shrub_geom_pts[:, 2].min())
    gh = float(shrub_geom_pts[:, 1].max() - shrub_geom_pts[:, 1].min())

    shrub_vis_pts = np.vstack([_cube_opaque_world_points(el, atlas_img) for el in shrub_els])
    vw = float(shrub_vis_pts[:, 0].max() - shrub_vis_pts[:, 0].min())
    vd = float(shrub_vis_pts[:, 2].max() - shrub_vis_pts[:, 2].min())
    vh = float(shrub_vis_pts[:, 1].max() - shrub_vis_pts[:, 1].min())
    print(
        f"Shrub GEOM   bbox: W={gw:.2f}u, D={gd:.2f}u, H={gh:.2f}u | "
        f"W:H={gw / max(1e-6, gh):.2f}:1 | D:H={gd / max(1e-6, gh):.2f}:1"
    )
    print(
        f"Shrub VISUAL bbox: W={vw:.2f}u, D={vd:.2f}u, H={vh:.2f}u | "
        f"W:H={vw / max(1e-6, vh):.2f}:1 | D:H={vd / max(1e-6, vh):.2f}:1 | "
        f"min_y={float(shrub_vis_pts[:, 1].min()):.4f}u"
    )

    # Verify transparent-border RGB bleeding
    opaque_mask = alphas == 255
    padded_op = np.pad(opaque_mask, 1, mode="constant", constant_values=False)
    adj_opaque = (
        padded_op[:-2, :-2] | padded_op[:-2, 1:-1] | padded_op[:-2, 2:]
        | padded_op[1:-1, :-2] | padded_op[1:-1, 2:]
        | padded_op[2:, :-2] | padded_op[2:, 1:-1] | padded_op[2:, 2:]
    )
    border_trans = (~opaque_mask) & adj_opaque
    rgb_sum = arr[..., :3].astype(np.int32).sum(axis=-1)
    black_border_px = int(np.sum(border_trans & (rgb_sum == 0)))
    all_trans_bled = int(np.sum((~opaque_mask) & (rgb_sum > 0)))

    # Verify symmetric cool-slate circular tree grate metrics
    g_arr = np.asarray(grate_img)
    g_op_mask = g_arr[..., 3] == 255
    g_op = g_arr[g_op_mask, :3].astype(np.int32)
    grate_rust_px = int(np.sum((g_op[:, 0] - g_op[:, 2]) > 20))
    grate_semi_px = int(np.sum((g_arr[..., 3] > 0) & (g_arr[..., 3] < 255)))
    nw_sub = g_arr[:24, :24]
    se_sub = g_arr[24:, 24:]
    nw_lum = float(nw_sub[nw_sub[..., 3] == 255, :3].mean())
    se_lum = float(se_sub[se_sub[..., 3] == 255, :3].mean())
    g_uniq = np.unique(g_op, axis=0)
    g_hues = [rgb_to_hsv(int(r), int(g), int(b))[0] for r, g, b in g_uniq]
    g_hue_spread = max(g_hues) - min(g_hues)

    # Verify shrub palette hues
    palette_hues = []
    for c_hex in SHRUB_HEX_RAMP:
        r, g, b, _ = parse_color(c_hex)
        h_deg, s, v = rgb_to_hsv(r, g, b)
        palette_hues.append(f"{c_hex}(H={h_deg:.1f},V={v*100:.1f}%)")

    def _count_groups(nodes) -> int:
        cnt = 0
        for n in nodes:
            if isinstance(n, dict):
                cnt += 1 + _count_groups(n.get("children", []))
        return cnt

    group_count = _count_groups(proj.to_dict().get("outliner", []))
    print(f"Saved: {out_path}")
    print(f"Elements: {len(proj.elements)} cubes | Groups: {group_count} | Resolution: {atlas_img.width}x{atlas_img.height} px | Density: {TEXEL_DENSITY} px/u (32 px/block)")
    print(f"Atlas opaque coverage: {coverage:.1f}% | Unique RGB colors: {unique_rgb} | Semi-transparent px: {semi}")
    print(f"Cutout RGB bleed check: border_black_px={black_border_px} | trans_px_with_rgb={all_trans_bled}/{int(np.sum(~opaque_mask))}")
    print(f"Tree grate check: opaque_px={len(g_op)} | NW_SE_delta={abs(nw_lum - se_lum):.2f} | hue_spread={g_hue_spread:.2f}deg | rust_px={grate_rust_px} | semi_px={grate_semi_px}")
    print(f"Shrub ramp: {', '.join(palette_hues)}")
    _print_grate_ascii(grate_img)


if __name__ == "__main__":
    main()
