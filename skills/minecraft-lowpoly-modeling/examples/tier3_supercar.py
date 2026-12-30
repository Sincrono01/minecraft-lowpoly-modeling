#!/usr/bin/env python3
"""Tier 3 Iteration 5 Builder (Final Refinement): Rotated-Cube Low-Poly Sports Supercar (765LT-Inspired).

Keeps ALL iter4 wins (`errors=0`, `warnings=0`, `0` Z-fighting, `0` texel density
offenders at `2.0 px/u`, `256x512` compact atlas, crisp `765LT` plate, quad
center exhausts, upright normalized rotations, warm-crimson hue-locked palette)
and fixes ALL 3 remaining defects from `iter4/critic.json`:

1. Continuous front cheek & flush recessed headlights:
   - Extended `front_cheek_L/R` upward to `Y=6.4–6.8` with sloped arch-bridging
     returns (`front_cheek_arch_bridge_L/R`, `front_cheek_upper_L/R`) sweeping
     cleanly into `arch_F_L_flare_8` and `fender_front_top_L` (eliminating the
     `1.24u` vertical air gap forward of the front tire!).
   - Widened/tapered `front_nose_cheek_L/R` + corner bridge sealing tightly into
     `front_nose_bumper` and `splitter_corner_L`.
   - Recessed `headlight_lens_L/R` and `headlight_drl_blade_L/R` `0.75–0.85u`
     rearward inside angled dark housings + outer/lower bezels flush with the
     sloped fender plane (zero protruding flat white/cyan bars!).

2. Smooth hourglass waist-to-haunch & sealed side intake cavity:
   - Sealed the side intake pocket with a recessed dark backwall, angled duct
     floor/ceiling, and rear arch liner seal overlapping `side_intake_well_L/R`,
     `arch_R_L_liner`, and `side_skirt_L` by `>= 0.25u` (zero background sliver
     ahead of `arch_R_L_flare_8`).
   - Tucked `side_intake_blade_outer_L/R` and its carbon leading edge flush
     inside the scoop mouth.
   - Added angled waist-to-haunch transition panels (`waist_haunch_upper_L/R`,
     `waist_haunch_shoulder_L/R`) flaring smoothly from `door_upper_L`/
     `door_crown_L` (`X≈12.7`) outward to `haunch_top_L` (`X≈15.5`) over
     `Z=[-14, +2]` for a continuous hourglass beltline in `P6`.

3. Continuous wheel arches to rocker skirts, flush rear quarter & grounded rear tires:
   - Extended BOTH front and rear arches with normalized-upright lower segments
     (`-1` and `9`) and tapered lower return legs bringing them cleanly down to
     `Y=2.0–2.6` to meet `side_skirt_L`, `front_cheek_L`, and `rear_quarter_low_L`.
   - Widened `rear_quarter_L` + added `rear_quarter_arch_wrap_L` outward to
     `X≈15.5–15.8` closing the `1.48u` overhang gap in `C4`.
   - Lowered `arch_R_L_flare` crown by `~0.50u` (via `arch_gap=0.35` + exact
     tire clearance) for tight `~0.8u` rear tire fitment, and adjusted `haunch_top_L`
     to hug it smoothly.
   - Shifted `wheel_RL/RR` assembly down dynamically (`~0.067u`) so **ALL 4
     tires** rest at EXACT `min_y = 0.000u`!
   - Slightly enriched the seamless world-space softbox clearcoat highlight
     contrast across hood, roof, and fender crowns (still smooth & continuous).

Profile: STRICT `cube_only` (zero mesh elements).
Orientation: +Z South (Front), -Z North (Rear), +Y Up, +X East (Driver Left).
Scale: 1 block = 16 BB units = 1.0 m.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

SKILL_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from bbmodel_lib import (
    BBCube,
    BBGroup,
    BBModelProject,
    FACE_NAMES,
    get_cube_corners_world,
    get_cube_face_corners_world,
    normalize_upright_angle,
    snap_dim,
)
from pixelart_lib import (
    FONT_3X5,
    carbon_weave,
    pack_project_uvs,
    rgb_to_hsv,
    tinted_glass_streak,
)

DEFAULT_OUT_PATH = Path(__file__).resolve().parent / "output" / "tier3_supercar.bbmodel"
PX_PER_UNIT = 2.0  # 32 px/block (Hero density)


def _walk_groups(nodes: Sequence) -> Iterable[BBGroup]:
    for n in nodes:
        if isinstance(n, BBGroup):
            yield n
            yield from _walk_groups(n.children)

# ---------------------------------------------------------------------------
# Explicit Warm-Crimson / Deep-Maroon Automotive Clearcoat Palette
# Hue locked tightly within [356 deg .. 7 deg]. Enriched glossy softbox peak!
# ---------------------------------------------------------------------------
RED_CORAL_CORE = (246, 86, 66, 255)    # enriched warm-coral softbox highlight peak
RED_CORAL_SOFT = (236, 66, 52, 255)    # smooth warm-coral clearcoat halo
RED_UP_HI      = (228, 50, 41, 255)    # sunlit crown lip
RED_UP_MID     = (214, 38, 33, 255)    # primary sunlit +Y red (hood, roof, fender)
RED_UP_LO      = (192, 30, 28, 255)    # subtle +Y bevel / outer crease
RED_FR_HI      = (212, 37, 33, 255)    # upper front/rear fascia
RED_FR_MID     = (192, 31, 29, 255)    # primary front/rear fascia
RED_SIDE_HI    = (204, 35, 31, 255)    # upper flank lip
RED_SIDE_MID   = (182, 29, 29, 255)    # primary east/west flank
RED_SIDE_LO    = (154, 24, 26, 255)    # lower flank warm crimson
RED_SHAD_1     = (120, 20, 23, 255)    # crisp contact AO (warm deep crimson)
RED_SHAD_2     = (88, 16, 19, 255)     # deepest crease AO (desaturated dark maroon)
RED_UNDER      = (72, 14, 17, 255)     # underside (-Y) dark maroon
RED_SEAM       = (108, 19, 22, 255)    # subtle panel shut-line seam

RED_PALETTE_ALL = {
    "CORAL_CORE": RED_CORAL_CORE,
    "CORAL_SOFT": RED_CORAL_SOFT,
    "UP_HI": RED_UP_HI,
    "UP_MID": RED_UP_MID,
    "UP_LO": RED_UP_LO,
    "FR_HI": RED_FR_HI,
    "FR_MID": RED_FR_MID,
    "SIDE_HI": RED_SIDE_HI,
    "SIDE_MID": RED_SIDE_MID,
    "SIDE_LO": RED_SIDE_LO,
    "SHAD_1": RED_SHAD_1,
    "SHAD_2": RED_SHAD_2,
    "UNDER": RED_UNDER,
}

# Glass / Carbon / Hardware
GLASS_BASE  = "#1A212C"
CARBON_BASE = "#1C2026"

# Tire / Alloy / Caliper / Hub
TIRE_HI   = (46, 51, 60, 255)
TIRE_BASE = (30, 34, 42, 255)
TIRE_DARK = (20, 23, 29, 255)

RIM_HI   = (192, 202, 212, 255)
RIM_MID  = (138, 148, 162, 255)
SPK_BASE = (96, 105, 118, 255)
SPK_DARK = (62, 69, 80, 255)

DISC_HI   = (140, 150, 162, 255)
DISC_BASE = (100, 108, 120, 255)
DISC_HOLE = (48, 53, 62, 255)

CAL_HI   = (248, 208, 68, 255)
CAL_BASE = (226, 172, 24, 255)
CAL_SHAD = (164, 112, 18, 255)

GOLD_HI   = (246, 210, 82, 255)
GOLD_BASE = (198, 148, 30, 255)

# Lights, Exhaust, Plate, Grille, Recess
CRB_AO   = (16, 19, 25, 255)
CRB_DARK = (23, 27, 34, 255)
CRB_BASE = (33, 38, 46, 255)
CRB_MID  = (48, 54, 65, 255)

HL_CORE = (244, 250, 255, 255)
HL_GLOW = (142, 204, 248, 255)
HL_BEV  = (56, 66, 82, 255)
HL_HOUS = (16, 20, 28, 255)

TL_CORE = (255, 164, 96, 255)
TL_GLOW = (242, 54, 40, 255)
TL_DARK = (132, 18, 22, 255)

EXH_HI   = (176, 186, 198, 255)
EXH_MID  = (114, 124, 138, 255)
EXH_HEAT = (92, 98, 122, 255)
EXH_BORE = (16, 18, 25, 255)

AMBER_HI = (248, 182, 62, 255)
AMBER_BK = (188, 102, 24, 255)

PLT_WHT = (236, 240, 244, 255)
PLT_BDR = (52, 60, 72, 255)
PLT_TXT = (24, 30, 40, 255)
PLT_RED = (212, 30, 28, 255)


# ---------------------------------------------------------------------------
# Snapping & Angle Normalization Helpers
# ---------------------------------------------------------------------------

def snap05(v: float, min_val: float = 0.5) -> float:
    """Snap a positive dimension to exact 0.5u multiples (integer px at 2.0 px/u)."""
    return snap_dim(v, step=0.5, min_val=min_val)


def _canvas(w: int, h: int, fill: Tuple[int, int, int, int]) -> np.ndarray:
    arr = np.empty((max(1, h), max(1, w), 4), dtype=np.uint8)
    arr[..., 0] = fill[0]
    arr[..., 1] = fill[1]
    arr[..., 2] = fill[2]
    arr[..., 3] = fill[3]
    return arr


# ---------------------------------------------------------------------------
# World-Space Continuous Automotive Clearcoat Painter
# ---------------------------------------------------------------------------

_PAINT_CACHE: Dict[Tuple, Image.Image] = {}

WORLD_SWEEP_ROLES = {
    "body",
    "hood_front",
    "hood_upper",
    "roof_main",
    "roof_crown",
    "panel_smooth",
    "haunch_top",
    "arch_top",
    "wing_top",
    "buttress_top",
}


def _apply_world_space_clearcoat(
    arr: np.ndarray,
    face_corners_world: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    role: str,
) -> None:
    """Project a seamless, symmetric world-space (|X|, Z) studio softbox sweep & contact AO.

    Crosses multi-cube seams (hood_lower -> hood_upper -> hood_bridge -> fender ->
    roof -> buttress -> haunch) with zero phase jumps, and stays mirror-symmetric
    across X=0 so `mirror_x()` UV reuse stays completely seamless.
    """
    h, w, _ = arr.shape
    tl, tr, br, bl = face_corners_world

    # Bilinear pixel-center world coordinates
    u = (np.arange(w, dtype=np.float64) + 0.5) / max(1, w)
    v = (np.arange(h, dtype=np.float64) + 0.5) / max(1, h)
    top = tl[None, :] * (1.0 - u[:, None]) + tr[None, :] * u[:, None]
    bot = bl[None, :] * (1.0 - u[:, None]) + br[None, :] * u[:, None]
    pts = top[None, :, :] * (1.0 - v[:, None, None]) + bot[None, :, :] * v[:, None, None]

    wx = pts[..., 0]
    wy = pts[..., 1]
    wz = pts[..., 2]
    ax = np.abs(wx)

    # Enriched continuous world-space studio softbox sweep across hood, roof & fender crowns
    sweep_phase = 0.026 * wz + 0.022 * ax
    d1 = np.abs(sweep_phase - 0.63)  # sweeps smoothly across nose/hood -> front fender crowns
    d2 = np.abs(sweep_phase - 0.07)  # sweeps smoothly across roof crown -> rear haunches

    # Base sunlit tone driven subtly by world height & distance from centerline
    base_hi = (wy > 12.0) | ((ax < 6.4) & (wz > 13.5))
    arr[base_hi] = RED_UP_HI
    arr[~base_hi] = RED_UP_MID

    # Subtle outer panel bevel fade near wide fenders / lower nose corners / rear deck
    outer_shade = ((ax > 13.6) & (wz > 25.0)) | ((wz < -29.5) & (ax > 9.5)) | ((wz < -31.8) & (ax > 4.0))
    arr[outer_shade] = RED_UP_LO

    # Gentle continuous world-space curvature shading (ensures zero flat monochromatic
    # faces while remaining 100% seamless across adjacent panel edges!)
    curve_hi = (np.sin(wz * 0.24 + ax * 0.12) > 0.30) & ~outer_shade
    curve_lo = (np.sin(wz * 0.24 + ax * 0.12) < -0.52)
    arr[curve_hi & (arr[..., 0] == RED_UP_MID[0])] = RED_UP_HI
    arr[curve_lo & (arr[..., 0] == RED_UP_MID[0])] = RED_UP_LO
    arr[curve_lo & (arr[..., 0] == RED_UP_HI[0])] = RED_UP_MID
    if role == "body" and h >= 3:
        arr[0, :] = RED_UP_HI
        arr[-1, :] = RED_UP_LO
    if role == "haunch_top":
        arr[ax > 13.9] = RED_UP_MID
        arr[(ax > 14.8) | (wz < -28.4)] = RED_UP_LO
    if role == "roof_crown" and h >= 2:
        arr[0, :] = RED_UP_HI

    # Lush continuous warm-coral softbox clearcoat bands (seamless across ALL panel seams!)
    soft_mask = (d1 < 0.088) | (d2 < 0.084)
    core_mask = (d1 < 0.034) | (d2 < 0.032)
    arr[soft_mask] = RED_CORAL_SOFT
    arr[core_mask] = RED_CORAL_CORE

    # Subtle glossy crown highlight hugging front fender crests & roof centerline
    center_sheen = (ax < 1.6) & (wz > -11.5) & (wz < 36.2)
    arr[center_sheen & (arr[..., 1] < RED_CORAL_SOFT[1])] = RED_CORAL_SOFT
    fender_crest = (ax > 9.4) & (ax < 12.6) & (wz > 17.5) & (wz < 27.5) & (wy > 9.6)
    arr[fender_crest & (arr[..., 1] < RED_CORAL_SOFT[1])] = RED_CORAL_SOFT
    haunch_crest = (ax > 11.4) & (ax < 14.4) & (wz > -26.5) & (wz < -15.0) & (wy > 11.5)
    arr[haunch_crest & (arr[..., 1] < RED_CORAL_SOFT[1])] = RED_CORAL_SOFT

    # Crisp edge/contact AO around hood extraction vents (flanking x=±3.5..6.8, z=23.5..28.9)
    if role in ("hood_front", "hood_upper", "panel_smooth"):
        near_vent_outer = (ax >= 3.0) & (ax <= 7.2) & (wz >= 23.0) & (wz <= 29.4)
        near_vent_inner = (ax >= 3.45) & (ax <= 6.75) & (wz >= 23.6) & (wz <= 28.8)
        arr[near_vent_outer & ~near_vent_inner] = RED_SHAD_1
        cowl_ao = (wz >= 13.5) & (wz <= 15.0) & (ax <= 9.0)
        arr[cowl_ao] = RED_SIDE_LO

    # Smooth wheel-arch crown (subtle sunlit outer lip, NO dark segment-by-segment zebra bars!)
    if role == "arch_top":
        if h >= 2:
            arr[0, :] = RED_CORAL_SOFT if np.any(core_mask | soft_mask) else RED_UP_HI
            arr[-1, :] = RED_UP_MID
        elif w >= 2:
            arr[:, 0] = RED_UP_HI
            arr[:, -1] = RED_UP_MID

    # Subtle leading-edge clearcoat highlight on rear wing upper trim
    if role == "wing_top" and h >= 2:
        arr[0, :] = RED_CORAL_CORE
        if h >= 3:
            arr[1, :] = RED_CORAL_SOFT

    # Subtle crown highlight along roof center & angled side bevels
    if role == "roof_crown":
        roof_edge_ao = (ax > 7.55)
        arr[roof_edge_ao] = RED_SIDE_LO

    # Crisp subtle hood nose emblem centered near front of hood_lower
    if role == "hood_front" and w >= 8 and h >= 8:
        cx = w // 2
        arr[h - 4 : h - 2, cx - 1 : cx + 1] = CRB_DARK
        arr[h - 3, cx - 1] = GOLD_HI


def paint_red_clearcoat(
    w: int,
    h: int,
    face_key: str,
    role: str = "body",
    face_corners_world: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Image.Image:
    """Warm-crimson automotive clearcoat with world-space +Y sweep & zero purple AO."""
    if face_key == "down":
        arr = _canvas(w, h, RED_UNDER)
        if h >= 3:
            arr[0, :] = RED_SHAD_2
            arr[-1, :] = RED_UNDER
        elif w >= 2:
            arr[:, 0] = RED_SHAD_2
        return Image.fromarray(arr, mode="RGBA")

    if face_key == "up":
        hi, mid, lo = RED_UP_HI, RED_UP_MID, RED_UP_LO
    elif face_key in ("north", "south"):
        hi, mid, lo = RED_FR_HI, RED_FR_MID, RED_SIDE_LO
    else:
        hi, mid, lo = RED_SIDE_HI, RED_SIDE_MID, RED_SIDE_LO

    arr = _canvas(w, h, mid)

    if h >= 2:
        arr[0, :] = hi
    if h >= 3:
        arr[-1, :] = lo
    if h == 1 and w >= 2:
        arr[0, 0] = lo
        arr[0, -1] = hi
    if w == 1 and h >= 2:
        arr[0, 0] = hi
        arr[-1, 0] = lo

    if face_key == "up" and role in WORLD_SWEEP_ROLES and face_corners_world is not None:
        _apply_world_space_clearcoat(arr, face_corners_world, role)

    elif role == "arch_side":
        if face_key in ("east", "west") and h >= 3:
            arr[0, :] = RED_UP_HI
            arr[-1, :] = RED_SIDE_LO
        elif face_key == "up" and h >= 2:
            arr[0, :] = RED_UP_HI
            arr[-1, :] = RED_UP_MID
        elif face_key in ("north", "south") and h >= 2:
            arr[0, :] = hi
            arr[-1, :] = RED_SIDE_LO

    elif role == "door_upper" and face_key in ("east", "west"):
        if h >= 4:
            arr[0, :] = RED_CORAL_CORE
            arr[1, :] = RED_CORAL_SOFT
            arr[-1, :] = RED_SIDE_MID

    elif role == "door_panel" and face_key in ("east", "west"):
        if h >= 5:
            arr[0, :] = RED_SIDE_HI
            arr[1, :] = RED_CORAL_SOFT if h >= 6 else RED_SIDE_HI
            arr[-2, :] = RED_SIDE_LO
            arr[-1, :] = RED_SHAD_1
        if w >= 12 and h >= 5:
            seam_x = 3
            arr[0 : h - 1, seam_x] = RED_SEAM
            hy0 = max(1, h // 3)
            arr[hy0 : hy0 + 2, 5 : 8] = CRB_DARK
            arr[hy0 - 1, 5 : 8] = RED_CORAL_SOFT

    elif role == "low":
        if h >= 5:
            arr[0, :] = hi
            arr[1 : h - 2, :] = mid
            arr[-2, :] = RED_SHAD_1
            arr[-1, :] = RED_SHAD_2
        elif h >= 3:
            arr[0, :] = hi
            arr[-2, :] = RED_SIDE_LO
            arr[-1, :] = RED_SHAD_1
        elif h == 2:
            arr[0, :] = mid
            arr[1, :] = RED_SHAD_1

    elif role == "rear_quarter" and face_key in ("east", "west", "north"):
        if h >= 5:
            arr[0, :] = RED_CORAL_SOFT
            arr[1, :] = hi
            arr[-2, :] = RED_SIDE_LO
            arr[-1, :] = RED_SHAD_1

    elif role == "intake_strake":
        if face_key in ("east", "west", "south", "north"):
            if h >= 4:
                arr[0, :] = RED_CORAL_CORE
                arr[1, :] = RED_UP_HI
                arr[2 : h - 1, :] = RED_SIDE_HI
                arr[-1, :] = RED_SHAD_1
            elif h == 3:
                arr[0, :] = RED_CORAL_CORE
                arr[1, :] = RED_UP_HI
                arr[-1, :] = RED_SIDE_LO
            elif h == 2:
                arr[0, :] = RED_CORAL_SOFT
                arr[1, :] = mid
        elif face_key == "up" and h >= 2:
            arr[0, :] = RED_CORAL_CORE
            arr[-1, :] = RED_UP_MID

    elif role == "buttress_top" and face_key in ("east", "west"):
        if h >= 3:
            arr[0, :] = RED_CORAL_SOFT
            arr[1 : h - 1, :] = RED_SIDE_HI
            arr[-1, :] = RED_SHAD_1

    if (h == 1 and w >= 16) or (w == 1 and h >= 16):
        if h == 1:
            arr[0, 0] = RED_SIDE_LO
            arr[0, -1] = RED_SIDE_LO
            arr[0, w // 2] = RED_CORAL_SOFT
        else:
            arr[0, 0] = RED_SIDE_LO
            arr[-1, 0] = RED_SIDE_LO
            arr[h // 2, 0] = RED_CORAL_SOFT

    return Image.fromarray(arr, mode="RGBA")


def paint_carbon_twill(w: int, h: int) -> Image.Image:
    key = ("carbon", w, h)
    if key not in _PAINT_CACHE:
        _PAINT_CACHE[key] = carbon_weave(w, h, base_color=CARBON_BASE, seed=0, ao=True)
    return _PAINT_CACHE[key].copy()


def paint_dark_recess(w: int, h: int, deep: bool = False) -> Image.Image:
    """Low-contrast cool slate-navy recess / wheel-well liner (zero 1px moire)."""
    base = CRB_AO if deep else CRB_DARK
    alt = CRB_DARK if deep else CRB_BASE
    arr = _canvas(w, h, base)
    if w >= 4 and h >= 3:
        ys, xs = np.indices((h, w))
        mask = ((xs // 2) + (ys // 2)) % 3 == 0
        arr[mask] = alt
        arr[0, :] = alt
        arr[-1, :] = CRB_AO
    elif h >= 2:
        arr[0, :] = alt
    elif w >= 2:
        arr[:, 0] = alt
    return Image.fromarray(arr, mode="RGBA")


def paint_intake_cavity(w: int, h: int) -> Image.Image:
    """Deep recessed dark aero duct cavity (subtle depth lines, zero waffle moire)."""
    arr = _canvas(w, h, CRB_AO)
    if h >= 3:
        for y in range(h):
            if y == 0:
                arr[y, :] = CRB_BASE
            elif y == 1:
                arr[y, :] = CRB_DARK
            elif y % 4 == 2:
                arr[y, :] = CRB_DARK
        if w >= 3:
            arr[:, 0] = CRB_DARK
            arr[:, -1] = CRB_AO
    elif h == 2:
        arr[0, :] = CRB_DARK
    return Image.fromarray(arr, mode="RGBA")


def paint_grille(w: int, h: int) -> Image.Image:
    """Restrained low-contrast dark radiator/rear mesh."""
    arr = _canvas(w, h, CRB_AO)
    if w >= 2 and h >= 2:
        for y in range(h):
            for x in range(w):
                if y % 2 == 0 and x % 2 == 0:
                    arr[y, x] = CRB_BASE
                elif y % 2 == 0:
                    arr[y, x] = CRB_DARK
    if h >= 3:
        arr[0, :] = CRB_MID
        arr[-1, :] = CRB_AO
    return Image.fromarray(arr, mode="RGBA")


def paint_glass_auto(w: int, h: int, streak_count: int = 2) -> Image.Image:
    key = ("glass", w, h, streak_count)
    if key not in _PAINT_CACHE:
        img = tinted_glass_streak(
            w, h, base_color=GLASS_BASE, seed=0, streak_count=streak_count
        )
        if (h == 1 and w >= 16) or (w == 1 and h >= 16):
            arr = np.asarray(img, dtype=np.uint8).copy()
            edge_col = (16, 20, 28, 255)
            mid_col = (38, 48, 62, 255)
            if h == 1:
                arr[0, 0] = edge_col
                arr[0, -1] = edge_col
                arr[0, w // 2] = mid_col
            else:
                arr[0, 0] = edge_col
                arr[-1, 0] = edge_col
                arr[h // 2, 0] = mid_col
            img = Image.fromarray(arr, mode="RGBA")
        _PAINT_CACHE[key] = img
    return _PAINT_CACHE[key].copy()


def paint_tire(w: int, h: int, is_tread: bool = False) -> Image.Image:
    arr = _canvas(w, h, TIRE_BASE)
    if is_tread and h >= 2 and w >= 2:
        for y in range(h):
            for x in range(w):
                if (x in (1, w - 2)) if w >= 5 else (x % 2 == 1):
                    arr[y, x] = TIRE_DARK
                elif y == 0:
                    arr[y, x] = TIRE_HI
    else:
        if h >= 2:
            arr[0, :] = TIRE_HI
        if h >= 3:
            arr[-1, :] = TIRE_DARK
    return Image.fromarray(arr, mode="RGBA")


def paint_alloy(w: int, h: int, is_lip: bool = False) -> Image.Image:
    if is_lip:
        arr = _canvas(w, h, RIM_MID)
        if h >= 2:
            arr[0, :] = RIM_HI
        if h >= 3:
            arr[-1, :] = SPK_BASE
        return Image.fromarray(arr, mode="RGBA")
    arr = _canvas(w, h, SPK_BASE)
    if h >= 2:
        arr[0, :] = RIM_MID
    if h >= 3:
        arr[-1, :] = SPK_DARK
    return Image.fromarray(arr, mode="RGBA")


def paint_brake_disc(w: int, h: int) -> Image.Image:
    arr = _canvas(w, h, DISC_BASE)
    for y in range(h):
        for x in range(w):
            if (x + y) % 3 == 0:
                arr[y, x] = DISC_HOLE
            elif y == 0:
                arr[y, x] = DISC_HI
    return Image.fromarray(arr, mode="RGBA")


def paint_caliper(w: int, h: int) -> Image.Image:
    arr = _canvas(w, h, CAL_BASE)
    if h >= 2:
        arr[0, :] = CAL_HI
    if h >= 3:
        arr[-1, :] = CAL_SHAD
    return Image.fromarray(arr, mode="RGBA")


def paint_hub_crest(w: int, h: int) -> Image.Image:
    arr = _canvas(w, h, SPK_DARK)
    if w >= 2 and h >= 2:
        arr[0, :] = RIM_MID
        arr[-1, :] = CRB_AO
    if w >= 3 and h >= 3:
        arr[1 : h - 1, 1 : w - 1] = GOLD_BASE
        arr[1, 1] = GOLD_HI
    elif w >= 1 and h >= 1:
        arr[h // 2, w // 2] = GOLD_HI
    return Image.fromarray(arr, mode="RGBA")


def paint_headlight_lens(w: int, h: int) -> Image.Image:
    """Dark-backed recessed polygonal headlight lens with twin projectors & crisp white DRL."""
    arr = _canvas(w, h, HL_HOUS)
    if w >= 3 and h >= 3:
        arr[0, :] = HL_BEV
        arr[:, 0] = CRB_BASE
        arr[:, -1] = CRB_BASE
        arr[h - 1, 1 : w - 1] = HL_CORE
        if h >= 4:
            arr[h - 2, 1 : w - 1] = HL_GLOW
        py = max(1, h // 2 - (1 if h >= 5 else 0))
        if w >= 7:
            arr[py, 2 : 4] = HL_CORE
            arr[py, w - 4 : w - 2] = HL_GLOW
            if py + 1 < h - 1:
                arr[py + 1, 2] = HL_GLOW
        elif w >= 5:
            arr[py, 1 : 3] = HL_CORE
            arr[py, w - 2] = HL_GLOW
        arr[0, 0] = CRB_AO
        arr[0, -1] = CRB_AO
    elif h >= 2:
        arr[0, :] = HL_BEV
        arr[-1, :] = HL_CORE
    else:
        arr[:, :] = HL_CORE
    return Image.fromarray(arr, mode="RGBA")


def paint_drl_blade(w: int, h: int) -> Image.Image:
    arr = _canvas(w, h, HL_CORE)
    if w >= 3:
        arr[:, 0] = HL_GLOW
        arr[:, -1] = HL_GLOW
    if h >= 2:
        arr[-1, :] = HL_GLOW
    return Image.fromarray(arr, mode="RGBA")


def paint_taillight(w: int, h: int) -> Image.Image:
    arr = _canvas(w, h, TL_DARK)
    for y in range(h):
        if y == h // 2 or h <= 2:
            arr[y, :] = TL_GLOW
        if w >= 4 and y == h // 2:
            arr[y, 1 : w - 1] = TL_CORE
    if w >= 3 and h >= 2:
        arr[:, 0] = CRB_AO
        arr[:, -1] = TL_DARK
    return Image.fromarray(arr, mode="RGBA")


def paint_exhaust_rear(w: int, h: int) -> Image.Image:
    arr = _canvas(w, h, EXH_MID)
    if w >= 2 and h >= 2:
        arr[0, :] = EXH_HI
        arr[-1, :] = EXH_HEAT
    if w >= 3 and h >= 3:
        arr[1 : h - 1, 1 : w - 1] = EXH_BORE
    return Image.fromarray(arr, mode="RGBA")


def paint_exhaust_side(w: int, h: int) -> Image.Image:
    arr = _canvas(w, h, EXH_MID)
    if h >= 2:
        arr[0, :] = EXH_HI
        arr[-1, :] = EXH_HEAT
    return Image.fromarray(arr, mode="RGBA")


def paint_side_marker(w: int, h: int) -> Image.Image:
    arr = _canvas(w, h, AMBER_HI)
    if h >= 2:
        arr[-1, :] = AMBER_BK
    return Image.fromarray(arr, mode="RGBA")


def paint_license_plate_765lt(w: int, h: int) -> Image.Image:
    """Crisp pixel-font white license plate reading '765LT' (dark 765, red LT)."""
    arr = _canvas(w, h, PLT_WHT)
    if w >= 4 and h >= 4:
        arr[0, :] = PLT_BDR
        arr[-1, :] = PLT_BDR
        arr[:, 0] = PLT_BDR
        arr[:, -1] = PLT_BDR
    text = "765LT"
    gw, gh, sp = 3, 5, 1
    tw = len(text) * (gw + sp) - sp
    sx = (w - tw) // 2
    sy = (h - gh) // 2
    for idx, ch in enumerate(text):
        glyph = FONT_3X5[ch]
        col = PLT_TXT if idx < 3 else PLT_RED
        gx0 = sx + idx * (gw + sp)
        for gy, row in enumerate(glyph):
            for gx, px in enumerate(row):
                if px == "#":
                    yy, xx = sy + gy, gx0 + gx
                    if 0 <= yy < h and 0 <= xx < w:
                        arr[yy, xx] = col
    return Image.fromarray(arr, mode="RGBA")


# ---------------------------------------------------------------------------
# Geometry Utilities (0.5u-Snapped Exact Texel Density + Upright Normals)
# ---------------------------------------------------------------------------

def cull_faces(cube: BBCube, face_names: Sequence[str]) -> BBCube:
    for fn in face_names:
        cube.faces[fn] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
    return cube


def cull_all_except(cube: BBCube, keep: Sequence[str]) -> BBCube:
    kset = set(keep)
    for fn in FACE_NAMES:
        if fn not in kset:
            cube.faces[fn] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
    return cube


def add_box(
    proj: BBModelProject,
    mat_map: Dict[str, str],
    name: str,
    f_pt: Sequence[float],
    t_pt: Sequence[float],
    mat: str,
    origin: Optional[Sequence[float]] = None,
    rot: Sequence[float] = (0.0, 0.0, 0.0),
    parent: Optional[BBGroup] = None,
    cull: Sequence[str] = (),
    snap_dims: bool = True,
) -> BBCube:
    x0, y0, z0 = (float(v) for v in f_pt)
    x1, y1, z1 = (float(v) for v in t_pt)
    if snap_dims:
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        dx, dy, dz = snap05(x1 - x0), snap05(y1 - y0), snap05(z1 - z0)
        x0, x1 = cx - dx * 0.5, cx + dx * 0.5
        y0, y1 = cy - dy * 0.5, cy + dy * 0.5
        z0, z1 = cz - dz * 0.5, cz + dz * 0.5
    if origin is None:
        orig = [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)]
    else:
        orig = [float(v) for v in origin]
    cube = proj.add_cube(name, [x0, y0, z0], [x1, y1, z1], origin=orig, rotation=rot, parent=parent)
    mat_map[cube.uuid] = mat
    if cull:
        cull_faces(cube, cull)
    return cube


def add_sloped_slab(
    proj: BBModelProject,
    mat_map: Dict[str, str],
    name: str,
    x0: float,
    x1: float,
    p_front: Tuple[float, float],
    p_rear: Tuple[float, float],
    thickness: float,
    mat: str,
    parent: Optional[BBGroup] = None,
    yaw: float = 0.0,
    roll: float = 0.0,
    cull: Sequence[str] = (),
) -> BBCube:
    """Create a 0.5u-snapped upright cube whose TOP face connects p_front to p_rear."""
    yf, zf = p_front
    yr, zr = p_rear
    if zf < zr:
        yf, zf, yr, zr = yr, zr, yf, zf
    dz = zf - zr
    dy = yf - yr
    length = snap05(math.hypot(dz, dy))
    thick = snap05(thickness)
    width = snap05(x1 - x0)
    pitch_deg = -math.degrees(math.atan2(dy, dz))
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (yf + yr)
    cz = 0.5 * (zf + zr)
    cube = proj.add_cube(
        name,
        [cx - width * 0.5, cy - thick, cz - length * 0.5],
        [cx + width * 0.5, cy, cz + length * 0.5],
        origin=[cx, cy, cz],
        rotation=[round(pitch_deg, 3), round(yaw, 3), round(roll, 3)],
        parent=parent,
    )
    mat_map[cube.uuid] = mat
    if cull:
        cull_faces(cube, cull)
    return cube


def add_exotic_wheel(
    proj: BBModelProject,
    mat_map: Dict[str, str],
    name: str,
    center: Tuple[float, float, float],
    radius: float,
    width: float,
    segments: int = 12,
    spokes: int = 5,
    is_left_plus_x: bool = True,
    parent: Optional[BBGroup] = None,
) -> BBGroup:
    """Zero-Z-fighting cube-only exotic wheel with ALL rotations normalized to [-90, 90] deg."""
    ox, oy, oz = center
    grp = proj.add_group(name, origin=[ox, oy, oz], parent=parent)
    r = float(radius)
    w = snap05(width, 2.5)
    sgn = 1.0 if is_left_plus_x else -1.0

    t_thick = 1.00
    r_mid = r - t_thick * 0.5
    r_inner = r - t_thick
    seg_len = snap05(2.0 * r * math.tan(math.pi / segments) * 1.04)

    def _seg(
        sname: str,
        r_dist: float,
        theta_rad: float,
        dim_x: float,
        dim_r: float,
        dim_t: float,
        x_off: float,
        mat: str,
        cull: Sequence[str] = (),
    ) -> BBCube:
        deg = normalize_upright_angle(math.degrees(theta_rad))
        cx = ox + x_off
        cy = oy + r_dist * math.cos(theta_rad)
        cz = oz + r_dist * math.sin(theta_rad)
        hx, hy, hz = dim_x * 0.5, dim_r * 0.5, dim_t * 0.5
        cube = proj.add_cube(
            sname,
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz + hz],
            origin=[cx, cy, cz],
            rotation=[deg, 0.0, 0.0],
            parent=grp,
        )
        mat_map[cube.uuid] = mat
        if cull:
            cull_faces(cube, cull)
        return cube

    for i in range(segments):
        theta = 2.0 * math.pi * i / segments
        seg_w = w if (i % 2 == 0) else (w - 0.08)
        _seg(f"{name}_tire_{i}", r_mid, theta, seg_w, t_thick, seg_len, 0.0, "tire")

    rim_thick = 0.50
    rim_mid = r_inner - rim_thick * 0.45
    rim_len = snap05(2.0 * r_inner * math.tan(math.pi / segments) * 1.05)
    rim_w_base = w - 0.50
    for i in range(segments):
        theta = 2.0 * math.pi * i / segments
        rw = rim_w_base if (i % 2 == 0) else (rim_w_base - 0.08)
        _seg(f"{name}_rim_{i}", rim_mid, theta, rw, rim_thick, rim_len, 0.0, "rim")

    hub_r = 1.00
    hub_w = snap05(w * 0.60, 1.5)
    hub_off = sgn * (w * 0.10)
    _seg(f"{name}_hub", 0.0, 0.0, hub_w, hub_r * 2.0, hub_r * 2.0, hub_off, "hub", cull=("west",) if is_left_plus_x else ("east",))

    spoke_len = snap05((r_inner - rim_thick * 0.55) - (hub_r - 0.15))
    spoke_r_mid = (hub_r - 0.15) + spoke_len * 0.5
    for i in range(spokes):
        base_ang = 2.0 * math.pi * i / spokes
        for j, d_ang in enumerate((-0.15, 0.15)):
            ang = base_ang + d_ang
            sx_off = sgn * (w * 0.28 if j == 0 else w * 0.20)
            _seg(f"{name}_spoke_{i}_{j}", spoke_r_mid, ang, 0.50, spoke_len, 0.50, sx_off, "spoke")

    disc_r = r_inner * 0.78
    disc_segs = 8
    disc_len = snap05(2.0 * disc_r * math.tan(math.pi / disc_segs) * 1.04)
    disc_rad = snap05(disc_r * 0.52, 1.5)
    for i in range(disc_segs):
        theta = 2.0 * math.pi * i / disc_segs
        dx_off = -sgn * (w * 0.14 + (0.06 if i % 2 == 1 else 0.0))
        _seg(f"{name}_disc_{i}", disc_r - disc_rad * 0.5, theta, 0.50, disc_rad, disc_len, dx_off, "disc")

    cal_ang = math.radians(112.0)
    _seg(f"{name}_caliper", disc_r * 0.88, cal_ang, 1.00, 1.50, 2.00, -sgn * (w * 0.05), "caliper")

    return grp


def add_wheel_arch(
    proj: BBModelProject,
    mat_map: Dict[str, str],
    name: str,
    center: Tuple[float, float, float],
    wheel_r: float,
    x_inner: float,
    x_outer: float,
    y_floor_cut: float,
    parent: BBGroup,
    flare_thick: float = 0.50,
    arch_gap: float = 0.70,
    angle_step_deg: float = 18.5,
) -> Tuple[float, float, float]:
    """Continuous 11-segment wheel arch flare + lower skirt returns + dark inner liner.

    ALL rotation angles normalized strictly within [-90, +90] deg!
    Brings arch flares smoothly down to Y=2.0–2.6 to meet side_skirt, front_cheek,
    and rear_quarter_low with zero lower wheel-well air gap.
    """
    _, cy, cz = center
    liner_thick = 0.50
    liner_inner_r = wheel_r + arch_gap
    liner_r_mid = liner_inner_r + liner_thick * 0.5

    arch_r_in = liner_inner_r + 0.10
    arch_r_out = arch_r_in + flare_thick
    r_mid = 0.5 * (arch_r_in + arch_r_out)

    # Indices 0..8 cover -74..+74 deg; add lower -92.5 and +92.5 deg segments!
    idx_and_deg = [(-1, -92.5)] + [(i, round((i - 4) * angle_step_deg, 2)) for i in range(9)] + [(9, 92.5)]
    half_rad = math.radians(angle_step_deg * 0.5)

    raw_in_chord = 2.0 * arch_r_in * math.tan(half_rad)
    seg_len = max(2.0, math.ceil((raw_in_chord + 0.06) * 2.0) / 2.0)
    liner_len = seg_len - 0.08

    corner_overshoot = math.hypot(arch_r_out, seg_len * 0.5) - arch_r_out

    base_w = snap05(x_outer - x_inner, 2.5)
    base_cx = 0.5 * (x_inner + x_outer)

    for idx, raw_deg in idx_and_deg:
        theta = math.radians(raw_deg)
        deg = normalize_upright_angle(raw_deg)
        py = cy + r_mid * math.cos(theta)
        pz = cz + r_mid * math.sin(theta)
        x_shift = -0.025 if (idx % 2 == 1) else 0.0
        xi = base_cx - base_w * 0.5 + x_shift
        xo = base_cx + base_w * 0.5 + x_shift
        s_tag = f"m1" if idx == -1 else str(idx)
        cube = proj.add_cube(
            f"{name}_flare_{s_tag}",
            [xi, py - flare_thick * 0.5, pz - seg_len * 0.5],
            [xo, py + flare_thick * 0.5, pz + seg_len * 0.5],
            origin=[base_cx + x_shift, py, pz],
            rotation=[deg, 0.0, 0.0],
            parent=parent,
        )
        mat_map[cube.uuid] = "arch_top" if abs(raw_deg) <= 38.0 else "arch_side"
        cull_faces(cube, ("west",))

        ly = cy + liner_r_mid * math.cos(theta)
        lz = cz + liner_r_mid * math.sin(theta)
        l_xo = x_outer - 0.50 - (0.025 if idx % 2 == 1 else 0.0)
        l_xi = x_inner - 0.55 - (0.025 if idx % 2 == 1 else 0.0)
        l_w = snap05(l_xo - l_xi, 2.5)
        l_cx = 0.5 * (l_xi + l_xo)
        liner = proj.add_cube(
            f"{name}_liner_{s_tag}",
            [l_cx - l_w * 0.5, ly - liner_thick * 0.5, lz - liner_len * 0.5],
            [l_cx + l_w * 0.5, ly + liner_thick * 0.5, lz + liner_len * 0.5],
            origin=[l_cx, ly, lz],
            rotation=[deg, 0.0, 0.0],
            parent=parent,
        )
        mat_map[liner.uuid] = "well"
        cull_faces(liner, ("west",))

    # Lower arch return legs sealing cleanly down to y_floor_cut (Y=2.0–2.6)
    # Rear leg (-Z) and front leg (+Z) overlap flare_m1 and flare_9 seamlessly!
    leg_z_rear = cz - r_mid
    leg_z_front = cz + r_mid
    leg_y_top = cy - 0.15
    leg_x_shift = -0.05  # offset slightly from flare_m1/9 (-0.025) to guarantee zero Z-fighting
    for tag, lz in (("rear", leg_z_rear), ("front", leg_z_front)):
        add_box(
            proj, mat_map, f"{name}_leg_{tag}",
            [base_cx - base_w * 0.5 + leg_x_shift, y_floor_cut, lz - 0.75],
            [base_cx + base_w * 0.5 + leg_x_shift, leg_y_top, lz + 0.75],
            "arch_side", parent=parent, cull=("west",),
        )
        # Inner dark return liner tucked behind leg
        lin_x_shift = -0.05
        add_box(
            proj, mat_map, f"{name}_leg_liner_{tag}",
            [x_inner - 0.55 + lin_x_shift, y_floor_cut, lz - 0.55],
            [x_outer - 0.55 + lin_x_shift, leg_y_top + 0.25, lz + 0.55],
            "well", parent=parent, cull=("west",),
        )

    is_front = cz > 0.0
    well_z0 = cz - (wheel_r + (0.8 if is_front else 1.5))
    well_z1 = cz + (wheel_r - 0.8 if is_front else wheel_r + 1.4)
    well_y1 = cy + (wheel_r - 1.2 if is_front else wheel_r + 0.5)
    bw_x1 = min(x_inner, 10.45)
    add_box(
        proj, mat_map, f"{name}_backwall",
        [bw_x1 - 0.50, y_floor_cut, well_z0],
        [bw_x1, well_y1, well_z1],
        "well", parent=parent, cull=("west",),
    )

    return (liner_inner_r - wheel_r), (cy + arch_r_out), corner_overshoot


# ---------------------------------------------------------------------------
# Main Builder
# ---------------------------------------------------------------------------

def build_supercar() -> Tuple[BBModelProject, Dict[str, float]]:
    proj = BBModelProject(name="tier3_supercar", model_identifier="tier3_supercar")
    mat_map: Dict[str, str] = {}
    metrics: Dict[str, float] = {}

    root = proj.add_group("supercar_root", origin=[0.0, 0.0, 0.0])

    # Staggered supercar wheel stance (exact ground alignment computed below!)
    F_AXLE = (12.60, 5.00, 21.5)
    F_RAD  = 5.00
    F_WID  = 4.00

    # Rear axle lowered by ~0.067u (matched dynamically later so ALL 4 wheels == 0.000u!)
    R_AXLE = (13.00, 5.433, -21.5)
    R_RAD  = 5.50
    R_WID  = 4.50

    # =======================================================================
    # 1. CENTER CHASSIS, FLOORPAN & UNDERBODY (NOT mirrored)
    # =======================================================================
    g_chassis = proj.add_group("chassis", origin=[0.0, 2.0, 0.0], parent=root)

    add_box(proj, mat_map, "floor_center", [-9.5, 2.0, -31.5], [9.5, 3.5, 31.5], "carbon", parent=g_chassis, cull=("east", "west", "south"))
    add_box(proj, mat_map, "floor_belly", [-8.0, 1.5, -24.0], [8.0, 1.98, 24.0], "carbon_dark", parent=g_chassis, cull=("up",))

    # Pinched mid-body spine tucked strictly inside door waist (x=±9.2!)
    add_box(proj, mat_map, "chassis_mid_spine", [-9.2, 3.52, -15.6], [9.2, 8.52, 15.4], "carbon_dark", parent=g_chassis, cull=("down",))
    add_box(proj, mat_map, "engine_bay_core", [-6.5, 5.94, -29.0], [6.5, 10.44, -11.0], "well", parent=g_chassis, cull=("down",))
    for sx in (-2.5, 2.5):
        add_box(proj, mat_map, f"engine_plenum_{'L' if sx > 0 else 'R'}", [sx - 0.75, 10.46, -26.5], [sx + 0.75, 11.46, -14.5], "exhaust_side", parent=g_chassis, cull=("down",))
    add_box(proj, mat_map, "engine_brace_center", [-0.5, 10.46, -27.0], [0.5, 11.46, -13.5], "red_side", parent=g_chassis, cull=("down",))

    # Cockpit interior core
    add_box(proj, mat_map, "cockpit_tub", [-7.5, 8.54, -9.8], [7.5, 11.54, 10.5], "well", parent=g_chassis, cull=("down",))
    add_box(proj, mat_map, "cockpit_dash", [-7.25, 9.0, 5.9], [7.25, 12.0, 10.4], "carbon_dark", parent=g_chassis, cull=("down",))
    for sx, tag in ((-3.5, "R"), (3.5, "L")):
        add_box(proj, mat_map, f"seat_back_{tag}", [sx - 2.0, 9.5, -5.5], [sx + 2.0, 14.5, -3.5], "carbon", rot=[-14.0, 0.0, 0.0], parent=g_chassis)

    # =======================================================================
    # 2. CENTER FRONT NOSE (TAPERED 3-PIECE WEDGE), SPLITTER & HOOD
    # =======================================================================
    g_front = proj.add_group("front_body", origin=[0.0, 4.0, 30.0], parent=root)

    # Tapered teardrop arrow-head carbon front splitter
    add_box(proj, mat_map, "front_splitter_main", [-10.0, 1.35, 31.6], [10.0, 1.85, 35.6], "carbon", parent=g_front)
    add_box(proj, mat_map, "front_splitter_mid", [-7.75, 1.35, 35.62], [7.75, 1.85, 36.62], "carbon", parent=g_front, cull=("north",))
    add_box(proj, mat_map, "front_splitter_tip", [-5.0, 1.35, 36.64], [5.0, 1.85, 37.14], "carbon", parent=g_front, cull=("north",))

    # Recessed front radiator intake cavity
    add_box(proj, mat_map, "front_intake_core", [-9.25, 1.88, 29.8], [9.25, 4.38, 33.8], "grille", parent=g_front, cull=("down", "north"))

    # Center piece of the 3-piece tapered nose bumper wedge — spans x=±6.5u!
    add_sloped_slab(proj, mat_map, "front_nose_bumper", -6.5, 6.5, (5.12, 36.1), (6.42, 32.5), 1.50, "red_top", parent=g_front)
    add_box(proj, mat_map, "front_nose_divider", [-0.75, 1.88, 33.90], [0.75, 4.38, 35.40], "carbon", rot=[16.0, 0.0, 0.0], parent=g_front)

    # Raised 2-stage clamshell hood
    add_sloped_slab(proj, mat_map, "hood_lower", -6.25, 6.25, (6.35, 33.0), (9.45, 22.8), 1.50, "hood_front", parent=g_front)
    add_sloped_slab(proj, mat_map, "hood_upper", -8.25, 8.25, (9.40, 23.0), (10.65, 14.0), 1.50, "hood_upper", parent=g_front)

    # Subtle center cowl aero vent recess
    add_box(proj, mat_map, "hood_vent_recess", [-3.0, 9.55, 19.8], [3.0, 10.05, 22.3], "intake_cavity", rot=[-8.0, 0.0, 0.0], parent=g_front)
    add_box(proj, mat_map, "cowl_bar", [-8.5, 9.35, 13.4], [8.5, 10.85, 15.4], "carbon", parent=g_front)

    # =======================================================================
    # 3. CENTER CABIN / FLUSH CAMBERED ROOF / WINDSHIELD / ENGINE DECK
    # =======================================================================
    g_cabin = proj.add_group("cabin", origin=[0.0, 14.0, -2.0], parent=root)

    add_sloped_slab(proj, mat_map, "windshield_glass", -7.75, 7.75, (10.70, 14.6), (17.75, 2.3), 0.50, "glass", parent=g_cabin)

    # Flush gently cambered roof crown
    add_sloped_slab(proj, mat_map, "roof_main", -4.75, 4.75, (18.08, 2.3), (17.88, -10.3), 1.00, "roof_main", parent=g_cabin)
    add_box(proj, mat_map, "roof_rear_lip", [-6.5, 16.82, -10.9], [6.5, 17.82, -9.4], "roof_crown", rot=[-11.0, 0.0, 0.0], parent=g_cabin, cull=("down",))
    add_box(proj, mat_map, "roof_front_lip", [-7.0, 17.02, 1.4], [7.0, 18.02, 2.6], "roof_crown", rot=[11.0, 0.0, 0.0], parent=g_cabin, cull=("down",))

    add_box(proj, mat_map, "rear_cabin_glass", [-7.0, 12.2, -10.6], [7.0, 17.1, -10.1], "glass", parent=g_cabin)

    add_sloped_slab(proj, mat_map, "engine_deck_glass", -5.75, 5.75, (16.40, -10.2), (11.80, -28.7), 0.50, "glass", parent=g_cabin)
    for i in range(5):
        t = (i + 0.5) / 5.0
        lz = -11.5 - t * 15.6
        ly = 16.35 - t * 4.30
        add_box(
            proj, mat_map, f"engine_louver_{i}",
            [-6.0, ly + 0.15, lz - 0.50],
            [6.0, ly + 0.65, lz + 0.50],
            "carbon",
            rot=[-24.0, 0.0, 0.0],
            parent=g_cabin,
        )
    add_box(proj, mat_map, "rear_deck_cap", [-8.25, 10.5, -33.2], [8.25, 12.0, -28.0], "red_top", parent=g_cabin)

    # =======================================================================
    # 4. CENTER REAR FASCIA (TAPERED TAIL), EXHAUSTS, PLATE (765LT) & DIFFUSER
    # =======================================================================
    g_rear = proj.add_group("rear_body", origin=[0.0, 7.0, -33.0], parent=root)

    add_box(proj, mat_map, "rear_grille_panel", [-11.8, 6.8, -34.2], [11.8, 10.3, -31.7], "grille", parent=g_rear)
    add_box(proj, mat_map, "rear_brow_bar", [-12.2, 10.32, -34.4], [12.2, 11.32, -32.4], "red_top", parent=g_rear)
    add_box(proj, mat_map, "rear_bumper_low", [-11.5, 3.78, -34.3], [11.5, 6.78, -31.8], "red_low", parent=g_rear)

    for idx, ex in enumerate((-4.0, -1.5, 1.5, 4.0)):
        add_box(
            proj, mat_map, f"exhaust_tip_{idx}",
            [ex - 1.0, 8.15, -35.25],
            [ex + 1.0, 10.15, -33.75],
            "exhaust",
            parent=g_rear,
            cull=("south",),
        )

    plt_cube = add_box(
        proj, mat_map, "license_plate_765lt",
        [-5.75, 3.85, -34.82],
        [5.75, 8.35, -34.32],
        "plate",
        parent=g_rear,
    )
    cull_all_except(plt_cube, ("north",))

    add_sloped_slab(proj, mat_map, "diffuser_ramp", -10.5, 10.5, (2.25, -28.6), (3.55, -34.8), 0.50, "carbon", parent=g_rear)
    add_box(proj, mat_map, "diffuser_lip", [-11.0, 3.00, -35.15], [11.0, 3.50, -34.15], "carbon_dark", parent=g_rear)
    for idx, fx in enumerate((-9.0, -5.5, -2.0, 2.0, 5.5, 9.0)):
        add_box(
            proj, mat_map, f"diffuser_fin_{idx}",
            [fx - 0.25, 1.50, -35.40],
            [fx + 0.25, 3.50, -30.40],
            "carbon",
            rot=[10.0, 0.0, 0.0],
            parent=g_rear,
        )

    # =======================================================================
    # 5. ACTIVE SWAN-NECK REAR WING
    # =======================================================================
    g_wing = proj.add_group("rear_wing", origin=[0.0, 14.0, -33.0], parent=root)

    add_box(
        proj, mat_map, "wing_main_plane",
        [-14.0, 16.3, -36.4],
        [14.0, 17.3, -30.9],
        "carbon",
        rot=[-10.0, 0.0, 0.0],
        parent=g_wing,
    )
    add_box(
        proj, mat_map, "wing_red_trim",
        [-13.75, 17.32, -36.2],
        [13.75, 17.82, -35.2],
        "wing_top",
        rot=[-10.0, 0.0, 0.0],
        parent=g_wing,
    )

    # =======================================================================
    # 6. LEFT (+X) SYMMETRIC HALF -> Packed FIRST, then mirror_x() to Right (-X)!
    # =======================================================================
    g_side_L = proj.add_group("side_L", origin=[0.0, 0.0, 0.0], parent=root)

    # -- Tapered front splitter outer winglet --
    add_box(proj, mat_map, "splitter_corner_L", [8.0, 1.38, 29.8], [12.5, 1.88, 34.8], "carbon", rot=[0.0, 26.0, 0.0], parent=g_side_L)
    add_box(proj, mat_map, "splitter_endplate_L", [12.6, 1.40, 28.8], [13.1, 3.40, 31.8], "carbon", rot=[10.0, 22.0, 0.0], parent=g_side_L)

    # -- FIX 1a: Widened/tapered front_nose_cheek_L bridging nose bumper & splitter_corner_L --
    add_sloped_slab(
        proj, mat_map, "front_nose_cheek_L",
        5.1, 11.1,
        (4.18, 35.8), (4.55, 32.3), 1.50,
        "red_top", parent=g_side_L, yaw=22.0, roll=-2.0,
    )
    # Corner return bridge sealing nose bumper side tightly into headlight inner housing
    add_box(
        proj, mat_map, "headlight_inner_bridge_L",
        [5.0, 4.30, 30.6], [7.2, 6.80, 33.4],
        "well", rot=[16.5, 20.0, 0.0], parent=g_side_L, cull=("west",),
    )

    # -- FIX 1b: Tall seamless front cheek sweeping upward to Y=6.4–6.8 into arch_F_L_flare_8 & fender_front_top_L! --
    add_box(proj, mat_map, "front_cheek_L", [9.2, 1.90, 27.6], [13.2, 6.40, 33.1], "red_side", rot=[0.0, 24.0, 0.0], parent=g_side_L)
    # Upper front cheek shoulder & angled arch-bridge sealing the 1.24u vertical gap forward of front tire!
    add_box(proj, mat_map, "front_cheek_arch_bridge_L", [10.0, 1.98, 26.8], [14.5, 6.98, 29.3], "red_side", rot=[12.0, 10.0, 0.0], parent=g_side_L)
    add_sloped_slab(
        proj, mat_map, "front_cheek_upper_L",
        9.4, 13.9,
        (6.48, 32.0), (8.25, 27.2), 1.50,
        "panel_smooth", parent=g_side_L, yaw=18.0, roll=-4.0,
    )
    add_box(proj, mat_map, "front_y_vane_L", [5.7, 2.00, 32.4], [11.2, 3.50, 34.4], "red_low", rot=[0.0, 22.0, -4.0], parent=g_side_L)
    add_box(proj, mat_map, "front_upper_brow_L", [5.6, 3.44, 32.6], [11.4, 4.44, 35.1], "red_top", rot=[0.0, 22.0, -2.0], parent=g_side_L)

    # -- FIX 1c: Deeply RECESSED polygonal headlight housing (lens & DRL pulled 0.75-0.85u rearward!) --
    add_box(proj, mat_map, "headlight_housing_L", [5.9, 4.36, 30.5], [11.1, 6.86, 33.5], "well", rot=[16.5, 22.0, 0.0], parent=g_side_L)
    hl_lens = add_box(proj, mat_map, "headlight_lens_L", [6.25, 4.58, 32.85], [10.75, 6.58, 33.35], "headlight_lens", rot=[16.5, 22.0, 0.0], parent=g_side_L)
    cull_faces(hl_lens, ("north",))
    add_box(proj, mat_map, "headlight_drl_blade_L", [6.30, 4.40, 33.16], [10.70, 4.90, 33.66], "drl_blade", rot=[16.5, 22.0, 0.0], parent=g_side_L, cull=("north",))
    add_box(proj, mat_map, "headlight_bevel_outer_L", [10.98, 4.42, 30.3], [11.48, 7.12, 33.8], "carbon", rot=[16.5, 22.0, 0.0], parent=g_side_L)
    add_box(proj, mat_map, "headlight_bevel_lower_L", [5.95, 4.18, 32.2], [11.25, 4.68, 33.7], "carbon", rot=[16.5, 22.0, 0.0], parent=g_side_L)

    # Sculpted flush upper eyelid brow pitched cleanly to hood_lower (16.9 deg)
    add_sloped_slab(
        proj, mat_map, "headlight_brow_L",
        5.8, 11.4,
        (6.98, 33.9), (8.62, 28.5), 0.50,
        "panel_smooth", parent=g_side_L, yaw=20.0, roll=2.0,
    )

    # -- Flanking angled dark hood extraction vents (seated flush on hood_lower!) --
    add_sloped_slab(
        proj, mat_map, "hood_extract_bezel_L",
        3.6, 6.6,
        (7.80, 28.6), (9.22, 23.9), 0.50,
        "carbon", parent=g_side_L, yaw=-14.0, roll=2.0, cull=("down",),
    )
    add_sloped_slab(
        proj, mat_map, "hood_extract_vent_L",
        3.95, 6.25,
        (7.92, 28.2), (9.24, 24.3), 0.50,
        "intake_cavity", parent=g_side_L, yaw=-14.0, roll=2.0, cull=("down",),
    )

    # -- Flush pitch-matched hood-to-fender bridge panels --
    add_sloped_slab(
        proj, mat_map, "hood_bridge_low_L",
        5.5, 11.5,
        (6.85, 32.8), (10.10, 22.6), 1.50,
        "panel_smooth", parent=g_side_L, yaw=-9.0, roll=12.5,
    )
    add_sloped_slab(
        proj, mat_map, "hood_bridge_high_L",
        6.8, 12.8,
        (10.05, 23.0), (10.95, 14.0), 1.50,
        "panel_smooth", parent=g_side_L, yaw=-3.0, roll=11.0,
    )

    # -- Tapered front fender crown flowing smoothly OVER the front arch crest --
    add_sloped_slab(
        proj, mat_map, "fender_front_top_L",
        8.8, 13.8,
        (8.18, 29.8), (11.18, 20.8), 1.00,
        "panel_smooth", parent=g_side_L, yaw=8.0, roll=-4.0,
    )
    add_sloped_slab(
        proj, mat_map, "fender_front_rear_L",
        8.9, 14.4,
        (11.15, 21.0), (10.45, 13.6), 1.00,
        "panel_smooth", parent=g_side_L, yaw=-2.0, roll=-5.0,
    )
    # Front fender trailing louver slash + amber side marker flush on taller front_cheek_L
    add_box(proj, mat_map, "fender_vent_L", [13.0, 3.5, 12.5], [14.0, 8.5, 14.5], "intake_cavity", parent=g_side_L)
    mk_cube = add_box(proj, mat_map, "side_marker_front_L", [12.85, 4.40, 27.6], [13.35, 4.90, 29.1], "marker", rot=[0.0, 24.0, 0.0], parent=g_side_L)
    cull_all_except(mk_cube, ("east",))

    # -- FIX 3a: Continuous 11-segment Front Wheel Arch + Lower Skirt Return Legs (down to Y=2.0!) --
    g_arch_F = proj.add_group("fender_front_L", origin=[F_AXLE[0], F_AXLE[1], F_AXLE[2]], parent=g_side_L)
    clr_f, crest_f, ovs_f = add_wheel_arch(
        proj, mat_map, "arch_F_L", F_AXLE, F_RAD,
        x_inner=10.55, x_outer=15.05, y_floor_cut=2.0, parent=g_arch_F,
        flare_thick=0.50, arch_gap=0.70, angle_step_deg=18.5,
    )
    metrics["front_arch_clearance"] = clr_f
    metrics["front_arch_crest_y"] = crest_f
    metrics["front_arch_overshoot"] = ovs_f

    # -- Sculpted Pinched Carbon Side Skirt (extended slightly to overlap front & rear arch legs!) --
    add_box(proj, mat_map, "side_skirt_L", [9.2, 1.55, -15.6], [12.2, 2.55, 15.6], "carbon", parent=g_side_L, cull=("west",))
    add_box(proj, mat_map, "side_skirt_blade_L", [12.22, 1.65, -12.0], [12.72, 2.15, 11.0], "carbon", parent=g_side_L)

    # -- Sharply Pinched Door Waist --
    add_box(proj, mat_map, "door_lower_L", [9.2, 2.58, -6.5], [11.7, 6.08, 12.5], "door_panel", parent=g_side_L, cull=("west",))
    add_box(proj, mat_map, "door_upper_L", [9.2, 6.10, -6.0], [11.7, 9.60, 13.0], "door_upper", rot=[0.0, 6.0, -5.0], parent=g_side_L, cull=("west",))
    add_box(proj, mat_map, "door_crown_L", [8.3, 9.48, -7.2], [11.8, 10.48, 13.4], "panel_smooth", rot=[0.0, 5.0, -7.0], parent=g_side_L)

    # -- FIX 2: SEALED SIDE AIR INTAKE DUCT, TUCKED OUTER BLADE & SMOOTH HOURGLASS WAIST-TO-HAUNCH --
    # Deep recessed dark cavity (tucked inward past door_lower_L.east & raised +0.06u above side_skirt_L.up!)
    add_box(proj, mat_map, "side_intake_well_L", [9.0, 2.61, -15.5], [11.5, 9.61, -6.4], "intake_cavity", parent=g_side_L, cull=("west",))
    # Sealed recessed dark backwall closing gap ahead of arch_R_L_flare_8 & overlapping well, liner & skirt by >=0.25u!
    # Inset Y by 0.08u top/bottom vs lip_rear & sill to guarantee zero coplanar Z-fighting.
    add_box(
        proj, mat_map, "side_intake_backwall_L",
        [9.5, 2.54, -16.1], [15.5, 10.04, -14.1],
        "intake_cavity", rot=[0.0, -16.0, 0.0], parent=g_side_L, cull=("west",),
    )
    # Angled dark inner duct floor & ceiling sealing top/bottom of cavity completely
    add_box(
        proj, mat_map, "side_intake_duct_floor_L",
        [9.6, 2.52, -15.6], [14.6, 3.52, -7.2],
        "intake_cavity", rot=[-4.0, -18.0, 0.0], parent=g_side_L, cull=("west",),
    )
    add_box(
        proj, mat_map, "side_intake_duct_ceil_L",
        [9.6, 8.95, -15.6], [14.6, 9.95, -7.2],
        "intake_cavity", rot=[4.0, -16.0, 0.0], parent=g_side_L, cull=("west",),
    )
    # Two deeply recessed inner dark carbon splitter vanes tucked strictly INSIDE the duct!
    for s_idx, sy in enumerate((4.65, 7.05)):
        add_box(
            proj, mat_map, f"side_intake_slat_{s_idx}_L",
            [10.0, sy, -13.8], [12.0, sy + 0.50, -8.8],
            "carbon", rot=[0.0, -22.0, 0.0], parent=g_side_L,
        )
    # Outer aero intake blade TUCKED FLUSH inside the scoop mouth (no floating handle!)
    add_box(
        proj, mat_map, "side_intake_blade_outer_L",
        [11.35, 3.35, -13.3], [12.85, 9.35, -10.8],
        "intake_strake", rot=[16.0, -22.0, -6.0], parent=g_side_L,
    )
    add_box(
        proj, mat_map, "side_intake_blade_trim_L",
        [11.12, 3.60, -11.95], [11.62, 9.10, -10.45],
        "carbon", rot=[16.0, -22.0, -6.0], parent=g_side_L,
    )
    # Swept lower sill cheek framing the bottom of the teardrop duct (clear of arch leg liner & backwall!)
    add_box(
        proj, mat_map, "side_intake_sill_L",
        [10.2, 2.44, -15.4], [14.7, 3.44, -6.8],
        "red_low", rot=[-4.0, -18.0, 0.0], parent=g_side_L,
    )
    # Overhanging rear scoop lip overlapping rear arch leg & backwall seamlessly
    add_box(
        proj, mat_map, "side_intake_lip_rear_L",
        [11.9, 2.24, -15.8], [15.55, 10.34, -14.3],
        "red_side", rot=[0.0, -18.0, 0.0], parent=g_side_L,
    )
    add_box(
        proj, mat_map, "side_intake_lip_top_L",
        [10.2, 9.45, -15.4], [14.7, 10.45, -6.4],
        "panel_smooth", rot=[4.0, -16.0, -6.0], parent=g_side_L,
    )

    # Smooth hourglass waist-to-haunch transition panels (Z=-14..+2, X=12.7->15.5!)
    add_box(
        proj, mat_map, "waist_haunch_shoulder_L",
        [10.6, 8.60, -14.8], [14.35, 10.60, -3.3],
        "red_side", rot=[0.0, -16.0, -5.0], parent=g_side_L,
    )
    add_sloped_slab(
        proj, mat_map, "waist_haunch_upper_L",
        9.4, 14.15,
        (10.50, -0.5), (12.15, -14.5), 1.00,
        "panel_smooth", parent=g_side_L, yaw=-13.0, roll=-5.0,
    )

    # -- Multi-axis A-pillar, cambered roof side bevel, C-pillar gusset & UPRIGHT buttress --
    add_sloped_slab(proj, mat_map, "a_pillar_L", 7.6, 8.6, (10.6, 14.6), (17.65, 2.3), 1.00, "carbon", parent=g_side_L, yaw=5.0, roll=14.0)
    add_box(proj, mat_map, "side_window_L", [8.15, 10.2, -9.0], [9.15, 16.2, 7.8], "glass", rot=[0.0, 0.0, 22.0], parent=g_side_L)
    add_box(
        proj, mat_map, "c_pillar_gusset_L",
        [6.8, 10.2, -10.8], [8.8, 16.2, -7.8],
        "carbon", rot=[-18.0, 6.0, 20.0], parent=g_side_L,
    )
    add_box(
        proj, mat_map, "buttress_backing_L",
        [5.6, 10.2, -13.8], [8.4, 16.7, -8.4],
        "well", parent=g_side_L, cull=("west", "up"),
    )

    # Angled side-bevel cambered roof crown panel
    add_sloped_slab(
        proj, mat_map, "roof_crown_side_L",
        4.2, 8.2,
        (17.72, 2.26), (17.52, -10.26), 1.00,
        "roof_crown", parent=g_side_L, roll=-10.5,
    )
    add_box(proj, mat_map, "roof_rail_L", [7.35, 16.45, -10.4], [8.35, 17.45, 2.4], "carbon", rot=[0.0, 0.0, -10.5], parent=g_side_L)

    # Upright flying buttress (rot_x = -15.267 deg!)
    add_sloped_slab(
        proj, mat_map, "flying_buttress_L",
        5.6, 8.1,
        (17.45, -9.2), (12.10, -28.8), 1.50,
        "buttress_top", parent=g_side_L, yaw=6.0,
    )
    add_box(proj, mat_map, "buttress_fin_L", [7.3, 10.6, -28.0], [9.3, 13.6, -10.8], "red_side", rot=[-14.0, 8.0, 0.0], parent=g_side_L)

    # Wing mirror tucked cleanly onto pinched door shoulder
    add_box(proj, mat_map, "mirror_stalk_L", [11.0, 9.6, 9.0], [12.5, 11.1, 10.0], "carbon", rot=[0.0, -10.0, -24.0], parent=g_side_L)
    add_box(proj, mat_map, "mirror_cap_L", [11.9, 11.0, 8.4], [13.4, 12.0, 10.4], "red_top", rot=[0.0, -16.0, 0.0], parent=g_side_L)
    mg_cube = add_box(proj, mat_map, "mirror_glass_L", [12.05, 11.1, 7.88], [13.55, 12.1, 8.38], "glass_small", rot=[0.0, -16.0, 0.0], parent=g_side_L)
    cull_all_except(mg_cube, ("north",))

    # -- FIX 3b & 3c: Tighter 11-segment Rear Arch (arch_gap=0.35 -> ~0.85u crown clearance!) + Flush Wide Rear Quarter --
    g_arch_R = proj.add_group("fender_rear_L", origin=[R_AXLE[0], R_AXLE[1], R_AXLE[2]], parent=g_side_L)
    clr_r, crest_r, ovs_r = add_wheel_arch(
        proj, mat_map, "arch_R_L", R_AXLE, R_RAD,
        x_inner=10.50, x_outer=16.00, y_floor_cut=2.0, parent=g_arch_R,
        flare_thick=0.50, arch_gap=0.35, angle_step_deg=18.5,
    )
    metrics["rear_arch_clearance"] = clr_r
    metrics["rear_arch_crest_y"] = crest_r
    metrics["rear_arch_overshoot"] = ovs_r

    # Lowered haunch top hugging the tighter rear arch crown cleanly (cleared +0.10u off liner_4.down)!
    add_sloped_slab(
        proj, mat_map, "haunch_top_L",
        8.6, 15.3,
        (12.72, -13.7), (12.05, -29.2), 1.00,
        "haunch_top", parent=g_side_L, yaw=5.0, roll=-5.0,
    )
    # Widened rear quarter bumper closing the 1.48u flare overhang gap in C4!
    add_box(proj, mat_map, "rear_quarter_L", [9.2, 3.80, -32.6], [14.7, 10.80, -26.6], "rear_quarter", rot=[0.0, 20.0, 0.0], parent=g_side_L, cull=("west",))
    # Rear quarter outer wrap bridging cleanly from arch_R_L_flare_0 back into rear_quarter_L
    add_box(proj, mat_map, "rear_quarter_arch_wrap_L", [11.0, 2.25, -29.4], [15.7, 11.25, -26.9], "rear_quarter", rot=[0.0, 10.0, 0.0], parent=g_side_L, cull=("west",))
    add_box(proj, mat_map, "rear_quarter_low_L", [10.0, 2.20, -32.8], [14.5, 4.20, -27.3], "carbon", rot=[0.0, 20.0, 0.0], parent=g_side_L)

    # Slim fiery LED taillight blade matched cleanly to tapered rear fascia
    add_box(proj, mat_map, "taillight_L", [5.8, 9.0, -34.52], [12.3, 10.0, -34.02], "taillight", parent=g_side_L, cull=("south",))

    # Rear wing swan-neck upright + endplate
    add_box(proj, mat_map, "wing_upright_L", [5.6, 11.3, -33.6], [6.6, 16.8, -31.1], "carbon", rot=[-16.0, 0.0, 0.0], parent=g_side_L)
    add_box(proj, mat_map, "wing_endplate_L", [14.02, 15.4, -36.7], [14.52, 18.4, -30.2], "red_side", rot=[-8.0, 0.0, 0.0], parent=g_side_L)

    # -- Staggered Front & Rear Exotic Wheels (+X Left side, ALL upright angles!) --
    g_wheel_FL = add_exotic_wheel(proj, mat_map, "wheel_FL", F_AXLE, F_RAD, F_WID, segments=12, spokes=5, is_left_plus_x=True, parent=g_side_L)
    g_wheel_RL = add_exotic_wheel(proj, mat_map, "wheel_RL", R_AXLE, R_RAD, R_WID, segments=12, spokes=5, is_left_plus_x=True, parent=g_side_L)

    # Exact per-axle wheel min_y matching so ALL 4 wheels sit at EXACT 0.000u!
    def _group_min_y(target_grp: BBGroup) -> float:
        ys = []
        for el, chain in proj.iter_elements_with_parents():
            if isinstance(el, BBCube) and target_grp in chain:
                ys.append(float(get_cube_corners_world(el, chain)[:, 1].min()))
        return min(ys)

    fl_min = _group_min_y(g_wheel_FL)
    rl_min = _group_min_y(g_wheel_RL)
    delta_rl = fl_min - rl_min  # shifts wheel_RL exact to match wheel_FL min_y!
    if abs(delta_rl) > 1e-6:
        for el, chain in proj.iter_elements_with_parents():
            if isinstance(el, BBCube) and g_wheel_RL in chain:
                el.from_pt[1] += delta_rl
                el.to_pt[1] += delta_rl
                el.origin[1] += delta_rl
        g_wheel_RL.origin[1] += delta_rl

    # =======================================================================
    # 7. PACK LOCKED-DENSITY UVs (2.00 px/u!) WITH WORLD-SPACE CLEARCOAT!
    # =======================================================================
    parent_chain_map: Dict[str, List[BBGroup]] = {
        el.uuid: chain for el, chain in proj.iter_elements_with_parents()
    }

    RED_ROLE_MAP = {
        "red_top": "body",
        "red_side": "body",
        "red_low": "low",
        "hood_front": "hood_front",
        "hood_upper": "hood_upper",
        "roof_main": "roof_main",
        "roof_crown": "roof_crown",
        "door_panel": "door_panel",
        "door_upper": "door_upper",
        "wing_top": "wing_top",
        "panel_smooth": "panel_smooth",
        "haunch_top": "haunch_top",
        "arch_top": "arch_top",
        "arch_side": "arch_side",
        "rear_quarter": "rear_quarter",
        "intake_strake": "intake_strake",
        "buttress_top": "buttress_top",
    }

    def paint_cb(elem: BBCube, face_key: str, w_px: int, h_px: int) -> Image.Image:
        m = mat_map.get(elem.uuid, "red_side")
        if m in RED_ROLE_MAP:
            fcw = None
            role = RED_ROLE_MAP[m]
            if face_key == "up" and role in WORLD_SWEEP_ROLES:
                fcw = get_cube_face_corners_world(elem, face_key, parent_chain_map.get(elem.uuid, ()))
            return paint_red_clearcoat(w_px, h_px, face_key, role=role, face_corners_world=fcw)
        if m == "carbon":
            return paint_carbon_twill(w_px, h_px)
        if m == "carbon_dark":
            return paint_dark_recess(w_px, h_px, deep=False)
        if m == "well":
            return paint_dark_recess(w_px, h_px, deep=True)
        if m == "intake_cavity":
            return paint_intake_cavity(w_px, h_px)
        if m == "grille":
            return paint_grille(w_px, h_px)
        if m == "glass":
            return paint_glass_auto(w_px, h_px, streak_count=2)
        if m == "glass_small":
            return paint_glass_auto(w_px, h_px, streak_count=1)
        if m == "tire":
            return paint_tire(w_px, h_px, is_tread=(face_key in ("up", "down", "north", "south")))
        if m == "rim":
            return paint_alloy(w_px, h_px, is_lip=True)
        if m == "spoke":
            return paint_alloy(w_px, h_px, is_lip=False)
        if m == "hub":
            return paint_hub_crest(w_px, h_px) if face_key in ("east", "west") else paint_alloy(w_px, h_px, is_lip=False)
        if m == "disc":
            return paint_brake_disc(w_px, h_px)
        if m == "caliper":
            return paint_caliper(w_px, h_px)
        if m == "headlight_lens":
            return paint_headlight_lens(w_px, h_px)
        if m == "drl_blade":
            return paint_drl_blade(w_px, h_px)
        if m == "taillight":
            return paint_taillight(w_px, h_px)
        if m == "exhaust":
            return paint_exhaust_rear(w_px, h_px) if face_key == "north" else paint_exhaust_side(w_px, h_px)
        if m == "exhaust_side":
            return paint_exhaust_side(w_px, h_px)
        if m == "marker":
            return paint_side_marker(w_px, h_px)
        if m == "plate":
            return paint_license_plate_765lt(w_px, h_px) if face_key == "north" else paint_dark_recess(w_px, h_px)
        return paint_red_clearcoat(w_px, h_px, face_key, role="body")

    pack_project_uvs(
        proj,
        px_per_unit=PX_PER_UNIT,
        paint_callbacks=paint_cb,
        padding=0,
        min_size=256,
        max_size=1024,
        extrude=True,
        post_bleed_transparent=False,
    )

    # =======================================================================
    # 8. MIRROR +X (Left) -> -X (Right) REUSING PACKED UVs + CLEAN NAMING!
    # =======================================================================
    g_side_R = proj.mirror_x(g_side_L, new_name_suffix="_R", parent=root, duplicate=True)
    g_side_R.name = "side_R"
    for grp in _walk_groups([g_side_R]):
        if grp is not g_side_R:
            grp.name = grp.name.replace("_L_R", "_R").replace("_L_", "_R_").replace("FL_R", "FR").replace("RL_R", "RR")
    emap = {e.uuid: e for e in proj.elements}

    def _clean_elem_names(node: BBGroup) -> None:
        for ch in node.children:
            if isinstance(ch, BBGroup):
                _clean_elem_names(ch)
            elif ch in emap:
                nm = emap[ch].name
                if nm.endswith("_L_R"):
                    nm = nm[:-4] + "_R"
                if "_L_" in nm and nm.endswith("_R"):
                    nm = nm[:-2].replace("_L_", "_R_")
                nm = nm.replace("_L_R", "_R").replace("_L_", "_R_").replace("FL_", "FR_").replace("RL_", "RR_")
                if nm.endswith("_L"):
                    nm = nm[:-2] + "_R"
                if ("wheel_FR" in nm or "wheel_RR" in nm) and nm.endswith("_R"):
                    nm = nm[:-2]
                emap[ch].name = nm

    _clean_elem_names(g_side_R)

    # =======================================================================
    # 9. EXACT WORLD-SPACE FLOOR GROUNDING (ALL 4 wheels -> min_y == 0.000!)
    # =======================================================================
    min_y = min(
        float(get_cube_corners_world(el, parent_chain)[:, 1].min())
        for el, parent_chain in proj.iter_elements_with_parents()
        if isinstance(el, BBCube)
    )
    if abs(min_y) > 1e-6:
        shift_y = -min_y
        for el in proj.elements:
            if isinstance(el, BBCube):
                el.from_pt[1] += shift_y
                el.to_pt[1] += shift_y
                el.origin[1] += shift_y
        for grp in _walk_groups(proj.outliner):
            grp.origin[1] += shift_y

    return proj, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tier 3 cube_only sports supercar (.bbmodel).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output .bbmodel path")
    args = parser.parse_args()
    out_path = args.out

    proj, metrics = build_supercar()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proj.save(out_path)
    n_cubes = sum(1 for e in proj.elements if isinstance(e, BBCube))
    n_groups = sum(1 for _ in _walk_groups(proj.outliner))
    print(f"Saved: {out_path}")
    print(f"Elements: {len(proj.elements)} ({n_cubes} cubes, 0 meshes) | Groups: {n_groups}")
    print(f"Atlas: {proj.resolution[0]}x{proj.resolution[1]} px @ {PX_PER_UNIT:.1f} px/u ({PX_PER_UNIT * 16:.0f} px/block)")
    print(f"Front arch: clearance={metrics['front_arch_clearance']:.2f}u, crest_y={metrics['front_arch_crest_y']:.2f}u, corner_overshoot={metrics['front_arch_overshoot']:.3f}u")
    print(f"Rear arch:  clearance={metrics['rear_arch_clearance']:.2f}u, crest_y={metrics['rear_arch_crest_y']:.2f}u, corner_overshoot={metrics['rear_arch_overshoot']:.3f}u")

    # Upright rotation audit across ALL cubes
    bad_rots = []
    max_rx = 0.0
    max_rz = 0.0
    bad_mirror_names = []
    for el, chain in proj.iter_elements_with_parents():
        if not isinstance(el, BBCube):
            continue
        rx, ry, rz = el.rotation
        max_rx = max(max_rx, abs(rx))
        max_rz = max(max_rz, abs(rz))
        if abs(rx) > 90.0 + 1e-6 or abs(rz) > 90.0 + 1e-6:
            bad_rots.append((el.name, el.rotation))
        if "_L_" in el.name and el.name.endswith("_R"):
            bad_mirror_names.append(el.name)
    print(f"Upright rotation audit: {len(bad_rots)} cubes with |rot_x|>90 or |rot_z|>90 (max |rot_x|={max_rx:.3f} deg, max |rot_z|={max_rz:.3f} deg)")
    print(f"Mirror naming hygiene: {len(bad_mirror_names)} double-suffix names")
    if bad_rots:
        for nm, r in bad_rots:
            print(f"  BAD ROT: {nm} -> {r}")
        sys.exit(1)

    # Per-wheel exact ground contact verification
    for wname in ("wheel_FL", "wheel_FR", "wheel_RL", "wheel_RR"):
        ys_min = [
            float(get_cube_corners_world(el, chain)[:, 1].min())
            for el, chain in proj.iter_elements_with_parents()
            if isinstance(el, BBCube) and el.name.startswith(wname)
        ]
        ys_max = [
            float(get_cube_corners_world(el, chain)[:, 1].max())
            for el, chain in proj.iter_elements_with_parents()
            if isinstance(el, BBCube) and el.name.startswith(wname)
        ]
        print(f"  {wname}: min_y={min(ys_min):.4f}u, max_y={max(ys_max):.4f}u")

    # Audit red palette hue stability
    hues = []
    for k, (r, g, b, _) in RED_PALETTE_ALL.items():
        h, s, v = rgb_to_hsv(r, g, b)
        signed_h = h - 360.0 if h > 180.0 else h
        hues.append((k, signed_h, s, v))
    h_vals = [x[1] for x in hues]
    print(f"Red palette signed hue range: [{min(h_vals):.1f} deg, {max(h_vals):.1f} deg] (span={max(h_vals)-min(h_vals):.1f} deg)")

    # Key continuity world-bound checks
    check_keys = (
        "front_cheek_L", "front_cheek_arch_bridge_L", "front_cheek_upper_L",
        "arch_F_L_flare_8", "arch_F_L_flare_9", "arch_F_L_leg_front", "arch_F_L_leg_rear",
        "headlight_housing_L", "headlight_lens_L", "headlight_drl_blade_L",
        "side_intake_backwall_L", "side_intake_blade_outer_L", "side_intake_lip_rear_L",
        "waist_haunch_upper_L", "waist_haunch_shoulder_L",
        "arch_R_L_flare_4", "arch_R_L_flare_8", "arch_R_L_leg_front", "arch_R_L_leg_rear",
        "rear_quarter_L", "rear_quarter_arch_wrap_L", "haunch_top_L",
    )
    for el, chain in proj.iter_elements_with_parents():
        if isinstance(el, BBCube) and el.name in check_keys:
            wp = get_cube_corners_world(el, chain)
            print(f"  {el.name:28s} X=[{wp[:,0].min():6.2f},{wp[:,0].max():6.2f}] Y=[{wp[:,1].min():6.2f},{wp[:,1].max():6.2f}] Z=[{wp[:,2].min():6.2f},{wp[:,2].max():6.2f}]")

    all_pts = [get_cube_corners_world(el, chain) for el, chain in proj.iter_elements_with_parents() if isinstance(el, BBCube)]
    pts = np.vstack(all_pts)
    print(f"BBox X=[{pts[:,0].min():.2f}, {pts[:,0].max():.2f}] (W={pts[:,0].max()-pts[:,0].min():.2f}u), "
          f"Y=[{pts[:,1].min():.3f}, {pts[:,1].max():.2f}] (H={pts[:,1].max()-pts[:,1].min():.2f}u), "
          f"Z=[{pts[:,2].min():.2f}, {pts[:,2].max():.2f}] (L={pts[:,2].max()-pts[:,2].min():.2f}u)")


if __name__ == "__main__":
    main()
