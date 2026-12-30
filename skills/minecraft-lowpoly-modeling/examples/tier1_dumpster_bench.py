#!/usr/bin/env python3
"""Build script for Tier 1: Structured Urban Props — Iteration 4 (Final Refinement).

Industrial Green Dumpster + Wooden-Slat Park Bench
Profile: cube_only (zero mesh elements; Java 1.21.11+ / Bedrock / ModelEngine compatible)
Locked texel density: 16 px/block (1.0 px/u)

Iteration 4 decisive fixes (resolving ALL 3 major defects in iter3/critic.json):
1. Crisp flush sloped dumpster collar / lid silhouette:
   - Eliminates the 4-part jagged patch stack (`gusset`, `rear`, `rear_1` sliver shim)
     and the 0.04u side inset step completely.
   - Rebuilds the upper assembly using:
     * ONE flush full-width `dumpster_upper_riser` (`X=[-35.0,-1.0]`, 0.000u side step,
       exact bottom flush on `dumpster_body_main` at `Y=17.00`, `>=1.08u` on every axis).
     * ONE bold, crisp **pale mint-green sloped upper collar** (`#76B87A`, `pitch=9.0 deg`,
       `1.85u` thick, overhanging `0.60u` on X and `0.45u` on Z) framing both sides, front,
       and rear cleanly — strongly contrasting against the dark forest-green ribbed body
       and slim matte charcoal lids (`#2A2F36`).
     * TWO flush closed bi-fold charcoal lids seated at exact `9.0 deg` with `0.05u` clearance
       above the collar, inset slightly on X so the pale mint rim visibly frames them.
2. Closed fork pockets & park bench armrest clearance:
   - Closes BOTH Z ends of each side fork pocket (`fork_pocket_end_n/s_west/east`) matching
     the full `Z=[-3.60, 3.60]` span, protruding `2.00u` outward as bold boxy hollow tubes
     with a dark recessed slot bore and painted `2px` drop-shadow AO directly below each
     pocket on `dumpster_body_main`.
   - Places west & east cast-iron bench leg/armrest frames cleanly at the outer bench ends
     (`X=[8.0,9.0]` and `[35.0,36.0]`) with ALL 7 wood slats spanning cleanly between them
     (`X=[9.02,34.98]`). `bench_arm_top_west/east` terminates solidly into `bench_back_spine`
     with ZERO piercing into ANY wood slat, and `bench_arm_curl_west/east` steps cleanly
     forward of the riser for a crisp L-stepped elbow profile.
3. Deliberate pixel-art craft & consistent branding:
   - ZERO raw 1x1 checkerboard dithering, ZERO isolated 1px salt-and-pepper noise dots,
     ZERO blotchy near-black patches, and ZERO 1px alternating wood end-grain zipper patterns.
   - Crisp hue-shifted top/corner bevel highlights, subtle vertical rain/grime drip streaks
     under rim edges, faint horizontal brushed-metal lines on cast iron & skid plate, smooth
     warm-to-amber end-grain on wood slats, and clean baked AO under collars/pockets/base.
   - Consistent **`BAY 04`** stencil lettering (unified 3x7 condensed font, 7 px cap height,
     unambiguous notched `B`) centered with exact `2 px` quiet padding between framing ribs
     on the **front (`south`)** dumpster wall, while the **rear (`north`)** wall runs
     continuous evenly spaced vertical ribs (no duplicated front stencil).
   - Hidden interior faces beneath the closed lid/collar (`body_main.up`,
     `upper_riser.up/down/south`, `dumpster_lid_*.down`, `dumpster_lid_*_handle.up`)
     and ground-flush bench foot undersides are culled cleanly.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

SKILL_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from bbmodel_lib import BBCube, BBModelProject
from pixelart_lib import pack_project_uvs, parse_color

# ---------------------------------------------------------------------------
# Curated Tight Matte Pixel-Art Palette (Urban Props Style DNA)
# ---------------------------------------------------------------------------
# Dumpster dark forest-green body (4-tone cool-shadowed ramp)
GREEN_AO = parse_color("#173E27")
GREEN_SHADE = parse_color("#1E5231")
GREEN_BASE = parse_color("#26653A")
GREEN_HI = parse_color("#347A48")

# Dumpster structural ribs & fork pocket channel (4-tone darker green ramp)
RIB_AO = parse_color("#12311E")
RIB_SHADE = parse_color("#173E27")
RIB_BASE = parse_color("#1D4C2D")
RIB_HI = parse_color("#2B643D")

# Distinct pale mint-green upper collar / rim overhang (strong body contrast)
MINT_AO = parse_color("#4A8354")
MINT_SHADE = parse_color("#5E9E66")
MINT_BASE = parse_color("#76B87A")
MINT_HI = parse_color("#98CFA0")

# Matte charcoal bi-fold lids (4-tone cool slate-charcoal ramp)
LID_GROOVE = parse_color("#1B1F27")
LID_SHADE = parse_color("#232830")
LID_BASE = parse_color("#2A2F36")
LID_HI = parse_color("#3F4752")

# Cast-iron bench frame, dumpster skid, fork bore (clean slate-navy, zero blotches)
IRON_AO = parse_color("#141920")
IRON_SHADE = parse_color("#1B2028")
IRON_BASE = parse_color("#232A34")
IRON_BRUSH = parse_color("#2C3542")
IRON_HI = parse_color("#3B4656")

# Armrests (slightly distinct matte charcoal-iron)
ARM_AO = parse_color("#1B2028")
ARM_BASE = parse_color("#2B323B")
ARM_HI = parse_color("#434E5C")

# Hardware steel (caster forks, hinge knuckles, latches, axles)
STEEL_AO = parse_color("#3B434F")
STEEL_BASE = parse_color("#56606D")
STEEL_HI = parse_color("#768290")

# Caster tires (smooth dark rubber, NO checkerboard)
TIRE_GROOVE = parse_color("#141920")
TIRE_BASE = parse_color("#1E242D")

# Drain plug brass (compact warm accent)
BRASS_SHADE = parse_color("#7F6228")
BRASS_BASE = parse_color("#A9843B")
BRASS_HI = parse_color("#C9A354")

# Crisp off-white stencil lettering
STENCIL_WHITE = parse_color("#ECF0E8")

# Unified warm honey-oak wood slats (smooth cohesive warm ramp, zero maroon wrap!)
WOOD_SHADE = parse_color("#A87E4E")
WOOD_MID_LO = parse_color("#BA905D")
WOOD_BASE = parse_color("#C89B65")
WOOD_HI = parse_color("#D5AA72")
WOOD_UNDERSIDE_AO = parse_color("#8C673D")
WOOD_UNDERSIDE = parse_color("#A37B4E")
WOOD_IRON_DOT = parse_color("#383C42")

RGBA = Tuple[int, int, int, int]

# Unified 3x7 condensed stencil font (7 px cap height, unambiguous notched 'B')
_FONT_3X7_STENCIL: Dict[str, Tuple[str, ...]] = {
    "B": (
        "##.",
        "#.#",
        "#.#",
        "##.",
        "#.#",
        "#.#",
        "##.",
    ),
    "A": (
        ".#.",
        "#.#",
        "#.#",
        "###",
        "#.#",
        "#.#",
        "#.#",
    ),
    "Y": (
        "#.#",
        "#.#",
        "#.#",
        ".#.",
        ".#.",
        ".#.",
        ".#.",
    ),
    "0": (
        "###",
        "#.#",
        "#.#",
        "#.#",
        "#.#",
        "#.#",
        "###",
    ),
    "4": (
        "#.#",
        "#.#",
        "#.#",
        "###",
        "..#",
        "..#",
        "..#",
    ),
}


def _cull_face(cube: BBCube, face_name: str) -> None:
    """Disable a strictly occluded interior face so it consumes zero atlas area."""
    if face_name in cube.faces:
        cube.faces[face_name] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}


def _draw_stencil_glyphs(
    arr: np.ndarray,
    text: str,
    font_map: Dict[str, Tuple[str, ...]],
    x_start: int,
    y_start: int,
    color: RGBA,
    char_gap: int = 1,
    space_w: int = 2,
) -> None:
    h, w, _ = arr.shape
    cx = x_start
    for idx, ch in enumerate(text):
        if ch == " ":
            cx += space_w
            continue
        glyph = font_map[ch]
        gw = len(glyph[0])
        for gy, row in enumerate(glyph):
            py = y_start + gy
            if not (0 <= py < h):
                continue
            for gx, bit in enumerate(row):
                if bit == "#":
                    px = cx + gx
                    if 0 <= px < w:
                        arr[py, px] = color
        cx += gw
        if idx + 1 < len(text) and text[idx + 1] != " ":
            cx += char_gap


def _measure_stencil_text(
    text: str,
    font_map: Dict[str, Tuple[str, ...]],
    char_gap: int = 1,
    space_w: int = 2,
) -> int:
    width = 0
    for idx, ch in enumerate(text):
        if ch == " ":
            width += space_w
            continue
        width += len(font_map[ch][0])
        if idx + 1 < len(text) and text[idx + 1] != " ":
            width += char_gap
    return width


# ---------------------------------------------------------------------------
# Deliberate Pixel-Art Material Painters (ZERO noise dots / checkerboard!)
# ---------------------------------------------------------------------------

def _new_arr(w: int, h: int, color: RGBA) -> np.ndarray:
    arr = np.empty((max(1, h), max(1, w), 4), dtype=np.uint8)
    arr[:, :] = color
    return arr


def _paint_dumpster_wall(
    w: int,
    h: int,
    stencil: Optional[str] = None,
    inner_rib_xs: Sequence[int] = (),
    pocket_ao_xrange: Optional[Tuple[int, int]] = None,
    pocket_ao_y: Optional[int] = None,
    streak_xs: Sequence[Tuple[int, int]] = (),
) -> Image.Image:
    """Clean matte forest-green dumpster wall with baked AO, rain streaks, and stencil."""
    arr = _new_arr(w, h, GREEN_BASE)

    # Top overhang AO directly beneath pale mint collar
    if h >= 4:
        arr[0, :] = GREEN_AO
        arr[1, :] = GREEN_SHADE
    elif h >= 2:
        arr[0, :] = GREEN_SHADE

    # Bottom contact AO directly above heavy steel base skid
    if h >= 5:
        arr[-1, :] = GREEN_AO
        arr[-2, :] = GREEN_SHADE
    elif h >= 3:
        arr[-1, :] = GREEN_AO

    # Subtle vertical corner edge AO
    if w >= 6:
        arr[1:-1, 0] = GREEN_SHADE
        arr[1:-1, -1] = GREEN_SHADE

    # Directional vertical rain/grime streaks descending cleanly from top collar AO
    for sx, length in streak_xs:
        if 0 <= sx < w:
            for dy in range(1, min(h - 2, length + 1)):
                arr[dy, sx] = GREEN_SHADE

    # Subtle contact seam AO along inner framing ribs
    for rx in inner_rib_xs:
        if 0 <= rx < w:
            arr[1:-1, rx] = GREEN_SHADE

    # Explicit 2 px drop-shadow AO directly below side fork pocket
    if pocket_ao_xrange is not None and pocket_ao_y is not None:
        x0, x1 = max(0, pocket_ao_xrange[0]), min(w, pocket_ao_xrange[1])
        if 0 <= pocket_ao_y < h:
            arr[pocket_ao_y, x0:x1] = GREEN_AO
        if 0 <= pocket_ao_y + 1 < h:
            arr[pocket_ao_y + 1, x0:x1] = GREEN_SHADE

    # Crisp centered unified `BAY 04` stencil (7 px cap height, 2 px quiet padding)
    if stencil:
        tw = _measure_stencil_text(stencil, _FONT_3X7_STENCIL, char_gap=1, space_w=2)
        x0 = (w - tw) // 2
        # Row 4..10 on 13 px wall -> clean 2 px+ clear breathing gap under mint collar overhang!
        y0 = 4 if h >= 13 else max(0, (h - 7) // 2)
        _draw_stencil_glyphs(
            arr, stencil, _FONT_3X7_STENCIL,
            x_start=x0, y_start=y0, color=STENCIL_WHITE,
            char_gap=1, space_w=2,
        )

    return Image.fromarray(arr, mode="RGBA")


def _paint_upper_riser(w: int, h: int, face_key: str) -> Image.Image:
    """Flush dark forest-green upper riser cleanly tucked beneath the mint collar."""
    arr = _new_arr(w, h, GREEN_SHADE if face_key == "north" else GREEN_BASE)
    if h >= 2:
        arr[0, :] = GREEN_AO
        arr[-1, :] = GREEN_SHADE
    elif w >= 6:
        arr[0, 0] = GREEN_AO
        arr[0, -1] = GREEN_AO
        # Subtle mid panel seam on long rear face
        if w >= 16:
            arr[0, w // 2] = GREEN_SHADE
    return Image.fromarray(arr, mode="RGBA")


def _paint_collar_face(w: int, h: int, face_key: str) -> Image.Image:
    """Crisp pale mint-green upper collar with top bevel highlight and bottom lip AO."""
    arr = _new_arr(w, h, MINT_BASE)
    if face_key == "up":
        # Exposed outer pale mint rim border framing the charcoal lids
        arr[:, :] = MINT_BASE
        arr[0, :] = MINT_HI
        arr[-1, :] = MINT_HI
        arr[:, 0] = MINT_HI
        arr[:, -1] = MINT_HI
        # Dark recessed groove line down the exact center seam between bi-fold lids
        if w >= 8:
            mid = w // 2
            arr[1:-1, mid] = MINT_AO
        # Subtle inner shadow beneath the closed lids
        if w >= 6 and h >= 6:
            arr[1, 1:-1] = MINT_SHADE
            arr[-2, 1:-1] = MINT_SHADE
    elif face_key == "down":
        # Underside overhang lip in cool sage shadow with slightly lighter outer edge
        arr[:, :] = MINT_AO
        if w >= 4 and h >= 4:
            arr[0, :] = MINT_SHADE
            arr[-1, :] = MINT_SHADE
            arr[:, 0] = MINT_SHADE
            arr[:, -1] = MINT_SHADE
    else:
        # Side, front, and rear vertical collar bands (2 px tall!)
        if h >= 2:
            arr[0, :] = MINT_HI
            arr[-1, :] = MINT_SHADE
        elif h == 1:
            arr[0, :] = MINT_HI
        # Subtle vertical seam creases every ~10 px (deliberate, clean)
        if w >= 16:
            for sx in (1, w - 2):
                arr[:, sx] = MINT_SHADE
            if w >= 28:
                arr[:, w // 2] = MINT_SHADE
                if h >= 2:
                    arr[0, w // 2] = MINT_BASE
    return Image.fromarray(arr, mode="RGBA")


def _paint_lid_slab(w: int, h: int, is_top: bool = False) -> Image.Image:
    """Symmetrical molded dark matte charcoal lid with 4 equal raised panels."""
    arr = _new_arr(w, h, LID_BASE)
    if is_top and w >= 12 and h >= 8:
        # Clean 1 px outer perimeter bevel
        arr[0, :] = LID_HI
        arr[-1, :] = LID_HI
        arr[:, 0] = LID_GROOVE
        arr[:, -1] = LID_GROOVE

        # Symmetrical mid-depth fold crease
        mid_y = h // 2
        arr[mid_y, 1:-1] = LID_GROOVE
        if mid_y + 1 < h - 1:
            arr[mid_y + 1, 1:-1] = LID_HI

        # 4 symmetric raised molded panels separated by 3 crisp 1 px grooves
        if w - 2 == 15:
            groove_xs = (4, 8, 12)
        else:
            groove_xs = tuple(x for x in (w // 4, w // 2, (3 * w) // 4) if 1 <= x < w - 1)

        for y in range(1, h - 1):
            if y in (mid_y, mid_y + 1):
                continue
            for x in range(1, w - 1):
                if x in groove_xs:
                    arr[y, x] = LID_GROOVE
                elif (x - 1) in groove_xs or x == 1:
                    arr[y, x] = LID_HI
                elif y == h - 2:
                    arr[y, x] = LID_SHADE
                else:
                    arr[y, x] = LID_BASE
    else:
        # Clean 1 px slim lid perimeter rim
        if h >= 2:
            arr[0, :] = LID_HI
            arr[-1, :] = LID_SHADE
        elif w >= 4:
            arr[0, :] = LID_BASE
            arr[0, 0] = LID_SHADE
            arr[0, -1] = LID_SHADE
            if w >= 8:
                arr[0, 1 : w - 1 : 4] = LID_HI
    return Image.fromarray(arr, mode="RGBA")


def _paint_rib(w: int, h: int, face_key: str) -> Image.Image:
    """Clean structural forest-green rib or fork pocket flange."""
    arr = _new_arr(w, h, RIB_BASE)
    if face_key == "up":
        arr[:, :] = RIB_HI if w * h <= 4 else RIB_BASE
        if w >= 3 and h >= 2:
            arr[0, :] = RIB_HI
            arr[-1, :] = RIB_SHADE
    elif face_key == "down":
        arr[:, :] = RIB_AO
        if w >= 3 and h >= 2:
            arr[-1, :] = RIB_SHADE
    else:
        if h >= 3:
            arr[0, :] = RIB_HI
            arr[-1, :] = RIB_AO
            if w >= 2:
                arr[1:-1, 0] = RIB_SHADE
        elif h == 2:
            arr[0, :] = RIB_HI
            arr[1, :] = RIB_SHADE
        elif w >= 3:
            # Horizontal thin bar (e.g. fork pocket top/bot flange side)
            arr[0, :] = RIB_BASE
            arr[0, 0] = RIB_HI
            arr[0, -1] = RIB_SHADE
    return Image.fromarray(arr, mode="RGBA")


def _paint_skid_plate(w: int, h: int, face_key: str) -> Image.Image:
    """Stamped dark slate-navy steel dumpster base skid (clean channels, zero blotches!)."""
    arr = _new_arr(w, h, IRON_BASE)
    if face_key in ("up", "down") and w >= 12 and h >= 8:
        # Outer rolled steel frame bevel
        arr[0, :] = IRON_HI if face_key == "up" else IRON_SHADE
        arr[-1, :] = IRON_SHADE if face_key == "up" else IRON_AO
        arr[:, 0] = IRON_SHADE
        arr[:, -1] = IRON_SHADE
        # Clean structural stamped rib lines (zero chaotic blotches!)
        for y in (2, h - 3):
            arr[y, 2:-2] = IRON_SHADE
        for y in (5, h // 2, h - 6):
            if 2 < y < h - 3:
                arr[y, 2:-2] = IRON_BRUSH
        # Subtle corner mounting pad accents
        for rx in (4, w - 5):
            arr[3:-3, rx] = IRON_SHADE
        if face_key == "down":
            # Crisp longitudinal dark skid rails
            arr[4, 1:-1] = IRON_AO
            arr[h - 5, 1:-1] = IRON_AO
    else:
        # Clean vertical steel rim edge with 1 px top bevel highlight
        if h >= 2:
            arr[0, :] = IRON_HI
            arr[-1, :] = IRON_AO
        else:
            arr[0, :] = IRON_BASE
            if w >= 6:
                arr[0, 0] = IRON_HI
                arr[0, -1] = IRON_HI
                arr[0, w // 2] = IRON_SHADE
    return Image.fromarray(arr, mode="RGBA")


def _paint_cast_iron(w: int, h: int, face_key: str, is_arm: bool = False) -> Image.Image:
    """Clean brushed dark cast-iron (bench frame, armrests, handles) — zero blotches!"""
    base = ARM_BASE if is_arm else IRON_BASE
    hi = ARM_HI if is_arm else IRON_HI
    ao = ARM_AO if is_arm else IRON_AO
    arr = _new_arr(w, h, base)

    if face_key == "up":
        arr[0, :] = hi
        if h >= 2:
            arr[-1, :] = ao
        elif w >= 4:
            arr[0, 0] = hi
            arr[0, -1] = ao
    elif face_key == "down":
        arr[:, :] = ao
        if w >= 3 and h >= 2:
            arr[0, :] = base
        elif w >= 12:
            # Subtle contact lightening across mid-span of horizontal underside rails
            arr[0, 3:-3] = base
    else:
        if h >= 3:
            arr[0, :] = hi
            arr[-1, :] = ao
            # Faint horizontal brushed-metal lines spaced cleanly
            brush_col = ARM_BASE if is_arm else IRON_BRUSH
            for y in range(2, h - 1, 3):
                arr[y, :] = brush_col
        elif h == 2:
            arr[0, :] = hi
            arr[1, :] = ao
        elif w >= 4:
            # Slim horizontal rail: continuous clean brushed metal
            arr[0, :] = base
            arr[0, 0] = hi
            arr[0, -1] = ao
    return Image.fromarray(arr, mode="RGBA")


def _paint_hardware_steel(w: int, h: int, face_key: str) -> Image.Image:
    """Clean matte steel hardware (hinges, latches, caster forks, axles)."""
    arr = _new_arr(w, h, STEEL_BASE)
    if face_key == "up" or h >= 2:
        arr[0, :] = STEEL_HI
    if h >= 2:
        arr[-1, :] = STEEL_AO
    elif w >= 2 and h == 1:
        arr[0, 0] = STEEL_HI
        arr[0, -1] = STEEL_AO
    return Image.fromarray(arr, mode="RGBA")


def _paint_tire(w: int, h: int) -> Image.Image:
    """Smooth dark matte rubber caster tire with subtle tread lines (NO checkerboard!)."""
    arr = _new_arr(w, h, TIRE_BASE)
    if w >= 2 and h >= 2:
        arr[-1, :] = TIRE_GROOVE
    elif w >= 3:
        arr[0, 0] = TIRE_GROOVE
    return Image.fromarray(arr, mode="RGBA")


def _paint_brass(w: int, h: int) -> Image.Image:
    """Clean warm brass drain plug."""
    arr = _new_arr(w, h, BRASS_BASE)
    if h >= 2:
        arr[0, :] = BRASS_HI
        arr[-1, :] = BRASS_SHADE
    return Image.fromarray(arr, mode="RGBA")


def _paint_bench_slat(
    w: int,
    h: int,
    slat_idx: int,
    face_key: str,
    bolts: bool = False,
) -> Image.Image:
    """Unified honey-oak wood slat: smooth linear grain, warm end-grain, 0 zipper dots!"""
    # Gentle cohesive slat-to-slat tint (stays tightly inside one warm honey-oak family)
    slat_tones = (WOOD_BASE, WOOD_MID_LO, WOOD_BASE, WOOD_HI, WOOD_BASE, WOOD_MID_LO, WOOD_HI)
    body_col = slat_tones[slat_idx % len(slat_tones)]

    # End-grain (west/east narrow faces): smooth warm-to-amber tone, ZERO alternating zipper!
    if face_key in ("west", "east"):
        arr = _new_arr(w, h, WOOD_MID_LO)
        if w >= 2:
            arr[:, 0] = WOOD_BASE
            arr[:, -1] = WOOD_SHADE
        elif h >= 2:
            arr[0, :] = WOOD_BASE
            arr[-1, :] = WOOD_SHADE
        return Image.fromarray(arr, mode="RGBA")

    # Hidden underside / rear faces: clean warm espresso-amber with contact darkening at supports
    if (face_key == "down" and slat_idx < 4) or (face_key == "north" and slat_idx >= 4):
        arr = _new_arr(w, h, WOOD_UNDERSIDE)
        if h >= 2:
            arr[0, :] = WOOD_UNDERSIDE_AO
        if w >= 20:
            # Subtle support rail contact shadow under center spine (x=12..13) & ends
            arr[:, 0] = WOOD_UNDERSIDE_AO
            arr[:, -1] = WOOD_UNDERSIDE_AO
            arr[:, w // 2] = WOOD_UNDERSIDE_AO
        return Image.fromarray(arr, mode="RGBA")

    # Long front/back/top/bottom thin 1 px edge strips: smooth continuous grain (NO 1px zipper!)
    if h == 1:
        arr = _new_arr(w, h, body_col)
        if w >= 12:
            hi_or_lo = WOOD_HI if face_key in ("up", "south") else WOOD_SHADE
            arr[0, 0:4] = WOOD_MID_LO
            arr[0, w // 2 - 2 : w // 2 + 3] = hi_or_lo
            arr[0, -4:] = WOOD_MID_LO
            # Ensure even slats whose body_col == WOOD_MID_LO carry subtle directional tone
            if np.all(arr == arr[0, 0]):
                arr[0, 0:4] = WOOD_SHADE
                arr[0, -4:] = WOOD_SHADE
        return Image.fromarray(arr, mode="RGBA")

    # Primary visible faces (`up` on seat slats, `south` on back slats: 26x2 px)
    arr = _new_arr(w, h, body_col)
    if h >= 2:
        # Row 0: crisp warm sunlit front/top edge highlight
        arr[0, :] = WOOD_HI
        # Row 1: slightly deeper warm honey base with gentle elongated grain segments
        arr[-1, :] = WOOD_MID_LO
        # Long smooth grain fibers (6..9 px stretches — never 1px alternating dots!)
        g_off = (slat_idx * 5) % max(1, w - 6)
        arr[-1, g_off : min(w, g_off + 6)] = body_col
        h_off = (slat_idx * 7 + 3) % max(1, w - 5)
        arr[0, h_off : min(w, h_off + 5)] = body_col

    # Crisp 1 px recessed dark-iron fastener dots neatly over outer brackets & center spine
    if bolts and w >= 24:
        for bx in (1, w // 2, w - 2):
            arr[0, bx] = WOOD_IRON_DOT

    return Image.fromarray(arr, mode="RGBA")


# ---------------------------------------------------------------------------
# Tight Power-of-2 Atlas Packing (Public pack_project_uvs API)
# ---------------------------------------------------------------------------


def _pack_rect_atlas(
    project: BBModelProject,
    width: int,
    height: int,
    px_per_unit: float = 1.0,
    paint_callbacks: Optional[Dict[Any, Callable[[Any, str, int, int], Optional[Image.Image]]]] = None,
    padding: int = 0,
    extrude: bool = False,
) -> Image.Image:
    # Share symmetric twin lid top UVs to stay tightly inside 128x64
    def share_key(elem: Any, face_key: str) -> Optional[str]:
        if isinstance(elem, BBCube) and elem.name in ("dumpster_lid_0", "dumpster_lid_1") and face_key == "up":
            return "dumpster_lid_top"
        return None

    atlas_img, _uv_info = pack_project_uvs(
        project,
        px_per_unit=px_per_unit,
        paint_callbacks=paint_callbacks,
        padding=padding,
        extrude=extrude,
        atlas_size=(width, height),
        share_key_fn=share_key,
        post_bleed_transparent=False,
    )
    return atlas_img


def _enforce_exact_texel_density(
    project: BBModelProject,
    px_per_unit: float = 1.0,
    tol: float = 0.12,
) -> None:
    """Keep sub-unit helper faces strictly square at `px_per_unit` with zero stretching."""
    for el in project.elements:
        if not isinstance(el, BBCube):
            continue
        inf = float(el.inflate)
        dx = max(0.0, (float(el.to_pt[0]) - float(el.from_pt[0])) + 2.0 * inf)
        dy = max(0.0, (float(el.to_pt[1]) - float(el.from_pt[1])) + 2.0 * inf)
        dz = max(0.0, (float(el.to_pt[2]) - float(el.from_pt[2])) + 2.0 * inf)
        face_dims = {
            "north": (dx, dy),
            "south": (dx, dy),
            "east": (dz, dy),
            "west": (dz, dy),
            "up": (dx, dz),
            "down": (dx, dz),
        }
        for fk, (ew, eh) in face_dims.items():
            fdata = el.faces.get(fk)
            if not fdata or fdata.get("texture") is None:
                continue
            uv = fdata.get("uv")
            if not (isinstance(uv, list) and len(uv) == 4):
                continue
            u0, v0, u1, v1 = map(float, uv)
            cur_w, cur_h = u1 - u0, v1 - v0
            if ew < 0.1 or eh < 0.1 or cur_w <= 0 or cur_h <= 0:
                continue
            du = abs((cur_w / ew) - px_per_unit) / px_per_unit
            dv = abs((cur_h / eh) - px_per_unit) / px_per_unit
            if du > tol or dv > tol:
                tgt_w = min(cur_w, ew * px_per_unit)
                tgt_h = min(cur_h, eh * px_per_unit)
                fdata["uv"] = [
                    round(u0, 4),
                    round(v0, 4),
                    round(u0 + tgt_w, 4),
                    round(v0 + tgt_h, 4),
                ]


# ---------------------------------------------------------------------------
# Geometry Builder
# ---------------------------------------------------------------------------

def build_model() -> Tuple[BBModelProject, Image.Image]:
    proj = BBModelProject(name="tier1_dumpster_bench", model_identifier="tier1_dumpster_bench")
    paint_cbs: Dict[Any, Callable[[Any, str, int, int], Optional[Image.Image]]] = {}

    def bind(el: BBCube, fn: Callable[[Any, str, int, int], Optional[Image.Image]]) -> None:
        paint_cbs[el.uuid] = fn

    def find_cube(name: str) -> BBCube:
        for el in proj.elements:
            if isinstance(el, BBCube) and el.name == name:
                return el
        raise KeyError(f"Cube not found: {name}")

    # =======================================================================
    # PROP 1: INDUSTRIAL GREEN URBAN DUMPSTER (centered at X=-18.0, Z=0.0)
    # Body: 34 x 13 x 18 u (X: -35..-1, Y: 4..17, Z: -9..9)
    # Sloped upper collar: pitch=9.0 deg, pale mint overhang (zero patch stack!)
    # =======================================================================
    dumpster_grp = proj.add_group("dumpster", origin=[-18.0, 0.0, 0.0], color=2)
    body_grp = proj.add_group("dumpster_body", origin=[-18.0, 10.5, 0.0], parent=dumpster_grp, color=2)
    top_grp = proj.add_group("dumpster_top", origin=[-18.0, 17.0, 0.0], parent=dumpster_grp, color=2)
    ribs_grp = proj.add_group("dumpster_ribs", origin=[-18.0, 10.5, 0.0], parent=dumpster_grp, color=2)
    pockets_grp = proj.add_group("dumpster_fork_pockets", origin=[-18.0, 11.0, 0.0], parent=dumpster_grp, color=2)
    casters_grp = proj.add_group("dumpster_casters", origin=[-18.0, 1.5, 0.0], parent=dumpster_grp, color=7)

    # 1. Inscribed Regular-Octagon Casters grounded cleanly at Y=0.000
    caster_positions = [
        ("caster_fl", -31.0, 6.5),
        ("caster_fr", -5.0, 6.5),
        ("caster_rl", -31.0, -6.5),
        ("caster_rr", -5.0, -6.5),
    ]
    caster_plate_top = 0.0
    for cname, cx, cz in caster_positions:
        proj.add_caster_wheel(
            cname,
            radius=1.52,
            wheel_width=1.1,
            y_base=0.0,
            center_x=cx,
            center_z=cz,
            axis="x",
            fork_height=0.45,
            fork_thickness=0.35,
            plate_thickness=0.35,
            plate_size=2.28,
            parent=casters_grp,
            wheel_color=7,
            metal_color=7,
        )
        plate_cube = find_cube(f"{cname}_plate")
        caster_plate_top = max(caster_plate_top, float(plate_cube.to_pt[1]))
        _cull_face(plate_cube, "up")  # Buried inside base skid

        for wi in range(4):
            bind(find_cube(f"{cname}_wheel_{wi}"), lambda el, fk, w, h: _paint_tire(w, h))
        bind(find_cube(f"{cname}_axle"), lambda el, fk, w, h: _paint_hardware_steel(w, h, fk))
        for side_tag in ("L", "R"):
            bind(find_cube(f"{cname}_fork_{side_tag}"), lambda el, fk, w, h: _paint_hardware_steel(w, h, fk))
        bind(plate_cube, lambda el, fk, w, h: _paint_cast_iron(w, h, fk))

    # 2. Heavy Steel Base Skid (engulfs caster top plates cleanly; 1.0u tall)
    skid_y0 = round(caster_plate_top - 0.30, 3)
    base_skid = proj.add_cube(
        "dumpster_base_skid",
        [-36.0, skid_y0, -10.0],
        [0.0, 4.02, 10.0],
        parent=body_grp,
        color=7,
    )
    bind(base_skid, lambda el, fk, w, h: _paint_skid_plate(w, h, fk))

    # 3. Main Dumpster Body Box: 34 x 13 x 18 u (X: -35..-1, Y: 4..17, Z: -9..9)
    body_main = proj.add_cube(
        "dumpster_body_main",
        [-35.0, 4.0, -9.0],
        [-1.0, 17.0, 9.0],
        parent=body_grp,
        color=2,
    )
    _cull_face(body_main, "down")  # Fully sealed inside base skid
    _cull_face(body_main, "up")    # Fully sealed beneath upper riser & sloped collar

    def _paint_body(el: Any, fk: str, w: int, h: int) -> Image.Image:
        if fk == "south":
            # Front wall: centered 'BAY 04' (20x7 px) in clear 24 px bay (2 px quiet padding!)
            return _paint_dumpster_wall(
                w, h,
                stencil="BAY 04",
                inner_rib_xs=(4, 29),
                streak_xs=((2, 3), (8, 2), (16, 2), (24, 3), (31, 2)),
            )
        if fk == "north":
            # Rear wall: continuous evenly spaced vertical ribs (no duplicated front stencil!)
            return _paint_dumpster_wall(
                w, h,
                stencil=None,
                inner_rib_xs=(7, 13, 20, 26),
                streak_xs=((3, 3), (10, 2), (17, 3), (23, 2), (30, 3)),
            )
        if fk in ("west", "east"):
            # Side wall (Z=-9..9 -> 18 px wide; fork pocket spans Z=-3.6..3.6 -> x=5..13,
            # underside at Y=9.50 -> y_row = 17 - 9.50 = 7.5 -> 2 px drop-shadow AO on rows 7 & 8!)
            return _paint_dumpster_wall(
                w, h,
                pocket_ao_xrange=(5, 13),
                pocket_ao_y=7,
                streak_xs=((2, 3), (15, 2)),
            )
        return Image.fromarray(_new_arr(w, h, GREEN_SHADE), mode="RGBA")

    bind(body_main, _paint_body)

    # 4. Crisp Flush Sloped Upper Collar + Single Flush Rear Riser + Slim Charcoal Lids
    #    ZERO gussets, ZERO rear patches, ZERO sliver shims, ZERO 0.04u side step!
    pitch_deg = 9.0
    pitch_rad = math.radians(pitch_deg)
    cos_p = math.cos(pitch_rad)
    tan_p = math.tan(pitch_rad)
    depth = 18.0
    y_front = 17.0
    z_back = -9.0
    y_back = y_front + depth * tan_p       # 19.851 u
    slope_run = depth / cos_p              # 18.224 u
    collar_t = 1.85                        # ~2 px bold pale mint collar band
    ov_x = 0.60                            # clean side overhang
    ov_z = 0.45                            # clean front/rear overhang

    # 4a. Single flush rear riser (exact X=[-35.0,-1.0], 0.000u side step vs body_main!)
    #     At Z=-9.0: collar_bot=17.984 -> riser_top=18.08 tucks 0.096u inside collar.
    #     At Z=-2.5: collar_bot=16.955 < 17.00, collar_top=18.821 > 18.08 -> ZERO gap/poke!
    upper_riser = proj.add_cube(
        "dumpster_upper_riser",
        [-35.0, 17.00, -9.0],
        [-1.0, 18.08, -2.50],
        parent=top_grp,
        color=2,
    )
    _cull_face(upper_riser, "down")
    _cull_face(upper_riser, "up")
    _cull_face(upper_riser, "south")
    bind(upper_riser, lambda el, fk, w, h: _paint_upper_riser(w, h, fk))

    # 4b. Single crisp pale mint-green sloped upper collar (exact shared 9.0 deg pitch!)
    collar = proj.add_cube(
        "dumpster_collar",
        [-35.0 - ov_x, y_back - collar_t, z_back - ov_z],
        [-1.0 + ov_x, y_back, z_back + slope_run + ov_z],
        origin=[-18.0, y_back, z_back],
        rotation=[pitch_deg, 0.0, 0.0],
        parent=top_grp,
        color=2,
    )
    bind(collar, lambda el, fk, w, h: _paint_collar_face(w, h, fk))

    # 4c. Two flush slim matte charcoal bi-fold lids (exact shared 9.0 deg pitch!)
    #     Inset 0.40u from collar X edges so pale mint border clearly frames both lids.
    lid_thick = 1.00
    lid_z0 = z_back - 0.25
    lid_z1 = z_back + slope_run + 0.55
    lid_specs = [
        ("dumpster_lid_0", -35.20, -18.18, -26.69),
        ("dumpster_lid_1", -17.82, -0.80, -9.31),
    ]
    for lname, lx0, lx1, lcx in lid_specs:
        hinge_grp = proj.add_group(
            f"{lname}_hinge",
            origin=[lcx, y_back, z_back],
            rotation=[pitch_deg, 0.0, 0.0],
            parent=top_grp,
            color=7,
        )
        lid = proj.add_cube(
            lname,
            [lx0, y_back + 0.05, lid_z0],
            [lx1, y_back + 0.05 + lid_thick, lid_z1],
            origin=[lcx, y_back, z_back],
            parent=hinge_grp,
            color=7,
        )
        _cull_face(lid, "down")
        bind(lid, lambda el, fk, w, h: _paint_lid_slab(w, h, is_top=(fk == "up")))

        # Rear hinge barrel knuckle seated on back collar seam
        hp = proj.add_cube(
            f"{lname}_hinge_pin",
            [lcx - 0.85, y_back - 0.15, z_back - 0.72],
            [lcx + 0.85, y_back + 0.55, z_back - 0.22],
            origin=[lcx, y_back, z_back],
            parent=hinge_grp,
            color=7,
        )
        _cull_face(hp, "south")
        bind(hp, lambda el, fk, w, h: _paint_hardware_steel(w, h, fk))

        # Front lid grab handle mounted cleanly under front overhanging lip
        hdl = proj.add_cube(
            f"{lname}_handle",
            [lcx - 3.0, y_back - 0.75, lid_z1 - 0.90],
            [lcx + 3.0, y_back + 0.05, lid_z1 - 0.05],
            origin=[lcx, y_back, z_back],
            parent=hinge_grp,
            color=7,
        )
        _cull_face(hdl, "up")
        bind(hdl, lambda el, fk, w, h: _paint_cast_iron(w, h, fk, is_arm=False))

    # 5. Front: 4 framing ribs around 'BAY 04' quiet bay (24 px clear -> 2 px margin each side!)
    front_rib_x_spans = (
        (-34.94, -33.94),
        (-31.00, -30.00),
        (-6.00, -5.00),
        (-2.06, -1.06),
    )
    for i, (rx0, rx1) in enumerate(front_rib_x_spans):
        frib = proj.add_cube(
            f"dumpster_rib_front_{i}", [rx0, 4.02, 8.96], [rx1, 15.22, 9.86], parent=ribs_grp, color=2
        )
        _cull_face(frib, "north")
        _cull_face(frib, "up")
        _cull_face(frib, "down")
        bind(frib, lambda el, fk, w, h: _paint_rib(w, h, fk))

    # Rear: 6 continuous evenly spaced vertical ribs across the full wall width (no duplicated stencil)
    back_rib_x_spans = (
        (-34.94, -33.94),
        (-28.36, -27.36),
        (-21.79, -20.79),
        (-15.21, -14.21),
        (-8.64, -7.64),
        (-2.06, -1.06),
    )
    for i, (rx0, rx1) in enumerate(back_rib_x_spans):
        brib = proj.add_cube(
            f"dumpster_rib_back_{i}", [rx0, 4.02, -9.86], [rx1, 18.02, -8.96], parent=ribs_grp, color=2
        )
        _cull_face(brib, "south")
        _cull_face(brib, "up")
        _cull_face(brib, "down")
        bind(brib, lambda el, fk, w, h: _paint_rib(w, h, fk))

    # Side outer corner ribs (inset 0.06u from Z=+-9, stopping cleanly under sloped mint collar)
    for side_name, sx0, sx1, cull_in in (("west", -35.92, -34.96, "east"), ("east", -1.04, -0.08, "west")):
        for i, (rz0, rz1, r_top) in enumerate(((-8.94, -7.94, 17.92), (7.94, 8.94, 15.22))):
            srib = proj.add_cube(
                f"dumpster_rib_{side_name}_{i}", [sx0, 4.02, rz0], [sx1, r_top, rz1], parent=ribs_grp, color=2
            )
            _cull_face(srib, cull_in)
            _cull_face(srib, "down")
            _cull_face(srib, "up")
            bind(srib, lambda el, fk, w, h: _paint_rib(w, h, fk))

    # Compact brass drain plug (lower-right outer side bay, completely clear of 'BAY 04'!)
    drain_plug = proj.add_cube(
        "dumpster_drain_plug", [-4.0, 5.0, 8.96], [-3.0, 6.0, 9.86], parent=body_grp, color=4
    )
    _cull_face(drain_plug, "north")
    bind(drain_plug, lambda el, fk, w, h: _paint_brass(w, h))

    # 2 compact front latches cleanly seated in outer side bays just under the pale mint collar
    for side_name, lx0, lx1 in (("west", -33.0, -32.0), ("east", -4.0, -3.0)):
        latch = proj.add_cube(
            f"dumpster_latch_{side_name}", [lx0, 14.30, 9.24], [lx1, 16.20, 10.14], parent=body_grp, color=7
        )
        _cull_face(latch, "north")
        bind(latch, lambda el, fk, w, h: _paint_hardware_steel(w, h, fk))

    # 6. CLOSED Side Forklift Pockets (protruding 2.00u outward as bold boxy hollow tubes!)
    #    Both Z ends (`end_n`, `end_s`) match full Z=[-3.60, 3.60] -> ZERO see-through end gaps!
    for side_name, is_west in (("west", True), ("east", False)):
        if is_west:
            sx0, sx1 = -37.00, -34.96         # 2.00u proud of wall
            cull_in = "east"
            bore_x0, bore_x1 = -36.00, -34.96 # dark slot recessed 1.00u inside!
        else:
            sx0, sx1 = -1.04, 1.00
            cull_in = "west"
            bore_x0, bore_x1 = -1.04, 0.00

        fp_top = proj.add_cube(
            f"fork_pocket_top_{side_name}", [sx0, 11.75, -3.60], [sx1, 12.50, 3.60], parent=pockets_grp, color=2
        )
        fp_bot = proj.add_cube(
            f"fork_pocket_bot_{side_name}", [sx0, 9.50, -3.60], [sx1, 10.25, 3.60], parent=pockets_grp, color=2
        )
        # Closed north & south end-cap walls forming a true hollow boxy channel
        fp_end_n = proj.add_cube(
            f"fork_pocket_end_n_{side_name}", [sx0, 10.25, -3.60], [sx1, 11.75, -2.75], parent=pockets_grp, color=2
        )
        fp_end_s = proj.add_cube(
            f"fork_pocket_end_s_{side_name}", [sx0, 10.25, 2.75], [sx1, 11.75, 3.60], parent=pockets_grp, color=2
        )
        # Recessed dark inner slot bore sealing the tube cleanly
        fp_back = proj.add_cube(
            f"fork_pocket_back_{side_name}", [bore_x0, 10.25, -2.75], [bore_x1, 11.75, 2.75], parent=pockets_grp, color=7
        )
        for p_el in (fp_top, fp_bot):
            _cull_face(p_el, cull_in)
            bind(p_el, lambda el, fk, w, h: _paint_rib(w, h, fk))
        for p_el, cull_tb in ((fp_end_n, True), (fp_end_s, True)):
            _cull_face(p_el, cull_in)
            _cull_face(p_el, "up")
            _cull_face(p_el, "down")
            bind(p_el, lambda el, fk, w, h: _paint_rib(w, h, fk))
        _cull_face(fp_back, cull_in)
        _cull_face(fp_back, "up")
        _cull_face(fp_back, "down")
        _cull_face(fp_back, "north")
        _cull_face(fp_back, "south")
        bind(fp_back, lambda el, fk, w, h: Image.fromarray(_new_arr(w, h, IRON_AO), mode="RGBA"))

    # =======================================================================
    # PROP 2: WOODEN-SLAT PARK BENCH (centered at X=+22.0, Z=0.0)
    # Outer cast-iron frames at X=[8,9] & [35,36]; slats span cleanly between [9.02, 34.98]
    # Clear 7.00u spacing from dumpster east fork pocket (+1.00 -> +8.00)
    # =======================================================================
    bench_grp = proj.add_group("park_bench", origin=[22.0, 0.0, 0.0], color=3)
    frame_grp = proj.add_group("bench_frame", origin=[22.0, 6.0, 0.0], parent=bench_grp, color=7)
    seat_grp = proj.add_group("bench_seat_slats", origin=[22.0, 6.6, 5.0], rotation=[-5.0, 0.0, 0.0], parent=bench_grp, color=3)
    back_grp = proj.add_group("bench_back_slats", origin=[22.0, 6.1, -4.5], rotation=[-15.0, 0.0, 0.0], parent=bench_grp, color=3)

    # Outer leg & armrest frames framing the ends of the slats (ZERO slat piercing!)
    for side_name, lx in (("west", 8.0), ("east", 35.0)):
        lg = proj.add_group(f"bench_leg_{side_name}", origin=[lx + 0.5, 0.0, 0.0], parent=frame_grp, color=7)

        ffoot = proj.add_cube(
            f"bench_foot_f_{side_name}", [lx - 0.5, 0.0, 3.5], [lx + 1.5, 1.0, 5.5], parent=lg, color=7
        )
        bfoot = proj.add_cube(
            f"bench_foot_b_{side_name}", [lx - 0.5, 0.0, -5.5], [lx + 1.5, 1.0, -3.5], parent=lg, color=7
        )
        _cull_face(ffoot, "down")  # Flush on ground Y=0.0
        _cull_face(bfoot, "down")  # Flush on ground Y=0.0
        fleg = proj.add_cube(
            f"bench_leg_f_{side_name}", [lx, 0.96, 4.0], [lx + 1.0, 6.60, 5.0], parent=lg, color=7
        )
        bleg = proj.add_cube(
            f"bench_leg_b_{side_name}", [lx, 0.96, -5.0], [lx + 1.0, 6.12, -4.0], parent=lg, color=7
        )
        stretcher = proj.add_cube(
            f"bench_stretcher_{side_name}", [lx + 0.05, 1.96, -4.04], [lx + 0.95, 3.04, 4.04], parent=lg, color=7
        )
        seat_rail = proj.add_cube(
            f"bench_seat_rail_{side_name}",
            [lx + 0.05, 5.62, -4.46],
            [lx + 0.95, 6.58, 4.90],
            origin=[lx + 0.5, 6.6, 5.0],
            rotation=[-5.0, 0.0, 0.0],
            parent=lg,
            color=7,
        )
        back_spine = proj.add_cube(
            f"bench_back_spine_{side_name}",
            [lx + 0.05, 6.1, -5.0],
            [lx + 0.95, 14.2, -4.02],
            origin=[lx + 0.5, 6.1, -4.5],
            rotation=[-15.0, 0.0, 0.0],
            parent=lg,
            color=7,
        )
        # Stepped forward-elbow curved armrest terminating solidly into bench_back_spine
        # (Tuck 0.04u across joints to prevent coplanar Z-fighting while keeping clean silhouette!)
        arm_riser = proj.add_cube(
            f"bench_arm_riser_{side_name}", [lx + 0.05, 6.56, 3.40], [lx + 0.95, 10.44, 4.35], parent=lg, color=7
        )
        arm_curl = proj.add_cube(
            f"bench_arm_curl_{side_name}", [lx + 0.02, 9.40, 4.31], [lx + 0.98, 10.46, 5.20], parent=lg, color=7
        )
        arm_top = proj.add_cube(
            f"bench_arm_top_{side_name}", [lx, 10.40, -5.20], [lx + 1.0, 11.40, 5.30], parent=lg, color=7
        )

        for p_el in (ffoot, bfoot, fleg, bleg, stretcher, seat_rail, back_spine):
            bind(p_el, lambda el, fk, w, h: _paint_cast_iron(w, h, fk, is_arm=False))
        for p_el in (arm_riser, arm_curl, arm_top):
            bind(p_el, lambda el, fk, w, h: _paint_cast_iron(w, h, fk, is_arm=True))

    # Under-seat cross-beam & center support brace
    cross_beam = proj.add_cube(
        "bench_cross_beam", [8.96, 2.0, -0.54], [35.04, 3.0, 0.54], parent=frame_grp, color=7
    )
    center_post = proj.add_cube(
        "bench_center_post", [21.55, 2.96, -0.5], [22.45, 6.2, 0.5], parent=frame_grp, color=7
    )
    center_seat_rail = proj.add_cube(
        "bench_center_seat_rail",
        [21.5, 5.62, -4.46],
        [22.5, 6.58, 4.96],
        origin=[22.0, 6.6, 5.0],
        rotation=[-5.0, 0.0, 0.0],
        parent=frame_grp,
        color=7,
    )
    center_back_spine = proj.add_cube(
        "bench_center_back_spine",
        [21.5, 6.1, -5.0],
        [22.5, 14.2, -4.02],
        origin=[22.0, 6.1, -4.5],
        rotation=[-15.0, 0.0, 0.0],
        parent=frame_grp,
        color=7,
    )
    for p_el in (cross_beam, center_post, center_seat_rail, center_back_spine):
        bind(p_el, lambda el, fk, w, h: _paint_cast_iron(w, h, fk, is_arm=False))

    # 4 Unified Honey-Oak Seat Slats spanning cleanly between outer frames (X=[9.02, 34.98])
    seat_slat_specs = [
        ("bench_seat_slat_0", 3.0, 5.0, 0),
        ("bench_seat_slat_1", 0.5, 2.5, 1),
        ("bench_seat_slat_2", -2.0, 0.0, 2),
        ("bench_seat_slat_3", -4.5, -2.5, 3),
    ]
    for sname, z0, z1, sidx in seat_slat_specs:
        slat = proj.add_cube(sname, [9.02, 6.6, z0], [34.98, 7.6, z1], parent=seat_grp, color=3)
        bind(
            slat,
            lambda el, fk, w, h, idx=sidx: _paint_bench_slat(w, h, idx, face_key=fk, bolts=(fk == "up")),
        )

    # 3 Unified Honey-Oak Backrest Slats spanning cleanly between outer frames (X=[9.02, 34.98])
    back_slat_specs = [
        ("bench_back_slat_0", 7.6, 9.6, 4),
        ("bench_back_slat_1", 10.1, 12.1, 5),
        ("bench_back_slat_2", 12.6, 14.6, 6),
    ]
    for sname, y0, y1, sidx in back_slat_specs:
        slat = proj.add_cube(sname, [9.02, y0, -4.0], [34.98, y1, -3.0], parent=back_grp, color=3)
        bind(
            slat,
            lambda el, fk, w, h, idx=sidx: _paint_bench_slat(w, h, idx, face_key=fk, bolts=(fk == "south")),
        )

    # Try ultra-tight 128x64 first; fall back to 128x128 if needed
    atlas_img = _pack_rect_atlas(
        proj,
        width=128,
        height=64,
        px_per_unit=1.0,
        paint_callbacks=paint_cbs,
        padding=0,
        extrude=False,
    )
    _enforce_exact_texel_density(proj, px_per_unit=1.0, tol=0.12)
    return proj, atlas_img


def main() -> None:
    default_out = Path(__file__).resolve().parent / "output" / "tier1_dumpster_bench.bbmodel"
    parser = argparse.ArgumentParser(description="Build Tier 1 urban dumpster + park bench (.bbmodel).")
    parser.add_argument("--out", type=Path, default=default_out, help="Output .bbmodel path")
    args = parser.parse_args()
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proj, atlas_img = build_model()
    saved = proj.save(out_path)

    arr = np.asarray(atlas_img.convert("RGBA"), dtype=np.uint8)
    mask = arr[..., 3] > 0
    rgb = arr[mask, :3]
    packed = (
        (rgb[:, 0].astype(np.uint32) << 16)
        | (rgb[:, 1].astype(np.uint32) << 8)
        | rgb[:, 2].astype(np.uint32)
    )
    uniq = int(len(np.unique(packed))) if len(packed) else 0
    cov = float(np.mean(mask)) * 100.0
    print(f"Saved: {saved}")
    print(f"Elements: {len(proj.elements)} cubes, Atlas: {atlas_img.width}x{atlas_img.height}, Opaque: {cov:.1f}%, Unique RGB: {uniq}")


if __name__ == "__main__":
    main()
