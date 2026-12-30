"""Tier 4 Hero Hybrid Modular Veranda Gazebo Diorama (.bbmodel, profile='free') — iter2.

Refinements over iter1 addressing every critic defect:
- P0: AC condenser unit + steel L-brackets + copper drip pipe repositioned onto the
  exterior North face of brick_wall_north (un-occluded in P2, P5, C4, P6) and
  weathered stacked cardboard boxes pulled forward beside the BBQ apron (un-occluded
  in P1, P3, P6, P7, C2).
- P1: Lush multi-tone green planter foliage cutouts (#2D5224 -> #477A33 -> #6FA34B,
  binary alpha, 1 px gutter, solid leafy center — zero hollow donuts) plus tilted
  and horizontal crown spray cards so P6 Ortho Top reads full and lush.
- P1: Grounded, fuller warm-ivory side-tied curtains (opaque bottom hem flush on
  deck Y=2.0 via 1u gutter extension, post edge tucked flush to column shaft,
  warm cream-linen palette, smooth tie-back sweep aligned to column collar Y=18..20).
- P1: Warm ivory/alabaster dual-tier hip roof with subtle low-contrast panel seams,
  8 diagonal hip-ridge cap rails (4 lower + 4 upper), and a solid finial base cap
  covering the upper apex (zero dark pinhole dot in P6).
- P1: Clean low-frequency tonal variation on concrete/stucco (zero salt-and-pepper
  speckle noise), lengthwise streaked valley rust on corrugated awning, and atlas
  repacked with padding=1, extrude=True.
- P2: Rear/east brick wall relief (stone string-course band, mid-wall pilaster pier,
  exterior louver vent, hose bib pipe), 2-pixel socketed catenary string light bulbs
  (dark socket top + warm glowing bulb bottom), and wood end-grain on table slats
  clearing all shading_flat warnings.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

SKILL_ROOT = Path(__file__).resolve().parents[1]
SKILL_SCRIPTS = SKILL_ROOT / "scripts"
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from bbmodel_lib import BBCube, BBMesh, BBModelProject, FACE_NAMES
from pixelart_lib import (
    apply_baked_ao,
    bleed_transparent_rgb,
    brick_masonry,
    hue_shift_ramp,
    pack_project_uvs,
    painted_metal,
    weathered_wood_planks,
    wood_slat_palette,
)

# ---------------------------------------------------------------------------
# Layout Constants (integer BB units -> exact 1.0 px/u texel density)
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "output"
DEFAULT_MODEL_PATH = DEFAULT_OUT_DIR / "tier4_diorama_gazebo.bbmodel"

DECK_Y = 2.0
COL_POS = 27.0          # Gazebo column centers at (+-27, +-27)
EAVE_Y = 40.0           # Top of column capitals / bottom of perimeter beams
BEAM_TOP_Y = 43.0       # Top of perimeter fascia beams / lower roof eaves

# Palette anchors (warm ivory/alabaster architecture contrasting against warm sand)
PALETTE = {
    "ivory_stucco": "#E6E0D5",
    "stone_cap": "#CCC5B8",
    "concrete_deck": "#B8B2A6",
    "paver_stone": "#B0A99C",
    "steel_collar": "#7B848E",
    "dark_iron": "#30363F",
    "roof_ivory": "#E8E2D7",
    "roof_ridge": "#CFC7B9",
    "roof_soffit": "#A6A29B",
    "roof_trim": "#CFC8BC",
    "brick_base": "#9D4B37",
    "curtain_linen": "#E8E2D6",
    "curtain_tie": "#9B764A",
    "wood_espresso": "#4B3022",
    "wood_table": "#8C603D",
    "cushion_slate": "#313B49",
    "pillow_crimson": "#B3282E",
    "pillow_ochre": "#CFA048",
    "rug_crimson": "#941D26",
    "rug_gold": "#C9AD7F",
    "ac_white": "#E0DDD6",
    "ac_badge": "#2B5DA8",
    "copper_pipe": "#A86C45",
    "rust_steel": "#7C8791",
    "rust_orange": "#9E4E29",
    "cardboard": "#A67B52",
    "cardboard_tape": "#CCB386",
    "soil_dark": "#3E2C22",
    "cable_dark": "#23272E",
    "bulb_glow": "#FFE27A",
    "terracotta": "#B55B3F",
}


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------


def _cull_faces(cube: BBCube, face_names: Tuple[str, ...]) -> None:
    for fn in face_names:
        cube.faces[fn] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}


def _single_face_plane(
    proj: BBModelProject,
    name: str,
    from_pt: List[float],
    to_pt: List[float],
    visible_face: str,
    parent,
    *,
    alpha_cutout: bool = False,
    shade: bool = False,
    color: int = 0,
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    origin: Optional[List[float]] = None,
) -> BBCube:
    """Create a zero-thickness alpha-cutout plane with ONLY one face textured."""
    faces = {
        fn: (
            {"uv": [0.0, 0.0, 16.0, 16.0], "texture": 0}
            if fn == visible_face
            else {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
        )
        for fn in FACE_NAMES
    }
    return proj.add_cube(
        name,
        from_pt,
        to_pt,
        origin=origin,
        rotation=rotation,
        parent=parent,
        faces=faces,
        shade=shade,
        color=color,
        alpha_cutout=alpha_cutout,
        texture=0,
    )


def _add_flat_quad_mesh(
    proj: BBModelProject,
    name: str,
    x0: float,
    x1: float,
    y: float,
    z0: float,
    z1: float,
    parent,
    color: int = 0,
) -> BBMesh:
    """Single upward-facing horizontal quad mesh (zero degenerate-cube error)."""
    cx = 0.5 * (x0 + x1)
    cz = 0.5 * (z0 + z1)
    hx = 0.5 * (x1 - x0)
    hz = 0.5 * (z1 - z0)
    verts = [
        [-hx, 0.0, hz],
        [hx, 0.0, hz],
        [hx, 0.0, -hz],
        [-hx, 0.0, -hz],
    ]
    faces = [[0, 1, 2, 3]]
    return proj.add_mesh(
        name, verts, faces, origin=[cx, y, cz], parent=parent, color=color, texture=0, ensure_outward=False
    )


def _add_hip_ridge_cap(
    proj: BBModelProject,
    name: str,
    p_start: Tuple[float, float, float],
    p_end: Tuple[float, float, float],
    parent,
    *,
    half_width: float = 0.72,
    height_top: float = 0.65,
    height_bot: float = -0.18,
    color: int = 0,
) -> BBMesh:
    """Create a crisp triangular-section ridge cap beam flush along a diagonal hip edge.

    Vertex positions are computed directly in world space relative to the midpoint
    origin so there is zero Euler gimbal mismatch and zero Z-fighting against the
    roof slopes (edges tuck `height_bot` below the ridge line).
    """
    a = np.asarray(p_start, dtype=np.float64)
    b = np.asarray(p_end, dtype=np.float64)
    mid = 0.5 * (a + b)
    d = b - a
    d_len = float(np.linalg.norm(d))
    fwd = d / max(d_len, 1e-6)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    r_len = float(np.linalg.norm(right))
    if r_len < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= r_len
    up = np.cross(right, fwd)
    up /= max(float(np.linalg.norm(up)), 1e-6)

    # Local vertices around midpoint origin
    a_loc = a - mid
    b_loc = b - mid
    v0 = a_loc - right * half_width + up * height_bot   # start left
    v1 = a_loc + right * half_width + up * height_bot   # start right
    v2 = a_loc + up * height_top                        # start crest
    v3 = b_loc - right * half_width + up * height_bot   # end left
    v4 = b_loc + right * half_width + up * height_bot   # end right
    v5 = b_loc + up * height_top                        # end crest

    verts = [v.tolist() for v in (v0, v1, v2, v3, v4, v5)]
    # Outward CCW faces: two side bevel quads + eave corner end triangle
    faces = [
        [0, 3, 5, 2],  # left slope face
        [2, 5, 4, 1],  # right slope face
        [0, 2, 1],     # start (eave) end cap
    ]
    return proj.add_mesh(
        name,
        verts,
        faces,
        origin=[round(float(mid[0]), 4), round(float(mid[1]), 4), round(float(mid[2]), 4)],
        parent=parent,
        color=color,
        texture=0,
        ensure_outward=False,
    )


def _mesh_face_normal(mesh: BBMesh, fid: str) -> np.ndarray:
    vids = mesh.faces[fid]["vertices"]
    if len(vids) < 3:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    p0 = np.asarray(mesh.vertices[vids[0]], dtype=np.float64)
    n = np.zeros(3, dtype=np.float64)
    for i in range(1, len(vids) - 1):
        p1 = np.asarray(mesh.vertices[vids[i]], dtype=np.float64)
        p2 = np.asarray(mesh.vertices[vids[i + 1]], dtype=np.float64)
        n += np.cross(p1 - p0, p2 - p0)
    ln = float(np.linalg.norm(n))
    return n / ln if ln > 1e-9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _quantize_atlas_opaque(atlas_img: Image.Image, max_colors: int = 112) -> Image.Image:
    """Quantize ONLY opaque pixels to `max_colors` (no dither) while preserving binary alpha."""
    arr = np.asarray(atlas_img.convert("RGBA"), dtype=np.uint8).copy()
    alpha = arr[..., 3]
    opaque_mask = alpha >= 128
    alpha = np.where(opaque_mask, 255, 0).astype(np.uint8)
    arr[..., 3] = alpha

    if np.count_nonzero(opaque_mask) > 0:
        op_rgb = arr[..., :3][opaque_mask]
        n = op_rgb.shape[0]
        side = int(math.ceil(math.sqrt(n)))
        padded = np.zeros((side * side, 3), dtype=np.uint8)
        padded[:n] = op_rgb
        tmp = Image.fromarray(padded.reshape(side, side, 3), mode="RGB")
        q = tmp.quantize(colors=int(max_colors), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        q_rgb = np.asarray(q.convert("RGB"), dtype=np.uint8).reshape(-1, 3)[:n]
        arr[..., :3][opaque_mask] = q_rgb

    out = Image.fromarray(arr, mode="RGBA")
    return bleed_transparent_rgb(out, passes=2)


# ---------------------------------------------------------------------------
# Custom Procedural Tile Painters (Clean Low-Frequency, Crisp Pixel Art)
# ---------------------------------------------------------------------------


def _low_freq_field(w: int, h: int, seed: int, cell_px: int = 6) -> np.ndarray:
    """Smooth low-frequency value field in [-1, 1] with zero single-pixel salt-and-pepper noise."""
    rng = np.random.default_rng(seed)
    gw = max(2, int(math.ceil(w / max(2, cell_px))) + 1)
    gh = max(2, int(math.ceil(h / max(2, cell_px))) + 1)
    grid = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
    # Bilinear upsample via PIL for smooth broad tonal patches
    img = Image.fromarray(np.clip((grid * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8), mode="L")
    up = img.resize((w, h), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(up, dtype=np.float32) / 255.0
    return arr * 2.0 - 1.0


def _paint_clean_stucco(
    w: int,
    h: int,
    base_hex: str,
    seed: int = 0,
    *,
    cell_px: int = 6,
    ao_bottom: float = 0.14,
    ao_top: float = 0.06,
    ao_edges: float = 0.04,
    soft_banding: bool = True,
) -> Image.Image:
    """Clean serene architectural stucco/stone with ultra-subtle low-frequency tonal variation."""
    ramp = hue_shift_ramp(base_hex, 5)
    base = np.array(ramp[2], dtype=np.float32)
    # Tight gentle offsets around base so stucco reads serene & smooth (never camo-blotchy!)
    col_lo = np.clip(np.round(base + np.array([-10.0, -9.0, -8.0, 0.0])), 0, 255).astype(np.uint8)
    col_mid = np.clip(np.round(base), 0, 255).astype(np.uint8)
    col_hi = np.clip(np.round(base + np.array([9.0, 8.0, 6.0, 0.0])), 0, 255).astype(np.uint8)
    edge_hi = np.clip(np.round(base + np.array([15.0, 14.0, 11.0, 0.0])), 0, 255).astype(np.uint8)
    edge_lo = np.clip(np.round(base + np.array([-20.0, -19.0, -16.0, 0.0])), 0, 255).astype(np.uint8)

    if w <= 2 or h <= 2:
        arr = np.full((h, w, 4), col_mid, dtype=np.uint8)
        if h >= 2:
            arr[0, :] = col_hi
            arr[-1, :] = col_lo
        elif w >= 2:
            arr[:, 0] = col_hi
            arr[:, -1] = col_lo
        return Image.fromarray(arr, mode="RGBA")

    field = _low_freq_field(w, h, seed=seed, cell_px=cell_px)
    arr = np.full((h, w, 4), col_mid, dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            v = float(field[y, x])
            if soft_banding:
                if v > 0.36:
                    arr[y, x] = col_hi
                elif v < -0.38:
                    arr[y, x] = col_lo
            else:
                t = np.clip(v, -1.0, 1.0)
                col = base + (col_hi.astype(np.float32) - base) * t if t >= 0 else base + (col_lo.astype(np.float32) - base) * (-t)
                arr[y, x] = np.clip(np.round(col), 0, 255).astype(np.uint8)

    # Crisp subtle architectural edge bevels
    if w >= 4 and h >= 4:
        arr[0, :] = edge_hi
        arr[:, 0] = edge_hi
        arr[-1, :] = edge_lo
        arr[:, -1] = edge_lo

    img = Image.fromarray(arr, mode="RGBA")
    return apply_baked_ao(img, bottom=ao_bottom, top_highlight=ao_top, edges=ao_edges, stepped_ao=2)


def _paint_patio_deck(w: int, h: int, seed: int, seams: bool = True, is_main: bool = True) -> Image.Image:
    """Clean poured-concrete patio slabs with soft low-frequency variation & crisp expansion joints."""
    img = _paint_clean_stucco(
        w, h, PALETTE["concrete_deck"], seed=seed, cell_px=12, ao_bottom=0.04, ao_top=0.03, ao_edges=0.03
    )
    arr = np.asarray(img, dtype=np.uint8).copy()
    ramp = hue_shift_ramp(PALETTE["concrete_deck"], 5)
    base = np.array(ramp[2], dtype=np.float32)
    seam_col = np.clip(np.round(base + np.array([-46.0, -45.0, -40.0, 0.0])), 0, 255).astype(np.uint8)
    hi_col = np.clip(np.round(base + np.array([13.0, 12.0, 10.0, 0.0])), 0, 255).astype(np.uint8)
    edge_lo = np.clip(np.round(base + np.array([-18.0, -17.0, -14.0, 0.0])), 0, 255).astype(np.uint8)

    if seams and w >= 16 and h >= 16:
        xs = [w // 2] if is_main else []
        ys = [h // 2]
        for sx in xs:
            arr[:, sx] = seam_col
            if sx + 1 < w:
                arr[:, sx + 1] = hi_col
        for sy in ys:
            arr[sy, :] = seam_col
            if sy + 1 < h:
                arr[sy + 1, :] = hi_col

    arr[0, :] = hi_col
    arr[-1, :] = edge_lo
    arr[:, 0] = hi_col
    arr[:, -1] = edge_lo
    return Image.fromarray(arr, mode="RGBA")


def _paint_soil_bed(w: int, h: int, seed: int = 51) -> Image.Image:
    """Rich organic clumped dark potting soil (zero harsh 1 px salt-and-pepper noise)."""
    ramp = hue_shift_ramp(PALETTE["soil_dark"], 5)
    field = _low_freq_field(w, h, seed=seed, cell_px=3)
    arr = np.full((h, w, 4), ramp[2], dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            v = float(field[y, x])
            if v > 0.35:
                arr[y, x] = ramp[3]
            elif v < -0.32:
                arr[y, x] = ramp[0]
            elif v < -0.05:
                arr[y, x] = ramp[1]
    return Image.fromarray(arr, mode="RGBA")


def _paint_hip_roof_slope(w: int, h: int, seed: int = 0) -> Image.Image:
    """Warm sunlit alabaster/ivory canopy slope with subtle low-contrast standing-seam ribs."""
    # Warm architectural ivory ramp (balances cleanly vs warm sand ground)
    ramp = [
        (184, 179, 170, 255),  # warm eave shadow
        (206, 200, 191, 255),  # gentle rib / lower edge
        (222, 217, 208, 255),  # warm alabaster midtone
        (234, 229, 221, 255),  # sunlit upper slope
        (244, 240, 233, 255),  # soft warm ridge highlight
    ]
    arr = np.full((h, w, 4), ramp[2], dtype=np.uint8)

    for y in range(h):
        yf = y / max(1, h - 1)
        if yf < 0.22:
            base = ramp[4]
        elif yf < 0.58:
            base = ramp[3]
        elif yf < 0.88:
            base = ramp[2]
        else:
            base = ramp[1]
        arr[y, :] = base

    # Very subtle hairline standing seams spaced widely so oblique hip edges stay smooth
    if w >= 12:
        step = max(8, w // 5)
        for x in range(step, w - 2, step):
            arr[:, x] = ramp[1]
            if x + 1 < w:
                # Only 1-step highlight instead of stark white stripe
                arr[:, x + 1] = np.clip(arr[:, x + 1].astype(np.int16) + 5, 0, 255).astype(np.uint8)

    if h >= 3:
        arr[0, :] = ramp[4]
        arr[-1, :] = ramp[0]
    return Image.fromarray(arr, mode="RGBA")


def _paint_hip_roof_soffit(w: int, h: int) -> Image.Image:
    """Warm-neutral shaded underside soffit panel for dual-tier gazebo canopy."""
    ramp = [
        (126, 123, 118, 255),
        (146, 142, 136, 255),
        (164, 159, 152, 255),
        (180, 175, 167, 255),
    ]
    arr = np.full((h, w, 4), ramp[2], dtype=np.uint8)
    for y in range(h):
        yf = y / max(1, h - 1)
        arr[y, :] = ramp[1] if yf < 0.35 else (ramp[2] if yf < 0.80 else ramp[3])
    if w >= 10:
        step = max(8, w // 4)
        for x in range(step, w - 1, step):
            arr[:, x] = ramp[0]
    return Image.fromarray(arr, mode="RGBA")


def _paint_ridge_cap(w: int, h: int) -> Image.Image:
    """Warm taupe-ivory architectural hip-ridge cap trim with subtle segment variation."""
    ramp = [
        (158, 151, 140, 255),
        (180, 173, 162, 255),
        (202, 195, 184, 255),
        (220, 214, 204, 255),
    ]
    arr = np.full((h, w, 4), ramp[2], dtype=np.uint8)
    for x in range(w):
        if x % 8 == 0:
            arr[:, x] = ramp[1]
        elif x % 8 == 4:
            arr[:, x] = ramp[3]
    if h >= 2:
        arr[0, :] = ramp[3]
        arr[-1, :] = ramp[0]
    return Image.fromarray(arr, mode="RGBA")


def _paint_louver_collar(w: int, h: int) -> Image.Image:
    """Ventilated louvered collar panel between lower and upper gazebo roofs."""
    frame_ramp = hue_shift_ramp(PALETTE["ivory_stucco"], 5)
    slat_ramp = hue_shift_ramp("#3A4049", 5)
    arr = np.full((h, w, 4), slat_ramp[1], dtype=np.uint8)

    for y in range(h):
        if y == 0:
            arr[y, :] = frame_ramp[4]
        elif y == h - 1:
            arr[y, :] = frame_ramp[2]
        else:
            arr[y, :] = slat_ramp[0] if (y % 2 == 1) else slat_ramp[3]

    arr[:, 0] = frame_ramp[3]
    if w >= 2:
        arr[:, -1] = frame_ramp[2]
    if w >= 12:
        mid = w // 2
        arr[1 : h - 1, mid] = frame_ramp[2]
    return Image.fromarray(arr, mode="RGBA")


def _paint_streaked_corrugated_rust(w: int, h: int, seed: int = 81) -> Image.Image:
    """Vertical corrugated metal with lengthwise valley rust streaks."""
    rng = random.Random(seed)
    m_ramp = hue_shift_ramp(PALETTE["rust_steel"], 5)
    # Authentic rust streak ramp (deep oxide -> warm rust -> pale ochre weathering)
    r_deep = (104, 48, 26, 255)
    r_mid = (152, 74, 38, 255)
    r_light = (182, 108, 62, 255)

    arr = np.full((h, w, 4), m_ramp[2], dtype=np.uint8)
    # Crisp 4-px vertical corrugation ribs (shadow valley, mid, bright ridge, mid)
    for x in range(w):
        phase = x % 4
        col = m_ramp[0] if phase == 0 else (m_ramp[3] if phase == 2 else m_ramp[2])
        arr[:, x] = col

    if h < 3:
        # Thin side edge of corrugated sheet: subtle valley/ridge variation with light oxide flecks
        for x in range(w):
            phase = x % 4
            if phase == 0 and rng.random() < 0.7:
                arr[:, x] = r_mid
            elif phase == 2:
                arr[:, x] = m_ramp[3]
            elif rng.random() < 0.35:
                arr[:, x] = r_light
        return Image.fromarray(arr, mode="RGBA")

    # Lengthwise vertical streaks running down corrugation valleys (phase == 0 or 1 or 3)
    for x in range(w):
        phase = x % 4
        if phase == 0:
            # Valley: strong streaks from top and/or bottom drip edge
            if rng.random() < 0.85:
                top_len = min(h, rng.randint(max(2, h // 3), max(3, int(h * 0.78))))
                for y in range(top_len):
                    t = y / max(1, top_len - 1)
                    arr[y, x] = r_deep if t < 0.35 else (r_mid if t < 0.75 else r_light)
                    # Occasional 1 px feather into adjacent mid slope near upper seam
                    if x + 1 < w and t < 0.45 and rng.random() < 0.45:
                        arr[y, x + 1] = r_mid if t < 0.25 else r_light
            if rng.random() < 0.65:
                bot_len = min(h, rng.randint(2, max(3, h // 2)))
                for y in range(h - bot_len, h):
                    t = (h - 1 - y) / max(1, bot_len - 1)
                    arr[y, x] = r_deep if t < 0.30 else (r_mid if t < 0.72 else r_light)
        elif phase in (1, 3):
            # Side of rib: occasional thin rust drip
            if rng.random() < 0.38:
                ln = min(h, rng.randint(2, max(3, int(h * 0.52))))
                from_top = rng.random() < 0.65
                ys = range(ln) if from_top else range(h - ln, h)
                for i, y in enumerate(ys):
                    frac = i / max(1, ln - 1)
                    if frac < 0.7 or rng.random() < 0.5:
                        arr[y, x] = r_mid if frac < 0.45 else r_light
        else:
            # Ridge crest: mostly clean galvanized metal, tiny weathered tip at eave seam
            if h >= 3 and rng.random() < 0.55:
                arr[0, x] = r_mid
                if rng.random() < 0.45:
                    arr[h - 1, x] = r_light

    return apply_baked_ao(Image.fromarray(arr, mode="RGBA"), bottom=0.22, top_highlight=0.08, edges=0.06)


def _paint_warm_curtain(w: int, h: int, side: str = "left") -> Image.Image:
    """Warm sunlit cream-linen side-tied curtain (binary alpha, 1 px gutter all 4 borders).

    When the element spans `Y=1..41` (h=40) and extends `1u` into the post face,
    row `h-2` rests flush on deck `Y=2.0` and col `1` (or `w-2`) hugs the column
    shaft with zero floating gap! Tie-back band aligns strictly to collar `Y=18..20`.
    """
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    # Warm alabaster-cream linen ramp (zero cool blue-gray)
    cloth_ramp = [
        (168, 159, 146, 255),  # 0 deep warm fold shadow
        (190, 182, 170, 255),  # 1 mid-low pleat
        (212, 204, 192, 255),  # 2 warm linen midtone
        (228, 221, 210, 255),  # 3 sunlit cream
        (240, 235, 226, 255),  # 4 soft ivory crest
    ]
    tie_dark = (110, 81, 50, 255)
    tie_mid = (148, 114, 72, 255)
    tie_hi = (176, 140, 92, 255)

    # Tie-back band corresponds to world Y=18..20 when element spans Y=1..41 (top = Y=41, row 0)
    # row = 41 - Y - 0.5 -> Y=20 -> row 20, Y=18 -> row 22
    tie_y0 = max(2, int(round(h * (41.0 - 20.5) / 40.0)))
    tie_y1 = min(h - 3, int(round(h * (41.0 - 17.5) / 40.0)))
    tie_mid_y = 0.5 * (tie_y0 + tie_y1)

    max_span = max(4, w - 3)  # keep col 0 AND col w-1 strictly transparent

    for y in range(1, h - 1):
        # Compute graceful drape width in pixels measured inward from the post side
        if y <= tie_mid_y:
            # Upper section: fuller top header sweeping smoothly inward in a concave curve
            t = (y - 1) / max(1.0, tie_mid_y - 1.0)  # 0 at top -> 1 at tie
            # Smooth easing curve (wide top 14-15px -> snug waist 4px)
            ease = (1.0 - t) ** 1.45
            span = 4.0 + (max_span - 4.0) * ease
            # Keep top 2 rows generous and full
            if y <= 2:
                span = max_span
        else:
            # Lower section: gentle modest flare hugging column down flush to deck Y=2.0
            t = (y - tie_mid_y) / max(1.0, (h - 2) - tie_mid_y)  # 0 at tie -> 1 at deck hem
            span = 4.0 + 3.4 * (t ** 1.1)

        px_count = max(3, min(max_span, int(round(span))))
        is_tie_row = tie_y0 <= y <= tie_y1

        for i in range(px_count):
            # Map from post side outward
            x = (1 + i) if side == "left" else (w - 2 - i)
            u = i / max(1.0, px_count - 1.0)  # 0 at post -> 1 at free curved edge

            if is_tie_row:
                # Woven tie-back sash wrapping snugly around gathered cloth
                if y == tie_y0:
                    col = tie_hi if i % 2 == 0 else tie_mid
                elif y == tie_y1:
                    col = tie_dark
                else:
                    col = tie_mid if (i < px_count - 1) else tie_dark
            else:
                # Soft curved fabric pleat shading (gentle contrast, zero harsh zebra stripes)
                n_pleats = 3.0 if px_count >= 10 else 2.0
                wave = math.cos(u * n_pleats * math.pi * 2.0 + 0.35)
                # Slight shadow darkening right above/below tie-back and along outer hem edge
                dist_tie = abs(y - tie_mid_y)
                cinch_ao = -0.55 if dist_tie <= 2.2 else (-0.22 if dist_tie <= 4.0 else 0.0)
                edge_ao = -0.45 if (i == px_count - 1) else 0.0
                hem_ao = -0.35 if (y == h - 2) else (0.30 if y <= 2 else 0.0)
                # Subtle warmth gradient: sunlit slightly brighter along outer curve & upper bay
                top_glow = (1.0 - y / max(1.0, h - 1.0)) * 0.45
                score = 2.25 + wave * 0.85 + cinch_ao + edge_ao + hem_ao + top_glow
                idx = int(np.clip(round(score), 0, 4))
                col = cloth_ramp[idx]

            arr[y, x] = col

    # Guarantee strict 1 px transparent outer gutter & binary alpha
    arr[0, :, 3] = 0
    arr[-1, :, 3] = 0
    arr[:, 0, 3] = 0
    arr[:, -1, 3] = 0
    arr[arr[..., 3] < 255] = (0, 0, 0, 0)
    return Image.fromarray(arr, mode="RGBA")


def _paint_lush_foliage_sprite(w: int, h: int, seed: int = 101, variant: str = "upright") -> Image.Image:
    """Lush, rich multi-tone green foliage cutout (strict binary alpha, 1 px gutter, ZERO hollow holes)."""
    rng = random.Random(seed)
    # Rich authentic garden greens (vibrant sunlit highlights, zero beige/yellow blowout!)
    greens = [
        (36, 72, 28, 255),   # 0 deep interior leaf shadow
        (48, 92, 36, 255),   # 1 #305C24 rich shadow green
        (76, 134, 52, 255),  # 2 #4C8634 lush mid green
        (116, 174, 72, 255), # 3 #74AE48 sunlit leaf green
        (146, 200, 92, 255), # 4 bright sunlit leaf tip
    ]
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.52 if variant == "upright" else (h - 1) * 0.5

    # Paint solid connected overlapping leaf lobes inside a guaranteed 1 px gutter
    lobes: List[Tuple[float, float, float]] = []
    if variant == "upright":
        # Dense rounded bush crown sitting above the planter soil
        lobes = [
            (cx, cy + 0.8, min(w, h) * 0.28),           # solid core (guarantees zero hollow center!)
            (cx - 2.3, cy + 1.2, 2.2),                  # lower-left tuft
            (cx + 2.3, cy + 1.2, 2.2),                  # lower-right tuft
            (cx - 2.6, cy - 0.6, 2.1),                  # mid-left lobe
            (cx + 2.6, cy - 0.6, 2.1),                  # mid-right lobe
            (cx - 1.2, cy - 2.4, 2.1),                  # upper-left lobe
            (cx + 1.3, cy - 2.3, 2.1),                  # upper-right lobe
            (cx, cy - 3.0, 2.0),                        # apex crown tuft
            (cx, cy + 2.4, 2.1),                        # grounded stem/lower leaf base
        ]
    else:
        # Broad leafy star/rosette crown for horizontal/tilted top sprays (fills P6 Ortho Top!)
        lobes = [(cx, cy, min(w, h) * 0.27)]
        for k in range(6):
            ang = k * (math.pi / 3.0) + rng.uniform(-0.18, 0.18)
            rad_dist = min(w, h) * rng.uniform(0.24, 0.30)
            lobes.append((cx + math.cos(ang) * rad_dist, cy + math.sin(ang) * rad_dist, rng.uniform(1.9, 2.3)))

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            inside = False
            min_d = 99.0
            for lx, ly, lr in lobes:
                d = math.hypot(x - lx, y - ly)
                if d <= lr:
                    inside = True
                    min_d = min(min_d, d / max(0.5, lr))
            if not inside:
                continue
            # Shade by vertical light + crown height + subtle cluster noise (keeps crisp dark interior & bright tips!)
            dist_c = math.hypot(x - cx, y - cy) / max(1.0, min(w, h) * 0.45)
            up_light = (1.0 - y / max(1.0, h - 1.0)) * (0.95 if variant == "upright" else 0.45)
            score = 1.0 + up_light * 1.65 + (0.65 if dist_c > 0.52 else -0.35) + rng.uniform(-0.42, 0.42)
            idx = int(np.clip(round(score), 0, 4))
            arr[y, x] = greens[idx]

    # Enforce strict 1 px transparent outer gutter & binary alpha
    arr[0, :, 3] = 0
    arr[-1, :, 3] = 0
    arr[:, 0, 3] = 0
    arr[:, -1, 3] = 0
    arr[arr[..., 3] < 255] = (0, 0, 0, 0)
    return Image.fromarray(arr, mode="RGBA")


def _paint_woven_rug(w: int, h: int) -> Image.Image:
    """Crimson geometric patio rug with muted gold double border."""
    r_ramp = hue_shift_ramp(PALETTE["rug_crimson"], 5)
    g_ramp = hue_shift_ramp(PALETTE["rug_gold"], 4)
    arr = np.full((h, w, 4), r_ramp[2], dtype=np.uint8)

    rng = random.Random(42)
    for y in range(h):
        arr[y, :] = r_ramp[2] if (y % 3 != 0) else r_ramp[1]
        if 3 <= y < h - 3:
            x = 3
            while x < w - 4:
                ln = rng.randint(2, 6)
                if rng.random() < 0.42:
                    col = r_ramp[3] if rng.random() < 0.48 else r_ramp[1]
                    arr[y, x : min(w - 3, x + ln)] = col
                x += ln + rng.randint(1, 3)

    if w >= 8 and h >= 8:
        arr[0, :] = r_ramp[0]
        arr[-1, :] = r_ramp[0]
        arr[:, 0] = r_ramp[0]
        arr[:, -1] = r_ramp[0]

        arr[1, 1:-1] = g_ramp[2]
        arr[-2, 1:-1] = g_ramp[2]
        arr[1:-1, 1] = g_ramp[2]
        arr[1:-1, -2] = g_ramp[2]

        arr[2, 2:-2] = r_ramp[0]
        arr[-3, 2:-2] = r_ramp[0]
        arr[2:-2, 2] = r_ramp[0]
        arr[2:-2, -3] = r_ramp[0]

    cx, cy = w // 2, h // 2
    if w >= 18 and h >= 14:
        for dy in range(-3, 4):
            span = 5 - abs(dy)
            for dx in range(-span, span + 1):
                if abs(dx) == span or abs(dy) == 3:
                    arr[cy + dy, cx + dx] = g_ramp[1]
                elif (abs(dx) + abs(dy)) % 2 == 0:
                    arr[cy + dy, cx + dx] = r_ramp[3]
                else:
                    arr[cy + dy, cx + dx] = r_ramp[1]

    return Image.fromarray(arr, mode="RGBA")


def _paint_cushion(w: int, h: int, base_hex: str, is_top: bool = False) -> Image.Image:
    ramp = hue_shift_ramp(base_hex, 5)
    arr = np.full((h, w, 4), ramp[2] if not is_top else ramp[3], dtype=np.uint8)
    if h >= 2 and w >= 2:
        arr[0, :] = ramp[4]
        arr[-1, :] = ramp[0]
        arr[:, 0] = ramp[1]
        arr[:, -1] = ramp[1]
    elif h >= 2:
        arr[0, :] = ramp[4]
        arr[-1, :] = ramp[0]
    elif w >= 2:
        arr[:, 0] = ramp[4]
        arr[:, -1] = ramp[0]
    if w >= 6 and h >= 6:
        for bx in (w // 3, (2 * w) // 3):
            arr[h // 2, bx] = ramp[0]
    if min(w, h) == 2 and max(w, h) >= 4:
        arr[0, :] = (78, 92, 112, 255)
        arr[-1, :] = (24, 30, 42, 255)
    return Image.fromarray(arr, mode="RGBA")


def _paint_pillow(w: int, h: int, base_hex: str) -> Image.Image:
    ramp = hue_shift_ramp(base_hex, 5)
    arr = np.full((h, w, 4), ramp[2], dtype=np.uint8)
    if w >= 3 and h >= 3:
        arr[1 : h - 1, 1 : w - 1] = ramp[3]
        arr[0, :] = ramp[4]
        arr[-1, :] = ramp[0]
        arr[:, 0] = ramp[1]
        arr[:, -1] = ramp[1]
    return Image.fromarray(arr, mode="RGBA")


def _paint_table_slat_edge(w: int, h: int) -> Image.Image:
    """Honey-oak end/edge grain with crisp end bevels (eliminates shading_flat on 16x1 faces)."""
    dark = (96, 62, 36, 255)
    mid = (140, 96, 61, 255)
    hi = (168, 120, 80, 255)
    arr = np.full((h, w, 4), mid, dtype=np.uint8)
    for x in range(w):
        if x == 0 or x == w - 1:
            arr[:, x] = dark
        elif x % 4 == 1:
            arr[:, x] = hi
        elif x % 5 == 3:
            arr[:, x] = dark
    return Image.fromarray(arr, mode="RGBA")


def _paint_ac_front(w: int, h: int) -> Image.Image:
    """Wall-mounted AC condenser front (circular fan grille + louvers + badge)."""
    c_ramp = hue_shift_ramp(PALETTE["ac_white"], 5)
    g_ramp = hue_shift_ramp("#444E5A", 5)
    badge_col = hue_shift_ramp(PALETTE["ac_badge"], 4)[2]

    arr = np.full((h, w, 4), c_ramp[3], dtype=np.uint8)
    arr[0, :] = c_ramp[4]
    arr[-1, :] = c_ramp[1]
    arr[:, 0] = c_ramp[2]
    arr[:, -1] = c_ramp[1]

    cx = max(2, int(round(w * 0.36)))
    cy = h // 2
    r_out = max(2.0, min(w * 0.31, h * 0.39))
    r_in = max(0.9, r_out * 0.36)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            d = math.hypot(x - cx, y - cy)
            if d <= r_in:
                arr[y, x] = g_ramp[0]
            elif d <= r_out:
                arr[y, x] = g_ramp[1] if ((y + x) % 2 == 0) else g_ramp[3]

    if w >= 8 and h >= 5:
        arr[1, w - 2] = badge_col
        arr[2, w - 2] = badge_col
        for y in range(3, h - 1):
            arr[y, w - 2] = c_ramp[0] if (y % 2 == 0) else c_ramp[2]
        if w >= 10:
            arr[1, w - 3] = badge_col
            for y in range(3, h - 1):
                arr[y, w - 3] = c_ramp[1] if (y % 2 == 0) else c_ramp[3]
    return Image.fromarray(arr, mode="RGBA")


def _paint_utility_vent(w: int, h: int) -> Image.Image:
    """Dark-iron louvered exterior utility vent grille breaking up the East brick wall."""
    frame = (58, 65, 74, 255)
    slat_hi = (104, 114, 126, 255)
    slat_dark = (30, 34, 42, 255)
    arr = np.full((h, w, 4), frame, dtype=np.uint8)
    for y in range(1, h - 1):
        col = slat_dark if (y % 2 == 1) else slat_hi
        arr[y, 1 : w - 1] = col
    arr[0, :] = slat_hi
    arr[-1, :] = slat_dark
    return Image.fromarray(arr, mode="RGBA")


def _paint_ember_bed(w: int, h: int) -> Image.Image:
    rng = random.Random(77)
    ash = hue_shift_ramp("#2A2326", 4)
    arr = np.full((h, w, 4), ash[1], dtype=np.uint8)
    ember_cols = [
        (196, 68, 30, 255),
        (232, 118, 42, 255),
        (252, 198, 86, 255),
    ]
    for y in range(h):
        for x in range(w):
            dist = math.hypot(x - (w - 1) * 0.5, y - (h - 1) * 0.45)
            max_d = max(1.0, min(w, h) * 0.5)
            if dist < max_d * 0.72 and rng.random() < 0.65:
                if dist < max_d * 0.34 and rng.random() < 0.45:
                    arr[y, x] = ember_cols[2]
                elif rng.random() < 0.55:
                    arr[y, x] = ember_cols[1]
                else:
                    arr[y, x] = ember_cols[0]
            elif rng.random() < 0.30:
                arr[y, x] = ash[0] if rng.random() < 0.6 else ash[2]
    return Image.fromarray(arr, mode="RGBA")


def _paint_cardboard(w: int, h: int, is_top: bool = False, with_label: bool = False) -> Image.Image:
    ramp = hue_shift_ramp(PALETTE["cardboard"], 5)
    tape_ramp = hue_shift_ramp(PALETTE["cardboard_tape"], 4)
    field = _low_freq_field(w, h, seed=w * 31 + h * 17, cell_px=4)
    arr = np.full((h, w, 4), ramp[3] if is_top else ramp[2], dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            if field[y, x] > 0.42:
                arr[y, x] = ramp[3] if not is_top else ramp[4]
            elif field[y, x] < -0.42:
                arr[y, x] = ramp[1]

    if is_top:
        mid_y = h // 2
        arr[mid_y, :] = tape_ramp[2]
        if h >= 4:
            arr[mid_y - 1, :] = tape_ramp[1]
        arr[0, :] = ramp[4]
        arr[-1, :] = ramp[1]
        arr[:, 0] = ramp[1]
        arr[:, -1] = ramp[1]
    else:
        mid_x = w // 2
        if w >= 4:
            arr[0 : max(1, h // 2), mid_x] = tape_ramp[2]
        if with_label and w >= 6 and h >= 5:
            arr[h - 3 : h - 1, 1 : 4] = tape_ramp[3]
            arr[h - 2, 1] = ramp[0]
            arr[h - 2, 3] = ramp[0]
        arr = np.asarray(
            apply_baked_ao(Image.fromarray(arr, mode="RGBA"), bottom=0.18, top_highlight=0.06, edges=0.06, stepped_ao=2),
            dtype=np.uint8,
        )
    return Image.fromarray(arr, mode="RGBA")


def _paint_socketed_bulb(w: int, h: int, face_key: str) -> Image.Image:
    """2-pixel tall pendant string-light bulb: dark socket cap on top, warm glowing glass below."""
    sock_dark = (34, 39, 48, 255)
    sock_hi = (58, 66, 78, 255)
    bulb_core = (255, 232, 134, 255)
    bulb_warm = (242, 198, 92, 255)
    arr = np.full((h, w, 4), bulb_core, dtype=np.uint8)
    if face_key == "up":
        arr[:, :] = sock_dark
        if w >= 1:
            arr[0, 0] = sock_hi
    elif face_key == "down":
        arr[:, :] = bulb_core
    else:
        # Side faces: top row = dark socket cap, bottom row = warm glowing bulb
        if h >= 2:
            arr[0, :] = sock_dark
            arr[1:, :] = bulb_warm
            arr[-1, 0] = bulb_core
        else:
            arr[0, :] = bulb_core
    return Image.fromarray(arr, mode="RGBA")


# ---------------------------------------------------------------------------
# Build Function
# ---------------------------------------------------------------------------


def build_tier4(out_path: Optional[Path] = None) -> BBModelProject:
    proj = BBModelProject(name="tier4_diorama_gazebo", model_identifier="tier4_diorama_gazebo")

    # Top-level modular outliner groups
    g_shell = proj.add_group("structure_shell", origin=[0.0, 0.0, 0.0], color=0)
    g_roof = proj.add_group("roof_mesh", origin=[0.0, BEAM_TOP_Y, 0.0], color=1)
    g_drapery = proj.add_group("drapery_alpha", origin=[0.0, 0.0, 0.0], color=2)
    g_furniture = proj.add_group("props_furniture", origin=[0.0, DECK_Y, 0.0], color=3)
    g_weathering = proj.add_group("props_weathering", origin=[0.0, DECK_Y, 0.0], color=4)

    # -----------------------------------------------------------------------
    # 1. STRUCTURE SHELL — Deck plinth, columns, beams, knee braces, brick wing
    # -----------------------------------------------------------------------

    deck_main = proj.add_cube(
        "deck_main", [-32.0, 0.0, -32.0], [32.0, DECK_Y, 32.0], parent=g_shell, color=0
    )
    _cull_faces(deck_main, ("down",))

    deck_east = proj.add_cube(
        "deck_east_wing", [32.0, 0.0, -30.0], [56.0, DECK_Y, 20.0], parent=g_shell, color=0
    )
    _cull_faces(deck_east, ("down", "west"))

    for tag, x0, x1 in (("L", -16.0, -2.0), ("R", 2.0, 16.0)):
        paver = proj.add_cube(f"step_paver_{tag}", [x0, 0.0, 34.0], [x1, 1.0, 42.0], parent=g_shell, color=0)
        _cull_faces(paver, ("down",))

    # 4 Gazebo corner columns
    for tag, cx, cz in (
        ("NW", -COL_POS, -COL_POS),
        ("NE", COL_POS, -COL_POS),
        ("SW", -COL_POS, COL_POS),
        ("SE", COL_POS, COL_POS),
    ):
        base = proj.add_cube(
            f"col_base_{tag}", [cx - 3.0, DECK_Y, cz - 3.0], [cx + 3.0, DECK_Y + 2.0, cz + 3.0], parent=g_shell, color=0
        )
        _cull_faces(base, ("down",))

        shaft = proj.add_cube(
            f"col_shaft_{tag}", [cx - 2.0, DECK_Y + 2.0, cz - 2.0], [cx + 2.0, EAVE_Y - 2.0, cz + 2.0], parent=g_shell, color=0
        )
        _cull_faces(shaft, ("up", "down"))

        # Steel clamping collar aligned cleanly with curtain tie-back band (Y = 18..20)
        proj.add_cube(
            f"col_collar_{tag}", [cx - 2.5, 18.0, cz - 2.5], [cx + 2.5, 20.0, cz + 2.5], parent=g_shell, color=5
        )

        cap = proj.add_cube(
            f"col_cap_{tag}", [cx - 3.0, EAVE_Y - 2.0, cz - 3.0], [cx + 3.0, EAVE_Y, cz + 3.0], parent=g_shell, color=0
        )
        _cull_faces(cap, ("up",))

    # Top fascia perimeter beams (Y: [40, 43], zero overlap)
    proj.add_cube("beam_N", [-29.0, EAVE_Y, -29.0], [29.0, BEAM_TOP_Y, -25.0], parent=g_shell, color=0)
    proj.add_cube("beam_S", [-29.0, EAVE_Y, 25.0], [29.0, BEAM_TOP_Y, 29.0], parent=g_shell, color=0)
    b_e = proj.add_cube("beam_E", [25.0, EAVE_Y, -25.0], [29.0, BEAM_TOP_Y, 25.0], parent=g_shell, color=0)
    b_w = proj.add_cube("beam_W", [-29.0, EAVE_Y, -25.0], [-25.0, BEAM_TOP_Y, 25.0], parent=g_shell, color=0)
    _cull_faces(b_e, ("north", "south"))
    _cull_faces(b_w, ("north", "south"))

    # 8 Angled knee braces tucked into column-to-beam inner corners
    for tag, sx, sz in (("NW", -1, -1), ("NE", 1, -1), ("SW", -1, 1), ("SE", 1, 1)):
        bx = sx * 22.0
        bz = sz * COL_POS
        proj.add_cube(
            f"knee_brace_x_{tag}",
            [bx - 4.0, 36.0, bz - 1.0],
            [bx + 4.0, 38.0, bz + 1.0],
            origin=[bx, 37.0, bz],
            rotation=[0.0, 0.0, 45.0 if sx < 0 else -45.0],
            parent=g_shell,
            color=0,
        )
        bx2 = sx * COL_POS
        bz2 = sz * 22.0
        proj.add_cube(
            f"knee_brace_z_{tag}",
            [bx2 - 1.0, 36.0, bz2 - 4.0],
            [bx2 + 1.0, 38.0, bz2 + 4.0],
            origin=[bx2, 37.0, bz2],
            rotation=[-45.0 if sz < 0 else 45.0, 0.0, 0.0],
            parent=g_shell,
            color=0,
        )

    # L-Shaped dark-mortar brick courtyard wing wall (East side)
    wall_n = proj.add_cube("brick_wall_north", [33.0, DECK_Y, -28.0], [55.0, 30.0, -24.0], parent=g_shell, color=6)
    _cull_faces(wall_n, ("down", "up"))
    proj.add_cube("brick_wall_north_cap", [32.0, 30.0, -29.0], [56.0, 32.0, -23.0], parent=g_shell, color=0)

    wall_e = proj.add_cube("brick_wall_east", [51.0, DECK_Y, -24.0], [55.0, 16.0, 14.0], parent=g_shell, color=6)
    _cull_faces(wall_e, ("down", "up", "north", "south"))
    cap_e = proj.add_cube("brick_wall_east_cap", [50.0, 16.0, -24.0], [56.0, 18.0, 14.0], parent=g_shell, color=0)
    _cull_faces(cap_e, ("north", "south"))

    # Architectural relief on rear/east exterior brick walls (string-course band + mid pilaster pier)
    band_n = proj.add_cube("brick_stringcourse_N", [33.0, 8.0, -29.0], [55.0, 10.0, -28.0], parent=g_shell, color=0)
    _cull_faces(band_n, ("south",))
    band_e_n = proj.add_cube("brick_stringcourse_E_N", [55.0, 8.0, -24.0], [56.0, 10.0, -9.0], parent=g_shell, color=0)
    _cull_faces(band_e_n, ("west", "south"))
    band_e_s = proj.add_cube("brick_stringcourse_E_S", [55.0, 8.0, -4.0], [56.0, 10.0, 14.0], parent=g_shell, color=0)
    _cull_faces(band_e_s, ("west", "north", "south"))

    pilaster_e = proj.add_cube("brick_pilaster_E", [55.0, DECK_Y, -9.0], [57.0, 16.0, -4.0], parent=g_shell, color=6)
    _cull_faces(pilaster_e, ("down", "up", "west"))
    pil_cap = proj.add_cube("brick_pilaster_E_cap", [54.0, 16.0, -10.0], [57.0, 19.0, -3.0], parent=g_shell, color=0)
    _cull_faces(pil_cap, ("down",))

    pier_e = proj.add_cube("brick_pier_east_end", [50.0, DECK_Y, 14.0], [56.0, 19.0, 20.0], parent=g_shell, color=6)
    _cull_faces(pier_e, ("down", "up"))
    proj.add_cube("brick_pier_east_cap", [49.0, 19.0, 13.0], [57.0, 21.0, 21.0], parent=g_shell, color=0)

    # Recessed brick curb connector joining NE column to brick courtyard wall cleanly (0.05u reveals)
    curb_n = proj.add_cube("brick_curb_connector", [29.0, DECK_Y, -27.95], [33.0, 8.0, -24.05], parent=g_shell, color=6)
    _cull_faces(curb_n, ("down", "west", "east"))

    # -----------------------------------------------------------------------
    # 2. ROOF MESH — Dual-tier warm-ivory hip roof + ridge caps + rust awning
    # -----------------------------------------------------------------------

    # Main wide lower hip roof mesh
    proj.add_hip_roof(
        "gazebo_hip_roof_lower",
        width=58.0,
        depth=58.0,
        height=15.0,
        ridge_len=0.0,
        origin=[0.0, BEAM_TOP_Y, 0.0],
        overhang=5.0,
        axis="z",
        thickness=2.0,
        open_bottom=True,
        parent=g_roof,
        color=1,
    )

    # 4 Diagonal hip-ridge cap rails on lower roof (corner eaves -> louvered collar base)
    for tag, sx, sz in (("NW", -1, -1), ("NE", 1, -1), ("SW", -1, 1), ("SE", 1, 1)):
        _add_hip_ridge_cap(
            proj,
            f"roof_ridge_lower_{tag}",
            (sx * 33.9, 43.05, sz * 33.9),
            (sx * 11.0, 53.15, sz * 11.0),
            g_roof,
            half_width=0.72,
            height_top=0.68,
            height_bot=-0.20,
            color=0,
        )

    # 4 Subtle exposed corner fascia rafter brackets bridging beams directly into lower roof rim
    for tag, sx, sz in (("NW", -1, -1), ("NE", 1, -1), ("SW", -1, 1), ("SE", 1, 1)):
        x0, x1 = (sx * 29.0, sx * 33.9) if sx > 0 else (sx * 33.9, sx * 29.0)
        z0, z1 = (sz * 29.0, sz * 33.9) if sz > 0 else (sz * 33.9, sz * 29.0)
        rafter = proj.add_cube(
            f"roof_eave_rafter_{tag}",
            [x0, 41.0, z0],
            [x1, 43.0, z1],
            parent=g_roof,
            color=0,
        )
        _cull_faces(rafter, ("up",))

    # Raised louvered ventilation collar cube (22 x 5 x 22, Y: [53.0, 58.0])
    vent_collar = proj.add_cube("roof_vent_collar", [-11.0, 53.0, -11.0], [11.0, 58.0, 11.0], parent=g_roof, color=1)
    _cull_faces(vent_collar, ("up", "down"))

    # Crisp collar flashing cap inset 0.04u inside upper hip roof rim (0 Z-fighting, connected!)
    collar_cap = proj.add_cube("roof_collar_flash", [-13.96, 58.0, -13.96], [13.96, 59.0, 13.96], parent=g_roof, color=0)
    _cull_faces(collar_cap, ("up",))

    # Upper ventilated cap hip roof mesh
    proj.add_hip_roof(
        "gazebo_hip_roof_upper",
        width=22.0,
        depth=22.0,
        height=7.0,
        ridge_len=0.0,
        origin=[0.0, 59.0, 0.0],
        overhang=3.0,
        axis="z",
        thickness=1.0,
        open_bottom=True,
        parent=g_roof,
        color=1,
    )

    # 4 Diagonal hip-ridge cap rails on upper roof (corner eaves -> solid finial base cap)
    for tag, sx, sz in (("NW", -1, -1), ("NE", 1, -1), ("SW", -1, 1), ("SE", 1, 1)):
        _add_hip_ridge_cap(
            proj,
            f"roof_ridge_upper_{tag}",
            (sx * 13.95, 59.05, sz * 13.95),
            (sx * 1.6, 65.2, sz * 1.6),
            g_roof,
            half_width=0.62,
            height_top=0.58,
            height_bot=-0.18,
            color=0,
        )

    # Solid finial base cap covering upper apex cleanly (ZERO dark pinhole dot in P6!)
    proj.add_cube("roof_finial_base", [-2.0, 65.0, -2.0], [2.0, 66.0, 2.0], parent=g_roof, color=0)
    finial = proj.add_cube("roof_finial", [-1.0, 66.0, -1.0], [1.0, 68.0, 1.0], parent=g_roof, color=5)
    _cull_faces(finial, ("down",))

    # Corrugated rusted metal lean-to awning over the North brick wall (0.05u clear of brick west edge)
    proj.add_cube(
        "rust_awning_sheet",
        [33.05, 28.5, -24.0],
        [52.0, 29.5, -10.0],
        origin=[42.5, 29.0, -24.0],
        rotation=[14.0, 0.0, 0.0],
        parent=g_roof,
        color=7,
    )
    for tag, bx in (("L", 35.0), ("R", 49.0)):
        strut = proj.add_cube(
            f"rust_awning_strut_{tag}",
            [bx, 24.5, -24.0],
            [bx + 1.0, 25.5, -14.0],
            origin=[bx + 0.5, 25.0, -24.0],
            rotation=[-16.0, 0.0, 0.0],
            parent=g_roof,
            color=5,
        )
        _cull_faces(strut, ("north",))

    # -----------------------------------------------------------------------
    # 3. DRAPERY ALPHA — Grounded warm-ivory side-tied curtains at all 4 corners
    #    Vertical span [1.0, 41.0] (h=40): row 39 = transparent gutter hidden
    #    below deck Y=2.0 -> opaque hem rests FLUSH on deck Y=2.0!
    #    Post-side edge extends 1.0u past +-25.0 into shaft so col 1 hugs post!
    # -----------------------------------------------------------------------

    curt_y0, curt_y1 = 1.0, 41.0
    curt_w = 18.0

    _single_face_plane(proj, "curtain_S_left", [-26.0, curt_y0, 27.0], [-26.0 + curt_w, curt_y1, 27.0], "south", g_drapery, alpha_cutout=True, shade=False, color=2)
    _single_face_plane(proj, "curtain_S_right", [26.0 - curt_w, curt_y0, 27.0], [26.0, curt_y1, 27.0], "south", g_drapery, alpha_cutout=True, shade=False, color=2)
    _single_face_plane(proj, "curtain_N_left", [-26.0, curt_y0, -27.0], [-26.0 + curt_w, curt_y1, -27.0], "south", g_drapery, alpha_cutout=True, shade=False, color=2)
    _single_face_plane(proj, "curtain_N_right", [26.0 - curt_w, curt_y0, -27.0], [26.0, curt_y1, -27.0], "south", g_drapery, alpha_cutout=True, shade=False, color=2)
    _single_face_plane(proj, "curtain_W_south", [-27.0, curt_y0, 26.0 - curt_w], [-27.0, curt_y1, 26.0], "east", g_drapery, alpha_cutout=True, shade=False, color=2)
    _single_face_plane(proj, "curtain_W_north", [-27.0, curt_y0, -26.0], [-27.0, curt_y1, -26.0 + curt_w], "east", g_drapery, alpha_cutout=True, shade=False, color=2)
    _single_face_plane(proj, "curtain_E_south", [27.0, curt_y0, 26.0 - curt_w], [27.0, curt_y1, 26.0], "east", g_drapery, alpha_cutout=True, shade=False, color=2)
    _single_face_plane(proj, "curtain_E_north", [27.0, curt_y0, -26.0], [27.0, curt_y1, -26.0 + curt_w], "east", g_drapery, alpha_cutout=True, shade=False, color=2)

    # -----------------------------------------------------------------------
    # 4. PROPS FURNITURE — Rug, loveseat sofa, angled armchair, coffee table
    # -----------------------------------------------------------------------

    _add_flat_quad_mesh(proj, "patio_rug", -17.0, 17.0, DECK_Y + 0.08, -11.0, 15.0, g_furniture, color=3)

    # Patio Loveseat / Sofa facing +Z (South)
    g_sofa = proj.add_group("patio_sofa", origin=[0.0, DECK_Y, -11.0], parent=g_furniture, color=3)
    for tag, lx, lz in (("BL", -14.0, -17.0), ("BR", 12.0, -17.0), ("FL", -14.0, -7.0), ("FR", 12.0, -7.0)):
        leg = proj.add_cube(f"sofa_leg_{tag}", [lx, DECK_Y, lz], [lx + 2.0, 8.0, lz + 2.0], parent=g_sofa, color=3)
        cull = ["down", "up"]
        cull.append("south" if tag in ("BL", "BR") else "north")
        _cull_faces(leg, tuple(cull))
    sofa_rail = proj.add_cube("sofa_base_rail", [-14.0, 6.0, -15.0], [14.0, 8.0, -7.0], parent=g_sofa, color=3)
    _cull_faces(sofa_rail, ("up",))
    arm_l = proj.add_cube("sofa_arm_L", [-14.0, 8.0, -17.0], [-12.0, 12.0, -5.0], parent=g_sofa, color=3)
    arm_r = proj.add_cube("sofa_arm_R", [12.0, 8.0, -17.0], [14.0, 12.0, -5.0], parent=g_sofa, color=3)
    _cull_faces(arm_l, ("down",))
    _cull_faces(arm_r, ("down",))
    s_back = proj.add_cube("sofa_back_wood", [-12.0, 8.0, -17.0], [12.0, 15.0, -15.0], parent=g_sofa, color=3)
    _cull_faces(s_back, ("down", "east", "west"))
    sc_l = proj.add_cube("sofa_seat_cushion_L", [-12.0, 8.0, -15.0], [0.0, 10.0, -5.0], parent=g_sofa, color=3)
    sc_r = proj.add_cube("sofa_seat_cushion_R", [0.0, 8.0, -15.0], [12.0, 10.0, -5.0], parent=g_sofa, color=3)
    _cull_faces(sc_l, ("east", "west", "north", "down"))
    _cull_faces(sc_r, ("east", "west", "north", "down"))
    bc_l = proj.add_cube("sofa_back_cushion_L", [-12.0, 10.0, -15.0], [0.0, 16.0, -13.0], parent=g_sofa, color=3)
    bc_r = proj.add_cube("sofa_back_cushion_R", [0.0, 10.0, -15.0], [12.0, 16.0, -13.0], parent=g_sofa, color=3)
    _cull_faces(bc_l, ("east", "west", "north", "down"))
    _cull_faces(bc_r, ("east", "west", "north", "down"))
    proj.add_cube(
        "sofa_pillow_L", [-11.5, 10.0, -12.5], [-6.5, 15.0, -10.5],
        origin=[-9.0, 12.5, -11.5], rotation=[-14.0, 22.0, -8.0], parent=g_sofa, color=3
    )
    proj.add_cube(
        "sofa_pillow_R", [6.5, 10.0, -12.5], [11.5, 15.0, -10.5],
        origin=[9.0, 12.5, -11.5], rotation=[-14.0, -20.0, 8.0], parent=g_sofa, color=3
    )

    # Matching Patio Armchair (West side, gently angled -24 deg toward rug & viewer)
    g_chair = proj.add_group("patio_armchair", origin=[-15.0, DECK_Y, 6.0], rotation=[0.0, -24.0, 0.0], parent=g_furniture, color=3)
    for tag, lx, lz in (("BL", -21.0, 0.0), ("BR", -21.0, 10.0), ("FL", -11.0, 0.0), ("FR", -11.0, 10.0)):
        leg = proj.add_cube(f"chair_leg_{tag}", [lx, DECK_Y, lz], [lx + 2.0, 8.0, lz + 2.0], parent=g_chair, color=3)
        cull = ["down", "up", "east" if tag in ("BL", "BR") else "west"]
        _cull_faces(leg, tuple(cull))
    c_rail = proj.add_cube("chair_base_rail", [-19.0, 6.0, 0.0], [-11.0, 8.0, 12.0], parent=g_chair, color=3)
    _cull_faces(c_rail, ("up",))
    c_arm_l = proj.add_cube("chair_arm_L", [-21.0, 8.0, 0.0], [-9.0, 12.0, 2.0], parent=g_chair, color=3)
    c_arm_r = proj.add_cube("chair_arm_R", [-21.0, 8.0, 10.0], [-9.0, 12.0, 12.0], parent=g_chair, color=3)
    _cull_faces(c_arm_l, ("down",))
    _cull_faces(c_arm_r, ("down",))
    c_back = proj.add_cube("chair_back_wood", [-21.0, 8.0, 2.0], [-19.0, 15.0, 10.0], parent=g_chair, color=3)
    _cull_faces(c_back, ("down", "north", "south"))
    cc_seat = proj.add_cube("chair_seat_cushion", [-19.0, 8.0, 2.0], [-9.0, 10.0, 10.0], parent=g_chair, color=3)
    _cull_faces(cc_seat, ("down", "north", "south", "west"))
    cc_back = proj.add_cube("chair_back_cushion", [-19.0, 10.0, 2.0], [-17.0, 16.0, 10.0], parent=g_chair, color=3)
    _cull_faces(cc_back, ("down", "north", "south", "west"))
    proj.add_cube(
        "chair_pillow_ochre", [-16.5, 10.0, 3.5], [-14.5, 14.5, 8.5],
        origin=[-15.5, 12.25, 6.0], rotation=[6.0, 14.0, -16.0], parent=g_chair, color=3
    )

    # Low Slatted Honey-Oak Coffee Table
    g_table = proj.add_group("patio_coffee_table", origin=[1.0, DECK_Y, 4.0], parent=g_furniture, color=3)
    for tag, lx, lz in (("BL", -6.0, 0.0), ("BR", 6.0, 0.0), ("FL", -6.0, 6.0), ("FR", 6.0, 6.0)):
        leg = proj.add_cube(f"table_leg_{tag}", [lx, DECK_Y, lz], [lx + 2.0, 7.0, lz + 2.0], parent=g_table, color=3)
        _cull_faces(leg, ("down", "up"))
    t_shelf = proj.add_cube("table_shelf", [-4.0, 4.0, 1.0], [6.0, 5.0, 7.0], parent=g_table, color=3)
    _cull_faces(t_shelf, ("west", "east"))
    for i, sz in enumerate((0.0, 3.0, 6.0)):
        proj.add_cube(f"table_slat_{i}", [-7.0, 7.0, sz], [9.0, 8.0, sz + 2.0], parent=g_table, color=3)
    tray = proj.add_cube("table_tray", [-4.0, 8.0, 2.0], [1.0, 9.0, 6.0], parent=g_table, color=5)
    _cull_faces(tray, ("down",))
    mug = proj.add_cube("table_mug", [3.0, 8.0, 3.0], [5.0, 10.0, 5.0], parent=g_table, color=6)
    _cull_faces(mug, ("down",))

    # -----------------------------------------------------------------------
    # 5. PROPS WEATHERING — Brick BBQ, exterior AC unit + louver vent,
    #    foreground cardboard boxes, socketed string lights, lush planters
    # -----------------------------------------------------------------------

    # 5A. Stepped Brick BBQ / Outdoor Hearth (dark mortar #2F221F)
    # Shifted slightly North (Z: [-10, 2]) to open the sunny front apron for cardboard boxes!
    g_bbq = proj.add_group("brick_bbq_hearth", origin=[45.0, DECK_Y, -4.0], parent=g_weathering, color=6)
    bbq_base = proj.add_cube("bbq_base", [40.0, DECK_Y, -10.0], [51.0, 14.0, 2.0], parent=g_bbq, color=6)
    _cull_faces(bbq_base, ("down", "up", "east"))
    ledge = proj.add_cube("bbq_hearth_ledge", [39.0, 14.0, -11.0], [51.0, 15.0, 3.0], parent=g_bbq, color=0)
    _cull_faces(ledge, ("east",))

    bbq_wing = proj.add_cube("bbq_prep_base", [34.0, DECK_Y, -9.0], [40.0, 13.0, 1.0], parent=g_bbq, color=6)
    _cull_faces(bbq_wing, ("down", "east", "up"))
    bbq_counter = proj.add_cube("bbq_prep_counter", [33.0, 13.0, -10.0], [39.0, 14.0, 2.0], parent=g_bbq, color=0)
    _cull_faces(bbq_counter, ("east",))

    f_back = proj.add_cube("bbq_fire_back", [40.0, 15.0, -10.0], [51.0, 21.0, -7.0], parent=g_bbq, color=6)
    _cull_faces(f_back, ("down", "up", "east"))
    fc_l = proj.add_cube("bbq_fire_cheek_L", [40.0, 15.0, -7.0], [42.0, 21.0, 2.0], parent=g_bbq, color=6)
    fc_r = proj.add_cube("bbq_fire_cheek_R", [49.0, 15.0, -7.0], [51.0, 21.0, 2.0], parent=g_bbq, color=6)
    _cull_faces(fc_l, ("down", "up", "north"))
    _cull_faces(fc_r, ("down", "up", "north", "east"))
    ember = proj.add_cube("bbq_ember_bed", [42.0, 15.0, -7.0], [49.0, 16.0, 1.0], parent=g_bbq, color=6)
    _cull_faces(ember, ("down", "west", "east", "north"))
    for i, gx in enumerate((42.5, 45.0, 47.5)):
        gbar = proj.add_cube(f"bbq_grate_bar_{i}", [gx, 18.0, -7.0], [gx + 1.0, 19.0, 1.0], parent=g_bbq, color=5)
        _cull_faces(gbar, ("north",))
    lintel = proj.add_cube("bbq_lintel", [40.0, 21.0, -7.0], [51.0, 24.0, 2.0], parent=g_bbq, color=6)
    lintel_b = proj.add_cube("bbq_lintel_back", [40.0, 21.0, -10.0], [51.0, 24.0, -7.0], parent=g_bbq, color=6)
    _cull_faces(lintel, ("north", "east"))
    _cull_faces(lintel_b, ("down", "south", "east"))
    hood1 = proj.add_cube("bbq_hood_step1", [41.0, 24.0, -9.0], [50.0, 28.0, 0.0], parent=g_bbq, color=6)
    _cull_faces(hood1, ("down",))
    hood2 = proj.add_cube("bbq_hood_step2", [42.0, 28.0, -8.0], [49.0, 32.0, -2.0], parent=g_bbq, color=6)
    _cull_faces(hood2, ("down",))
    stack = proj.add_cube("bbq_chimney_stack", [43.0, 32.0, -8.0], [48.0, 37.0, -3.0], parent=g_bbq, color=6)
    _cull_faces(stack, ("down",))
    cap = proj.add_cube("bbq_chimney_cap", [42.0, 37.0, -9.0], [49.0, 38.0, -2.0], parent=g_bbq, color=0)
    _cull_faces(cap, ("down",))

    # 5B. Wall-Mounted AC Condenser Unit on EXTERIOR NORTH face of brick_wall_north (Z=-28)
    # Un-occluded hero storytelling prop visible in P2 (3/4 Rear-Right), P5 (Back), C4 (Rear)!
    g_ac = proj.add_group("ac_condenser_unit", origin=[42.0, 19.5, -31.0], parent=g_weathering, color=5)
    ac_cab = proj.add_cube("ac_cabinet", [37.0, 16.0, -34.0], [47.0, 23.0, -29.0], parent=g_ac, color=5)
    _cull_faces(ac_cab, ("south",))
    for tag, bx in (("L", 38.0), ("R", 45.0)):
        bv = proj.add_cube(f"ac_bracket_v_{tag}", [bx, 13.0, -29.0], [bx + 1.0, 15.0, -28.0], parent=g_ac, color=5)
        _cull_faces(bv, ("south", "up", "down"))
        bh = proj.add_cube(f"ac_bracket_h_{tag}", [bx, 15.0, -34.0], [bx + 1.0, 16.0, -28.0], parent=g_ac, color=5)
        _cull_faces(bh, ("south", "up"))
        st = proj.add_cube(f"ac_standoff_{tag}", [bx, 21.0, -29.0], [bx + 1.0, 22.0, -28.0], parent=g_ac, color=5)
        _cull_faces(st, ("south", "north"))
    # Copper conduit running from East side of AC cabinet clear of string-course band down onto deck wing
    p_stub = proj.add_cube("ac_pipe_stub", [47.0, 18.0, -30.0], [49.0, 19.0, -28.0], parent=g_ac, color=6)
    _cull_faces(p_stub, ("south", "west"))
    p_vert = proj.add_cube("ac_pipe_vert", [48.0, DECK_Y, -30.0], [49.0, 18.0, -29.0], parent=g_ac, color=6)
    _cull_faces(p_vert, ("south", "down", "up"))

    # Exterior East-wall louvered utility vent & copper pipe bib (breaks up flat East wall in P2/C4)
    g_vent = proj.add_group("exterior_utility_vent", origin=[55.5, 13.0, 4.0], parent=g_weathering, color=5)
    vent_box = proj.add_cube("utility_vent_E", [55.0, 11.0, 0.0], [56.0, 15.0, 8.0], parent=g_vent, color=5)
    _cull_faces(vent_box, ("west",))
    hose_pipe = proj.add_cube("utility_pipe_E", [55.0, DECK_Y, -16.0], [56.0, 8.0, -15.0], parent=g_vent, color=6)
    _cull_faces(hose_pipe, ("west", "down", "up"))
    hose_stub = proj.add_cube("utility_spigot_E", [56.0, 6.0, -16.0], [57.0, 7.0, -15.0], parent=g_vent, color=5)
    _cull_faces(hose_stub, ("west",))

    # 5C. Weathered Stacked Cardboard Boxes pulled forward into the sunny front-east apron
    # Un-occluded in P1 (3/4 Front-Left), P3 (Front), P6 (Top), P7 (Viewport), C2 (Lower Front)!
    g_boxes = proj.add_group("cardboard_boxes", origin=[41.0, DECK_Y, 12.0], parent=g_weathering, color=3)
    box1 = proj.add_cube("cardboard_box_base", [35.0, DECK_Y, 9.0], [42.0, 8.0, 15.0], parent=g_boxes, color=3)
    _cull_faces(box1, ("down",))
    box2 = proj.add_cube(
        "cardboard_box_top", [36.0, 8.0, 10.0], [41.0, 12.0, 15.0],
        origin=[38.5, 10.0, 12.5], rotation=[0.0, 14.0, 0.0], parent=g_boxes, color=3
    )
    _cull_faces(box2, ("down",))
    box3 = proj.add_cube("cardboard_box_side", [42.5, DECK_Y, 10.0], [46.5, 7.0, 14.0], parent=g_boxes, color=3)
    _cull_faces(box3, ("down",))

    # 5D. Catenary String Lights with anti-Z-fighting odd segment offset & socketed 1x2x1 pendant bulbs
    g_lights = proj.add_group("catenary_string_lights", origin=[0.0, 39.5, 0.0], parent=g_weathering, color=4)
    string_specs = (
        ("front", (-25.0, 39.5, 25.0), (25.0, 39.5, 25.0), 5.0),
        ("west", (-25.0, 39.5, -25.0), (-25.0, 39.5, 25.0), 4.5),
        ("east", (25.0, 39.5, -25.0), (25.0, 39.5, 25.0), 4.5),
    )
    denom = 1.0 - math.cosh(1.2)
    for stag, p0, p1, sag in string_specs:
        wgrp = proj.add_catenary_wire(
            f"light_wire_{stag}", p0, p1, sag=sag, segments=8, thickness=0.5,
            parent=g_lights, color=5, texture=0,
        )
        for seg_idx, ch_uuid in enumerate(wgrp.children):
            seg_el = proj.get_element(ch_uuid)
            if seg_idx % 2 == 1 and isinstance(seg_el, BBCube):
                seg_el.from_pt[0] += 0.015
                seg_el.to_pt[0] -= 0.015
                seg_el.from_pt[1] += 0.015
                seg_el.to_pt[1] -= 0.015

        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        for bi in range(1, 6):
            u = bi / 6.0
            pt = a * (1.0 - u) + b * u
            sag_factor = (math.cosh(1.2 * (2.0 * u - 1.0)) - math.cosh(1.2)) / denom
            by = float(pt[1] - sag * sag_factor)
            bx, bz = float(pt[0]), float(pt[2])
            # 1x2x1 pendant bulb: top pixel row = dark socket cap, bottom row = warm glowing bulb
            proj.add_cube(
                f"light_bulb_{stag}_{bi}",
                [bx - 0.5, by - 2.35, bz - 0.5],
                [bx + 0.5, by - 0.35, bz + 0.5],
                parent=g_lights, color=4, shade=False,
            )

    # 5E. Two Cast-Stone Planter Boxes w/ Lush Multi-Tone Cutout Sprays + Tilted/Top Crown Cards
    g_planters = proj.add_group("planter_boxes", origin=[0.0, 0.0, 37.0], parent=g_weathering, color=2)
    for tag, px_center in (("L", -26.0), ("R", 26.0)):
        body = proj.add_cube(
            f"planter_body_{tag}", [px_center - 5.0, 0.0, 33.0], [px_center + 5.0, 8.0, 41.0],
            parent=g_planters, color=0
        )
        _cull_faces(body, ("down", "up"))
        rim = proj.add_cube(
            f"planter_rim_{tag}", [px_center - 6.0, 8.0, 32.0], [px_center + 6.0, 10.0, 42.0],
            parent=g_planters, color=0
        )
        _cull_faces(rim, ("down",))
        _add_flat_quad_mesh(proj, f"planter_soil_{tag}", px_center - 5.0, px_center + 5.0, 10.06, 33.0, 41.0, g_planters, color=6)

        y_base = 9.5
        # 4 upright crossed lush foliage planes
        for fi, yaw in enumerate((12.0 if tag == "L" else -10.0, 58.0 if tag == "L" else 48.0, 102.0 if tag == "L" else 96.0, 145.0 if tag == "L" else 138.0)):
            _single_face_plane(
                proj, f"planter_foliage_{tag}_{fi}",
                [px_center - 6.0, y_base, 37.0], [px_center + 6.0, y_base + 12.0, 37.0],
                "south", g_planters, alpha_cutout=True, shade=False, color=2,
                origin=[px_center, y_base + 6.0, 37.0], rotation=(0.0, yaw, 0.0),
            )
        # 2 angled tilted crown cards + 1 horizontal crown cap -> FULL lush green in P6 Ortho Top!
        for ti, (pitch, yaw) in enumerate(((56.0, 22.0 if tag == "L" else -18.0), (58.0, 112.0 if tag == "L" else 74.0))):
            _single_face_plane(
                proj, f"planter_crown_tilt_{tag}_{ti}",
                [px_center - 6.0, 11.2, 37.0], [px_center + 6.0, 23.2, 37.0],
                "south", g_planters, alpha_cutout=True, shade=False, color=2,
                origin=[px_center, 16.0, 37.0], rotation=(pitch, yaw, 0.0),
            )
        _single_face_plane(
            proj, f"planter_crown_top_{tag}",
            [px_center - 6.0, 15.6, 31.0], [px_center + 6.0, 15.6, 43.0],
            "up", g_planters, alpha_cutout=True, shade=False, color=2,
            origin=[px_center, 15.6, 37.0], rotation=(0.0, 18.0 if tag == "L" else -22.0, 0.0),
        )

    # -----------------------------------------------------------------------
    # Texel-Density-Locked UV Packing with Smart Sharing, padding=1, extrude=True
    # -----------------------------------------------------------------------

    def share_key(elem, face_key: str):
        nm = elem.name
        if isinstance(elem, BBMesh):
            if nm.startswith("gazebo_hip_roof_"):
                nrm = _mesh_face_normal(elem, face_key)
                if nrm[1] < -0.25:
                    return "roof_soffit"
                if abs(nrm[1]) < 0.25:
                    return "roof_fascia"
                return f"roof_slope_{nm[-5:]}"
            if nm.startswith("roof_ridge_lower_"):
                return "roof_ridge_lower_face" if face_key != "f2" else "roof_ridge_end"
            if nm.startswith("roof_ridge_upper_"):
                return "roof_ridge_upper_face" if face_key != "f2" else "roof_ridge_end"
            if nm.startswith("planter_soil_"):
                return "soil_bed"
            return None

        if nm.startswith("curtain_"):
            if nm in ("curtain_S_left", "curtain_N_left", "curtain_W_south", "curtain_E_south"):
                return "curtain_tied_left"
            return "curtain_tied_right"
        if nm.startswith("planter_foliage_"):
            return "foliage_upright_a" if (nm.endswith("_0") or nm.endswith("_2")) else "foliage_upright_b"
        if nm.startswith("planter_crown_"):
            return "foliage_crown_a" if nm.endswith("_0") or nm.endswith("_L") else "foliage_crown_b"
        if nm.startswith("col_base_") or nm.startswith("col_cap_"):
            return "stone_trim_face"
        if nm.startswith("col_shaft_"):
            return "col_shaft_stucco"
        if nm.startswith("col_collar_") or nm == "roof_finial":
            return "steel_collar"
        if nm.startswith("knee_brace_") or nm.startswith("roof_eave_rafter_") or nm in ("roof_collar_flash", "roof_finial_base"):
            return "ivory_trim"
        if nm in ("beam_N", "beam_S", "beam_E", "beam_W"):
            return "ivory_beam"
        if nm.startswith("deck_") and face_key != "up":
            return "deck_side"
        if nm.startswith("step_paver_"):
            return "paver_top" if face_key == "up" else "paver_side"
        if nm.startswith("planter_body_") or nm.startswith("planter_rim_"):
            return "planter_stone"
        if nm.startswith("brick_wall_north_cap") or nm.startswith("brick_wall_east_cap") or nm.startswith("brick_pier_east_cap") or nm.startswith("brick_pilaster_E_cap") or nm.startswith("brick_stringcourse_") or nm in ("bbq_hearth_ledge", "bbq_prep_counter", "bbq_chimney_cap"):
            return "stone_cap"
        if nm.startswith("brick_") or (nm.startswith("bbq_") and nm not in ("bbq_ember_bed", "bbq_hearth_ledge", "bbq_prep_counter", "bbq_chimney_cap") and not nm.startswith("bbq_grate_bar_")):
            return "dark_brick"
        if nm.startswith("bbq_grate_bar_") or nm.startswith("rust_awning_strut_") or nm.startswith("ac_bracket_") or nm.startswith("ac_standoff_") or nm == "utility_spigot_E":
            return "dark_iron"
        if nm.startswith("rust_awning_sheet"):
            return "rust_corrugated"
        if nm.startswith("ac_pipe_") or nm == "utility_pipe_E":
            return "copper_pipe"
        if nm == "roof_vent_collar":
            return "louver_collar"
        if nm.startswith("light_wire_"):
            return "wire_dark"
        if nm.startswith("light_bulb_"):
            return f"bulb_glow_{face_key if face_key in ('up', 'down') else 'side'}"
        if nm.startswith("sofa_leg_") or nm.startswith("chair_leg_") or nm.startswith("table_leg_") or nm in ("sofa_base_rail", "sofa_arm_L", "sofa_arm_R", "sofa_back_wood", "chair_base_rail", "chair_arm_L", "chair_arm_R", "chair_back_wood"):
            return "wood_espresso"
        if nm.startswith("sofa_seat_cushion_") or nm.startswith("sofa_back_cushion_") or nm in ("chair_seat_cushion", "chair_back_cushion"):
            return "cushion_slate_top" if face_key == "up" else "cushion_slate_side"
        if nm.startswith("sofa_pillow_"):
            return "pillow_crimson"
        if nm == "chair_pillow_ochre":
            return "pillow_ochre"
        if nm.startswith("table_slat_"):
            if face_key in ("north", "south"):
                return "wood_table_edge"
            return "wood_table_oak"
        if nm == "table_shelf":
            return "wood_table_oak"
        if nm.startswith("cardboard_box_"):
            if face_key == "up":
                return "cardboard_top"
            return "cardboard_side_label" if face_key == "south" else "cardboard_side"
        if nm == "ac_cabinet":
            return "ac_face_north" if face_key == "north" else "ac_housing"
        if nm == "utility_vent_E":
            return "utility_vent_grille" if face_key == "east" else "dark_iron"
        return None

    def paint(elem, face_key: str, w_px: int, h_px: int) -> Optional[Image.Image]:
        nm = elem.name
        seed = abs(hash((nm, face_key))) % 10000

        if isinstance(elem, BBMesh):
            if nm.startswith("gazebo_hip_roof_"):
                nrm = _mesh_face_normal(elem, face_key)
                if nrm[1] < -0.25:
                    return _paint_hip_roof_soffit(w_px, h_px)
                if abs(nrm[1]) < 0.25:
                    return _paint_clean_stucco(w_px, h_px, PALETTE["roof_trim"], seed=seed, cell_px=6, ao_bottom=0.10)
                return _paint_hip_roof_slope(w_px, h_px, seed=11 if "lower" in nm else 23)
            if nm.startswith("roof_ridge_"):
                return _paint_ridge_cap(w_px, h_px)
            if nm == "patio_rug":
                return _paint_woven_rug(w_px, h_px)
            if nm.startswith("planter_soil_"):
                return _paint_soil_bed(w_px, h_px, seed=51)

        if nm == "deck_main":
            if face_key == "up":
                return _paint_patio_deck(w_px, h_px, seed=10, seams=True, is_main=True)
            return _paint_clean_stucco(w_px, h_px, PALETTE["paver_stone"], seed=12, cell_px=8, ao_bottom=0.18)
        if nm == "deck_east_wing":
            if face_key == "up":
                return _paint_patio_deck(w_px, h_px, seed=20, seams=True, is_main=False)
            return _paint_clean_stucco(w_px, h_px, PALETTE["paver_stone"], seed=22, cell_px=8, ao_bottom=0.18)
        if nm.startswith("step_paver_"):
            return _paint_clean_stucco(w_px, h_px, PALETTE["paver_stone"], seed=30, cell_px=6, ao_bottom=0.12)

        if nm.startswith("col_shaft_") or nm.startswith("beam_") or nm.startswith("knee_brace_") or nm.startswith("roof_eave_rafter_") or nm in ("roof_collar_flash", "roof_finial_base"):
            return _paint_clean_stucco(w_px, h_px, PALETTE["ivory_stucco"], seed=40, cell_px=6, ao_bottom=0.14)
        if nm.startswith("col_base_") or nm.startswith("col_cap_") or nm.startswith("planter_body_") or nm.startswith("planter_rim_"):
            return _paint_clean_stucco(w_px, h_px, PALETTE["stone_cap"], seed=44, cell_px=5, ao_bottom=0.18)

        if nm.startswith("planter_foliage_"):
            f_seed = 101 if (nm.endswith("_0") or nm.endswith("_2")) else 207
            return _paint_lush_foliage_sprite(w_px, h_px, seed=f_seed, variant="upright")
        if nm.startswith("planter_crown_"):
            c_seed = 301 if (nm.endswith("_0") or nm.endswith("_L")) else 407
            return _paint_lush_foliage_sprite(w_px, h_px, seed=c_seed, variant="crown")

        if nm.startswith("col_collar_") or nm == "roof_finial":
            return painted_metal(w_px, h_px, base_color=PALETTE["steel_collar"], seed=60, panel_seams=False, ao=True, noise_strength=0.0, rust_spots=0.0)
        if nm.startswith("bbq_grate_bar_") or nm.startswith("rust_awning_strut_") or nm.startswith("ac_bracket_") or nm.startswith("ac_standoff_") or nm in ("table_tray", "utility_spigot_E"):
            return painted_metal(w_px, h_px, base_color=PALETTE["dark_iron"], seed=62, panel_seams=False, ao=True, noise_strength=0.0, rust_spots=0.0)
        if nm.startswith("ac_pipe_") or nm == "utility_pipe_E":
            return painted_metal(w_px, h_px, base_color=PALETTE["copper_pipe"], seed=65, panel_seams=False, ao=True, noise_strength=0.0, rust_spots=0.0)

        if nm.startswith("brick_wall_north_cap") or nm.startswith("brick_wall_east_cap") or nm.startswith("brick_pier_east_cap") or nm.startswith("brick_pilaster_E_cap") or nm.startswith("brick_stringcourse_") or nm in ("bbq_hearth_ledge", "bbq_prep_counter", "bbq_chimney_cap"):
            return _paint_clean_stucco(w_px, h_px, PALETTE["stone_cap"], seed=70, cell_px=6, ao_bottom=0.14)
        if nm == "bbq_ember_bed":
            return _paint_ember_bed(w_px, h_px)
        if nm.startswith("brick_") or nm.startswith("bbq_"):
            return brick_masonry(w_px, h_px, base_color=PALETTE["brick_base"], mortar_preset="dark", seed=75)

        if nm == "roof_vent_collar":
            return _paint_louver_collar(w_px, h_px)
        if nm == "rust_awning_sheet":
            return _paint_streaked_corrugated_rust(w_px, h_px, seed=81)

        if nm.startswith("curtain_"):
            side = "left" if nm in ("curtain_S_left", "curtain_N_left", "curtain_W_south", "curtain_E_south") else "right"
            return _paint_warm_curtain(w_px, h_px, side=side)

        if nm.startswith("sofa_leg_") or nm.startswith("chair_leg_") or nm.startswith("table_leg_") or nm in ("sofa_base_rail", "sofa_arm_L", "sofa_arm_R", "sofa_back_wood", "chair_base_rail", "chair_arm_L", "chair_arm_R", "chair_back_wood"):
            return weathered_wood_planks(w_px, h_px, base_color=PALETTE["wood_espresso"], seed=110, plank_variation=0.05, noise_strength=0.01)
        if nm.startswith("table_slat_"):
            if face_key in ("north", "south"):
                return _paint_table_slat_edge(w_px, h_px)
            slat_col = wood_slat_palette(PALETTE["wood_table"], 3, variation=0.06, seed=115)[0]
            return weathered_wood_planks(w_px, h_px, base_color=slat_col, seed=116, plank_variation=0.05, noise_strength=0.015)
        if nm == "table_shelf":
            slat_col = wood_slat_palette(PALETTE["wood_table"], 3, variation=0.06, seed=115)[0]
            return weathered_wood_planks(w_px, h_px, base_color=slat_col, seed=116, plank_variation=0.05, noise_strength=0.015)
        if nm.startswith("sofa_seat_cushion_") or nm.startswith("sofa_back_cushion_") or nm in ("chair_seat_cushion", "chair_back_cushion"):
            return _paint_cushion(w_px, h_px, PALETTE["cushion_slate"], is_top=(face_key == "up"))
        if nm.startswith("sofa_pillow_"):
            return _paint_pillow(w_px, h_px, PALETTE["pillow_crimson"])
        if nm == "chair_pillow_ochre":
            return _paint_pillow(w_px, h_px, PALETTE["pillow_ochre"])
        if nm == "table_mug":
            return painted_metal(w_px, h_px, base_color=PALETTE["terracotta"], seed=120, panel_seams=False, ao=True, noise_strength=0.0)

        if nm == "ac_cabinet":
            if face_key == "north":
                return _paint_ac_front(w_px, h_px)
            return painted_metal(w_px, h_px, base_color=PALETTE["ac_white"], seed=130, panel_seams=(w_px >= 6 and h_px >= 6), ao=True, noise_strength=0.0)
        if nm == "utility_vent_E":
            if face_key == "east":
                return _paint_utility_vent(w_px, h_px)
            return painted_metal(w_px, h_px, base_color=PALETTE["dark_iron"], seed=135, panel_seams=False, ao=True, noise_strength=0.0)

        if nm.startswith("cardboard_box_"):
            return _paint_cardboard(w_px, h_px, is_top=(face_key == "up"), with_label=(face_key == "south"))

        if nm.startswith("light_wire_"):
            return painted_metal(w_px, h_px, base_color=PALETTE["cable_dark"], seed=140, panel_seams=False, ao=False, noise_strength=0.0)
        if nm.startswith("light_bulb_"):
            return _paint_socketed_bulb(w_px, h_px, face_key)

        return _paint_clean_stucco(w_px, h_px, PALETTE["ivory_stucco"], seed=seed, cell_px=6, ao_bottom=0.14)

    atlas_img, _uv_info = pack_project_uvs(
        proj,
        px_per_unit=1.0,
        paint_callbacks=paint,
        padding=1,
        max_size=1024,
        min_size=64,
        extrude=True,
        share_key_fn=share_key,
        post_bleed_transparent=True,
    )

    # Tighten UV sampling width on thin catenary wire segments so they stay exact 1.0 px/u
    for el in proj.elements:
        if isinstance(el, BBCube) and el.name.startswith("light_wire_"):
            dx = abs(el.to_pt[0] - el.from_pt[0])
            dy = abs(el.to_pt[1] - el.from_pt[1])
            dz = abs(el.to_pt[2] - el.from_pt[2])
            dims = {
                "north": (dx, dy), "south": (dx, dy),
                "east": (dz, dy), "west": (dz, dy),
                "up": (dx, dz), "down": (dx, dz),
            }
            for fn in FACE_NAMES:
                fd = el.faces.get(fn)
                if fd and fd.get("texture") is not None:
                    u0, v0, u1, v1 = fd["uv"]
                    ew, eh = dims[fn]
                    du = min(abs(u1 - u0), ew)
                    dv = min(abs(v1 - v0), eh)
                    fd["uv"] = [round(u0, 4), round(v0, 4), round(u0 + du, 4), round(v0 + dv, 4)]

    # Compact cohesive pixel-art palette (<= 112 unique opaque RGB colors, strictly binary alpha)
    atlas_img = _quantize_atlas_opaque(atlas_img, max_colors=112)
    proj.set_texture_atlas(atlas_img, name="atlas.png")

    n_cubes = sum(1 for e in proj.elements if isinstance(e, BBCube))
    n_meshes = sum(1 for e in proj.elements if isinstance(e, BBMesh))
    n_cutouts = sum(1 for e in proj.elements if getattr(e, "alpha_cutout", False))
    arr = np.asarray(atlas_img, dtype=np.uint8)
    uniq_rgb = len(np.unique(arr[arr[..., 3] > 0][..., :3].reshape(-1, 3), axis=0))
    cov_pct = float(np.count_nonzero(arr[..., 3] > 0)) / float(arr.shape[0] * arr.shape[1]) * 100.0
    non_bin = int(np.count_nonzero((arr[..., 3] > 0) & (arr[..., 3] < 255)))

    model_path = Path(out_path) if out_path is not None else DEFAULT_MODEL_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    proj.save(model_path)
    print(f"Saved: {model_path}")
    print(f"Elements: {n_cubes} cubes, {n_meshes} meshes ({n_cutouts} alpha_cutout planes)")
    print(f"Atlas: {atlas_img.size[0]}x{atlas_img.size[1]} | non-zero coverage: {cov_pct:.1f}% | unique RGB: {uniq_rgb} | non-binary alpha px: {non_bin}")
    return proj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Tier 4 hybrid modular veranda gazebo diorama (.bbmodel).")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output .bbmodel path (default: examples/output/tier4_diorama_gazebo.bbmodel)",
    )
    args = parser.parse_args()
    build_tier4(out_path=args.out)
