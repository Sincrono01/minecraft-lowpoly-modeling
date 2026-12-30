"""Pixel-art procedural texture generators, hue-shifting, bitmap fonts, and UV auto-packer.

Designed for Blockbench `.bbmodel` v4.10 low-poly Minecraft modeling with strictly
locked texel density and binary-alpha cutout support.
"""

from __future__ import annotations

import colorsys
import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from bbmodel_lib import BBCube, BBMesh, BBModelProject, FACE_NAMES

ColorLike = Union[str, Sequence[int]]
RGBA = Tuple[int, int, int, int]
PaintCallback = Callable[[Any, str, int, int], Optional[Image.Image]]


# ---------------------------------------------------------------------------
# Color & Hue-Shifting Utilities
# ---------------------------------------------------------------------------


def parse_color(color: ColorLike) -> RGBA:
    """Parse hex string or RGB/RGBA tuple into (r, g, b, a) ints in 0..255."""
    if isinstance(color, str):
        h = color.strip().lstrip("#")
        if len(h) == 3:
            r, g, b = (int(c * 2, 16) for c in h)
            return (r, g, b, 255)
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
        if len(h) == 8:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
        raise ValueError(f"Invalid hex color: {color!r}")
    if len(color) == 3:
        return (int(color[0]), int(color[1]), int(color[2]), 255)
    if len(color) == 4:
        return (int(color[0]), int(color[1]), int(color[2]), int(color[3]))
    raise ValueError(f"Invalid color sequence: {color!r}")


def rgb_to_hsv(r: float, g: float, b: float) -> Tuple[float, float, float]:
    """Convert RGB (0..255) to HSV where H is in [0, 360), S and V in [0, 1]."""
    h, s, v = colorsys.rgb_to_hsv(
        float(np.clip(r, 0, 255)) / 255.0,
        float(np.clip(g, 0, 255)) / 255.0,
        float(np.clip(b, 0, 255)) / 255.0,
    )
    return (h * 360.0, s, v)


def hsv_to_rgb(h: float, s: float, v: float) -> Tuple[int, int, int]:
    """Convert HSV (H in degrees, S/V in 0..1) to RGB ints (0..255)."""
    r, g, b = colorsys.hsv_to_rgb(
        (float(h) % 360.0) / 360.0,
        float(np.clip(s, 0.0, 1.0)),
        float(np.clip(v, 0.0, 1.0)),
    )
    return (int(round(r * 255.0)), int(round(g * 255.0)), int(round(b * 255.0)))


def _lerp_hue(h0: float, h1: float, t: float) -> float:
    diff = ((h1 - h0 + 540.0) % 360.0) - 180.0
    return (h0 + diff * t) % 360.0


def hue_shift_ramp(
    base_hex_or_rgb: ColorLike,
    steps: int = 5,
    shadow_hue: Optional[float] = None,
) -> List[RGBA]:
    """Generate a non-monochromatic hue-shifted color ramp from dark to light.

    For cool/green/blue/neutral bases (or when `shadow_hue` is explicitly set),
    shadows shift cooler toward blue/purple (~245 deg) with slightly boosted
    saturation. For warm wood/ochre/amber/orange bases (hue ~15..65 deg,
    saturation >= 0.10) without an explicit `shadow_hue`, shadows drift subtly
    toward deep burnt umber/espresso (~26 deg, bounded delta <= 10 deg) so they
    never wrap backward through 0 deg red/magenta into maroon. Highlights shift
    warmer toward yellow/ochre (~50 deg) with slightly softened saturation.
    """
    n = max(2, int(steps))
    r, g, b, a = parse_color(base_hex_or_rgb)
    h0, s0, v0 = rgb_to_hsv(r, g, b)
    cool_hue = 245.0 if shadow_hue is None else float(shadow_hue)
    warm_hue = 50.0
    is_warm_base = (shadow_hue is None) and (15.0 <= h0 <= 65.0) and (s0 >= 0.10)

    # Ensure even neutral bases pick up subtle cool/warm tint instead of muddy gray
    eff_s0 = max(s0, 0.06)
    mid = (n - 1) * 0.5
    ramp: List[RGBA] = []
    for i in range(n):
        rel = (i - mid) / max(mid, 1.0)  # -1 (darkest) .. 0 (base) .. +1 (lightest)
        if rel < 0.0:
            t = -rel
            if is_warm_base:
                # Keep warm wood/ochre shadows in warm brown/espresso, never wrapping through 0 deg
                umber_hue = 26.0
                diff = ((umber_hue - h0 + 540.0) % 360.0) - 180.0
                delta = float(np.clip(diff * 0.65 * t, -10.0, 10.0))
                h = (h0 + delta) % 360.0
                s = float(np.clip(eff_s0 * (1.0 - 0.10 * t), 0.12, 0.88))
                v = float(np.clip(v0 * (1.0 - 0.56 * t), 0.06, 0.98))
            else:
                h = _lerp_hue(h0, cool_hue, 0.34 * t)
                s = float(np.clip(eff_s0 + 0.16 * t, 0.14, 0.94))
                v = float(np.clip(v0 * (1.0 - 0.56 * t), 0.06, 0.98))
        elif rel > 0.0:
            t = rel
            h = _lerp_hue(h0, warm_hue, 0.28 * t)
            s = float(np.clip(s0 * (1.0 - 0.24 * t), 0.04 if s0 < 0.05 else 0.08, 0.94))
            v = float(np.clip(v0 + (1.0 - v0) * 0.52 * t, 0.08, 0.99))
        else:
            h, s, v = h0, s0, v0
        cr, cg, cb = hsv_to_rgb(h, s, v)
        ramp.append((cr, cg, cb, a))
    return ramp


def apply_baked_ao(
    img: Image.Image,
    bottom: float = 0.22,
    top_highlight: float = 0.12,
    edges: float = 0.10,
    ao_tint: Tuple[int, int, int] = (28, 30, 58),
    hi_tint: Tuple[int, int, int] = (255, 244, 214),
    stepped_ao: int = 0,
) -> Image.Image:
    """Apply cool bottom/edge baked ambient occlusion and warm top highlight.

    When `stepped_ao > 0`, quantizes the bottom AO gradient into that many crisp
    pixel-art bands to keep material palettes tight and matte.
    """
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32).copy()
    h, w, _ = arr.shape
    if h == 0 or w == 0:
        return img.convert("RGBA")

    rgb = arr[..., :3]
    ao_col = np.array(ao_tint, dtype=np.float32)
    hi_col = np.array(hi_tint, dtype=np.float32)

    # Bottom gradient AO (strongest on bottom 1..3 rows depending on height)
    if bottom > 0:
        band = max(1, min(h, int(round(h * 0.30))))
        levels = max(0, int(stepped_ao))
        for i in range(band):
            y = h - 1 - i
            frac = (band - i) / band
            if levels > 0:
                frac = math.ceil(frac * levels) / levels
            t = float(bottom) * (frac ** 1.35)
            rgb[y] = rgb[y] * (1.0 - t) + (rgb[y] * (ao_col / 180.0) + ao_col * 0.25) * t

    # Side edge AO
    if edges > 0 and w >= 3:
        t = float(edges)
        rgb[:, 0] = rgb[:, 0] * (1.0 - t) + ao_col * t
        rgb[:, -1] = rgb[:, -1] * (1.0 - t) + ao_col * t

    # Warm top-edge highlight
    if top_highlight > 0 and h >= 2:
        t = float(top_highlight)
        rgb[0] = rgb[0] * (1.0 - t) + hi_col * t

    arr[..., :3] = np.clip(rgb, 0.0, 255.0)
    return Image.fromarray(np.round(arr).astype(np.uint8), mode="RGBA")


def _new_canvas(w: int, h: int, fill: RGBA) -> np.ndarray:
    arr = np.empty((max(1, int(h)), max(1, int(w)), 4), dtype=np.uint8)
    arr[..., 0] = fill[0]
    arr[..., 1] = fill[1]
    arr[..., 2] = fill[2]
    arr[..., 3] = fill[3]
    return arr


def _enforce_binary_alpha(arr: np.ndarray, threshold: int = 127) -> np.ndarray:
    arr[..., 3] = np.where(arr[..., 3] >= threshold, 255, 0).astype(np.uint8)
    return arr


# ---------------------------------------------------------------------------
# Procedural Pixel-Art Texture Generators
# ---------------------------------------------------------------------------


def painted_metal(
    w: int,
    h: int,
    base_color: ColorLike = "#5c7d99",
    seed: int = 0,
    panel_seams: bool = True,
    ao: bool = True,
    noise_strength: float = 0.03,
    rust_spots: float = 0.0,
) -> Image.Image:
    """Clean matte painted industrial metal with restrained hue-shifted shading.

    Uses a tight 4-6 tone hue-shifted ramp with subtle micro-variation by default
    so clean urban props never pick up noisy camo speckling or accidental orange
    rust pixels. Pass `rust_spots > 0` to intentionally add localized rust wear.
    """
    rng = random.Random(seed)
    ramp = hue_shift_ramp(base_color, 5)
    arr = _new_canvas(w, h, ramp[2])
    noise = float(np.clip(noise_strength, 0.0, 1.0))

    # Clean vertical tone banding with restrained micro-variation (stays within ramp[1..3])
    for y in range(h):
        yf = y / max(1, h - 1)
        row_col = ramp[3] if yf < 0.18 else (ramp[1] if yf > 0.82 else ramp[2])
        arr[y, :] = row_col
        if noise > 0.0:
            hi_thresh = noise * 0.55
            lo_thresh = noise
            for x in range(w):
                v = rng.random()
                if v < hi_thresh:
                    arr[y, x] = ramp[3]
                elif v < lo_thresh:
                    arr[y, x] = ramp[1]

    # Restrained horizontal brushed streaks scaled by noise_strength
    if noise >= 0.015:
        n_streaks = max(1, int(round(w * h * noise * 0.18)))
        for _ in range(n_streaks):
            y = rng.randrange(h)
            x0 = rng.randrange(w)
            ln = rng.randint(2, max(2, min(w, 6)))
            col = ramp[3] if rng.random() < 0.5 else ramp[1]
            arr[y, x0 : min(w, x0 + ln)] = col

    # Optional intentional rust clusters (off by default: zero orange leak on clean metal)
    rust_amt = float(np.clip(rust_spots, 0.0, 1.0))
    if rust_amt > 0.0 and w >= 3 and h >= 3:
        r_ramp = hue_shift_ramp("#8c4a27", 5)
        n_spots = max(1, int(round(w * h * rust_amt * 0.03)))
        for _ in range(n_spots):
            cx = rng.randrange(w)
            cy = min(h - 1, max(0, int(round(h * (1.0 - (rng.random() ** 1.6))))))
            rad = rng.randint(0, max(0, min(2, min(w, h) // 6)))
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and (dx * dx + dy * dy <= rad * rad):
                        arr[ny, nx] = r_ramp[1] if (dx == 0 and dy == 0) else r_ramp[2]

    if panel_seams and w >= 6 and h >= 6:
        arr[0, :] = ramp[3]
        arr[:, 0] = ramp[3]
        arr[-1, :] = ramp[0]
        arr[:, -1] = ramp[0]
        # Corner rivets
        if w >= 8 and h >= 8:
            for rx, ry in ((1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2)):
                arr[ry, rx] = ramp[4]

    img = Image.fromarray(arr, mode="RGBA")
    return apply_baked_ao(img, bottom=0.18, top_highlight=0.10, edges=0.08, stepped_ao=2) if ao else img


def automotive_gloss_with_reflection(
    w: int,
    h: int,
    base_color: ColorLike = "#d63230",
    seed: int = 0,
    ao: bool = True,
    with_streak: bool = False,
) -> Image.Image:
    """Clean automotive clearcoat paint with smooth vertical hue-shifted shading.

    By default (`with_streak=False`), produces seamless panel-ready paint driven
    by vertical bevel/normal hue-shifting, a crisp 1 px top lip highlight, and
    cool bottom crease AO — so adjacent multi-cube car panels flow cleanly with
    no broken diagonal glare slashes at seams. Pass `with_streak=True` to overlay
    a soft, broad, color-tinted diagonal sheen band (no harsh pure-white slash).
    """
    rng = random.Random(seed)
    ramp = hue_shift_ramp(base_color, 6)
    arr = _new_canvas(w, h, ramp[3])

    # Crisp 1 px top highlight blended gently between ramp[4] and ramp[5]
    top_lip: RGBA = (
        int(round(ramp[4][0] * 0.45 + ramp[5][0] * 0.55)),
        int(round(ramp[4][1] * 0.45 + ramp[5][1] * 0.55)),
        int(round(ramp[4][2] * 0.45 + ramp[5][2] * 0.55)),
        ramp[3][3],
    )

    # Tinted clearcoat sheen colors (derived from base ramp, never pure white)
    sheen_outer = ramp[4]
    sheen_core: RGBA = (
        int(round(ramp[4][0] * 0.30 + ramp[5][0] * 0.70)),
        int(round(ramp[4][1] * 0.30 + ramp[5][1] * 0.70)),
        int(round(ramp[4][2] * 0.30 + ramp[5][2] * 0.70)),
        ramp[3][3],
    )
    phase = rng.uniform(-0.08, 0.08)

    for y in range(h):
        yf = y / max(1, h - 1)
        if yf < 0.16:
            row_col = ramp[4]
        elif yf < 0.56:
            row_col = ramp[3]
        elif yf < 0.78:
            row_col = ramp[2]
        elif yf < 0.90:
            row_col = ramp[1]
        else:
            row_col = ramp[0]
        arr[y, :] = row_col

        if with_streak and w >= 4 and h >= 4:
            for x in range(w):
                xf = x / max(1, w - 1)
                diag = xf * 0.55 + yf * 0.75 + phase
                dist = abs(diag - 0.48)
                if dist < 0.06:
                    arr[y, x] = sheen_core
                elif dist < 0.13:
                    arr[y, x] = sheen_outer

    # Crisp 1 px top panel lip highlight
    if h >= 3:
        arr[0, :] = top_lip
    img = Image.fromarray(arr, mode="RGBA")
    return apply_baked_ao(img, bottom=0.20, top_highlight=0.10, edges=0.0, stepped_ao=2) if ao else img


def project_world_clearcoat(
    w: int,
    h: int,
    face_corners_world: Tuple[Sequence[float], Sequence[float], Sequence[float], Sequence[float]],
    base_color: ColorLike = "#d63230",
    *,
    sweep_weights: Tuple[float, float] = (0.026, 0.022),
    band_centers: Tuple[float, ...] = (0.63, 0.07),
    soft_width: float = 0.086,
    core_width: float = 0.033,
    curvature_amp: float = 0.12,
    height_split: float = 12.0,
    highlight_color: Optional[ColorLike] = None,
    soft_highlight_color: Optional[ColorLike] = None,
    mid_color: Optional[ColorLike] = None,
    low_color: Optional[ColorLike] = None,
    top_lip_highlight: bool = False,
) -> Image.Image:
    """Project a seamless, mirror-symmetric world-space `(|X|, Z)` clearcoat reflection.

    Evaluates bilinear pixel-center world coordinates from `face_corners_world`
    ordered `(TL, TR, BR, BL)` so adjacent multi-cube body panels (hood -> fender
    -> roof -> haunch) share continuous studio softbox highlight bands with zero
    phase jumps at seams. Strictly symmetric across `X = 0` (`|X|`) so mirrored
    UV reuse stays seamless.
    """
    w_i = max(1, int(w))
    h_i = max(1, int(h))
    ramp = hue_shift_ramp(base_color, 6)

    col_lo = parse_color(low_color) if low_color is not None else ramp[2]
    col_mid = parse_color(mid_color) if mid_color is not None else ramp[3]
    col_hi = parse_color(highlight_color) if highlight_color is not None else ramp[4]
    if soft_highlight_color is not None:
        col_soft = parse_color(soft_highlight_color)
    else:
        col_soft = (
            int(round(ramp[4][0] * 0.45 + ramp[5][0] * 0.55)),
            int(round(ramp[4][1] * 0.45 + ramp[5][1] * 0.55)),
            int(round(ramp[4][2] * 0.45 + ramp[5][2] * 0.55)),
            ramp[3][3],
        )
    col_core = ramp[5] if highlight_color is None else (
        int(round(min(255, col_soft[0] * 0.45 + ramp[5][0] * 0.55))),
        int(round(min(255, col_soft[1] * 0.45 + ramp[5][1] * 0.55))),
        int(round(min(255, col_soft[2] * 0.45 + ramp[5][2] * 0.55))),
        col_soft[3],
    )

    tl, tr, br, bl = (np.asarray(c, dtype=np.float64) for c in face_corners_world)
    u = (np.arange(w_i, dtype=np.float64) + 0.5) / w_i
    v = (np.arange(h_i, dtype=np.float64) + 0.5) / h_i
    top = tl[None, :] * (1.0 - u[:, None]) + tr[None, :] * u[:, None]
    bot = bl[None, :] * (1.0 - u[:, None]) + br[None, :] * u[:, None]
    pts = top[None, :, :] * (1.0 - v[:, None, None]) + bot[None, :, :] * v[:, None, None]

    wx = pts[..., 0]
    wy = pts[..., 1]
    wz = pts[..., 2]
    ax = np.abs(wx)

    arr = _new_canvas(w_i, h_i, col_mid)
    base_hi = (wy > float(height_split)) | ((ax < 6.4) & (wz > 13.5))
    arr[base_hi] = col_hi

    if curvature_amp > 0.0:
        wave = np.sin(wz * 0.24 + ax * float(curvature_amp))
        curve_hi = wave > 0.30
        curve_lo = wave < -0.52
        is_mid = (arr[..., 0] == col_mid[0]) & (arr[..., 1] == col_mid[1]) & (arr[..., 2] == col_mid[2])
        is_hi = (arr[..., 0] == col_hi[0]) & (arr[..., 1] == col_hi[1]) & (arr[..., 2] == col_hi[2])
        arr[curve_hi & is_mid] = col_hi
        arr[curve_lo & is_mid] = col_lo
        arr[curve_lo & is_hi] = col_mid

    if band_centers:
        wz_weight, ax_weight = float(sweep_weights[0]), float(sweep_weights[1])
        sweep_phase = wz_weight * wz + ax_weight * ax
        soft_mask = np.zeros((h_i, w_i), dtype=bool)
        core_mask = np.zeros((h_i, w_i), dtype=bool)
        for center in band_centers:
            dist = np.abs(sweep_phase - float(center))
            soft_mask |= dist < float(soft_width)
            core_mask |= dist < float(core_width)
        arr[soft_mask] = col_soft
        arr[core_mask] = col_core

    if top_lip_highlight and h_i >= 2:
        arr[0, :] = col_soft

    return Image.fromarray(arr, mode="RGBA")


def tinted_glass_streak(
    w: int,
    h: int,
    base_color: ColorLike = "#1A212C",
    seed: int = 0,
    frame_color: Optional[ColorLike] = None,
    streak_count: int = 2,
) -> Image.Image:
    """Deep tinted automotive glass with broad, soft, continuous reflection bands.

    Defaults to deep charcoal-navy (`#1A212C`) while preserving any caller
    `base_color`. Draws `streak_count` broad, continuous muted blue-grey
    diagonal bands scaled proportionally to pane size (3–5 px wide on large
    panes, 1–2 px on small side windows) plus a crisp 1 px recessed AO border.
    Zero high-contrast 1 px zebra or dashed striping.
    """
    w_i = max(1, int(w))
    h_i = max(1, int(h))
    rng = random.Random(seed)
    br, bg, bb_c, ba = parse_color(base_color)
    base_arr = np.array([br, bg, bb_c], dtype=np.float32)

    def _mix(target: Tuple[float, float, float], t: float) -> RGBA:
        tc = np.array(target, dtype=np.float32)
        c = np.clip(np.round(base_arr * (1.0 - t) + tc * t), 0, 255).astype(np.uint8)
        return (int(c[0]), int(c[1]), int(c[2]), ba)

    # Subtle vertical glass depth (slightly brighter cool sky tint at top, deeper below)
    top_col = _mix((96.0, 118.0, 144.0), 0.16)
    mid_col: RGBA = (br, bg, bb_c, ba)
    low_col = (
        int(round(br * 0.80)),
        int(round(bg * 0.82)),
        int(round(bb_c * 0.85)),
        ba,
    )
    deep_col = (
        int(round(br * 0.66)),
        int(round(bg * 0.68)),
        int(round(bb_c * 0.72)),
        ba,
    )

    # Soft muted blue-grey reflection band tones (never harsh pure white/cyan)
    glint_core_target = (118.0, 138.0, 162.0)
    glint_primary = _mix(glint_core_target, 0.56)
    glint_secondary = _mix(glint_core_target, 0.40)
    glint_feather = _mix((98.0, 118.0, 142.0), 0.28)

    arr = _new_canvas(w_i, h_i, mid_col)

    # Vertical gradient backdrop
    for y in range(h_i):
        yf = y / max(1, h_i - 1)
        if yf < 0.24:
            arr[y, :] = top_col
        elif yf < 0.62:
            arr[y, :] = mid_col
        elif yf < 0.84:
            arr[y, :] = low_col
        else:
            arr[y, :] = deep_col

    # Continuous broad diagonal reflection bands in pixel space (aspect-ratio stable)
    n_bands = max(0, min(4, int(streak_count)))
    if n_bands > 0 and w_i >= 3 and h_i >= 3:
        cos_a, sin_a = 0.76, 0.65
        diag_span = (w_i - 1) * cos_a + (h_i - 1) * sin_a
        jitter = rng.uniform(-0.03, 0.03) * diag_span

        is_large = (max(w_i, h_i) >= 20 and min(w_i, h_i) >= 10)
        is_medium = (max(w_i, h_i) >= 12 and min(w_i, h_i) >= 6)

        if is_large:
            primary_half = 2.1   # ~4-5 px wide including feather
            core_half = 1.15
            secondary_half = 1.45  # ~3 px wide
        elif is_medium:
            primary_half = 1.45  # ~3 px wide
            core_half = 0.75
            secondary_half = 0.95  # ~2 px wide
        else:
            primary_half = 0.90  # ~1-2 px wide
            core_half = 0.55
            secondary_half = 0.65  # ~1 px wide

        preset_fracs = {
            1: (0.38,),
            2: (0.30, 0.58),
            3: (0.24, 0.49, 0.74),
            4: (0.20, 0.40, 0.60, 0.80),
        }
        band_fracs = preset_fracs[n_bands]
        # Keep small panes uncluttered with at most 2 bands
        if not is_medium and len(band_fracs) > 2:
            band_fracs = band_fracs[:2]

        ys, xs = np.indices((h_i, w_i), dtype=np.float32)
        u = xs * cos_a + ys * sin_a

        for idx, frac in enumerate(band_fracs):
            center = frac * diag_span + jitter
            dist = np.abs(u - center)
            if idx == 0:
                outer_mask = dist <= primary_half
                core_mask = dist <= core_half
                arr[outer_mask] = glint_feather
                arr[core_mask] = glint_primary
            else:
                outer_mask = dist <= secondary_half
                core_mask = dist <= (secondary_half * 0.55)
                arr[outer_mask] = glint_feather
                arr[core_mask] = glint_secondary

    # Crisp 1 px recessed frame AO around perimeter borders (or explicit frame_color)
    if w_i >= 4 and h_i >= 4:
        if frame_color is not None:
            fc = parse_color(frame_color)
        else:
            fc = (
                int(round(br * 0.52)),
                int(round(bg * 0.54)),
                int(round(bb_c * 0.58)),
                ba,
            )
        arr[0, :] = fc
        arr[-1, :] = fc
        arr[:, 0] = fc
        arr[:, -1] = fc
    return Image.fromarray(arr, mode="RGBA")


def carbon_weave(
    w: int,
    h: int,
    base_color: ColorLike = "#1C2026",
    seed: int = 0,
    ao: bool = True,
) -> Image.Image:
    """Subtle low-contrast 2-tone dark charcoal diagonal twill carbon-fiber weave.

    Uses a smooth 2 px diagonal twill step (`#1C2026` / `#252B33`) with a subtle
    edge bevel (`#333A44`) so front splitters, diffusers, side skirts, wings,
    and vents show tactile weave without high-contrast 1 px moire striping.
    """
    w_i = max(1, int(w))
    h_i = max(1, int(h))
    br, bg, bb_c, ba = parse_color(base_color)

    # Preserve exact reference tones for the default #1C2026 charcoal base
    if (br, bg, bb_c) == (0x1C, 0x20, 0x26):
        dark_tow: RGBA = (0x1C, 0x20, 0x26, ba)
        light_tow: RGBA = (0x25, 0x2B, 0x33, ba)
        bevel_col: RGBA = (0x33, 0x3A, 0x44, ba)
    else:
        dark_tow = (br, bg, bb_c, ba)
        light_tow = (
            min(255, br + 9),
            min(255, bg + 11),
            min(255, bb_c + 13),
            ba,
        )
        bevel_col = (
            min(255, br + 23),
            min(255, bg + 26),
            min(255, bb_c + 30),
            ba,
        )

    phase = abs(int(seed)) % 4
    arr = _new_canvas(w_i, h_i, dark_tow)
    ys, xs = np.indices((h_i, w_i))
    # 2x2 diagonal twill (2 px wide bands -> zero 1 px moire/checkerboard)
    twill = ((xs + ys + phase) % 4) < 2
    arr[twill] = light_tow

    if ao and h_i >= 3:
        arr[0, :] = bevel_col
        arr[-1, :] = (
            max(0, int(round(dark_tow[0] * 0.80))),
            max(0, int(round(dark_tow[1] * 0.82))),
            max(0, int(round(dark_tow[2] * 0.85))),
            ba,
        )
    return Image.fromarray(arr, mode="RGBA")


def wood_slat_palette(
    base_rgb: ColorLike,
    count: int,
    variation: float = 0.06,
    seed: int = 0,
) -> List[RGBA]:
    """Generate cohesive wood slat colors within one unified warm hue family.

    Applies gentle per-slat value shifts (±`variation`, typically 5-8%) and very
    tight hue/saturation drift so slats on a bench or deck never clash like
    terracotta vs bright tan.
    """
    n = max(1, int(count))
    r, g, b, a = parse_color(base_rgb)
    h0, s0, v0 = rgb_to_hsv(r, g, b)
    var = float(np.clip(variation, 0.0, 0.25))
    rng = random.Random(seed)
    scale = min(1.0, var / 0.06) if var > 0.0 else 0.0
    slats: List[RGBA] = []
    for _ in range(n):
        dv = rng.uniform(-var, var)
        dh = rng.uniform(-4.0, 4.0) * scale
        ds = rng.uniform(-0.03, 0.03) * scale
        cr, cg, cb = hsv_to_rgb(
            h0 + dh,
            float(np.clip(s0 + ds, 0.05, 0.92)),
            float(np.clip(v0 + dv, 0.08, 0.95)),
        )
        slats.append((cr, cg, cb, a))
    return slats


def weathered_wood_planks(
    w: int,
    h: int,
    base_color: ColorLike = "#8a5d3b",
    seed: int = 0,
    plank_width: Optional[int] = None,
    orientation: str = "horizontal",
    plank_variation: float = 0.06,
    noise_strength: float = 0.04,
) -> Image.Image:
    """Cohesive wood planks with recessed seams, linear grain streaks, and baked AO.

    All slats stay within one unified hue family (±`plank_variation` value shift)
    with grain oriented cleanly along the board length rather than high-frequency
    random speckling.
    """
    rng = random.Random(seed)
    ramp = hue_shift_ramp(base_color, 5)
    arr = _new_canvas(w, h, ramp[2])
    noise = float(np.clip(noise_strength, 0.0, 1.0))

    horiz = orientation.lower().startswith("h")
    primary = h if horiz else w
    secondary = w if horiz else h
    is_narrow = min(w, h) <= 3
    pw = max(3, int(plank_width)) if plank_width else max(3, min(6, max(3, primary // 3)))

    n_planks = max(1, math.ceil(primary / pw))
    slat_colors = wood_slat_palette(base_color, n_planks, variation=plank_variation, seed=seed)

    for p in range(n_planks):
        start = p * pw
        end = min(primary, start + pw)
        span = end - start
        slat_ramp = hue_shift_ramp(slat_colors[p], 5)
        slat_mid = slat_colors[p]
        slat_lo = slat_ramp[1]
        slat_hi = slat_ramp[3]
        narrow_lo = slat_mid
        narrow_hi = slat_mid
        if is_narrow:
            sh, ss, sv = rgb_to_hsv(slat_mid[0], slat_mid[1], slat_mid[2])
            sr_l, sg_l, sb_l = hsv_to_rgb(sh, ss, float(np.clip(sv - 0.035, 0.08, 0.95)))
            sr_h, sg_h, sb_h = hsv_to_rgb(
                sh,
                float(np.clip(ss - 0.01, 0.05, 0.92)),
                float(np.clip(sv + 0.035, 0.08, 0.95)),
            )
            narrow_lo = (sr_l, sg_l, sb_l, slat_mid[3])
            narrow_hi = (sr_h, sg_h, sb_h, slat_mid[3])
        knot_pos = (
            rng.randrange(2, secondary - 2)
            if (not is_narrow and rng.random() < 0.22 and secondary >= 8)
            else -1
        )
        # Linear grain fiber row inside each plank (aligned along the board length);
        # skip on narrow slats (min(w, h) <= 3) so a 2px slat never splits 50/50.
        grain_row = -1 if is_narrow else start + rng.randrange(1 if span >= 3 else 0, span)

        for u in range(start, end):
            is_seam = (u == start and p > 0)
            is_top_bevel = (u == start + 1 and span >= 3)
            for v in range(secondary):
                if is_seam:
                    col = ramp[0]
                elif knot_pos >= 0 and abs(v - knot_pos) <= 1 and u == start + span // 2:
                    col = ramp[0] if v == knot_pos else slat_lo
                elif is_top_bevel:
                    col = slat_hi
                elif u == grain_row and rng.random() < 0.55:
                    col = slat_lo
                elif noise > 0.0 and rng.random() < noise:
                    if is_narrow:
                        col = narrow_hi if rng.random() < 0.45 else narrow_lo
                    else:
                        col = slat_hi if rng.random() < 0.45 else slat_lo
                else:
                    col = slat_mid
                if horiz:
                    arr[u, v] = col
                else:
                    arr[v, u] = col

    # Subtle plank butt joints (skipped on narrow slats to avoid harsh dark bars)
    if not is_narrow:
        for p in range(n_planks):
            start = p * pw
            end = min(primary, start + pw)
            if secondary >= 10 and rng.random() < 0.35:
                jv = rng.randint(2, secondary - 3)
                for u in range(start, end):
                    if horiz:
                        arr[u, jv] = ramp[0]
                    else:
                        arr[jv, u] = ramp[0]

    if is_narrow:
        return apply_baked_ao(Image.fromarray(arr, mode="RGBA"), bottom=0.06, top_highlight=0.04, edges=0.04)
    return apply_baked_ao(Image.fromarray(arr, mode="RGBA"), bottom=0.16, top_highlight=0.06, edges=0.06)


def corrugated_rust_metal(
    w: int,
    h: int,
    base_color: ColorLike = "#6e7780",
    rust_color: ColorLike = "#9e4d28",
    seed: int = 0,
    rust_amount: float = 0.32,
) -> Image.Image:
    """Vertical corrugated sheet metal with alternating rib shading and rust clusters."""
    rng = random.Random(seed)
    m_ramp = hue_shift_ramp(base_color, 5)
    r_ramp = hue_shift_ramp(rust_color, 5)
    arr = _new_canvas(w, h, m_ramp[2])

    # Vertical ribs (cycle 4 px: shadow, base, highlight, base)
    for x in range(w):
        phase = x % 4
        col = m_ramp[0] if phase == 0 else (m_ramp[3] if phase == 2 else m_ramp[2])
        arr[:, x] = col

    # Clustered rust patches (stronger near bottom and seams)
    rust_amt = float(np.clip(rust_amount, 0.0, 1.0))
    n_clusters = max(1, int(round(w * h * rust_amt * 0.045)))
    for _ in range(n_clusters):
        cx = rng.randrange(w)
        bias_y = int(round(h * (1.0 - (rng.random() ** 1.7))))
        cy = min(h - 1, max(0, bias_y))
        rad = rng.randint(1, max(1, min(3, min(w, h) // 4)))
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and (dx * dx + dy * dy <= rad * rad + rng.randint(0, 1)):
                    dist = math.hypot(dx, dy)
                    if dist < 0.7:
                        arr[ny, nx] = r_ramp[1] if rng.random() < 0.5 else r_ramp[0]
                    else:
                        arr[ny, nx] = r_ramp[2] if rng.random() < 0.65 else r_ramp[3]

    return apply_baked_ao(Image.fromarray(arr, mode="RGBA"), bottom=0.25, top_highlight=0.09, edges=0.07)


DARK_MORTAR_HEX = "#2F221F"
_MORTAR_PRESETS: Dict[str, str] = {
    "dark": DARK_MORTAR_HEX,
    "charcoal": DARK_MORTAR_HEX,
    "light": "#b3aba0",
}


def brick_masonry(
    w: int,
    h: int,
    base_color: ColorLike = "#a3483b",
    mortar_color: ColorLike = "#b3aba0",
    seed: int = 0,
    mortar_preset: Optional[str] = None,
) -> Image.Image:
    """Staggered running-bond brick wall with recessed mortar and per-brick hue shifts.

    Pass `mortar_preset="dark"` (or `mortar_color="#2F221F"` / `mortar_color="dark"`)
    for the dark espresso-charcoal mortar preset `#2F221F` without purple drift.
    """
    rng = random.Random(seed)
    b_ramp = hue_shift_ramp(base_color, 5)
    if mortar_preset is not None:
        preset_key = str(mortar_preset).strip().lower()
        if preset_key not in _MORTAR_PRESETS:
            raise ValueError(
                f"Unknown mortar_preset {mortar_preset!r}; expected one of {sorted(_MORTAR_PRESETS)}"
            )
        resolved_mortar: ColorLike = _MORTAR_PRESETS[preset_key]
    elif isinstance(mortar_color, str) and mortar_color.strip().lower() in _MORTAR_PRESETS:
        resolved_mortar = _MORTAR_PRESETS[mortar_color.strip().lower()]
    else:
        resolved_mortar = mortar_color

    m_rgba = parse_color(resolved_mortar)
    _, _, m_v = rgb_to_hsv(m_rgba[0], m_rgba[1], m_rgba[2])
    if m_v < 0.30:
        # Preserve exact dark mortar tone (e.g. #2F221F) rather than shifting darker/cooler
        mortar_fill: RGBA = m_rgba
    else:
        m_ramp = hue_shift_ramp(resolved_mortar, 4)
        mortar_fill = m_ramp[1]
    arr = _new_canvas(w, h, mortar_fill)

    brick_h = 3 if h >= 8 else 2
    brick_w = 6 if w >= 12 else 4
    rows = max(1, math.ceil(h / brick_h))

    for ry in range(rows):
        y0 = ry * brick_h
        y1 = min(h, y0 + brick_h - 1)
        x_shift = (brick_w // 2) if (ry % 2 == 1) else 0
        cols = math.ceil((w + brick_w) / brick_w) + 1
        for cx in range(cols):
            x0 = cx * brick_w - x_shift
            x1 = x0 + brick_w - 1
            tone = rng.choice([1, 2, 2, 3, 2, 4])
            # Brick interior
            for y in range(max(0, y0), max(0, y1)):
                for x in range(max(0, x0), min(w, x1)):
                    if rng.random() < 0.14:
                        arr[y, x] = b_ramp[max(0, min(4, tone + rng.choice([-1, 1])))]
                    elif y == y0:
                        arr[y, x] = b_ramp[min(4, tone + 1)]
                    else:
                        arr[y, x] = b_ramp[tone]

    return apply_baked_ao(Image.fromarray(arr, mode="RGBA"), bottom=0.22, top_highlight=0.06, edges=0.08)


def stucco_concrete(
    w: int,
    h: int,
    base_color: ColorLike = "#c4bfb2",
    seed: int = 0,
    weathering: float = 0.3,
    noise_strength: float = 0.08,
) -> Image.Image:
    """Matte speckled stucco/concrete with vertical rain streaks and baked AO.

    `noise_strength` controls surface speckle density (0.0 = clean flat plaster,
    default 0.08 = subtle matte grain).
    """
    rng = random.Random(seed)
    ramp = hue_shift_ramp(base_color, 5)
    arr = _new_canvas(w, h, ramp[2])
    noise = float(np.clip(noise_strength, 0.0, 1.0))

    if noise > 0.0:
        p_hi = noise * 0.46
        p_lo = noise * 0.86
        p_peak = noise
        for y in range(h):
            for x in range(w):
                v = rng.random()
                if v < p_hi:
                    arr[y, x] = ramp[3]
                elif v < p_lo:
                    arr[y, x] = ramp[1]
                elif v < p_peak:
                    arr[y, x] = ramp[4]

    # Vertical weathering drips
    n_streaks = int(round(w * float(np.clip(weathering, 0.0, 1.0)) * 0.55))
    for _ in range(n_streaks):
        x = rng.randrange(w)
        y_start = 0 if rng.random() < 0.6 else rng.randrange(max(1, h // 2))
        ln = rng.randint(2, max(2, h - y_start))
        col = ramp[1] if rng.random() < 0.7 else ramp[0]
        for y in range(y_start, min(h, y_start + ln)):
            if rng.random() < 0.75:
                arr[y, x] = col

    return apply_baked_ao(Image.fromarray(arr, mode="RGBA"), bottom=0.24, top_highlight=0.09, edges=0.09)


def roof_shingles(
    w: int,
    h: int,
    base_color: ColorLike = "#5b4644",
    seed: int = 0,
) -> Image.Image:
    """Overlapping staggered roof shingles with drop shadows and warm/cool tile variation."""
    rng = random.Random(seed)
    ramp = hue_shift_ramp(base_color, 5)
    arr = _new_canvas(w, h, ramp[2])

    course_h = 3 if h >= 8 else 2
    tile_w = 4 if w >= 10 else 3
    rows = max(1, math.ceil(h / course_h))

    for ry in range(rows):
        y0 = ry * course_h
        y1 = min(h, y0 + course_h)
        shift = (tile_w // 2) if (ry % 2 == 1) else 0
        cols = math.ceil((w + tile_w) / tile_w) + 1
        for cx in range(cols):
            x0 = cx * tile_w - shift
            x1 = x0 + tile_w
            tone = rng.choice([1, 2, 2, 3, 2])
            for y in range(y0, y1):
                for x in range(max(0, x0), min(w, x1)):
                    if y == y1 - 1 and course_h >= 2:
                        arr[y, x] = ramp[0]  # overlapping course shadow
                    elif x == x0 and x0 >= 0:
                        arr[y, x] = ramp[max(0, tone - 1)]
                    elif y == y0:
                        arr[y, x] = ramp[min(4, tone + 1)]
                    else:
                        arr[y, x] = ramp[tone]

    return apply_baked_ao(Image.fromarray(arr, mode="RGBA"), bottom=0.18, top_highlight=0.12, edges=0.06)


# ---------------------------------------------------------------------------
# Color Palettes & Presets
# ---------------------------------------------------------------------------

# Muted burgundy-plum -> rosewood -> dusty mauve ramp (hues ~325..345 deg)
# designed for dark ornamental shrubs/foliage so highlights stay cool-rose
# and never wrap past 0 deg into bright orange-peach.
BURGUNDY_SHRUB_PALETTE: Tuple[str, ...] = (
    "#2E1624",  # deep plum-indigo shadow
    "#4A1F31",  # dark wine / burgundy
    "#682F44",  # muted burgundy-plum midtone
    "#874759",  # rosewood highlight
    "#A36675",  # dusty mauve sunlit tip
)


def bleed_transparent_rgb(img: Image.Image, passes: int = 2) -> Image.Image:
    """Dilate neighboring opaque RGB values into `alpha == 0` pixels.

    Prevents dark `(0, 0, 0, 0)` edge-bleed halos under texture filtering or
    mipmapping while keeping every `alpha == 0` pixel strictly transparent.
    """
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    h, w, _ = arr.shape
    n_passes = max(0, int(passes))
    if h == 0 or w == 0 or n_passes == 0:
        return Image.fromarray(arr, mode="RGBA")

    orig_alpha = arr[..., 3].copy()
    filled = orig_alpha > 0
    if not np.any(filled) or np.all(filled):
        return Image.fromarray(arr, mode="RGBA")

    rgb = arr[..., :3].astype(np.float32)
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    for _ in range(n_passes):
        if np.all(filled):
            break
        sum_rgb = np.zeros((h, w, 3), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)
        for dy, dx in offsets:
            y_src_0 = max(0, -dy)
            y_src_1 = min(h, h - dy)
            x_src_0 = max(0, -dx)
            x_src_1 = min(w, w - dx)
            y_dst_0 = max(0, dy)
            y_dst_1 = min(h, h + dy)
            x_dst_0 = max(0, dx)
            x_dst_1 = min(w, w + dx)
            nbr_mask = filled[y_src_0:y_src_1, x_src_0:x_src_1]
            count[y_dst_0:y_dst_1, x_dst_0:x_dst_1] += nbr_mask
            sum_rgb[y_dst_0:y_dst_1, x_dst_0:x_dst_1] += (
                rgb[y_src_0:y_src_1, x_src_0:x_src_1] * nbr_mask[..., None]
            )
        to_fill = (~filled) & (count > 0.0)
        if not np.any(to_fill):
            break
        rgb[to_fill] = sum_rgb[to_fill] / count[to_fill, None]
        filled = filled | to_fill

    arr[..., :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    arr[..., 3] = orig_alpha
    return Image.fromarray(arr, mode="RGBA")


def prune_isolated_alpha_pixels(
    img: Image.Image,
    min_neighbors: int = 1,
    connectivity: int = 8,
) -> Image.Image:
    """Remove detached alpha confetti specks from a binary-alpha RGBA image.

    Any opaque pixel with fewer than `min_neighbors` opaque neighbors (in 8- or
    4-connectivity) is cleared to fully transparent `(0, 0, 0, 0)`. Enforces
    strictly binary alpha `{0, 255}`.
    """
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    h, w, _ = arr.shape
    if h == 0 or w == 0:
        return Image.fromarray(arr, mode="RGBA")
    arr = _enforce_binary_alpha(arr)
    req = max(0, int(min_neighbors))
    if req == 0:
        return Image.fromarray(arr, mode="RGBA")

    mask = (arr[..., 3] == 255).astype(np.uint8)
    padded = np.pad(mask, 1, mode="constant", constant_values=0)
    if int(connectivity) == 4:
        neighbors = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
        )
    else:
        neighbors = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        )
    prune_mask = (mask == 1) & (neighbors < req)
    arr[prune_mask] = (0, 0, 0, 0)
    return Image.fromarray(arr, mode="RGBA")


def circular_tree_grate(
    size: int = 48,
    base_hex: ColorLike = "#6D7680",
    inner_ratio: float = 0.30,
    slots: int = 12,
    rust_spots: float = 0.0,
    seed: int = 0,
) -> Image.Image:
    """Generate a strictly binary-alpha circular cast-iron radial tree grate.

    Features:
    - Strictly binary alpha (`0` or `255` ONLY).
    - Guaranteed 1 px transparent outer gutter on ALL 4 canvas borders
      (`x=0`, `y=0`, `x=size-1`, `y=size-1`).
    - Unbroken 2 px outer steel bezel ring (zero gear-like notches).
    - Continuous inner collar around the central soil opening (`~inner_ratio`).
    - Two concentric radial-slotted vent bands separated by a solid middle ring
      and straight constant-width radial ribs.
    - Narrow 1 px E-W split-seam groove with bolted lug pips.
    - Symmetric radial/bevel-only cool-neutral slate shading (zero NW-to-SE
      directional wash, tight hue spread <= 20 deg) and optional crevice rust.
    """
    n = max(16, int(size))
    rng = random.Random(seed)
    # Cool-neutral cast-iron slate ramp: preserve base hue within ~6 deg so
    # highlights never drift into icy cyan-teal and shadows never shift indigo.
    br, bg, bb_c, ba = parse_color(base_hex)
    h0, s0, v0 = rgb_to_hsv(br, bg, bb_c)
    ramp_specs = (
        (-2.0, min(0.22, s0 * 1.15), 0.72),  # deep recess / groove (~#4A525C)
        (-1.0, min(0.20, s0 * 1.08), 0.86),  # slot edge recess
        (0.0, s0, 1.00),                     # base cast-iron midtone
        (1.0, max(0.05, s0 * 0.88), 1.16),   # concentric bevel / spoke top
        (2.0, max(0.04, s0 * 0.78), 1.30),   # bolt lug pip cap (~#949CA6)
    )
    ramp: List[RGBA] = []
    for dh, s_val, v_mul in ramp_specs:
        cr, cg, cb = hsv_to_rgb(
            h0 + dh,
            float(np.clip(s_val, 0.0, 1.0)),
            float(np.clip(v0 * v_mul, 0.05, 0.96)),
        )
        ramp.append((cr, cg, cb, ba))
    arr = _new_canvas(n, n, (0, 0, 0, 0))

    cx = (n - 1) * 0.5
    cy = (n - 1) * 0.5
    # Fit strictly inside the 1 px outer gutter on all 4 borders
    r_outer = (n - 2) * 0.5 - 0.25
    bezel_w = 2.0
    r_bezel_in = r_outer - bezel_w

    r_hole = max(2.0, min(r_bezel_in - 3.5, r_outer * float(np.clip(inner_ratio, 0.12, 0.60))))
    collar_w = max(1.8, min(2.6, r_outer * 0.105))
    r_collar_out = r_hole + collar_w

    slot_span = max(0.0, r_bezel_in - r_collar_out)
    mid_w = max(1.3, min(2.0, slot_span * 0.17)) if slot_span >= 4.0 else 0.0
    r_mid_c = 0.5 * (r_collar_out + r_bezel_in)
    r_mid_in = r_mid_c - 0.5 * mid_w
    r_mid_out = r_mid_c + 0.5 * mid_w

    n_slots = max(4, int(slots))
    sector = (2.0 * math.pi) / n_slots
    use_outer_double = (r_mid_out * sector) >= 7.5
    outer_slots = n_slots * 2 if use_outer_double else n_slots
    outer_sector = (2.0 * math.pi) / outer_slots

    rib_hw = max(1.18, min(1.38, n * 0.0255)) if n >= 32 else max(0.95, n * 0.028)
    sub_rib_hw = max(1.14, rib_hw * 0.96) if n >= 40 else max(0.92, rib_hw * 0.92)
    seam_bar_hw = max(0.85, min(1.10, n * 0.022)) if n >= 24 else 0.70
    seam_row = n // 2

    rust_amt = float(np.clip(rust_spots, 0.0, 1.0))
    rust_ramp = hue_shift_ramp("#7F4326", 5) if rust_amt > 0.0 else None

    for y in range(1, n - 1):
        dy = y - cy
        for x in range(1, n - 1):
            dx = x - cx
            r = math.hypot(dx, dy)
            if r > r_outer or r < r_hole:
                continue

            ang = math.atan2(dy, dx)
            is_bezel = r >= r_bezel_in
            is_collar = r <= r_collar_out
            is_mid_ring = (mid_w > 0.0) and (r_mid_in <= r <= r_mid_out)

            # Narrow horizontal split-seam lug bar with a subtle 1 px recessed groove
            is_seam_bar = abs(dy) <= seam_bar_hw
            is_seam_line = y == seam_row

            # Constant-width straight radial ribs dividing inner & outer vent bands
            d_ang_in = ((ang + 0.5 * sector) % sector) - 0.5 * sector
            rib_d_in = r * abs(math.sin(d_ang_in))
            is_rib_in = (rib_d_in <= rib_hw) and (math.cos(d_ang_in) > 0.0)

            d_ang_out = ((ang + 0.5 * outer_sector) % outer_sector) - 0.5 * outer_sector
            out_hw = rib_hw if (not use_outer_double or abs(d_ang_in) < 0.25 * sector) else sub_rib_hw
            rib_d_out = r * abs(math.sin(d_ang_out))
            is_rib_out = (rib_d_out <= out_hw) and (math.cos(d_ang_out) > 0.0)

            is_in_band = r_collar_out < r < r_mid_in
            is_out_band = r_mid_out < r < r_bezel_in

            solid = (
                is_bezel
                or is_collar
                or is_mid_ring
                or is_seam_bar
                or (is_in_band and is_rib_in)
                or (is_out_band and is_rib_out)
            )
            if not solid:
                continue

            # Symmetric radial / bevel-only cast-iron shading (zero directional wash)
            # Target ~68-73% base midtone (idx=2) and ~27-32% bevel highlight / inner shadow
            idx = 2
            if is_bezel:
                if r <= r_bezel_in + 0.34:
                    idx = 1  # crisp recessed lip along outer slot edge
                elif r_bezel_in + 0.88 <= r <= r_bezel_in + 1.22:
                    idx = 3  # thin concentric bevel highlight ridge
                else:
                    idx = 2  # cast-iron midtone rim
            elif is_collar:
                if r <= r_hole + 0.38:
                    idx = 1  # recessed inner lip toward soil opening
                elif r_hole + 0.94 <= r <= r_hole + 1.28:
                    idx = 3  # thin concentric collar crest highlight
                else:
                    idx = 2
            elif is_mid_ring:
                if abs(r - r_mid_c) <= 0.24:
                    idx = 3  # crisp mid-ring bevel crown
                else:
                    idx = 2
            elif is_in_band and is_rib_in:
                if rib_d_in <= rib_hw * 0.22:
                    idx = 3  # subtle spoke center highlight
                elif rib_d_in >= rib_hw * 0.92:
                    idx = 1  # subtle slot-edge recess
                else:
                    idx = 2
            elif is_out_band and is_rib_out:
                if rib_d_out <= out_hw * 0.20:
                    idx = 3  # subtle spoke center highlight
                elif rib_d_out >= out_hw * 0.93:
                    idx = 1  # subtle slot-edge recess
                else:
                    idx = 2
            elif is_seam_bar:
                idx = 2

            # Narrow 1 px recessed E-W split-seam groove & symmetric lug bevel
            if is_seam_line:
                idx = 0 if (is_bezel or is_collar or is_mid_ring) else 1

            # Subtle cast-iron surface micro-variation (keeps midtone calm)
            if rng.random() < 0.03 and idx == 2:
                idx = rng.choice((1, 3))

            col = ramp[idx]

            # Optional restrained rust concentrated tightly at ring/collar/rib & seam joints
            if rust_ramp is not None:
                is_in_rib_joint = is_rib_in and (
                    (r_collar_out - 0.8 <= r <= r_collar_out + 1.0)
                    or (mid_w > 0.0 and r_mid_in - 1.0 <= r <= r_mid_in + 0.8)
                )
                is_out_rib_joint = is_rib_out and (
                    (mid_w > 0.0 and r_mid_out - 0.8 <= r <= r_mid_out + 1.0)
                    or (r_bezel_in - 1.0 <= r <= r_bezel_in + 0.8)
                )
                is_seam_joint = is_seam_bar and (is_collar or is_mid_ring or is_bezel)
                if is_in_rib_joint or is_out_rib_joint or is_seam_joint:
                    joint_bias = 1.35 if is_seam_joint else 1.0
                    if rng.random() < rust_amt * 0.28 * joint_bias:
                        col = rust_ramp[1] if rng.random() < 0.5 else rust_ramp[2]

            arr[y, x] = (col[0], col[1], col[2], 255)

    # Bolt lug heads on the split seam at outer bezel & inner collar junctions
    bolt_y_offsets = (-1, 1) if n >= 32 else (0,)
    for sign_x in (-1, 1):
        for r_bolt in (r_bezel_in + bezel_w * 0.5, r_hole + collar_w * 0.5):
            bx = int(round(cx + sign_x * r_bolt))
            for by_off in bolt_y_offsets:
                by = int(round(cy + by_off * max(1.0, seam_bar_hw * 0.75)))
                if 1 <= bx < n - 1 and 1 <= by < n - 1 and arr[by, bx, 3] == 255:
                    arr[by, bx] = (ramp[4][0], ramp[4][1], ramp[4][2], 255)

    # Strictly enforce 1 px transparent outer gutter on all 4 borders & binary alpha
    arr = _enforce_binary_alpha(arr)
    arr[0, :, 3] = 0
    arr[-1, :, 3] = 0
    arr[:, 0, 3] = 0
    arr[:, -1, 3] = 0
    arr[arr[..., 3] == 0] = (0, 0, 0, 0)
    return Image.fromarray(arr, mode="RGBA")


def alpha_foliage_cluster(
    w: int,
    h: int,
    base_color: ColorLike = "#3f7d32",
    seed: int = 0,
    density: float = 0.62,
    prune_isolated: bool = True,
    style: str = "compact",
) -> Image.Image:
    """Binary-alpha foliage cutout cluster (alpha strictly 0 or 255).

    Supports two styles:
    - ``"compact"`` (default): tight overlapping organic leaf puffs.
    - ``"spray"``: irregular multi-lobed leaf spray whose outer lobes reach
      0.85-0.96 of the canvas bounds inside a 1 px transparent gutter, with
      multi-pixel negative-space sky gaps and crisp bright sunlit tip pixels.

    When `prune_isolated` is True (default), strips detached 1-pixel alpha
    confetti specks so silhouettes read as crisp connected leaf clusters.
    """
    style_norm = str(style).strip().lower()
    if style_norm not in ("compact", "spray"):
        raise ValueError(f"Unknown foliage style {style!r}; expected 'compact' or 'spray'")

    rng = random.Random(seed)
    ramp = hue_shift_ramp(base_color, 5)
    arr = _new_canvas(w, h, (0, 0, 0, 0))

    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5

    if style_norm == "spray":
        # Stay strictly inside a 1 px outer gutter when canvas permits
        pad = 1 if (w >= 6 and h >= 6) else 0
        x_min, x_max = pad, max(pad, w - 1 - pad)
        y_min, y_max = pad, max(pad, h - 1 - pad)
        rx = max(1.0, (x_max - x_min) * 0.5)
        ry = max(1.0, (y_max - y_min) * 0.5)
        dens = float(np.clip(density, 0.2, 1.0))

        # Helper to stamp a single leaf tuft with radial-to-tip shading
        def _stamp_tuft(px: float, py: float, pr: float, tip_frac: float) -> None:
            y_lo = max(y_min, int(math.floor(py - pr)))
            y_hi = min(y_max, int(math.ceil(py + pr)))
            x_lo = max(x_min, int(math.floor(px - pr)))
            x_hi = min(x_max, int(math.ceil(px + pr)))
            for y in range(y_lo, y_hi + 1):
                for x in range(x_lo, x_hi + 1):
                    d2 = (x - px) ** 2 + (y - py) ** 2
                    if d2 <= pr * pr:
                        # Shade deeper at inner core, brighter on outer spray tips & upper edge
                        up_bias = (1.0 - y / max(1, h - 1)) * 0.24
                        edge_bias = math.sqrt(d2) / max(0.5, pr) * 0.14
                        score = tip_frac * 0.72 + up_bias + edge_bias + rng.uniform(-0.14, 0.14)
                        if score > 0.74:
                            idx = 4
                        elif score > 0.54:
                            idx = 3
                        elif score > 0.34:
                            idx = 2
                        elif score > 0.18:
                            idx = 1
                        else:
                            idx = 0
                        arr[y, x] = (ramp[idx][0], ramp[idx][1], ramp[idx][2], 255)

        # Fuller inner core tying spray lobes together (target 50-65% overall opaque fill)
        min_dim = min(w, h)
        _stamp_tuft(cx, cy + ry * 0.03, max(2.2, min_dim * 0.25), 0.16)

        # Build 7-8 fuller radiating spray lobes with guaranteed outer reach inside 1 px gutter
        n_arms = 8 if min_dim >= 16 else 6
        anchor_specs = (
            (0.0, rng.uniform(-0.14, 0.14)),              # right
            (math.pi, rng.uniform(-0.14, 0.14)),          # left
            (-0.5 * math.pi, rng.uniform(-0.14, 0.14)),   # top
            (0.5 * math.pi, rng.uniform(-0.14, 0.14)),    # bottom
        )
        arm_angles: List[Tuple[float, float]] = []
        for base_a, jit in anchor_specs:
            arm_angles.append((base_a + jit, rng.uniform(0.86, 0.96)))
        diag_bases = (-0.75 * math.pi, -0.25 * math.pi, 0.25 * math.pi, 0.75 * math.pi)
        for da in rng.sample(diag_bases, k=max(1, n_arms - len(anchor_specs))):
            arm_angles.append((da + rng.uniform(-0.16, 0.16), rng.uniform(0.68, 0.90)))

        for arm_idx, (ang, reach) in enumerate(arm_angles):
            ca, sa = math.cos(ang), math.sin(ang)
            n_steps = max(3, int(round(3 + dens * 2.0)))
            arm_tip_r = max(1.35, min_dim * rng.uniform(0.09, 0.12))
            for s in range(1, n_steps + 1):
                t = s / n_steps
                curl = math.sin(t * math.pi) * rng.uniform(-0.08, 0.08)
                bx = cx + (ca * reach * t - sa * curl) * rx
                by = cy + (sa * reach * t + ca * curl) * ry
                rad = arm_tip_r if s == n_steps else max(1.55, min_dim * (0.165 - 0.045 * t))
                bx = max(x_min + 0.5, min(x_max - 0.5, bx))
                by = max(y_min + 0.5, min(y_max - 0.5, by))
                _stamp_tuft(bx, by, rad, t)

                # Fuller branching side leaflet keeping every lobe >= 2 px wide
                if s == n_steps - 1 and arm_idx % 2 == 0 and min_dim >= 14:
                    side_sign = 1.0 if ((arm_idx // 2) % 2 == 0) else -1.0
                    s_ang = ang + side_sign * rng.uniform(0.50, 0.78)
                    sx = max(x_min + 0.6, min(x_max - 0.6, bx + math.cos(s_ang) * rad * 1.15))
                    sy = max(y_min + 0.6, min(y_max - 0.6, by + math.sin(s_ang) * rad * 1.15))
                    _stamp_tuft(sx, sy, max(1.35, rad * 0.85), min(1.0, t + 0.18))

        # Carve compact multi-pixel negative-space sky pockets inside mid canopy
        # while maintaining >= 50% total opaque fill and connected >= 2 px lobes.
        if w >= 12 and h >= 12:
            n_pockets = max(2, (w * h) // 130)
            for _ in range(n_pockets):
                p_ang = rng.uniform(0.0, 2.0 * math.pi)
                p_dist = rng.uniform(0.28, 0.58)
                hx = int(round(cx + math.cos(p_ang) * rx * p_dist))
                hy = int(round(cy + math.sin(p_ang) * ry * p_dist))
                pattern = ((0, 0), (1, 0), (0, 1)) if rng.random() < 0.7 else ((0, 0), (1, 0), (0, 1), (1, 1))
                for ox, oy in pattern:
                    px_h, py_h = hx + ox, hy + oy
                    if x_min <= px_h <= x_max and y_min <= py_h <= y_max:
                        arr[py_h, px_h] = (0, 0, 0, 0)

        # Strictly enforce 1 px transparent gutter on all 4 borders
        if pad > 0:
            arr[0, :, 3] = 0
            arr[-1, :, 3] = 0
            arr[:, 0, 3] = 0
            arr[:, -1, 3] = 0
            arr[arr[..., 3] == 0] = (0, 0, 0, 0)
    else:
        rx, ry = max(1.0, w * 0.44), max(1.0, h * 0.44)

        # Stamp overlapping organic leaf puffs
        n_puffs = max(4, int(round((w * h) * float(np.clip(density, 0.2, 1.0)) / 10.0)))
        for _ in range(n_puffs):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            dist = rng.uniform(0.0, 0.72) ** 0.85
            px = cx + math.cos(ang) * rx * dist
            py = cy + math.sin(ang) * ry * dist
            pr = max(1.1, min(w, h) * rng.uniform(0.14, 0.26))
            y_lo = max(0, int(math.floor(py - pr)))
            y_hi = min(h - 1, int(math.ceil(py + pr)))
            x_lo = max(0, int(math.floor(px - pr)))
            x_hi = min(w - 1, int(math.ceil(px + pr)))
            for y in range(y_lo, y_hi + 1):
                for x in range(x_lo, x_hi + 1):
                    if (x - px) ** 2 + (y - py) ** 2 <= pr * pr:
                        # Sunlit upper-left tips, deep blue-green interior/bottom
                        light = (1.0 - y / max(1, h - 1)) * 0.65 + (1.0 - x / max(1, w - 1)) * 0.2 + rng.uniform(-0.18, 0.22)
                        idx = 4 if light > 0.78 else (3 if light > 0.56 else (2 if light > 0.34 else (1 if light > 0.16 else 0)))
                        arr[y, x] = (ramp[idx][0], ramp[idx][1], ramp[idx][2], 255)

        # Subtle internal sky holes for crisp silhouette depth (stay binary!)
        if w >= 8 and h >= 8:
            for _ in range(max(1, (w * h) // 64)):
                hx = rng.randint(1, w - 2)
                hy = rng.randint(1, h - 2)
                if arr[hy, hx, 3] == 255 and rng.random() < 0.55:
                    arr[hy, hx] = (0, 0, 0, 0)

    arr = _enforce_binary_alpha(arr)
    img = Image.fromarray(arr, mode="RGBA")
    if prune_isolated:
        img = prune_isolated_alpha_pixels(img, min_neighbors=1)
    return img


def alpha_curtain_drapery(
    w: int,
    h: int,
    base_color: ColorLike = "#9a3a4a",
    seed: int = 0,
    folds: Optional[int] = None,
    style: str = "straight",
    tie_color: Optional[ColorLike] = None,
) -> Image.Image:
    """Binary-alpha pleated curtain/drapery cutout (alpha strictly 0 or 255).

    Guarantees a 1 px transparent gutter on ALL 4 edges (`row 0`, `row h-1`,
    `col 0`, `col w-1`) so zero `cutout_border_bleed` triggers.

    Supports styles:
    - ``"straight"`` (default): vertical pleated curtain with scalloped bottom hem.
    - ``"tied_left"``: swept and gathered gracefully toward the left edge with a
      tie-back sash band.
    - ``"tied_right"``: swept and gathered gracefully toward the right edge with a
      tie-back sash band.
    """
    style_norm = str(style).strip().lower()
    if style_norm not in ("straight", "tied_left", "tied_right"):
        raise ValueError(
            f"Unknown curtain style {style!r}; expected 'straight', 'tied_left', or 'tied_right'"
        )

    w_i = max(1, int(w))
    h_i = max(1, int(h))
    rng = random.Random(seed)
    ramp = hue_shift_ramp(base_color, 5)
    arr = _new_canvas(w_i, h_i, (0, 0, 0, 0))

    # Leave strict 1 px transparent gutter on all 4 borders when canvas permits
    pad_x = 1 if w_i >= 4 else 0
    pad_y = 1 if h_i >= 4 else 0
    x0, x1 = pad_x, w_i - pad_x
    y0, y1 = pad_y, h_i - pad_y
    inner_w = max(1, x1 - x0)
    inner_h = max(1, y1 - y0)

    n_folds = max(2, int(folds)) if folds else max(2, inner_w // 4)
    freq = n_folds * 2.0 * math.pi / max(1, inner_w)
    phase = rng.uniform(0.0, 0.6)

    if style_norm == "straight":
        for x in range(x0, x1):
            pleat = 0.5 + 0.5 * math.sin((x - x0) * freq + phase)
            hem_drop = int(round((1.0 - pleat) * max(1, inner_h * 0.16)))
            if rng.random() < 0.22:
                hem_drop += 1
            y_end = max(y0 + 1, y1 - hem_drop)
            base_idx = 4 if pleat > 0.85 else (3 if pleat > 0.6 else (2 if pleat > 0.35 else (1 if pleat > 0.15 else 0)))
            for y in range(y0, y_end):
                yf = (y - y0) / max(1, inner_h - 1)
                idx = base_idx
                if yf > 0.82:
                    idx = max(0, idx - 1)
                elif yf < 0.08:
                    idx = min(4, idx + 1)
                col = ramp[idx]
                arr[y, x] = (col[0], col[1], col[2], 255)

        if inner_w >= 4 and inner_h >= 4:
            for x in range(x0, x1, 2):
                for y in range(y1 - 1, max(y0, y1 - 3), -1):
                    if arr[y, x, 3] == 255 and rng.random() < 0.25:
                        arr[y, x] = (0, 0, 0, 0)
                        break
    else:
        # Swept / side-tied veranda curtain gathered smoothly at y_tie ≈ 0.56
        tied_left = style_norm == "tied_left"
        y_tie_frac = 0.56
        y_tie_px = y0 + int(round(y_tie_frac * max(1, inner_h - 1)))
        band_half = 1 if inner_h >= 16 else 0
        tie_base = parse_color(tie_color) if tie_color is not None else parse_color("#C9A255")
        tie_ramp = hue_shift_ramp(tie_base, 3)

        for y in range(y0, y1):
            yf = (y - y0) / max(1, inner_h - 1)
            # Smooth hourglass drape envelope anchored to the tied outer edge
            if yf <= y_tie_frac:
                t = yf / max(1e-6, y_tie_frac)
                # Concave inward sweep from full width (1.0) down to gathered waist (0.36)
                width_frac = 1.0 - 0.64 * (math.sin(t * math.pi * 0.5) ** 0.85)
            else:
                t = (yf - y_tie_frac) / max(1e-6, 1.0 - y_tie_frac)
                # Gentle outward flare below the tie-back knot (0.36 -> 0.68)
                width_frac = 0.36 + 0.32 * (t ** 0.78)

            span_px = max(2, int(round(width_frac * inner_w)))
            span_px = min(inner_w, span_px)
            is_tie_band = abs(y - y_tie_px) <= band_half

            for s in range(span_px):
                # Normalize across gathered curtain width so pleats pinch into the tie
                uf = s / max(1, span_px - 1)
                pleat = 0.5 + 0.5 * math.sin(uf * n_folds * 2.0 * math.pi + phase)
                # Slight scalloped bottom drop near the inner hem
                if yf > 0.86:
                    hem_limit = 1.0 - (1.0 - pleat) * 0.12 - (0.04 if s == span_px - 1 else 0.0)
                    if yf > hem_limit:
                        continue

                if is_tie_band:
                    if s == span_px - 1 or s == span_px - 2:
                        col = tie_ramp[2]  # bright knot highlight
                    elif y == y_tie_px:
                        col = tie_ramp[1]
                    else:
                        col = tie_ramp[0]
                else:
                    base_idx = 4 if pleat > 0.84 else (3 if pleat > 0.58 else (2 if pleat > 0.34 else (1 if pleat > 0.14 else 0)))
                    idx = base_idx
                    if yf > 0.82 or abs(y - y_tie_px) == band_half + 1:
                        idx = max(0, idx - 1)  # gathered shadow crease next to tie & hem
                    elif yf < 0.08:
                        idx = min(4, idx + 1)
                    if s == span_px - 1:
                        idx = max(0, idx - 1)  # crisp draped inner edge contour
                    col = ramp[idx]

                x = (x0 + s) if tied_left else (x1 - 1 - s)
                arr[y, x] = (col[0], col[1], col[2], 255)

    # Strictly enforce 1 px transparent gutter on all 4 borders & binary alpha
    arr = _enforce_binary_alpha(arr)
    if pad_y > 0:
        arr[0, :, 3] = 0
        arr[-1, :, 3] = 0
    if pad_x > 0:
        arr[:, 0, 3] = 0
        arr[:, -1, 3] = 0
    arr[arr[..., 3] == 0] = (0, 0, 0, 0)
    return Image.fromarray(arr, mode="RGBA")


# ---------------------------------------------------------------------------
# Bitmap Pixel Fonts & Orientation Helpers
# ---------------------------------------------------------------------------

FONT_3X5: Dict[str, Tuple[str, ...]] = {
    "A": (".#.", "#.#", "###", "#.#", "#.#"),
    "B": ("##.", "#.#", "##.", "#.#", "##."),
    "C": (".##", "#..", "#..", "#..", ".##"),
    "D": ("##.", "#.#", "#.#", "#.#", "##."),
    "E": ("###", "#..", "##.", "#..", "###"),
    "F": ("###", "#..", "##.", "#..", "#.."),
    "G": (".##", "#..", "#.#", "#.#", ".##"),
    "H": ("#.#", "#.#", "###", "#.#", "#.#"),
    "I": ("###", ".#.", ".#.", ".#.", "###"),
    "J": ("..#", "..#", "..#", "#.#", ".#."),
    "K": ("#.#", "#.#", "##.", "#.#", "#.#"),
    "L": ("#..", "#..", "#..", "#..", "###"),
    "M": ("#.#", "###", "###", "#.#", "#.#"),
    "N": ("#.#", "###", "###", "###", "#.#"),
    "O": (".#.", "#.#", "#.#", "#.#", ".#."),
    "P": ("##.", "#.#", "##.", "#..", "#.."),
    "Q": (".#.", "#.#", "#.#", "###", "..#"),
    "R": ("##.", "#.#", "##.", "#.#", "#.#"),
    "S": (".##", "#..", ".#.", "..#", "##."),
    "T": ("###", ".#.", ".#.", ".#.", ".#."),
    "U": ("#.#", "#.#", "#.#", "#.#", "###"),
    "V": ("#.#", "#.#", "#.#", "#.#", ".#."),
    "W": ("#.#", "#.#", "###", "###", "#.#"),
    "X": ("#.#", "#.#", ".#.", "#.#", "#.#"),
    "Y": ("#.#", "#.#", ".#.", ".#.", ".#."),
    "Z": ("###", "..#", ".#.", "#..", "###"),
    "0": ("###", "#.#", "#.#", "#.#", "###"),
    "1": (".#.", "##.", ".#.", ".#.", "###"),
    "2": ("###", "..#", "###", "#..", "###"),
    "3": ("###", "..#", ".##", "..#", "###"),
    "4": ("#.#", "#.#", "###", "..#", "..#"),
    "5": ("###", "#..", "###", "..#", "###"),
    "6": ("###", "#..", "###", "#.#", "###"),
    "7": ("###", "..#", "..#", ".#.", ".#."),
    "8": ("###", "#.#", "###", "#.#", "###"),
    "9": ("###", "#.#", "###", "..#", "###"),
    "'": (".#.", ".#.", "...", "...", "..."),
    "-": ("...", "...", "###", "...", "..."),
    "_": ("...", "...", "...", "...", "###"),
    "/": ("..#", "..#", ".#.", "#..", "#.."),
    ":": ("...", ".#.", "...", ".#.", "..."),
    ".": ("...", "...", "...", "...", ".#."),
    "!": (".#.", ".#.", ".#.", "...", ".#."),
    "+": ("...", ".#.", "###", ".#.", "..."),
    " ": ("...", "...", "...", "...", "..."),
    "^": (".#.", "###", ".#.", ".#.", ".#."),
    "v": (".#.", ".#.", ".#.", "###", ".#."),
    "<": (".#.", "##.", "###", "##.", ".#."),
    ">": (".#.", ".##", "###", ".##", ".#."),
}

FONT_5X7: Dict[str, Tuple[str, ...]] = {
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".####", "#....", "#....", "#....", "#....", "#....", ".####"),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".####", "#....", "#....", "#..##", "#...#", "#...#", ".####"),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": (".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "J": ("..###", "...#.", "...#.", "...#.", "#..#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    "0": (".###.", "#..##", "#.#.#", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"),
    "3": ("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    "4": ("#..#.", "#..#.", "#..#.", "#####", "...#.", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": (".###.", "#....", "####.", "#...#", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."),
    "'": ("..#..", "..#..", ".#...", ".....", ".....", ".....", "....."),
    "-": (".....", ".....", ".....", "#####", ".....", ".....", "....."),
    "_": (".....", ".....", ".....", ".....", ".....", ".....", "#####"),
    "/": ("....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."),
    ":": (".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."),
    ".": (".....", ".....", ".....", ".....", ".....", "..#..", "..#.."),
    "!": ("..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."),
    "+": (".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."),
    " ": (".....", ".....", ".....", ".....", ".....", ".....", "....."),
    "^": ("..#..", ".###.", "#####", "..#..", "..#..", "..#..", "..#.."),
    "v": ("..#..", "..#..", "..#..", "..#..", "#####", ".###.", "..#.."),
    "<": ("..#..", ".#...", "#####", ".#...", "..#..", ".....", "....."),
    ">": ("..#..", "...#.", "#####", "...#.", "..#..", ".....", "....."),
}


def _lookup_glyph(glyphs: Dict[str, Tuple[str, ...]], ch: str) -> Tuple[str, ...]:
    if ch == "v":
        return glyphs["v"]
    up = ch.upper()
    if up in glyphs:
        return glyphs[up]
    return glyphs[" "]


def draw_pixel_text(
    img: Image.Image,
    text: str,
    x: Optional[int] = None,
    y: Optional[int] = None,
    color: ColorLike = (255, 255, 255, 255),
    shadow_color: Optional[ColorLike] = None,
    font: str = "5x7",
    scale: int = 1,
    center: bool = True,
    spacing: int = 1,
) -> Image.Image:
    """Render crisp bitmap pixel text onto `img` with zero anti-aliasing."""
    out = img.convert("RGBA")
    arr = np.asarray(out, dtype=np.uint8).copy()
    h, w, _ = arr.shape
    glyphs = FONT_3X5 if str(font).lower().startswith("3") else FONT_5X7
    gw = 3 if glyphs is FONT_3X5 else 5
    gh = 5 if glyphs is FONT_3X5 else 7
    sc = max(1, int(scale))
    sp = max(0, int(spacing))

    lines = str(text).split("\n")
    max_line_w = max((len(ln) * (gw + sp) - sp) * sc for ln in lines) if lines else 0
    total_h = (len(lines) * (gh + sp) - sp) * sc if lines else 0

    start_x = ((w - max_line_w) // 2) if (x is None and center) else (0 if x is None else int(x))
    start_y = ((h - total_h) // 2) if (y is None and center) else (0 if y is None else int(y))

    fg = parse_color(color)
    sh = parse_color(shadow_color) if shadow_color is not None else None

    def _blit_text(ox: int, oy: int, col: RGBA) -> None:
        for li, line in enumerate(lines):
            lw = (len(line) * (gw + sp) - sp) * sc
            lx = ox + (((max_line_w - lw) // 2) if (center and len(lines) > 1) else 0)
            ly = oy + li * (gh + sp) * sc
            for ci, ch in enumerate(line):
                glyph = _lookup_glyph(glyphs, ch)
                gx0 = lx + ci * (gw + sp) * sc
                for gy, row in enumerate(glyph):
                    for gx, px in enumerate(row):
                        if px == "#":
                            y0, y1 = max(0, ly + gy * sc), min(h, ly + (gy + 1) * sc)
                            x0, x1 = max(0, gx0 + gx * sc), min(w, gx0 + (gx + 1) * sc)
                            if y0 < y1 and x0 < x1:
                                arr[y0:y1, x0:x1] = col

    if sh is not None:
        _blit_text(start_x + sc, start_y + sc, sh)
    _blit_text(start_x, start_y, fg)
    return Image.fromarray(arr, mode="RGBA")


def draw_arrow(
    img: Image.Image,
    direction: str = "up",
    color: ColorLike = (255, 255, 255, 255),
    bg_padding: int = 1,
    size: Optional[int] = None,
) -> Image.Image:
    """Draw a crisp pixel-art directional arrow onto `img`."""
    out = img.convert("RGBA")
    arr = np.asarray(out, dtype=np.uint8).copy()
    h, w, _ = arr.shape
    col = parse_color(color)
    d_key = str(direction).strip().lower()
    mapping = {
        "up": "up", "u": "up", "north": "up", "n": "up", "^": "up",
        "down": "down", "d": "down", "dn": "down", "south": "down", "s": "down", "v": "down",
        "left": "left", "l": "left", "west": "left", "w": "left", "<": "left",
        "right": "right", "r": "right", "east": "right", "e": "right", ">": "right",
    }
    canon = mapping.get(d_key, "up")

    avail = max(3, min(w, h) - 2 * max(0, int(bg_padding)))
    sz = avail if size is None else max(3, min(avail, int(size)))
    cx, cy = w // 2, h // 2
    half = sz // 2

    def _px(px: int, py: int) -> None:
        if 0 <= px < w and 0 <= py < h:
            arr[py, px] = col

    if canon == "up":
        tip_y = cy - half
        head_h = max(2, sz // 2)
        for i in range(head_h):
            for dx in range(-i, i + 1):
                _px(cx + dx, tip_y + i)
        for y in range(tip_y + head_h, cy + half + 1):
            _px(cx, y)
            if sz >= 7:
                _px(cx - 1, y)
    elif canon == "down":
        tip_y = cy + half
        head_h = max(2, sz // 2)
        for i in range(head_h):
            for dx in range(-i, i + 1):
                _px(cx + dx, tip_y - i)
        for y in range(cy - half, tip_y - head_h + 1):
            _px(cx, y)
            if sz >= 7:
                _px(cx - 1, y)
    elif canon == "left":
        tip_x = cx - half
        head_w = max(2, sz // 2)
        for i in range(head_w):
            for dy in range(-i, i + 1):
                _px(tip_x + i, cy + dy)
        for x in range(tip_x + head_w, cx + half + 1):
            _px(x, cy)
            if sz >= 7:
                _px(x, cy - 1)
    else:  # right
        tip_x = cx + half
        head_w = max(2, sz // 2)
        for i in range(head_w):
            for dy in range(-i, i + 1):
                _px(tip_x - i, cy + dy)
        for x in range(cx - half, tip_x - head_w + 1):
            _px(x, cy)
            if sz >= 7:
                _px(x, cy - 1)

    return Image.fromarray(arr, mode="RGBA")


def _measure_bitmap_text(text: str, font_name: str, scale: int, spacing: int) -> Tuple[int, int]:
    glyphs = FONT_3X5 if str(font_name).lower().startswith("3") else FONT_5X7
    gw = 3 if glyphs is FONT_3X5 else 5
    gh = 5 if glyphs is FONT_3X5 else 7
    sc = max(1, int(scale))
    sp = max(0, int(spacing))
    lines = str(text).split("\n")
    max_w = max(((len(ln) * (gw + sp) - sp) * sc if ln else 0) for ln in lines) if lines else 0
    total_h = ((len(lines) * (gh + sp) - sp) * sc) if lines else 0
    return (max_w, total_h)


def make_stencil_plate(
    text: str,
    w: Optional[int] = None,
    h: Optional[int] = None,
    bg_color: ColorLike = "#f0ede6",
    text_color: ColorLike = "#1f242b",
    border_color: Optional[ColorLike] = "#3a4048",
    font: str = "auto",
    scale: int = 1,
    padding: int = 2,
    spacing: int = 1,
    shadow_color: Optional[ColorLike] = None,
) -> Image.Image:
    """Create a crisp high-contrast stencil backing plate with centered bitmap text.

    Automatically sizes the plate with safe `padding` when `w`/`h` are omitted,
    or chooses between `5x7` and `3x5` fonts when explicit dimensions are given
    so lettering remains centered inside an uncluttered safe zone.
    """
    pad = max(0, int(padding))
    sc = max(1, int(scale))
    sp = max(0, int(spacing))
    b_px = 1 if border_color is not None else 0

    f_key = str(font).strip().lower()
    if f_key == "auto":
        if w is not None and h is not None:
            tw5, th5 = _measure_bitmap_text(text, "5x7", sc, sp)
            avail_w = int(w) - 2 * (pad + b_px)
            avail_h = int(h) - 2 * (pad + b_px)
            chosen_font = "5x7" if (tw5 <= avail_w and th5 <= avail_h) else "3x5"
        else:
            chosen_font = "5x7"
    else:
        chosen_font = "3x5" if f_key.startswith("3") else "5x7"

    tw, th = _measure_bitmap_text(text, chosen_font, sc, sp)
    pw = int(w) if w is not None else max(4, tw + 2 * (pad + b_px))
    ph = int(h) if h is not None else max(4, th + 2 * (pad + b_px))

    bg = parse_color(bg_color)
    arr = _new_canvas(pw, ph, bg)
    if border_color is not None and pw >= 4 and ph >= 4:
        bc = parse_color(border_color)
        arr[0, :] = bc
        arr[-1, :] = bc
        arr[:, 0] = bc
        arr[:, -1] = bc

    plate = Image.fromarray(arr, mode="RGBA")
    return draw_pixel_text(
        plate,
        text,
        color=text_color,
        shadow_color=shadow_color,
        font=chosen_font,
        scale=sc,
        center=True,
        spacing=sp,
    )


def draw_stencil_on_canvas(
    canvas: Image.Image,
    text: str,
    x: Optional[int] = None,
    y: Optional[int] = None,
    w: Optional[int] = None,
    h: Optional[int] = None,
    bg_color: ColorLike = "#f0ede6",
    text_color: ColorLike = "#1f242b",
    border_color: Optional[ColorLike] = "#3a4048",
    font: str = "auto",
    scale: int = 1,
    padding: int = 2,
    spacing: int = 1,
    shadow_color: Optional[ColorLike] = None,
    center: bool = True,
) -> Image.Image:
    """Composite an uncluttered high-contrast stencil plate onto `canvas`."""
    out = canvas.convert("RGBA").copy()
    plate = make_stencil_plate(
        text,
        w=w,
        h=h,
        bg_color=bg_color,
        text_color=text_color,
        border_color=border_color,
        font=font,
        scale=scale,
        padding=padding,
        spacing=spacing,
        shadow_color=shadow_color,
    )
    dx = ((out.width - plate.width) // 2) if (x is None and center) else (0 if x is None else int(x))
    dy = ((out.height - plate.height) // 2) if (y is None and center) else (0 if y is None else int(y))
    out.alpha_composite(plate, dest=(dx, dy))
    return out


def make_directional_face_texture(
    w: int,
    h: int,
    label: str,
    base_color: ColorLike,
    arrow_dir: str = "up",
    border_color: Optional[ColorLike] = None,
    seed: int = 0,
    text_color: ColorLike = (255, 255, 255, 255),
) -> Image.Image:
    """Create a labeled orientation reference face texture with crisp border, arrow & text."""
    ramp = hue_shift_ramp(base_color, 5)
    arr = _new_canvas(w, h, ramp[2])
    bc = parse_color(border_color) if border_color is not None else ramp[4]
    if w >= 2 and h >= 2:
        arr[0, :] = bc
        arr[-1, :] = bc
        arr[:, 0] = bc
        arr[:, -1] = bc
    img = Image.fromarray(arr, mode="RGBA")

    if h >= 14 and w >= 10:
        font_name = "3x5" if w < len(label) * 6 + 2 else "5x7"
        img = draw_pixel_text(img, label, y=2, color=text_color, shadow_color=ramp[0], font=font_name, center=True)
        # Draw arrow in lower portion
        arrow_box = Image.new("RGBA", (max(5, w - 4), max(5, h - 10)), (0, 0, 0, 0))
        arrow_box = draw_arrow(arrow_box, direction=arrow_dir, color=text_color, bg_padding=0, size=min(7, max(3, h // 3)))
        img.alpha_composite(arrow_box, dest=((w - arrow_box.width) // 2, h - arrow_box.height - 2))
    else:
        font_name = "3x5"
        img = draw_pixel_text(img, label, color=text_color, shadow_color=ramp[0], font=font_name, center=True)
    return img


# ---------------------------------------------------------------------------
# MaxRects Bin Packer (Best Short Side Fit)
# ---------------------------------------------------------------------------


class _MaxRectsPacker:
    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.free: List[Tuple[int, int, int, int]] = [(0, 0, self.width, self.height)]

    def insert(self, rw: int, rh: int) -> Optional[Tuple[int, int]]:
        best_score = (10**9, 10**9)
        best_rect: Optional[Tuple[int, int, int, int]] = None
        for fx, fy, fw, fh in self.free:
            if rw <= fw and rh <= fh:
                leftover_h = fh - rh
                leftover_w = fw - rw
                short_side = min(leftover_w, leftover_h)
                long_side = max(leftover_w, leftover_h)
                score = (short_side, long_side)
                if score < best_score:
                    best_score = score
                    best_rect = (fx, fy, rw, rh)
        if best_rect is None:
            return None
        self._split_free(best_rect)
        self._prune_free()
        return (best_rect[0], best_rect[1])

    def _split_free(self, placed: Tuple[int, int, int, int]) -> None:
        px, py, pw, ph = placed
        new_free: List[Tuple[int, int, int, int]] = []
        for fx, fy, fw, fh in self.free:
            if px >= fx + fw or px + pw <= fx or py >= fy + fh or py + ph <= fy:
                new_free.append((fx, fy, fw, fh))
                continue
            if py > fy:
                new_free.append((fx, fy, fw, py - fy))
            if py + ph < fy + fh:
                new_free.append((fx, py + ph, fw, (fy + fh) - (py + ph)))
            if px > fx:
                new_free.append((fx, fy, px - fx, fh))
            if px + pw < fx + fw:
                new_free.append((px + pw, fy, (fx + fw) - (px + pw), fh))
        self.free = new_free

    def _prune_free(self) -> None:
        pruned: List[Tuple[int, int, int, int]] = []
        n = len(self.free)
        for i in range(n):
            ax, ay, aw, ah = self.free[i]
            contained = False
            for j in range(n):
                if i == j:
                    continue
                bx, by, bw, bh = self.free[j]
                if ax >= bx and ay >= by and ax + aw <= bx + bw and ay + ah <= by + bh:
                    contained = True
                    break
            if not contained:
                pruned.append((ax, ay, aw, ah))
        self.free = pruned


def _project_mesh_face_2d(
    verts: Dict[str, List[float]],
    v_ids: Sequence[str],
) -> Tuple[Dict[str, Tuple[float, float]], float, float, float, float]:
    """Project mesh face vertices onto an orthonormal 2D plane in face space."""
    pts = [np.asarray(verts[vid], dtype=np.float64) for vid in v_ids]
    p0 = pts[0]
    normal = np.zeros(3, dtype=np.float64)
    for i in range(1, len(pts) - 1):
        normal += np.cross(pts[i] - p0, pts[i + 1] - p0)
    n_len = float(np.linalg.norm(normal))
    if n_len < 1e-9:
        return ({vid: (0.0, 0.0) for vid in v_ids}, 0.0, 1.0, 0.0, 1.0)
    n_hat = normal / n_len

    # Prefer horizontal U axis when face isn't completely flat
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n_hat, world_up))) > 0.92:
        u_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        u_axis = np.cross(world_up, n_hat)
    u_axis = u_axis - n_hat * float(np.dot(u_axis, n_hat))
    u_len = float(np.linalg.norm(u_axis))
    if u_len < 1e-9:
        u_axis = pts[1] - p0
        u_axis = u_axis - n_hat * float(np.dot(u_axis, n_hat))
        u_len = float(np.linalg.norm(u_axis))
    u_axis /= max(u_len, 1e-9)
    v_axis = np.cross(n_hat, u_axis)

    coords: Dict[str, Tuple[float, float]] = {}
    us: List[float] = []
    vs: List[float] = []
    for vid, pt in zip(v_ids, pts):
        rel = pt - p0
        u = float(np.dot(rel, u_axis))
        v = float(np.dot(rel, v_axis))
        coords[vid] = (u, v)
        us.append(u)
        vs.append(v)
    return (coords, min(us), max(us), min(vs), max(vs))


def mirror_uvs(uv: Sequence[float]) -> List[float]:
    """Horizontally flip a cube face UV box `[u1, v1, u2, v2]` -> `[u2, v1, u1, v2]`."""
    return [float(uv[2]), float(uv[1]), float(uv[0]), float(uv[3])]


def _lookup_paint_callback(
    paint_callbacks: Any,
    elem: Any,
    face_key: str,
) -> Optional[PaintCallback]:
    if paint_callbacks is None:
        return None
    if callable(paint_callbacks):
        return paint_callbacks
    if isinstance(paint_callbacks, dict):
        for k in (
            (elem.uuid, face_key),
            (elem.name, face_key),
            elem.uuid,
            elem.name,
            "*",
        ):
            if k in paint_callbacks:
                return paint_callbacks[k]
    return None


def _default_tile_color(elem: Any, face_key: str) -> RGBA:
    palette = (
        "#6d879b", "#9b7e6d", "#6d9b7f", "#9b8c6d",
        "#7d6d9b", "#9b6d7c", "#5e8f8b", "#8a8f63",
    )
    base = palette[int(getattr(elem, "color", 0)) % len(palette)]
    ramp = hue_shift_ramp(base, 5)
    if face_key == "up":
        return ramp[3]
    if face_key == "down":
        return ramp[0]
    if face_key in ("east", "north"):
        return ramp[2]
    return ramp[1]


def _paste_with_extrusion(
    atlas_arr: np.ndarray,
    tile_arr: np.ndarray,
    x: int,
    y: int,
    ext: int,
) -> None:
    th, tw, _ = tile_arr.shape
    ah, aw, _ = atlas_arr.shape
    atlas_arr[y : y + th, x : x + tw] = tile_arr
    if ext <= 0:
        return
    # Clamp-extrude 4 edges and corners without stepping outside atlas bounds
    x0, y0 = max(0, x - ext), max(0, y - ext)
    x1, y1 = min(aw, x + tw + ext), min(ah, y + th + ext)
    if y0 < y:
        atlas_arr[y0:y, x : x + tw] = tile_arr[0:1, :]
    if y + th < y1:
        atlas_arr[y + th : y1, x : x + tw] = tile_arr[th - 1 : th, :]
    if x0 < x:
        atlas_arr[y : y + th, x0:x] = tile_arr[:, 0:1]
    if x + tw < x1:
        atlas_arr[y : y + th, x + tw : x1] = tile_arr[:, tw - 1 : tw]
    if y0 < y and x0 < x:
        atlas_arr[y0:y, x0:x] = tile_arr[0, 0]
    if y0 < y and x + tw < x1:
        atlas_arr[y0:y, x + tw : x1] = tile_arr[0, tw - 1]
    if y + th < y1 and x0 < x:
        atlas_arr[y + th : y1, x0:x] = tile_arr[th - 1, 0]
    if y + th < y1 and x + tw < x1:
        atlas_arr[y + th : y1, x + tw : x1] = tile_arr[th - 1, tw - 1]


_ATLAS_SIZE_CANDIDATES: Tuple[Tuple[int, int], ...] = (
    (64, 64),
    (128, 64),
    (64, 128),
    (128, 128),
    (256, 128),
    (128, 256),
    (256, 256),
    (512, 256),
    (256, 512),
    (512, 512),
    (1024, 512),
    (512, 1024),
    (1024, 1024),
)


def pack_project_uvs(
    project: BBModelProject,
    px_per_unit: float = 1.0,
    paint_callbacks: Optional[Union[Dict[Any, PaintCallback], PaintCallback]] = None,
    padding: int = 1,
    max_size: int = 1024,
    min_size: int = 64,
    extrude: bool = True,
    *,
    atlas_size: Optional[Union[int, Tuple[int, int]]] = None,
    resolution: Optional[Union[int, Tuple[int, int]]] = None,
    share_key_fn: Optional[Callable[[Any, str], Any]] = None,
    post_bleed_transparent: bool = True,
) -> Tuple[Image.Image, Dict[Tuple[str, str], Dict[str, Any]]]:
    """Pack all active cube & mesh faces into a power-of-2 atlas at locked texel density.

    Tests both square and 2:1 / 1:2 rectangular power-of-2 atlas dimensions
    sorted by area (smallest first) unless an explicit `atlas_size` or `resolution`
    is supplied.

    Parameters
    ----------
    share_key_fn:
        Optional callback `share_key_fn(elem, face_key) -> hashable | None`.
        When two faces return the same non-None key (and matching pixel dimensions
        and element kind), they share a single packed UV island and the paint
        callback is invoked only once for that island.
    post_bleed_transparent:
        When True (default), runs `bleed_transparent_rgb(atlas, passes=2)` after
        packing to eliminate dark `(0, 0, 0, 0)` edge halos while keeping alpha
        strictly binary.

    Respects cube `inflate`, culls degenerate edge faces on zero-thickness planes,
    supports per-face paint callbacks returning native-resolution RGBA PIL images,
    optionally extrudes border pixels to eliminate edge bleeding, embeds the PNG
    into `project`, and returns `(atlas_image, uv_map_info)`.
    """
    ppu = max(0.05, float(px_per_unit))
    pad = max(0, int(padding))
    items: List[Dict[str, Any]] = []
    eps = 1e-6

    for el in project.elements:
        if isinstance(el, BBCube):
            inf = float(el.inflate)
            dx = max(0.0, (float(el.to_pt[0]) - float(el.from_pt[0])) + 2.0 * inf)
            dy = max(0.0, (float(el.to_pt[1]) - float(el.from_pt[1])) + 2.0 * inf)
            dz = max(0.0, (float(el.to_pt[2]) - float(el.from_pt[2])) + 2.0 * inf)

            face_dims: Dict[str, Tuple[float, float]] = {
                "north": (dx, dy),
                "south": (dx, dy),
                "east": (dz, dy),
                "west": (dz, dy),
                "up": (dx, dz),
                "down": (dx, dz),
            }
            for fn in FACE_NAMES:
                fdata = el.faces.get(fn)
                if fdata is None or fdata.get("texture") is None:
                    continue
                ew, eh = face_dims[fn]
                if ew < eps or eh < eps:
                    # Cull degenerate zero-area face
                    el.faces[fn] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
                    continue
                w_px = max(1, int(round(ew * ppu)))
                h_px = max(1, int(round(eh * ppu)))
                skey = share_key_fn(el, fn) if share_key_fn is not None else None
                items.append({
                    "elem": el,
                    "face_key": fn,
                    "kind": "cube",
                    "w": w_px,
                    "h": h_px,
                    "share_key": skey,
                })
        elif isinstance(el, BBMesh):
            for fid, fdata in el.faces.items():
                if fdata.get("texture") is None:
                    continue
                vids = fdata.get("vertices", [])
                if len(vids) < 3:
                    continue
                coords, min_u, max_u, min_v, max_v = _project_mesh_face_2d(el.vertices, vids)
                span_u = max_u - min_u
                span_v = max_v - min_v
                w_px = max(1, int(round(span_u * ppu)))
                h_px = max(1, int(round(span_v * ppu)))
                skey = share_key_fn(el, fid) if share_key_fn is not None else None
                items.append({
                    "elem": el,
                    "face_key": fid,
                    "kind": "mesh",
                    "w": w_px,
                    "h": h_px,
                    "coords": coords,
                    "min_u": min_u,
                    "max_u": max_u,
                    "min_v": min_v,
                    "max_v": max_v,
                    "share_key": skey,
                })

    # Group faces sharing the same non-None share_key (with matching kind & pixel size)
    # into a single packed island slot so shared UVs save atlas area cleanly.
    pack_groups: List[Dict[str, Any]] = []
    shared_lookup: Dict[Tuple[Any, str, int, int], Dict[str, Any]] = {}
    for it in items:
        skey = it["share_key"]
        if skey is not None:
            full_key = (skey, it["kind"], it["w"], it["h"])
            existing = shared_lookup.get(full_key)
            if existing is not None:
                existing["members"].append(it)
                continue
            grp = {
                "leader": it,
                "members": [it],
                "w": it["w"],
                "h": it["h"],
                "share_key": skey,
            }
            shared_lookup[full_key] = grp
            pack_groups.append(grp)
        else:
            pack_groups.append({
                "leader": it,
                "members": [it],
                "w": it["w"],
                "h": it["h"],
                "share_key": None,
            })

    # Largest height/area first for tight MaxRects packing
    pack_groups.sort(key=lambda g: (max(g["w"], g["h"]), g["w"] * g["h"], g["w"]), reverse=True)

    # Candidate power-of-2 atlas dimensions (square + 2:1 / 1:2 sorted by area)
    fixed_sz = atlas_size if atlas_size is not None else resolution
    if fixed_sz is not None:
        if isinstance(fixed_sz, int):
            sizes: List[Tuple[int, int]] = [(max(1, int(fixed_sz)), max(1, int(fixed_sz)))]
        else:
            sizes = [(max(1, int(fixed_sz[0])), max(1, int(fixed_sz[1])))]
    else:
        lo_sz = max(64, int(min_size))
        hi_sz = max(lo_sz, int(max_size))
        sizes = [
            (cw, ch)
            for (cw, ch) in _ATLAS_SIZE_CANDIDATES
            if min(cw, ch) >= lo_sz and max(cw, ch) <= hi_sz
        ]
        if not sizes:
            # Handle custom max_size > 1024 cleanly
            p2 = 64
            while p2 < lo_sz:
                p2 *= 2
            extra: List[Tuple[int, int]] = []
            while p2 <= hi_sz:
                extra.append((p2, p2))
                if p2 * 2 <= hi_sz:
                    extra.append((p2 * 2, p2))
                    extra.append((p2, p2 * 2))
                p2 *= 2
            sizes = sorted(set(extra), key=lambda s: (s[0] * s[1], 0 if s[0] == s[1] else 1, -s[0]))
        if not sizes:
            sizes = [(hi_sz, hi_sz)]

    # Try packing with requested extrusion & padding, gracefully tightening only if needed
    attempts = [(1 if extrude else 0, pad)]
    if extrude and pad > 0:
        attempts.append((1, 0))
    if extrude:
        attempts.append((0, pad))
    if pad > 0:
        attempts.append((0, 0))

    chosen_size: Optional[Tuple[int, int]] = None
    chosen_ext = 0
    placements: List[Tuple[int, int]] = []

    for ext_try, gap_try in attempts:
        for atlas_w, atlas_h in sizes:
            packer = _MaxRectsPacker(atlas_w, atlas_h)
            cur_places: List[Tuple[int, int]] = []
            ok = True
            for grp in pack_groups:
                slot_w = grp["w"] + 2 * ext_try + gap_try
                slot_h = grp["h"] + 2 * ext_try + gap_try
                pos = packer.insert(slot_w, slot_h)
                if pos is None:
                    ok = False
                    break
                cur_places.append((pos[0] + ext_try, pos[1] + ext_try))
            if ok:
                chosen_size = (atlas_w, atlas_h)
                chosen_ext = ext_try
                placements = cur_places
                break
        if chosen_size is not None:
            break

    if chosen_size is None:
        raise ValueError(
            f"Unable to pack {len(pack_groups)} UV islands ({len(items)} faces) "
            f"at px_per_unit={ppu} into candidates {sizes}."
        )

    atlas_w, atlas_h = chosen_size
    atlas_arr = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
    uv_map_info: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for grp, (x, y) in zip(pack_groups, placements):
        leader = grp["leader"]
        el_lead = leader["elem"]
        fkey_lead = leader["face_key"]
        w_px, h_px = leader["w"], leader["h"]

        cb = _lookup_paint_callback(paint_callbacks, el_lead, fkey_lead)
        tile_img: Optional[Image.Image] = None
        if cb is not None:
            tile_img = cb(el_lead, fkey_lead, w_px, h_px)

        if tile_img is None:
            col = _default_tile_color(el_lead, fkey_lead)
            tile_img = painted_metal(w_px, h_px, base_color=col, seed=abs(hash((el_lead.name, fkey_lead))) % 10000, panel_seams=(w_px >= 6 and h_px >= 6), ao=True)
        else:
            tile_img = tile_img.convert("RGBA")
            if tile_img.size != (w_px, h_px):
                tile_img = tile_img.resize((w_px, h_px), resample=Image.NEAREST)

        _paste_with_extrusion(atlas_arr, np.asarray(tile_img, dtype=np.uint8), x, y, chosen_ext)

        is_shared = len(grp["members"]) > 1
        for it in grp["members"]:
            el = it["elem"]
            fkey = it["face_key"]
            if it["kind"] == "cube":
                uv_box = [float(x), float(y), float(x + w_px), float(y + h_px)]
                el.faces[fkey]["uv"] = uv_box
                el.faces[fkey]["texture"] = 0
                info: Dict[str, Any] = {"rect": (x, y, w_px, h_px), "uv": uv_box, "name": el.name}
            else:
                span_u = max(it["max_u"] - it["min_u"], 1e-6)
                span_v = max(it["max_v"] - it["min_v"], 1e-6)
                uv_dict: Dict[str, List[float]] = {}
                for vid, (u, v) in it["coords"].items():
                    px_u = float(np.clip(x + (u - it["min_u"]) / span_u * w_px, x, x + w_px))
                    px_v = float(np.clip(y + (it["max_v"] - v) / span_v * h_px, y, y + h_px))
                    uv_dict[vid] = [round(px_u, 4), round(px_v, 4)]
                el.faces[fkey]["uv"] = uv_dict
                el.faces[fkey]["texture"] = 0
                info = {"rect": (x, y, w_px, h_px), "uv": uv_dict, "name": el.name}
            if is_shared:
                info["shared_key"] = grp["share_key"]
            uv_map_info[(el.uuid, fkey)] = info

    atlas_img = Image.fromarray(atlas_arr, mode="RGBA")
    if post_bleed_transparent:
        atlas_img = bleed_transparent_rgb(atlas_img, passes=2)
    project.set_texture_atlas(atlas_img, name="atlas.png")
    return (atlas_img, uv_map_info)


__all__ = [
    "parse_color",
    "rgb_to_hsv",
    "hsv_to_rgb",
    "hue_shift_ramp",
    "apply_baked_ao",
    "painted_metal",
    "automotive_gloss_with_reflection",
    "project_world_clearcoat",
    "tinted_glass_streak",
    "carbon_weave",
    "weathered_wood_planks",
    "wood_slat_palette",
    "corrugated_rust_metal",
    "DARK_MORTAR_HEX",
    "brick_masonry",
    "stucco_concrete",
    "roof_shingles",
    "BURGUNDY_SHRUB_PALETTE",
    "bleed_transparent_rgb",
    "prune_isolated_alpha_pixels",
    "circular_tree_grate",
    "alpha_foliage_cluster",
    "alpha_curtain_drapery",
    "FONT_3X5",
    "FONT_5X7",
    "draw_pixel_text",
    "draw_arrow",
    "make_stencil_plate",
    "draw_stencil_on_canvas",
    "make_directional_face_texture",
    "mirror_uvs",
    "pack_project_uvs",
]
