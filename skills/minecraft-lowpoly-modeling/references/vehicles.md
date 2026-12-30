# Vehicles & Rotated-Cube Automotive Reference (`cube_only` & Hybrid)

Empirical rules distilled from **Tier 3** (`765LT`-inspired low-poly sports supercar in strict `cube_only` profile, `82/100`, `errors=0, warnings=0`, `453` cubes, `256×512` atlas at `97.0%` coverage). Reference anchors: yellow sports supercar and red mid-engine supercar (`765LT`) detail sheet.

---

## 1. Proportions & Aerodynamic Envelope (`1 block = 16u = 1.0m`)

- **Steve reference:** `1.8m = 28.8u`. An exotic mid-engine supercar reads low-slung at **`0.62–0.67×` Steve height**.
- **Canonical footprint (`+Z` South = Front):**
  - Length: **`74–75u`** (`4.62–4.69` blocks)
  - Width: **`32u`** (`2.00` blocks) across rear haunches
  - Height: **`18–19u`** (`1.12–1.19` blocks) at cabin roof crown
  - Staggered wheels: Front Ø **`~10.2–10.8u`**, Rear Ø **`~11.0–11.4u`**, **ALL 4 tires grounded exact at `min_y = 0.000u`**
- **Planform hourglass flow (Top Ortho `P6`):** Taper front nose corners inward, flare front arches (`~±15u`), pinch door waist smoothly (`door-to-rear-arch width ratio >= 0.78–0.82` avoids overly boxy abrupt steps), flare muscular rear haunches (`±16u`), and taper rear bumper corners inward (`±14–15°` yawed wraps).
- **Wing & greenhouse balance:** Keep street/longtail rear wing height **`<= 1.0×` cabin roof crown** (`~16–18u`) unless building a track GT variant. Crown the roof gently with inward-rolled side-bevel rails (`8–12°` roll overlapping `roof_main`) instead of stacked flat "wedding-cake" horizontal slabs with air gaps.

---

## 2. `cube_only` Multi-Axis Rotation & `mirror_x()` Rules

- **Pack UVs BEFORE `mirror_x()`:** Build the **`+X` (Left)** half, run `pack_project_uvs()`, then duplicate to **`-X` (Right)** with `mirror_x()` so mirrored panels share UV islands cleanly (`256×512` instead of `1024×1024`, zero density drift).
- **Clean mirror naming:** Normalize internal `_L_` → `_R_` tokens rather than blindly appending `_R` (avoid double-suffix names like `arch_F_L_flare_0_R`).
- **Euler `ZYX` front-corner yaw signs (`+Z` Front):** On the **`+X` (Left)** front corner, **positive `+Y` yaw** (`+20°..+26°`) sweeps a nose cheek/splitter/headlight **backward** around the front corner; negative yaw makes corners jut awkwardly forward.
- **Upright rotation normalization (`|rot_x|, |rot_z| <= 90°`):** Never leave sloped slabs at `rot_x ≈ 165°–176°` (which flips the dark shadowed bottom face upward toward `+Y`). Normalize `164.733° → -15.267°` and `176.309° → -3.691°`. `validate_bbmodel.py` flags any cube with `|rot_x| > 90°` or `|rot_z| > 90°` as `[WARN:inverted_rotation]`.

---

## 3. Sculpted Details Without Gaps or Z-Fighting

- **Half-unit snapping (`snap05()`):** Snap cube dimensions to multiples of **`0.50u`** at **`2.0 px/u` (`32 px/block`)** so every face produces exact integer pixel sizes. This single habit dropped Tier 3 texel density offenders from **`274` → `0`** across `2,526` faces (`2.000–2.083 px/u`)!
- **Flush hood-to-fender blending:** Join sloped clamshell hood stages to flared front fender crowns using pitch-matched angled cheek-bridge wedges (`roll ≈ 11°–13°`) so zero open triangular canyons show from 3/4 views. Add flanking dark recessed **hood extraction vents** tucked flush into the hood slope.
- **Recessed headlights (no protruding bricks):** Frame dark-backed polygonal housings (`~2.0–2.5u` tall) flush with the sloped fender plane; recess the lens and DRL LED blade **`0.6–0.8u` rearward** inside outer/lower carbon bevels and brow trims.
- **Continuous wheel arches & inner wells:** Use **`9` chord-matched overlapping segments** (`~18.5°` step) with `0.025u` anti-Z-fighting radial stagger and dark inner liners tucked `0.04u` inward. Extend lower arch return legs cleanly down to **`Y = 2.0–2.6u`** to meet rocker skirts, front cheeks, and rear quarters with zero wheel-well gaps.
- **Multi-segment wheels + calipers:** `12`-segment tires & rim lips with alternating even/odd axial widths (eliminating coplanar sidewall Z-fighting), `10` twin-Y gunmetal spokes, crest hubs, `8`-segment brake discs, and high-contrast yellow/red brake calipers visible between spokes.
- **Sealed side air intakes:** Frame a recessed dark duct cavity (floor, ceiling, backwall overlapping rear arch liner and skirt by `0.25u`) with recessed inner slats and a flush body-colored outer aero blade — never float flat vertical black waffle boxes or hollow open ladders.
- **Rear fascia & `765LT` plate:** Pair slim recessed crimson-amber LED taillights, quad center-exit exhausts, a `6`-fin angled carbon diffuser, rear engine louvers over metallic V8 hints, and a centered bitmap pixel-font rear license plate (`23×9 px`, `3x5` crisp font, charcoal digits + crimson suffix).

---

## 4. Glossy Automotive Paint, Glass & Carbon Shading

- **Seamless multi-cube paint:** Use `pixelart_lib.automotive_gloss_with_reflection(..., with_streak=False)` (no independent per-cube random-phase white/salmon slashes that shatter across panel seams!).
- **World-space clearcoat sweep:** When adding glossy softbox highlights across multi-cube hoods, roofs, fenders, and doors, project highlight bands from **shared symmetric world-space `(|X|, Z)` coordinates** with warm coral-red tones (`+15–25%` luminance, never harsh white).
- **Warm-crimson AO clamping (`<= 12°` hue span):** **Never** let `hue_shift_ramp()` pull vivid red/crimson shadows toward `245°` blue-violet — that creates saturated **purple/magenta horizontal stripes** along lower skirts and rear valences. Clamp red AO stops explicitly within deep warm crimson / dark maroon (`signed hue [-3.1°, +6.7°]`, progressive shadow desaturation) confined to the bottom `1–2 px`.
- **Tinted automotive glass:** Use `pixelart_lib.tinted_glass_streak(..., base_color="#1A212C", streak_count=2)` for deep charcoal-navy glass with **`2–3` broad continuous soft muted blue-grey diagonal reflection bands** (`3–5 px` wide on windshields, `1–2 px` on mirrors/side panes) and crisp `1 px` recessed frame AO — never choppy `1 px` zebra stripes.
- **Low-contrast carbon weave:** Use `pixelart_lib.carbon_weave()` (subtle 2×2 diagonal charcoal twill `#1C2026`/`#252B33`) on splitters, skirts, diffusers, wings, and interior vents to eliminate `1 px` moire noise.
- **Explicit forward-axis check:** Verify whether the target plugin or rig expects **`+Z` (South)** or **`-Z` (North)** as forward before placing headlights, grille, mirrors, steering wheel, and license plates.
- **Knobby off-road tire lug ratio:** On all-terrain/utility tires, keep tread lug width wider than the gap between lugs (chunky `~1.5–2:1` lug-to-gap ratio) so tires read solid and rugged rather than spiky or cog-like.
- **Utility weathering & guarded lamps:** For rugged or work vehicles, favor an **opaque lower-panel dust/mud gradient and subtle bumper wear** over glossy clearcoat streaks. Behind dark headlight cages or brush guards, keep a **bright inner hotspot pixel** inside each lens so lamps stay legible from 3/4 views.
- **Cargo bed prop visibility:** Stack open-bed cargo slightly **above the tailgate and side-rail lip** so silhouettes remain readable in low rear 3/4 angles rather than disappearing inside the bed tub.

---

## 5. Texel Density Trade-Off: `16 px/block` vs `32 px/block`

| Metric | `16 px/block` (`1.0 px/u`) | **`32 px/block` (`2.0 px/u`) — Recommended for Hero Vehicles** |
| :--- | :--- | :--- |
| **Pixel-font license plate (`765LT`)** | `~11×4 px` — cramped/unreadable in `3×5` font | **`23×9 px` — razor-sharp at close-up & 3/4 views** |
| **LED DRL blades, exhaust rings, calipers** | Sub-pixel (`0.5–1 px`), loses hollow/layered detail | **Crisp `1–2 px` recessed rims & twin-Y spokes** |
| **Clearcoat & windshield bands** | Stepped/coarse across small angled panels | **Smooth broad diagonal reflection bands** |
| **Atlas footprint (with pre-`mirror_x` packing)** | `128×256` (~`10–15 KB` PNG) | **`256×512` (`97.0%` coverage, `62` RGB colors, tiny file)** |
| **Thin `< 1u` bevel rounding** | Harder to snap (`1.0u` minimum for `1 px`) | **Clean `0.50u` grid (`snap05`) → `0` density offenders** |
| **When to use** | Distant traffic/background vehicles | **Hero supercars, showcase vehicles, close-up renders** |
