---
name: minecraft-lowpoly-modeling
description: Create, texture, validate, and render verified Minecraft low-poly 3D models (props, foliage, vehicles, architecture, dioramas) in Blockbench .bbmodel format (v4.10/v5.0), supporting both Hybrid (cube + mesh) and Cube-Only (Java 1.21.11+ / Bedrock / ModelEngine) profiles with locked texel density, hue-shifted pixel-art textures, baked AO, and binary alpha cutouts.
---

# `minecraft-lowpoly-modeling` (v1.0.1 — Production Ready)

> **Status:** **v1.0.1 Production Ready** — Rosetta Stone **PASS** + Curriculum **Tier 1 Urban Props (`83/100`)**, **Tier 2 Foliage & Cutouts (`82/100`)**, **Tier 3 Rotated-Cube Supercar (`82/100`)**, **Tier 4 Hybrid Modular Gazebo Diorama (`89/100`)** + Blind Holdouts **Tier 5 (`88/100` & `91/100`)**. All verified with `0` linter errors and snapshotted at `v1.0.1`.

## Quick Architecture Overview
- **Format:** Blockbench `.bbmodel` (`format_version: "4.10"`, `model_format: "free"`, `box_uv: false`, base64-embedded RGBA PNG atlas).
- **Profiles:**
  - `free` (Hybrid): combines `cube` + `mesh` elements for hip/pitched roofs, ridge caps, octagonal canopies, parabolic dishes, and flat ground quads (export via Blockbench to glTF/OBJ/Blender).
  - `cube_only`: pure rotated `cube` elements exportable directly to Minecraft Java `1.21.11+` (`export_java_1_21_11()`), Bedrock `.geo.json`, and ModelEngine/BetterModel.
- **Coordinates & Scale:** `1 block = 16 BB units = 1.0 m`; Steve = `28.8u` (`1.8 m`); `+X East`, `+Y Up`, `+Z South (Front)`; Euler rotation order **`ZYX`** (`Rz @ Ry @ Rx`) in degrees around `origin`.
- **Texel Density Tiers:** **`1.0 px/u` (`16 px/block`)** for architecture, props, hedges, and dioramas; **`2.0 px/u` (`32 px/block`)** for hero vehicles, signage, plates, and intricate close-up cutouts (e.g., radial grates).

## Explicit Prohibitions
- **NEVER import private `_`-prefixed helpers** (e.g., `_MaxRectsPacker`, `_lerp_hue`, `_new_canvas`) from `bbmodel_lib` or `pixelart_lib`. Always use documented public APIs (`pack_project_uvs(..., share_key_fn=...)`, `project_world_clearcoat()`, `add_wheel_arch()`, `add_hip_roof()`, `snap_dim()`, `normalize_upright_angle()`, etc.).
- **NEVER read or hand-edit raw `.bbmodel` JSON files** directly when building, inspecting, or debugging models. Always use `bbmodel_lib.py`, `validate_bbmodel.py`, and `render_studio.py`.
- **NEVER use semi-transparent alpha (`1–254`)** — cutouts must be strictly binary `{0, 255}` with a `1 px` transparent outer gutter.

## Archetype Routing Table

| Subject / Archetype | Reference Docs (Read First) | Canonical Example | Profile & Density |
| :--- | :--- | :--- | :--- |
| **Urban props, bins, benches, dumpsters, crates** | [`style_dna_and_scale.md`](references/style_dna_and_scale.md), [`props_and_foliage.md`](references/props_and_foliage.md) | [`tier1_dumpster_bench.py`](examples/tier1_dumpster_bench.py) | `cube_only`, `1.0 px/u` |
| **Hedges, shrubs, plants, tree grates, alpha cutouts** | [`style_dna_and_scale.md`](references/style_dna_and_scale.md), [`props_and_foliage.md`](references/props_and_foliage.md) | [`tier2_foliage_hedge.py`](examples/tier2_foliage_hedge.py) | `cube_only`, `2.0 px/u` |
| **Cars, supercars, trucks, rotated-cube vehicles** | [`style_dna_and_scale.md`](references/style_dna_and_scale.md), [`vehicles.md`](references/vehicles.md) | [`tier3_supercar.py`](examples/tier3_supercar.py) | `cube_only`, `2.0 px/u` |
| **Buildings, gazebos, porches, interiors, dioramas** | [`style_dna_and_scale.md`](references/style_dna_and_scale.md), [`architecture_modular.md`](references/architecture_modular.md) | [`tier4_diorama_gazebo.py`](examples/tier4_diorama_gazebo.py) | `free`, `1.0 px/u` |
| **Engine export (Java `1.21.11+`, Bedrock, ModelEngine, glTF)** | [`export_profiles.md`](references/export_profiles.md) | Any matching tier example | Per target table |

## Public API Quick Index (`scripts/`)

### [`bbmodel_lib.py`](scripts/bbmodel_lib.py) — Geometry, Transforms, Mirroring & Export
- **Core builder:** `BBModelProject`, `BBGroup`, `BBCube`, `BBMesh`, `add_group()`, `add_cube()`, `add_mesh()`, `set_texture_atlas()`, `save()`, `load()`.
- **Math & normalization:** `euler_zyx_matrix()`, `matrix_to_euler_zyx()`, `align_z_axis_to_vec()`, `transform_point()`, `apply_parent_chain()`, `mirror_rotation_x()`, `snap_dim(v, step=0.5)`, `normalize_upright_angle(deg)` (clamps `[-90°, +90°]`).
- **Symmetry:** `mirror_x()` — duplicates/mirrors across `X=0`, preserves `ZYX` handedness, flips UVs & winding, and **smartly swaps `_L_` ↔ `_R_` tokens** (no `_L_R` double suffixes).
- **Mesh helpers (`free`):** `add_pitched_roof()`, `add_hip_roof(..., ridge_len=0.0, overhang=0.0, thickness=0.0, open_bottom=True)`, `add_octagonal_canopy(..., open_bottom=False, thickness=0.0)`, `add_parabolic_dish()`, `add_beveled_box()`.
- **Parametric macros:** `add_segmented_wheel()`, `add_wheel_arch(..., segments=11, include_legs=True, include_backwall=False)`, `add_catenary_wire()`, `add_caster_wheel()`, `add_sloped_enclosure_top()`, `add_foliage_cluster()`.
- **Export:** `export_java_1_21_11(path, texture_ref="minecraft:block/model")` (`cube_only`; raises `ValueError` on meshes).

### [`pixelart_lib.py`](scripts/pixelart_lib.py) — Locked-Density Atlas Packer & Painters
- **Atlas packer:** `pack_project_uvs(project, px_per_unit=1.0, paint_callbacks=..., padding=1, max_size=1024, min_size=64, extrude=True, share_key_fn=..., post_bleed_transparent=True)` — MaxRects POT packer with island sharing, edge extrusion, and RGB bleed.
- **Color & AO:** `hue_shift_ramp()` (warm-wood shadow guard), `apply_baked_ao()`, `wood_slat_palette()`, `bleed_transparent_rgb(img, passes=2)`, `prune_isolated_alpha_pixels()`.
- **Materials:** `painted_metal(..., noise_strength=0.03, rust_spots=0.0)`, `automotive_gloss_with_reflection(..., with_streak=False)`, `project_world_clearcoat(w, h, face_corners_world, base_color=...)`, `tinted_glass_streak()`, `carbon_weave()`, `weathered_wood_planks()`, `corrugated_rust_metal()`, `brick_masonry(..., mortar_preset="dark")`, `stucco_concrete(..., weathering=0.3, noise_strength=0.08)`, `roof_shingles()`.
- **Cutouts & grates:** `alpha_curtain_drapery(..., style="straight"|"tied_left"|"tied_right", tie_color=None)`, `alpha_foliage_cluster(..., style="compact"|"spray", prune_isolated=True)`, `circular_tree_grate()`, `BURGUNDY_SHRUB_PALETTE`.
- **Decals & text:** `make_stencil_plate()`, `draw_stencil_on_canvas()`, `draw_pixel_text()`, `draw_arrow()`.

### [`validate_bbmodel.py`](scripts/validate_bbmodel.py) & [`render_studio.py`](scripts/render_studio.py)
- **`validate_bbmodel.py`:** Pure-Python linter checking schema/UUIDs, bounds, degenerate cubes, exact world-space Z-fighting (`< 0.004u`), floating islands, texel density (`> 15%`), raw-pixel binary alpha (`{0, 255}`), flat shading, `atlas_utilization`, `palette_bloat`, `floor_penetration`, `cutout_border_bleed`, and `inverted_rotation`.
- **`render_studio.py`:** Headless Blender 5.3.1 EEVEE studio renderer outputting `*_turnaround_sheet.png` (8 panels w/ Steve `28.8u` silhouette, 16u grid, viewport & wireframe), `*_closeup_sheet.png` (4 close-ups), and `*_atlas_debug.png` (4× nearest-neighbor atlas).

## Core 6-Step Workflow
1. **Pick profile & density:** Choose `free` vs `cube_only` and `1.0` vs `2.0 px/u` from the Archetype Routing Table above.
2. **Build clean geometry:** Use integer units (`1.0 px/u`) or `snap_dim(..., 0.5)` (`2.0 px/u`). Inset decals/trim `>= 0.01–0.02u` (odd wire/arch segments `0.015–0.025u`). Ground bases flush at `y = 0.0` and keep `|rot_x|, |rot_z| <= 90°`. For symmetric models, build `+X` first and `mirror_x()` **after** packing.
3. **Cull occluded faces:** Set strictly hidden interior/bottom faces to `texture: None` so atlas pixels stay dense. Keep standoff back faces textured.
4. **Pack & paint textures:** Call `pack_project_uvs(..., padding=1, extrude=True, share_key_fn=..., post_bleed_transparent=True)` with tight 4–6 tone hue-shifted ramps, low-noise stucco (`0.0–0.06`), dark mortar (`mortar_preset="dark"`), and `1 px` transparent gutters on all cutouts.
5. **Validate (`0` errors target):** Run `validate_bbmodel.py` (see exact CLI below) and fix every error and actionable warning.
6. **Render & visually audit:** Run `render_studio.py` and inspect all 3 output PNG sheets using the Visual Self-Audit Checklist before finalizing.

## Exact CLI Commands

Set `<SKILL_DIR>` to the installed skill root — works identically from a workspace (`.agents/skills/minecraft-lowpoly-modeling`) or global install (`~/.gemini/config/skills/minecraft-lowpoly-modeling`). Invoke with `python` on `PATH` or a project `.venv` (e.g., `.venv\Scripts\python.exe`). **Requirements:** `pillow`, `numpy` (plus `blender` on `PATH` or standard Windows install path for `render_studio.py`).

```powershell
# 1. Validate a model (substitute --profile free|cube_only and --expected-density 1.0|2.0)
python <SKILL_DIR>/scripts/validate_bbmodel.py `
  path/to/model.bbmodel --profile free --expected-density 1.0 --summary --json-out path/to/lint.json

# Cube-only hero vehicle example (2.0 px/u)
python <SKILL_DIR>/scripts/validate_bbmodel.py `
  path/to/car.bbmodel --profile cube_only --expected-density 2.0 --summary --json-out path/to/lint.json

# 2. Render studio turnaround, close-up, and 4x atlas debug sheets
python <SKILL_DIR>/scripts/render_studio.py `
  path/to/model.bbmodel --out-dir path/to/renders
```

Optional flags: `validate_bbmodel.py --expected-size X,Y,Z`; `render_studio.py --prefix <name> --panel-size 512 --ortho-right`.

## Visual Self-Audit Checklist (Inspect All 3 Sheets)
- **Turnaround (`turnaround_sheet.png`, P1–P8):**
  - **Silhouette & Steve scale (`P4`):** Proportions feel grounded and accurate next to the `28.8u` Steve silhouette; clear headroom in doors/gazebos; clean planform taper in Ortho Top (`P6`).
  - **Ground contact & islands:** Zero floating elements, zero below-ground tire/base clipping (`min_y >= 0.0`).
  - **Anti-occlusion & 360° polish:** Hero storytelling props (AC unit, boxes, signage, hearth, exhausts) read clearly in `P1`/`P2`/`P3`/`P5`, not buried in tight corners. Rear faces carry intentional relief (pilasters, vents, louvers, plates).
  - **Wireframe hygiene (`P8`):** Crisp low-poly quads/cubes, zero triangulated soup, zero unexpected inverted faces.
- **Close-Ups (`closeup_sheet.png`, C1–C4):**
  - **Zero Z-fighting & clean seams:** No flickering stripes on roofs, arches, trim, or wires; hip-ridge caps and apex finial close roof seams cleanly with zero pinhole dots.
  - **Binary alpha cutouts & top fill:** Crisp hard-edged `{0, 255}` foliage/drapery with zero halos or border clipping; curtains sit flush on decks (`1u` gutter trick) with matching tie-back/collar tones; planters read lush in both `C2` and `P6` Ortho Top (via tilted crown cards).
  - **Recessed & fine craft:** Recesses (fork pockets, headlights, intakes, BBQ hearth) look deep and closed; decals/plates legible with `>= 2 px` quiet margins.
- **Atlas Debug (`atlas_debug.png`):**
  - **Density, padding & gutters:** Square texels, zero stretched islands, `padding=1` with `extrude=True` bleed, clear `0`-alpha gutters around every cutout sprite, compact hue-shifted palette (no neon/purple red AO, no salt-and-pepper stucco speckle, no stray black pixels around cutouts).

## Canonical Examples (`examples/`)
- [`examples/tier1_dumpster_bench.py`](examples/tier1_dumpster_bench.py) — `cube_only` (`1.0 px/u`) urban dumpster + slatted park bench (`100` cubes, `128×64`, `97.5%`, `34` RGB, Critic `83/100`).
- [`examples/tier2_foliage_hedge.py`](examples/tier2_foliage_hedge.py) — `cube_only` (`2.0 px/u`) boxwood hedge + burgundy spray shrub + radial tree grate (`82` cubes, `52` cutout planes, `128×128`, `59.6%`, `30` RGB, Critic `82/100`).
- [`examples/tier3_supercar.py`](examples/tier3_supercar.py) — `cube_only` (`2.0 px/u`) rotated-cube `765LT`-inspired supercar (`453` cubes, `0` density offenders, `512×256`, `97.0%`, `62` RGB, Critic `82/100`).
- [`examples/tier4_diorama_gazebo.py`](examples/tier4_diorama_gazebo.py) — `free` (`1.0 px/u`) dual-tier hip gazebo diorama + courtyard wing + AC unit + lush planters + socketed lights (`187` cubes + `13` meshes, `256×256`, `110` RGB, `0` errors, Critic `89/100`).
