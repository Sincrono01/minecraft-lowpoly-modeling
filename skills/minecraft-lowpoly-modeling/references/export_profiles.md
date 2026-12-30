# Export Profiles & Target Engine Guide

Choose the target profile **before** building geometry. A `cube_only` model ports directly to every Minecraft runtime, whereas a `free` (hybrid `cube + mesh`) model unlocks faceted curves, hip roofs, and parabolic dishes for Blockbench, DCC, and web viewers.

---

## 1. Profile Selection Table

| Criteria | `free` (Hybrid `cube` + `mesh`) | `cube_only` (Pure Rotated `cube`) |
| :--- | :--- | :--- |
| **Validator Flag** | `--profile free` (default) | `--profile cube_only` |
| **Allowed Geometry** | `cube` + `mesh` (quads, tris, hip roofs, canopies, dishes, beveled boxes) | Strictly `cube` elements (axis-aligned or rotated) + zero-thickness cutout planes |
| **Best For** | Hero dioramas, gazebos, pitched/hip roofs, RV dishes, faceted showcase cars, radial grates | Urban props, commercial buildings, rotated-cube vehicles, mobs, vanilla resource packs |
| **Java `1.21.11+` JSON** | Not directly supported (raises `ValueError` on `BBMesh`) | Native via `export_java_1_21_11()` |
| **Bedrock `.geo.json`** | Export/convert cubes only (meshes unsupported) | Native via Blockbench export |
| **ModelEngine / BetterModel** | Unsupported (requires bone-rigged cubes) | Native via Blockbench `.bbmodel` import |
| **glTF / OBJ / Blender** | Native via Blockbench export & `render_studio.py` | Native via Blockbench export & `render_studio.py` |

> **Hybrid tip:** Even in `free` mode, keep orthogonal walls, columns, decks, and furniture frames as `cube` elements and reserve `mesh` only for slopes, cones, ridge caps, and thin ground quads.

---

## 2. Minecraft Java Edition `1.21.11+` (`export_java_1_21_11()`)

### Exact Python Usage
```python
from pathlib import Path
from bbmodel_lib import BBModelProject

proj = BBModelProject.load("my_prop.bbmodel")
# Raises ValueError if any BBMesh element exists!
proj.export_java_1_21_11(
    Path("assets/my_pack/models/block/my_prop.json"),
    texture_ref="my_pack:block/my_prop",
)
```

### What `export_java_1_21_11()` Does Automatically
- **Rejects meshes:** Raises `ValueError` if any `BBMesh` element is present.
- **Composes parent-chain transforms:** Flattens `BBGroup` hierarchy rotations and origins (`Rz @ Ry @ Rx`) into world-space `{origin, x, y, z, rescale: false}` element rotations (Java `1.21.11+` supports arbitrary multi-axis Euler rotation).
- **Normalizes UVs to `0..16`:** Converts pixel-space `[u0, v0, u1, v1]` UVs by `16.0 / resolution_w` and `16.0 / resolution_h`, drops culled faces (`texture: None`), and preserves per-face `rotation`.
- **Single-texture reference:** Writes `"textures": {"0": texture_ref, "particle": texture_ref}` and `"texture_size": [w, h]`.

### Resource Pack Layout & Constraints
- Save the extracted PNG atlas to `assets/<namespace>/textures/block/<name>.png` matching `texture_ref`.
- Keep rotations upright (`|rot_x|, |rot_z| <= 90°`) and avoid degenerate zero-volume cubes other than intentional cutout planes.
- For pre-`1.21.11` Java packs (strictly single-axis `{axis, angle}` in `22.5°` increments), restrict element rotations accordingly before exporting inside Blockbench.
- Note: `visible_box` and `display` transforms (`gui`, `thirdperson_righthand`, `fixed`, etc.) can be added inside Blockbench or merged into the exported JSON as needed.

---

## 3. Bedrock Edition (`.geo.json`)
- Open the verified `cube_only` `.bbmodel` in Blockbench and convert project format to **Bedrock Entity** (`File → Convert Project → Bedrock Entity`), then export `Geometry (.geo.json)`.
- **UV mode:** Our pipeline outputs **`box_uv: false` (per-face UV)** at locked texel density (`1.0` or `2.0 px/u`). Keep per-face UV in Bedrock (`format_version >= 1.12.0` supports per-face UV arrays) — do **not** auto-switch to legacy `box_uv: true`, which scrambles custom atlas layouts.
- **Bone hierarchy & pivots:** Top-level Outliner groups become Bedrock `bones` with exact world `pivot` coordinates (`origin`). Place joint pivots cleanly (e.g., wheel centers, lid hinges, doors) before exporting.
- **Transparency:** Use an entity material supporting alpha testing (`entity_alphatest`) for binary `{0, 255}` cutout planes; keep `DoubleSide` / cull-disabled enabled on thin foliage/curtain bones.
- **Forward-Axis Orientation (`+Z South` vs `-Z North`):** This skill authors models facing `+Z South` (standard Blockbench front). Bedrock `.geo.json` entities commonly expect `-Z North` as forward — when exporting, wrap all elements in a root group at `origin = [0, 0, 0]` and rotate `Y = 180°`.

---

## 4. ModelEngine / BetterModel (Entity & Prop Plugins)
- Both plugins ingest Blockbench **`.bbmodel`** files directly using **`cube_only`** geometry and Outliner bone hierarchies.
- **Naming conventions:**
  - `hitbox` — Optional invisible bounding cube defining collision size.
  - `p_body`, `p_head`, `p_mount`, `b_*` — Prefix bone names per plugin convention (e.g., `p_` pivot / seat / passenger bones, `b_` base bones, `h_` head tracking). Keep names lowercase alphanumeric + `_`, with unique names across all bones.
- **Hierarchy & rotations:** Keep parent bone `origin` at real animation pivots (e.g., hinge lines, axles). Remember ModelEngine rigs rely on bone rotations and clean child attachments — avoid deep unnecessary nesting.
- **Textures:** Use power-of-2 atlases (`64×64`, `128×64`, `128×128`, `256×256`, `256×512`) with `padding=1, extrude=True` and strictly binary `{0, 255}` alpha on cutout regions. Avoid oversized `2048+` atlases that bloat resource-pack downloads.
- **Forward-Axis Orientation (`+Z South` vs `-Z North`):** If the target rig/plugin expects `-Z North` forward rather than this skill's `+Z South` default, wrap the model inside a root group at `origin = [0, 0, 0]` and apply `Y = 180°` rotation on export.

---

## 5. glTF / GLB / OBJ (DCC, Web & Showcase Renders)
- Open the **`free`** (hybrid) or `cube_only` `.bbmodel` in Blockbench and export via `File → Export → Export glTF Model` (or `OBJ`).
- **Nearest-neighbor filtering:** Set sampler magnification/minification filters to **`Nearest`** (`NEAREST_MIPMAP_NEAREST` or no mipmaps) in Three.js, Unity, Unreal, or Blender (`tex_node.interpolation = 'Closest'`) to keep crisp pixel-art edges without bilinear blur.
- **Binary alpha cutout:** Set material alpha mode to **`MASK`** with `alphaCutoff = 0.5` (`GREATER_THAN 0.5`, Blender EEVEE `surface_render_method = 'DITHERED'`). Never use alpha blending (`BLEND`) for binary `{0, 255}` foliage or curtains — it causes depth-sorting flicker.
- **Double-sided thin cards:** Enable **`doubleSided: true`** (`DoubleSide` in Three.js / backface culling disabled) on materials containing zero-thickness cutout planes (foliage, curtains, grates).
- **Scale & orientation:** `1 Minecraft block = 16 BB units = 1.0 m`. Blockbench exports `glTF` right-handed Y-up; apply `0.0625` (`1/16`) scale when importing raw BB units directly into metric engines.
