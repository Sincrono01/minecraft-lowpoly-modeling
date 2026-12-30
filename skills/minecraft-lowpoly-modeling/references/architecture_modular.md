# Modular Architecture & Hybrid Diorama Reference (`free` Hybrid)

Empirical rules distilled from **Tier 4** (Modular Veranda Gazebo Diorama, `89/100`, `0` errors, `0` flat monochromatic faces, `200` elements: `187` cubes + `13` crisp low-poly meshes, `256×256` atlas, `110` RGB colors, locked `1.0 px/u`). Reference anchors: desert RV porch & carport diorama, coastal villa exterior, material & weathering close-ups, and white veranda gazebo with brick chimney.

---

## 1. Hybrid `cube` + `mesh` Strategy & Locked Texel Density
- **Keep orthogonal shells as `cube` elements:** Decks, pavers, columns, perimeter beams, brick courtyard walls, pilasters, furniture frames, BBQ hearths, AC condensers, and boxes stay crisp integer-unit cubes.
- **Reserve `mesh` for sloped & thin features:** Use `bbmodel_lib.add_hip_roof()`, `add_pitched_roof()`, `add_octagonal_canopy()`, triangular hip-ridge cap beams, and single upward-facing horizontal quad meshes (rugs, soil beds) to eliminate degenerate zero-thickness cube errors.
- **Unified `1.0 px/u` (`16 px/block`) density:** Use integer BB-unit dimensions across both cubes and meshes so `pack_project_uvs(..., px_per_unit=1.0)` holds tightly across every face (`0` density offenders across `865` faces in Tier 4).
- **Slope UV alignment (`|n.y| < 0.92`):** Classify mesh faces by world normal before painting/sharing UVs: soffit undersides (`n.y < -0.25`), vertical eave fascias (`|n.y| < 0.25`), and sloped standing-seam roofs (`n.y >= 0.25`). For sloped standing-seam ribs on roofs (`|n.y| < 0.92`), project UVs horizontally along the eave run and up the pitch so seam ribs stay aligned without diagonal UV twisting across triangles.

---

## 2. Dual-Tier Ventilated Hip Roofs & Structural Connections
- **Thickened open-bottom canopies:** Build lower and upper roof tiers with `proj.add_hip_roof(..., thickness=2.0, open_bottom=True)` (or `add_octagonal_canopy(..., thickness=..., open_bottom=True)`) so eaves show crisp fascia thickness and shaded soffits without wasting atlas space or creating dark interior bottom caps.
- **Diagonal hip-ridge caps:** Terminate oblique triangle seams cleanly with triangular-section ridge cap meshes spanning directly from eave corners to the louvered collar / apex base (computed in world space around the midpoint origin, tucked `-0.18` to `-0.20u` into the slope to avoid Z-fighting).
- **Apex finial base cap (no pinhole dots):** Cap upper pyramid peaks with a solid small base block (`4×1×4u` under a `2×2×2u` finial) so Ortho Top (`P6`) shows a crisp architectural cap rather than a dark pinch dot.
- **Corner rafter connectors & collar flashing:** Bridge perimeter beams out into overhanging roof rims with corner eave rafters (`roof_eave_rafter_*`) and inset collar flashing (`0.04u` inside the upper roof rim) so the roof hierarchy stays physically connected with zero `floating_grounded_element` warnings and zero Z-fighting.
- **Palette warmth:** Keep ivory/alabaster canopies warm (`#E8E2D7`–`#F4F0E9`) with low-contrast standing seams spaced widely (`>= 8 px` apart) so oblique hip edges stay smooth against warm ground planes.

---

## 3. Modular Outliner Hierarchy & Grounding
Organize architectural dioramas into clean semantic top-level Outliner groups:
- `structure_shell` — Ground-hugging decks (`y = 0.0`), stepping pavers, columns, collars, fascia beams, angled knee braces, masonry wing walls, pilasters, and curb connectors.
- `roof_mesh` — Dual-tier hip roofs, diagonal hip-ridge caps, eave rafters, louvered vent collar, collar flashing, finial base/cap, and lean-to corrugated awnings.
- `drapery_alpha` — Single-face zero-thickness binary-alpha curtains (`shade=False`, `alpha_cutout=True`).
- `props_furniture` — Patio rug quad mesh, loveseat, angled armchair, slatted coffee table, cushions, pillows, tray/mug.
- `props_weathering` — Brick BBQ hearth, exterior AC condenser + conduit, utility vent/spigot, stacked cardboard boxes, catenary string lights, and cast-stone planters.

**Horizontal slab rule:** Seat decks and pavers flush at `y = 0.0` (cull `"down"` faces) and **never** paint vertical rain-drip grime streaks onto flat horizontal deck surfaces — use low-frequency tonal variation and crisp expansion-joint seams (`1 px` shadow + `1 px` highlight).

---

## 4. Grounded Side-Tied Alpha Curtains & Drapery
- **Use `pixelart_lib.alpha_curtain_drapery(..., style="straight"|"tied_left"|"tied_right")`:** Produces strictly binary `{0, 255}` alpha with a guaranteed `1 px` transparent outer gutter on all 4 borders (`row 0`, `row h-1`, `col 0`, `col w-1`), preventing `cutout_border_bleed`.
- **The `1 px` transparent gutter grounding trick:** Because every cutout plane has a `1 px` transparent bottom/side border, extend the geometry **`1.0u` below the deck** (e.g., `Y = 1.0..41.0` for a `DECK_Y = 2.0` deck) and **`1.0u` into the column shaft** (e.g., `-26.0` overlapping a `-29..-25` post). The transparent gutter hides inside the deck and post so the **opaque hem sits flush on `Y = 2.0`** and the cloth hugs the shaft with zero gap.
- **Single-face planes only:** Texture only one outward face (`"south"` or `"east"`) on zero-thickness planes (`alpha_cutout=True`, `shade=False`) so renderers never Z-fight opposite collapsed faces.
- **Warm linen & tie-back harmony:** Use warm alabaster/ivory drapery (`#E8E2D6` ramp, not cool blue-grey stripes) and **harmonize tie-back sash color with adjacent 3D column collar blocks** at the tie height (e.g., `Y = 18..20`). Mismatched warm-brown ties abutting cool-slate collars stand out noticeably in close-ups (`C2`–`C4`).

---

## 5. Materials, Weathering & Rear 360° Polish
- **Smooth low-frequency stucco & concrete:** Pass low `noise_strength` (`0.0–0.06` in `stucco_concrete(..., noise_strength=0.04)`, or a bilinear low-frequency tonal patch field) to avoid random salt-and-pepper speckle noise. Keep panel bevels subtle (`1 px` top highlight, `1 px` bottom shadow).
- **Dark-mortar masonry:** Use `brick_masonry(..., base_color="#9D4B37", mortar_preset="dark")` (`#2F221F` recessed mortar) on chimneys, BBQs, and wing walls for crisp high-craft contrast against pale stucco and ivory stone caps.
- **Lengthwise corrugated rust:** Paint vertical corrugation ribs (`4 px` cycle: valley, mid, ridge, mid) with **lengthwise oxide streaks running down the valleys** from top/bottom drip edges (per the material close-ups), rather than blobby random spots.
- **Rear & exterior wall relief:** Break up flat back/side masonry walls with stone string-course bands, stepped pilaster piers with caps, recessed louver vents, copper conduit pipes, and hose spigots so rear views (`P2`, `P5`, `C4`) match front hero quality.
- **Socketed catenary string lights:** Build cables with `proj.add_catenary_wire(..., segments=8, thickness=0.5)`. Inset **odd segments by `0.015u`** in `X`/`Y` to prevent adjacent segment Z-fighting. Hang `1×2×1u` pendant bulbs (`shade=False`): dark slate socket row on top (`up` + side row 0), warm glowing yellow bulb below (`#FFE27A`).
- **Standoff rear faces:** Do **not** cull the wall-facing back panel of standoff props (such as an AC cabinet bridged `1.0u` in front of a brick wall by L-brackets) — assign a simple shaded rear panel UV so grazing angles never reveal a backface void.
- **Narrow wood slats:** Paint distinct end-grain bevels on `16×1u` table/bench slat ends to prevent `shading_flat` warnings.

---

## 6. Lush Multi-Tone Planter Foliage & Top-View Fill
- **Solid leafy sprite centers:** Use rich multi-tone green ramps (`#24481C` → `#305C24` → `#4C8634` → `#74AE48` → `#92C85C`, binary alpha, `1 px` gutter) with overlapping core lobes so sprays never look like hollow donuts.
- **Upright + tilted + crown cards:** Pair `4` upright crossed foliage planes with **`2` steeply tilted crown cards (`56°–58°`)** and an optional gently tilted crown cap (`12°–18°`, avoiding a razor-flat horizontal slice seam in close-ups like `C2`). Without tilted/horizontal crown planes, plants vanish edge-on in Ortho Top (`P6`).
- **Dark clumped soil:** Seat foliage into a dark clumped mulch quad mesh (`y = rim_top + 0.06u`, low-frequency clumps, zero 1 px confetti).

---

## 7. Atlas Packing & Anti-Occlusion Staging
- **Smart UV packing:** Pack with:
  ```python
  atlas_img, uv_info = pack_project_uvs(
      proj, px_per_unit=1.0, paint_callbacks=paint,
      padding=1, extrude=True, share_key_fn=share_key,
      post_bleed_transparent=True,
  )
  ```
- **Palette quantization:** Quantize **only opaque pixels** (`alpha >= 128`, no dither, `<= 112` colors for complex architectural dioramas), snap alpha back to `{0, 255}`, and re-run `bleed_transparent_rgb(out, passes=2)`.
- **POT height stepping & rectangular candidates:** `padding=1, extrude=True` across ~200 architectural elements can push packed height just past `128 px` (e.g., `~162 px`), stepping up to `256×256` (~`45%` opaque) and emitting a benign `[WARN:atlas_utilization]` — this is valid POT quantization, not a visual defect. When targeting strict memory budgets, consider rectangular POT atlases (`2:1` / `1:2`, e.g., `256×128` or `128×256`) or tighter `share_key_fn` reuse.
- **Anti-occlusion staging rule:** Place hero storytelling props (wall-mounted AC condenser + L-brackets + conduit, stacked cardboard boxes, BBQ hearth) on **exterior or open courtyard bays** clearly visible across `P1`, `P2`, `P3`, and `C2`–`C4`. Never bury key props inside tight L-corners or directly behind corner columns/planters in the hero `3/4` view.
- **Hero-prop sightline check:** Keep freestanding signs, sandwich boards, or tall displays clear of detailed primary facade features (glass doors, vents, fans, display windows) along the front `+Z` camera sightline.
- **Framed-signage inner safe margin:** Keep painted lettering and icons at least **`>= 1 px` inside outer bezels or sign frames** so strokes never collide with raised border trim.
- **Micro-prop integer-pixel rounding:** For tiny props `< 4u` on any axis (brackets, cups, bottle caps, handles, trim fins), snap dimensions deliberately to the active density grid (`1.0u` at `1.0 px/u`, `0.5u` at `2.0 px/u`) so thin faces keep square texels instead of rounding unevenly.
