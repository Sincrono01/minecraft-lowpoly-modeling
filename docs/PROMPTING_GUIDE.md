# Prompting & Best-Practices Guide — `minecraft-lowpoly-modeling`

This guide helps you get consistent, studio-grade Blockbench `.bbmodel` assets from AI agents using this Skill — whether you're building a single hero asset from a reference photo or delegating an entire asset pack across parallel subagents.

---

## 1. Anatomy of a High-Performing Prompt

Always specify **5 lightweight parameters** when asking an agent to build a model:

1. **Subject & Reference**: Brief description (and optional reference image attached in chat or placed in the workspace).
2. **Profile**:
   - `cube_only` — Required for **Minecraft Java 1.21.11+ JSON**, **Bedrock `.geo.json`**, **ModelEngine**, and **BetterModel**.
   - `free` (Hybrid `cube + mesh`) — Best for pitched/hip roofs, octagonal umbrellas, parabolic dishes, curved fenders, and showcase/Blender/glTF assets.
3. **Real-World Dimensions (in meters)**:
   - Scale is locked at **`1 Minecraft block = 1.0 m = 16 BB units`** (Steve = `1.8 m = 28.8u`).
   - **Vehicles / props:** Give `Length × Width × Height` in meters (e.g., `4.6 m × 2.0 m × 1.2 m`).
   - **Buildings:** Give footprint + wall/roof height rather than bare `m²` (e.g., *"~48 m² corner shop: 8 m × 6 m footprint, 3.5 m walls, 5.0 m pitched roof"*).
   - **Atlas size tip:** Single `.bbmodel` structures up to `~10×10 m`–`12×12 m` at `16 px/block` pack comfortably into `512×512` or `1024×1024`. For larger buildings (`200+ m²`), split into modular shell + reusable props.
4. **Texel Density & Complexity Budget (LOD)**:
   - **Lightweight / server-friendly props:** `30–90` elements, `16 px/block` (`1.0 px/u`).
   - **Hero props / compact buildings / dioramas:** `100–250` elements, `16 px/block` (`1.0 px/u`).
   - **Hero vehicles / intricate signage / close-up grates:** `300–550` elements, `32 px/block` (`2.0 px/u`).
   - *Avoid* requesting 1,500+ micro-cubes on one prop — in Minecraft low-poly art, **clean silhouette + crisp pixel-art texture beats noisy micro-geometry**.
5. **Style, Palette & Verification Loop**:
   - Name 3–5 anchor colors + weathering level (*factory-fresh*, *lightly worn*, *heavily weathered with rust/moss*).
   - Explicitly ask the agent to run `validate_bbmodel.py` (`0` errors) + `render_studio.py` (adding `--ortho-right` for asymmetric builds) and perform **1–2 visual self-refinement passes** inspecting `turnaround_sheet.png`, `closeup_sheet.png`, and `atlas_debug.png`.

---

## 2. Changing Themes & Art Styles Safely

The Skill encodes **universal Minecraft low-poly engineering laws** (locked texel density, hue-shifted shading, baked AO, binary `{0, 255}` cutouts, anti-Z-fighting, `ZYX` math), **not** a fixed modern theme. You can freely prompt:

- **Medieval / Fantasy**: Timber framing (`weathered_wood_planks`), dark-mortar stonework (`brick_masonry(..., mortar_preset="dark")`), pitched slate/shingle roofs (`add_pitched_roof`, `roof_shingles`), moss/ivy cutouts (`alpha_foliage_cluster`), hanging signs (`draw_pixel_text`).
- **Cyberpunk / Sci-Fi**: Matte/satin hull plating (`painted_metal`), carbon grilles (`carbon_weave`), diagonal-streak neon/tinted glass (`tinted_glass_streak`), emissive-style pixel signage.
- **Modern / Architectural**: Low-noise stucco (`stucco_concrete(..., noise_strength=0.04)`), slatted wood accents, glass balustrades, crisp paving seams.
- **Post-Apocalyptic / Industrial**: Corrugated rusted tin (`corrugated_rust_metal`), bolted frames, weathered decals, crates, cables (`add_catenary_wire`).

*Boundary to respect:* Keep the target within **crisp nearest-neighbor low-poly / voxel-adjacent craft** (not smooth high-poly sculpting or blurry photorealistic 4K PBR textures).

---

## 3. Tips for Next-Level Pixel-Art Texturing

1. **Anchor the palette & temperature**: Give a concrete mood (e.g., *"warm limestone `#CFC7B8`, dark walnut `#4A3324`, slate-blue roof `#485A6B`, oxidized copper `#4E8A78`, muted mossy base AO"*).
2. **Request explicit storytelling micro-details**: Legible signage/plates (`"BAKERY"`, `"4X4-85"`, `"BAY 04"`), diagonal window reflections, roof drip streaks, bolts/hinges, interior shelves or rugs.
3. **Inspect `atlas_debug.png`**: Ask the agent to audit `atlas_debug.png` during its refinement pass to ensure square texels, zero flat untextured rectangles, clean `1 px` transparent gutters around cutouts, and compact hue-shifted palettes.

---

## 4. Multi-Agent / Orchestrator Parallel Workflows

Because this Skill is **100% headless and stateless** (zero live GUI socket lock), an Orchestrator can safely delegate multiple assets to parallel subagents:

- **Pass a shared 5-line "Style Bible"** to every worker subagent:
  ```text
  Shared Style Bible:
  - Profile: cube_only (ModelEngine / Java 1.21.11+)
  - Texel density: 16 px/block (1.0 px/u)
  - Shared palette: #C8BFB0 stucco, #4E3728 dark oak, #3B5B6E slate roof, #B84B39 terracotta accent, #2D323A charcoal iron
  - Weathering: light rain streaks under eaves, warm-shifted highlights, cool-shifted shadows
  - Output dir: models/<asset_name>/ (do not touch other folders)
  ```
- **Concurrency tip**: Run code generation & linting in parallel freely, and cap simultaneous `render_studio.py` (Blender) invocations to **2–3 at a time** on typical desktop hardware to avoid RAM/GPU contention.
- **Independent Critic pattern**: For flagship hero models, spawn a separate fresh subagent to critique `turnaround_sheet.png`, `closeup_sheet.png`, and `atlas_debug.png` against your reference image before the builder's final polish pass.

---

## 5. Choosing Your LLM Tier

- **Fast / high-throughput reasoning models (e.g., Helium High)**: Ideal for batch-producing props, furniture, foliage kits, kiosks, and standard vehicles cleanly and quickly.
- **Flagship deep-reasoning models (e.g., Neon High)**: Recommended when reconstructing complex 3D geometry faithfully from a single reference photo, inventing intricate custom pixel-art textures (stained glass, crests, complex liveries), or acting as the visual critic on hero showcase pieces.
