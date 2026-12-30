# Props & Organic Foliage Reference (`cube_only` & Hybrid)

Empirical rules distilled from **Tier 1** (Urban Dumpster + Park Bench, `83/100`) and **Tier 2** (Boxwood Hedge + Burgundy Shrub + Circular Tree Grate, `82/100`).

---

## 1. Structured Urban Props (`cube_only`, `16 px/block` = `1.0 px/u`)

### Geometry & Silhouettes
- **Sloped enclosures & lids:** Share **one** pitch angle across rear riser, upper collar, and hinged lids (`bbmodel_lib.add_sloped_enclosure_top()`). Never stack stepped sub-`0.25u` sliver shims or tilt an unpropped lid `> 2°` above a closed solid box without an interior cavity and prop rod.
- **Perimeter ribs & decals:** Flank a centered flat front decal bay with 3D vertical ribs outside `>= 2 px` quiet margins. Run continuous evenly spaced ribs across the rear wall rather than duplicating front bay lettering.
- **Recessed pockets (e.g., forklift channels):** Close all perimeter walls (matching Z-end caps) so pockets read as true hollow tubes with dark recessed bores; paint a `2 px` contact AO drop-shadow directly beneath on the parent wall.
- **Casters & wheels:** Use `bbmodel_lib.add_caster_wheel()` (4 staggered-width inscribed regular-octagon slabs grounded flush at `y = 0`) to avoid pointy 45° star corners and sidewall Z-fighting.
- **Structural rail / slat clearance:** Terminate bench armrests and rails cleanly against angled backrest spines — never pierce rotated wood slats. Prefer ground-flush sled runners where matching reference silhouettes.
- **Planters & stone bases:** Keep chamfered concrete/cast-stone walls clean with subtle top/bottom lip AO and light micro-mottling. Avoid centered horizontal highlight ticks inside bordered rectangles (they read as dresser drawer pulls). Match `0.02u` Y-insets across stacked plinth/wall/rim chamfers.

### Palette, Shading & Stencil Typography
- **Matte low-noise restraint:** Keep clean painted props within tight **4–6 tone hue-shifted ramps** (`painted_metal(..., noise_strength=0.02, rust_spots=0.0)`). Never scatter unmotivated orange/rust speckles, raw `1×1` checkerboards, or isolated salt-and-pepper noise dots.
- **Warm wood shadow hue guard:** Never wrap warm honey-oak/ochre/amber hues (`15°–65°`) backward through red/magenta into rusty maroon (`hue_shift_ramp()` clamps warm shadow drift to deep burnt umber `~26°`, `Δ <= 10°`).
- **Cohesive slats & narrow boards:** Use `wood_slat_palette()` (±5–8% value shift across one warm hue family). `weathered_wood_planks()` automatically guards `min(w, h) <= 3` slats against 50/50 stripe banding. Use low-contrast muted warm-brown/bronze `1 px` fastener dots (`<= 20–25%` luminance drop) on narrow slats.
- **Stencils & badges:** Use `make_stencil_plate()` / `draw_stencil_on_canvas()` with consistent cap-height across sibling faces, `>= 2 px` quiet margins free of hazard stickers, and zero crossing ribs.

---

## 2. Organic Foliage & Binary Alpha-Cutout Rules (`cube_only` or `free`)

### Hard Technical Invariants
- **Strictly binary alpha (`{0, 255}` ONLY):** Zero semi-transparent pixels (`1–254`) anywhere in raw texture buffers. `validate_bbmodel.py` audits **every raw pixel** across all embedded textures.
- **1 px transparent outer gutter:** Leave `alpha == 0` along all 4 canvas/tile borders of every cutout plane to avoid clipping and `cutout_border_bleed` warnings.
- **RGB edge-bleed dilation:** Run `pixelart_lib.bleed_transparent_rgb(atlas, passes=2)` after packing so `alpha == 0` pixels bordering opaque regions inherit neighbor RGB rather than `(0, 0, 0, 0)` (prevents dark fringes in bilinear/mipmapped engines).
- **Collapsed-axis deduplication (renderer invariant):** Zero-thickness cutout planes must emit **only one** textured face per collapsed axis (rendered double-sided via `use_backface_culling = False`). Emitting both opposite faces at exact `d = 0.0` causes pure-black coplanar Z-fighting in both Blender EEVEE `DITHERED` and Cycles.
- **Texel density choice:** `16 px/block` (`1.0 px/u`) suits large hedges/props; **`32 px/block` (`2.0 px/u`)** is ideal for detailed foliage kits containing radial tree grates (e.g., `24u` grate = `48×48 px` crisp ironwork).

### Boxwood Hedges (Core + Alpha-Shell)
- **Flush base seating:** Match `hedge_base_core` footprint flush with `hedge_main_core` seated inside the planter rim (`0` pinched undercut waist in side ortho `P4`). Cull occluded interior planter rim faces and fully buried soil beds (or expose a slim dark mulch ring) so atlas pixels aren't wasted.
- **Shell recess & corner overlap:** Seat the top cutout shell **recessed inside** the vertical cutout shells (never overhanging `0.3u` outward, which creates a dark horizontal T-junction wafer seam). Pull vertical shells `0.25–0.50u` off the solid core and overlap corners cleanly (`0.15–0.20u`).
- **Organic crown & corner breakup:** Wrap short low-angle perimeter tufts AND soft interior micro-tufts across the full crown (protrusion `~0.4–1.4u`; avoid tall perimeter-only "cat-ear" fins). Tuck shorter staggered corner leaf clusters around all 4 corners and add muted relief tufts on **all 4 sides** (use distinct rotated/re-seeded leaf masks across opposite faces so bright `'+'` stamps never repeat). Keep boxwood green ramps tight (**5–6 distinct hue-shifted tones**).

### Crossed Foliage Cards (Shrubs & Bushes)
- **Sprawling grounded proportions:** Target rounded multi-lobed ratios (`W:H ≈ 1.2–1.5:1`), clamping exact rotated world `min_y >= 0.0` (avoid `-0.12u` clipping below ground). Keep lower splayed skirt cards close to ground (`0.0–0.25u`) so bushes feel rooted rather than perched on a tiny block.
- **Chunky connected leaf sprays:** Use `alpha_foliage_cluster(..., style="spray", prune_isolated=True)` and `prune_isolated_alpha_pixels()` to remove detached 1 px confetti specks. Aim for **`50–65%` opaque coverage** with broad connected `2–3 px` leaf lobes and multi-pixel sky gaps.
- **Cool wine/plum burgundy ramps:** Keep shadows and mids in cool burgundy-plum hues (`325°–345°`, `BURGUNDY_SHRUB_PALETTE[0:3]`) to avoid drifting muddy orange/terracotta, optionally lifting only top sunlit tip accents toward dusty rose (`#A35A5B`–`#C48476`, `V≈65–77%`).
- **UV variation:** Paint distinct sprays and mirror UVs (`flip_u=True`) on opposite/shared cards so no two angles repeat identically.

### Horizontal Ground Cutouts (Tree Grates, Manholes, Rugs)
- **Use `pixelart_lib.circular_tree_grate()`:** Guarantees binary `{0, 255}` alpha, unbroken `2 px` outer steel bezel, continuous inner collar (~`30%` soil opening), two concentric radial-slotted vent bands, narrow `1 px` E–W split-seam groove, and `1 px` transparent outer gutter.
- **Symmetric bevel-only shading:** On flat horizontal ground planes already lit by the world sun, **avoid** strong baked NW–SE directional gradients (causes icy cyan vs dark indigo halves). Keep NW–SE luminance delta `<= 15` (`~1.2` achieved) and cool-neutral slate hue spread `<= 20°` (`~1.6°` achieved).
- **Spoke continuity & weathering:** Keep radial rib half-width `>= 1.0 px` at `48×48` (`~1.5–2 px` visual width across cardinal & diagonal spokes) and avoid scattered single-pixel orange rust confetti (`rust_spots=0.0` for clean cast iron, or cluster tightly at bolt/collar joints).
