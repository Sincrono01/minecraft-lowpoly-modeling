# Style DNA & Scale Calibration Reference

> Distilled empirically from 9 curated low-poly Minecraft reference studies. This document defines the authoritative visual aesthetic, scale budgets, texel density, shading discipline, alpha rules, Z-fighting tolerances, profile split (`free` vs `cube_only`), and Blockbench coordinate conventions for the `minecraft-lowpoly-modeling` pipeline.

---

## 1. Catalog of All 9 Reference Archetypes

### 1.1 Yellow Sports Supercar (Wedge Exotic Archetype)
- **Subject / Category:** Hero exotic vehicle (Blockbench dark-checkerboard viewport capture).
- **Visual Style:** Hybrid `free` (`mesh` faceted bodywork + thin planar/cube aero details).
- **Silhouette & Proportions:** Low-slung wedge profile (~1.1–1.2 m tall / 18–19u, ~2.0 m wide / 32u, ~4.7 m long / 75u; wheel diameter ~0.68 m / 11u). Sharp Y-shaped front air intake framing, flared angular wheel arches, low raked windshield frame (glass omitted/transparent in this WIP shot revealing interior cockpit), louvered rear engine deck with cross-brace bars.
- **Notable Details:**
  - Crisp diagonal glossy paint reflection streaks painted onto hood & roof panels.
  - Multi-spoke gunmetal alloy wheels (12 thin spokes, bright rim lip, gold center crest, red brake calipers behind spokes).
  - Checkered dark radiator grille mesh inside front intakes.
  - Small pixel-art decals: front nose emblem crest, rear quarter Italian tricolor badge, red/amber side marker lights.
  - Door handle seam, angled side mirrors, dark slate side skirts & chin splitter.
- **Color Palette (approx. sampled):**
  - Body highlight: `#FFE066` | Body base: `#F2AE1A` | Mid-shadow: `#CC8410` | Deep shadow: `#8C5310`
  - Splitter / aero trim: `#3C424B` | Deep charcoal trim: `#1F242B`
  - Alloy spokes: `#6B727B` | Rim lip highlight: `#9AA2AC` | Brake caliper: `#B8322E`
  - Headlight housing/glow: `#DCE6F2` | Tricolor accent: `#1E8449` / `#F0F0F0` / `#C0392B`
- **Suggested Profile:** `free` (hybrid mesh essential for faceted compound curves, raked pillars, and sculpted intakes).

---

### 1.2 Commercial Buildings & Store Interiors Sheet
- **Subject / Category:** Architectural contact sheet (56 panels across ~7 retail/commercial buildings: corner pharmacy w/ green cross, strip mall row, wood-floored boutique/jewelry shop, glass-front gallery plaza, white rusticated stone bank/office w/ floor emblem, checkered-floor grocery market, brick strip shop).
- **Visual Style:** Modular orthogonal `cube_only`-friendly architecture with interior/exterior continuity.
- **Silhouette & Proportions:** Flat-roofed commercial boxes with stepped parapets, cantilevered awnings, wide recessed storefront bays, generous retail interior ceiling heights (~3.5–4.5 blocks / 56–72u), stout interior support columns, aisle shelving, and service counters.
- **Notable Details:**
  - Storefront glazing features bold **diagonal light reflection stripes** across cool blue-grey tinted glass.
  - High-density pixel-art grocery/product shelves packed with colorful packaging blocks.
  - Distinct interior flooring systems: cool white large tile, warm honey-oak wood plank strips, dark slate tile, checkered vinyl tile, concrete with circular medallion decal (gold pine-arrow logo on navy circle).
  - Exterior wall treatments: weathered beige stucco w/ vertical roofline grime streaks, white rusticated masonry block, terracotta/brick lower courses, dark corrugated metal rolling shutters.
  - Crisp fascia signage with pixel fonts, green cross emblem, and gold lettering over dark awnings.
  - Boxwood hedges & small leafy potted trees framing entrances.
- **Color Palette (approx. sampled):**
  - Stucco base: `#D6D0C6` | Stucco shadow: `#9E988E` | Parapet/trim: `#6E6A65`
  - Glass tint: `#4B5E6C` | Glass streak: `#C8D6DF`
  - Warm wood floor: `#B88A52` | Wood shadow: `#7D5730`
  - Tile cool white: `#DFE4E6` | Tile shadow: `#9FA6A9` | Dark slate: `#4A4E52`
  - Red velvet wall: `#8C322E` | Green cross: `#2F8F53` | Brick lower course: `#9D5B42`
- **Suggested Profile:** `cube_only` (predominantly axis-aligned modular cubes and planes; directly portable to Java 1.21.11+, Bedrock, and ModelEngine).

---

### 1.3 Desert RV / Trailer Home Porch Diorama
- **Subject / Category:** Residential hero structure + props (daylight outdoor render on warm sand ground).
- **Visual Style:** Hybrid `free` (`mesh` octagonal parabolic dish, angled solar panels, angled corrugated sheets, catenary wires) + `cube`-based trailer body, timber porch, and props.
- **Silhouette & Proportions:** Single-wide vintage RV elevated on brick/stone skirting & visible small rear wheel (~2.6–2.8 m / 42–45u body height, ~8–9 m / 128–144u long, ~2.5 m / 40u wide). Attached raised timber porch with X-braced railing, 4-step stairs with handrail, corrugated tin porch roof. Side lean-to carport with patched rusted sheets over dark-green scalloped tarp valance.
- **Notable Details:**
  - **Corrugated rusted metal sheets:** cool steel grey ribs mottled with warm burnt-orange/brown rust patches.
  - **Vintage horizontal striped siding:** off-white ribbed aluminum with gold, orange, faded red, and deep slate-blue retro stripes, plus vertical rain/rust drip streaks beneath window seams & lights.
  - **Octagonal parabolic satellite dish** with thin tripod feed-horn struts on wall bracket.
  - **Tilted solar panels:** dark blue grid cells with aluminum frame rails.
  - **Alpha-cutout elements:** crossed desert sagebrush/dry grass tufts around base; pixelated scalloped/frayed edge on the dark-green carport valance.
  - **Catenary string lights:** drooping thin dark wire curves with tiny glowing yellow bulb cubes.
  - **Props:** open-flap cardboard boxes with tape stripes, red fire extinguisher, leaning spare corrugated sheets, spaced concrete stepping slabs w/ subtle edge AO, white RV door w/ small dark window & pixel reflection dots.
- **Color Palette (approx. sampled):**
  - RV cream siding: `#D9D4CA` | Retro gold: `#D89C32` | Retro orange: `#CC602A` | Deep slate stripe: `#2E475E`
  - Steel sheet: `#8E99A2` | Rust patch: `#8D4B28` | Porch wood: `#6E462A` | Wood AO: `#3C2515`
  - Cardboard: `#9E7647` | Carport green valance: `#253B30` | Concrete paver: `#A5AEB3`
  - Desert sage: `#4A6E62` | Dry grass: `#A9945E` | Solar blue: `#1D3C6B`
- **Suggested Profile:** `free` (hybrid mesh for octagonal dish, angled roofs, and catenary string lights; core shell is cube-based).

---

### 1.4 Red Mid-Engine Supercar (`765LT`-Inspired) Detail Sheet
- **Subject / Category:** Hero exotic vehicle (6-panel light-grey studio contact sheet: 4 macro close-ups + front 3/4 + rear 3/4).
- **Visual Style:** Hybrid `free` (`mesh` sculpted bodywork, chamfered wheel arches, canopy glass, rear diffuser fins).
- **Silhouette & Proportions:** Sleek mid-engine exotic (~1.12 m / 18u tall, ~2.0 m / 32u wide, ~4.6 m / 74u long). Sharp knife-edge aero vents, sunken teardrop headlights, aggressive rear diffuser strakes, quad center-exit exhausts.
- **Notable Details:**
  - **Glossy paint highlight streaks:** bright orange-red crisp pixel stripes on hood & fender crests.
  - **Tinted glass reflection bands:** crisp slate-blue diagonal stripes over dark blue-navy tinted glass (never pure black/neutral grey).
  - **Macro wheel craft:** faceted polygonal dark tire tread notches, bright metallic rim highlight, gunmetal spokes w/ red inner caliper accents.
  - **Rear details:** 4 square-ring exhaust tips with dark bores, checkered dark rear grille mesh, thin LED tail light strip, crisp white license plate decal reading **`765LT`** (dark `765`, red `LT` suffix).
- **Color Palette (approx. sampled):**
  - Paint highlight: `#FF6B4A` | Paint base: `#E02A1E` | Mid-shadow: `#B81E1A` | Deep shadow: `#7A1415`
  - Tinted glass: `#1C2430` | Glass streak: `#5E6E82`
  - Carbon/trim: `#23272E` | Tire rubber: `#191B1F` | Rim highlight: `#A8B2BE` | Plate white: `#E8ECEF`
- **Suggested Profile:** `free` (hybrid mesh required for aero curvature and beveled arches).

---

### 1.5 Modern Rooftop Terrace Close-Up
- **Subject / Category:** Architectural terrace & outdoor furniture props (daylight elevated view).
- **Visual Style:** Hybrid `free` (`mesh` octagonal cantilevered patio umbrella, angled chairs/guitars) + crisp `cube` modular pergola, walls, and hedges.
- **Silhouette & Proportions:** Pergola clear height ~2.8–3.0 m (45–48u); cantilevered umbrella canopy ~3.5 m (56u) wide raised ~2.4 m (38u) off deck. Dining table ~0.75 m (12u) tall, chairs ~0.85 m (14u) back height.
- **Notable Details:**
  - **Octagonal umbrella canopy:** clean faceted white/cool-grey panel shading with subtle rib seams and heavy dark-wood cantilever arm + steel pivot bracket.
  - **Deck & stucco shading:** large concrete slabs with crisp dark seam AO grooves and subtle pixel surface variation.
  - **Horizontal wood siding:** warm brown planks with dark shadow crevice lines between slats.
  - **Woven crimson patio rug:** stepped red/burgundy stripes with dark outer border AO.
  - **Alpha-cutout foliage:** dense dark-to-lime boxwood hedge wall; potted miniature palm & tall background palms with serrated alpha-cutout fronds.
  - **Grounded lifestyle props:** sun loungers (red & natural wood), stacked dark speakers/amps, guitars leaning against furniture, wooden pallet & crate, tiny colored glass bottles.
- **Color Palette (approx. sampled):**
  - Concrete deck: `#D8DADF` | Deck seam: `#A2A6AD` | Warm stucco: `#B8AFA4` | Stucco AO: `#7A7268`
  - Umbrella white: `#EBEDF0` | Umbrella shadow: `#C9CED4` | Wood plank: `#805D42` | Cantilever wood: `#5A3924`
  - Rug crimson: `#8A1B24` | Hedge mid: `#3D6B2A` | Hedge dark: `#1B3618` | Lounger red: `#B8322C`
- **Suggested Profile:** `free` (hybrid mesh for octagonal canopy and angled props; building shell works in `cube_only`).

---

### 1.6 Modern Coastal Villa Exterior
- **Subject / Category:** Full two-story modern residential building + driveway & pool (elevated 3/4 daylight render).
- **Visual Style:** Hybrid `free` (octagonal umbrella, angled solar arrays, curved/chamfered pool coping, palm fronds) + modular `cube` villa shell.
- **Silhouette & Proportions:** Wide horizontal massing (~6.5 m / 104u tall, ~14–16 m / 224–256u wide). Two wide recessed slatted dark-brown garage doors (~5.5 m / 88u wide each), stout square stucco balcony pillars, glass balustrade railing.
- **Notable Details:**
  - **Running-bond cobblestone pavers:** cool slate-grey stone bricks with crisp dark mortar joints across driveway.
  - **Recessed double garage doors:** horizontal wood-slat louvers recessed deeply inside concrete jambs for crisp shadow depth.
  - **Glass balcony railing:** cool translucent-look panels framed by slender aluminum posts and top rail.
  - **Strong baked AO:** dark contact strips under roof overhangs, beam-to-column joints, planter bases, garage reveals, and window sills.
  - **Lavender planters:** alpha-cutout purple flower spikes with green stems inside beige trough planters.
  - **Rooftop solar arrays:** repeated tilted dark-blue PV panels with crisp cell grids.
- **Color Palette (approx. sampled):**
  - Villa stucco: `#B9B1A5` | Roof fascia: `#D8D4CD` | Paver grey: `#8B9299` | Paver mortar: `#585F66`
  - Garage slat: `#4B4138` | Pool coping: `#C8CDD0` | Pool water: `#6DB6C2` | Water stripe: `#9AD1D8`
  - Solar blue: `#1F3E6E` | Lavender flower: `#6C4FA0`
- **Suggested Profile:** `free` (hybrid mesh for octagonal umbrella, pool corner bevels, solar panels; architecture core is cube-based).

---

### 1.7 Material & Weathering Close-Ups (8-Panel Study)
- **Subject / Category:** Material macro reference sheet across 3 buildings: yellow clapboard house (top 2), modern concrete villa (mid 4), desert RV trailer (bottom 2).
- **Visual Style:** Hybrid `free` (pitched shingled roof, solar angles, AC wall brackets) + high-craft cube detailing.
- **Notable Details:**
  - **Yellow clapboard siding:** crisp lap-board horizontal shading with bright 1px top highlight per plank and darker lower shadow.
  - **Wall-mounted AC condenser unit:** blocky white housing w/ crisp circular pixel fan grille, dark vent core, tiny blue brand badge, mounted on thin dark steel brackets.
  - **Pitched asphalt shingle roof:** staggered warm espresso-charcoal shingles (brown-shifted darks, not neutral grey!), white gutters/downspouts with slight AO grime, dormer vent, tiny rooftop decal.
  - **Modern concrete & fixtures:** crisp recessed clerestory window w/ diagonal glass streak, dual-cone vertical wall sconce, clean slab joint lines.
  - **Weathered wood porch planks (RV close-up):** rich plank-to-plank color variation (chocolate, honey, mossy-olive worn edge) with dark crevice grooves.
  - **RV door & grime:** vertical rust/rain drip streaks beneath window seams, white door with **3 tiny diagonal white pixel reflection dots** on dark window glass and small orange safety decal.
  - **Corrugated rust sheets (close-up):** stark cool-blue-grey ribs (`#8E99A2`) vs warm burnt-orange rust mottling (`#9A4F2B`).
- **Color Palette (approx. sampled):**
  - Clapboard lit: `#EBC474` | Clapboard base: `#D99D44` | Clapboard shadow: `#B57828`
  - Shingle warm dark: `#332B27` | Shingle mid: `#4A3F38` | Shingle deep: `#26201D`
  - AC casing: `#D4D8DD` | AC grille: `#6B747C` | Brand badge: `#2B5DA8`
  - Deck plank mid: `#5A3B23` | Deck plank warm: `#7A5333` | Deck plank worn moss: `#585A34`
  - Rust warm: `#9A4F2B` | Rust deep: `#6E341C` | Corrugated steel: `#8E99A2`
- **Suggested Profile:** `free` (hybrid mesh for pitched roof planes/brackets/solar; cubes for walls/AC unit/doors).

---

### 1.8 White Veranda Gazebo with Draped Curtains & Brick Chimney
- **Subject / Category:** Outdoor pavilion structure + furniture + brick masonry BBQ/chimney (Blockbench dark-checkerboard viewport capture).
- **Visual Style:** Hybrid `free` (`mesh` two-tier vented pyramidal canopy roof + catenary light wire) + `cube` / binary alpha-cutout planes (curtains, lounge set, chimney).
- **Silhouette & Proportions:** Square gazebo footprint (~3.5–4.0 m / 56–64u), eave height ~2.3 m (37u), vented peak height ~3.4 m (54u). Steel corner posts with mid-height clamping collar brackets. Outdoor dark-wood sofa, armchair, ottoman on red rug. Foreground stepped brick BBQ/chimney.
- **Notable Details:**
  - **Binary alpha-cutout draped curtains:** tied-back semi-open fabric silhouettes rendered strictly with hard-edged pixelated alpha (`0` or `255` — **zero soft feathering**), shaded with cool-grey vertical fold gradients.
  - **Two-tier vented white canopy:** crisp bright white faces with subtle cool-grey angled shade panels.
  - **Chunky pixel-art brick masonry:** staggered terracotta/rust/dark-brown bricks with deep cool-brown mortar grooves and crisp 1px upper-edge bevel highlights on horizontal ledges.
  - **Catenary string lights:** thin dark sagging wire with glowing warm-yellow pendant cube bulbs.
  - **Conical cypress trees & shrubs:** layered alpha-cutout foliage tufts in background.
- **Color Palette (approx. sampled):**
  - Canopy white: `#EFF2F5` | Canopy shade: `#CDD3DA` | Curtain fold: `#B4BCC4`
  - Post steel: `#8A929B` | Lounge wood: `#332018` | Cushion dark: `#272E36` | Red pillow: `#B82328`
  - Rug red: `#9E1A22` | Brick warm: `#A04D36` | Brick dark: `#5A332A` | Mortar: `#2F221F` | Cypress: `#3D6127`
- **Suggested Profile:** `free` (hybrid mesh for 2-tier pitched canopy & string light curves; curtains use binary alpha planes).

---

### 1.9 Urban Street Props & Foliage Asset Sheet
- **Subject / Category:** 14-item modular prop & foliage catalog (3 rows × 5 columns on warm sand ground).
- **Inventory (L→R, T→B):**
  1–5. Boxwood hedges (freestanding long, long in white trough, medium in trough, tall thick in trough, medium thick in trough).
  6–7. Reddish-plum dry alpha-cutout shrub clusters (large & small).
  8. **Circular radial manhole / tree grate** (slotted polygonal ring mesh).
  9–10. Park benches (wood slats + black steel frame; wood slats + beveled concrete end blocks).
  11. Modern urban dual-tone trash bin (beige body + dark charcoal hooded lid).
  12. Green wheeled residential trash bin w/ vertical rib recesses & side wheels.
  13. Green industrial dumpster w/ hinged dark lid, casters & white stenciled pixel text **`BA'`** / **`BAY`**.
  14. Vertical street ad kiosk (`BAY` sunset beach poster w/ palm silhouette & pixel font).
  15. No-parking regulatory pole sign (slender grey pole + red/white icon plate).
- **Visual Style:** Modular `cube_only`-ready craft (13 of 14 props), except circular slotted grate (`free` ring mesh).
- **Notable Details:**
  - Dense dark-to-lime pixelated leaf contrast on hedges with alpha-cutout protruding edge tufts.
  - Strictly binary alpha-cutout crossed foliage cards on reddish-plum shrubs.
  - Crisp pixel stencil/poster typography (`BAY` lettering legible even at small texel counts).
  - Clean vertical edge highlights & strong bottom AO on trash bins/dumpster.
- **Color Palette (approx. sampled):**
  - Hedge dark: `#1B3618` | Hedge mid: `#3D6B2A` | Hedge tip: `#6FA343` | Planter white: `#D8DCDF`
  - Plum shrub dark: `#4A2428` | Plum mid: `#8C4B48` | Plum tip: `#BD7D64`
  - Grate steel: `#757E88` | Bench wood: `#C99D66` | Bench frame: `#1F242A`
  - Dual-tone bin body: `#CFCBC2` | Hood lid: `#45494F`
  - Dumpster green: `#2B693C` | Dumpster lid: `#2A2F36`
  - Kiosk sky/sun: `#F0C656` | Kiosk ocean: `#3BA4C9` | Sign red: `#C92828`
- **Suggested Profile:** `cube_only` for 13/14 props; `free` for the circular slotted grate.

---

## 2. Scale Calibration Table

**Fundamental World Unit:**
- `1 Minecraft block` = **`16 BB units`** = **`1.0 m`**
- `1 BB unit (1u)` = `0.0625 m` (`6.25 cm`)

**Player (Steve) Reference:**
- Canonical raw Blockbench humanoid rig height: **`32u`** (`head 8u + torso 12u + legs 12u = 32u`, unscaled `2.0 m`).
- In-game rendered Minecraft Steve height: **`1.8 m`** = **`28.8 BB units`** (exact `0.9×` render scale on the `32u` rig: head `7.2u`, torso `10.8u`, legs `10.8u`, shoulder width `14.4u` / `16u` raw).
- **Eye height:** `1.62 m` = **`25.92u`** (doors and windows must align cleanly with this sightline!).

| Category | Real-World Metric Range | BB Units (`1m = 16u`) | Ratio vs Steve (`1.8m / 28.8u`) | Reference Anchors |
| :--- | :--- | :--- | :--- | :--- |
| **Exotic Supercar** | `4.6–4.7 m` L × `2.0 m` W × `1.1–1.2 m` H | `74–75u` L × `32u` W × `18–19u` H | `0.61–0.67×` height | Yellow & red supercars (wheel Ø `~11u / 0.68m`) |
| **Sedan / Utility Van** | `4.5–5.2 m` L × `1.8–2.1 m` W × `1.45–2.0 m` H | `72–83u` L × `29–34u` W × `23–32u` H | `0.81–1.11×` height | Clearance fits 2–3 block wide garage |
| **Commercial Doorway** | `0.9–1.0 m` W × `2.1–2.2 m` H | `14–16u` W × `34–35u` H | `1.17–1.22×` height | Slightly taller than vanilla 2-block (`32u`) |
| **Retail Interior Ceiling** | `3.5–4.5 m` H | `56–72u` H | `1.94–2.50×` height | Commercial buildings sheet (open 3rd-person cam feel) |
| **Garage Door (Double)** | `5.0–5.5 m` W × `2.4–2.6 m` H | `80–88u` W × `38–42u` H | `1.33–1.44×` height | Coastal villa exterior (fits 2× `32u` cars) |
| **Single-Wide RV / Trailer** | `8.0–9.0 m` L × `2.5 m` W × `2.6–2.8 m` H | `128–144u` L × `40u` W × `42–45u` H | `1.44–1.56×` height | Desert RV porch diorama (elevated on skirting) |
| **Gazebo / Pergola Clear H** | `2.3–3.0 m` eave (`3.4 m` peak) | `37–48u` eave (`54u` peak) | `1.28–1.67×` height | Rooftop terrace & white veranda gazebo |
| **Dining Table / Counter** | `0.75–0.90 m` H | `12–14.4u` H | `0.42–0.50×` height | Rooftop terrace & commercial buildings sheet |
| **Chair / Bench Seat** | `0.45 m` seat (`0.85 m` back) | `7.2u` seat (`13.6u` back) | `0.25×` seat / `0.47×` back | Rooftop terrace & urban props sheet |
| **Urban Trash Bin** | `0.95–1.10 m` H × `0.55 m` W | `15–18u` H × `9u` W | `0.53–0.61×` height | Urban props sheet |
| **Industrial Dumpster** | `1.8–2.1 m` W × `1.2–1.35 m` H | `29–34u` W × `19–22u` H | `0.67–0.75×` height | Urban props sheet |
| **Street Sign / Ad Kiosk** | `2.0–2.4 m` H | `32–38u` H | `1.11–1.33×` height | Urban props sheet (eye-level legibility) |
| **Boxwood Hedge (Low/Tall)** | `0.6–1.6 m` H | `10–26u` H | `0.33–0.89×` height | Urban props sheet |
| **Palm / Cypress Tree** | `4.0–7.5 m` H | `64–120u` H | `2.22–4.17×` height | Coastal villa & white veranda gazebo |

---

## 3. Texel Density Standard

Consistency across mixed models prevents jarring blurry-next-to-sharp mismatches:

| Tier | Resolution | BB Density (`px_per_unit`) | Use Cases |
| :--- | :--- | :--- | :--- |
| **Standard (Architectural / Macro)** | **`16 px / block`** | **`1.0 px / u`** | Buildings, walls, roofs, floors, hedges, large planters, dumpsters, benches, large terrain props. |
| **Hero (Close-Up / High Detail)** | **`32 px / block`** | **`2.0 px / u`** | Exotic supercars, hero vehicles, license plates, close-up signage/kiosks, AC units/instruments, intricate handheld props. |

### Zero-Stretch Locked UV Policy
1. **Square texels always:** Every textured face must satisfy `uv_width / face_width == uv_height / face_height == px_per_unit` (within rounding to integer pixels).
2. **Never squash/stretch** an atlas island to fit a non-square face — resize the UV box proportionally to physical dimensions.
3. **Nearest-neighbor sampling mandatory:** In Blender use `interpolation = 'Closest'`; in Blockbench/Minecraft keep crisp unfiltered pixels. Zero mipmap blur or bilinear filtering in renders.
4. **Integer pixel snapping:** Snap UV rectangle bounds `(u1, v1, u2, v2)` to whole texture pixels so texel boundaries align cleanly with face edges (prevent half-pixel seam bleed).
5. **Atlas padding:** Keep `1–2 px` transparent gutter around islands with alpha cutouts (or bleed solid edge colors `1 px` outward on opaque islands) to prevent bleeding at grazing angles.

---

## 4. Pixel-Art Color & Shading DNA

### 4.1 Hue-Shifting Rules (No Neutral Gray Shading!)
**NEVER darken by subtracting RGB evenly or multiply by neutral black/gray.**
- **Shadows shift COOL** (toward blue, indigo, slate-purple, or cool teal) as luminance drops.
  - Warm yellows (`#F2AE1A`) → warm amber/rust (`#8C5310`), NOT muddy olive-brown.
  - Reds (`#E02A1E`) → deep crimson/burgundy (`#7A1415`), NOT dark brown-black.
  - Whites/creams (`#EFF2F5`, `#D9D4CA`) → cool slate blue-grey (`#C9CED4`, `#9FA6A9`), NOT neutral `#777777`.
  - Blacks/tires/trim → deep navy-charcoal (`#1B232E` / `#1F242B`), NOT pure `#000000`.
  - Shingles/bricks → deep espresso/plum-brown (`#26201D`, `#2F221F`), retaining subtle warmth/cool tint.
- **Highlights shift WARM or BRIGHT** (toward cream-yellow, pale ochre, warm orange-red, or icy cyan-white depending on material temperature).
  - Yellows → bright lemon-cream (`#FFE066`).
  - Reds → fiery coral-orange (`#FF6B4A`).
  - Greens/foliage → lime/olive-yellow (`#6FA343`).
  - Glass/chrome/cool steel → pale cyan/ice-blue (`#DCE6F2`, `#C8D6DF`).

### 4.2 Baked Ambient Occlusion (AO)
Paint subtle **1–3 px AO darkening bands** directly into textures at structural contact zones:
- Bottom edges of walls, planters, trash bins, cabinets, and doors touching the ground/deck.
- Inside **wheel wells**, recessed door jambs, garage reveals, and under AC units.
- Directly beneath **roof eaves, parapets, horizontal lap-siding overlaps, and pergola beams**.
- Along **vertical wall corners** and **concrete slab expansion joints**.

### 4.3 Crisp Upper / Exposed Edge Highlights (1 px Bevel Illusion)
- Paint a **1 px brighter highlight line** along top horizontal edges of trim, window sills, clapboard planks, brick ledges, dumpsters, benches, and metal fenders.
- Pair with a **1 px darker shadow line** immediately beneath the lip to fake crisp chamfered geometry with zero extra triangles.

### 4.4 Observed Material Treatments Across All 9 Archetypes
1. **Automotive Gloss Paint** (yellow & red sports supercars): High-chroma base, cool/deep recessed flanks, crisp diagonal rectangular highlight streaks painted directly across hood, roof, and fender crowns.
2. **Tinted Glass & Windows** (commercial buildings sheet, red mid-engine supercar, material & weathering close-ups): Deep blue-navy tinted fill (`#1C2430`–`#4B5E6C`) crossed by crisp **diagonal light slate-white reflection stripes** (or 3 stepped diagonal white pixels on tiny RV door panes).
3. **Weathered Wood Planks** (desert RV porch diorama, material & weathering close-ups): Strong plank-to-plank hue/value variance (honey, chocolate, muted olive wear), dark crevice grooves between boards, occasional end-grain darkening.
4. **Corrugated Rusted Metal** (desert RV porch diorama, material & weathering close-ups): Regular alternating cool steel-blue highlight/shadow ribs overlaid with irregular high-contrast burnt-orange/rust blotches concentrated near overlaps and edges.
5. **Brick / Masonry** (white veranda gazebo, commercial buildings sheet): Staggered brick hues (terracotta, dark plum-rust, warm ochre), recessed cool-brown mortar, crisp 1 px top bevel highlights on cap ledges.
6. **Stucco & Concrete** (commercial buildings sheet, rooftop terrace, coastal villa exterior, material close-ups): Low-contrast subtle pixel noise, crisp dark expansion seams, subtle vertical rain/grime drip streaks under parapets and window sills.
7. **Asphalt Roof Shingles** (material & weathering close-ups): Staggered warm-espresso/charcoal tiles with subtle tonal jitter and bright white eaves/gutter trim contrast.
8. **Decals, Plates & Pixel Fonts** (red mid-engine supercar, urban props sheet): High-contrast legible micro-typography (`765LT`, `BAY`, `BA'`), minimal crisp pixel strokes on solid clean backgrounds with `>= 1 px` quiet margin.

### 4.5 Structured Prop Craft & Decal Restraint
- **Matte low-noise color discipline:** Keep clean urban and painted-metal props within tight **4–6 tone hue-shifted ramps** per material. Avoid high-frequency random speckling or unmotivated orange/rust blotches on clean green/blue/neutral painted metal (keep `noise_strength` low and leave `rust_spots=0.0` unless intentional weathering is requested).
- **Cohesive wood-plank hue unity:** Keep every slat on a prop (benches, decks, crates, fences) within **one unified warm hue family** with gentle **±5–8% value shift** (`wood_slat_palette()`). Never alternate jarring high-contrast hues like terracotta vs bright tan across neighboring planks.
- **Strict decal-clearance zones:** Reserve uncluttered, flat face zones with generous quiet padding for painted stencils, badges, and license plates (`make_stencil_plate()` / `draw_stencil_on_canvas()`). **Never mount structural ribs, side brackets, or fork pockets across stencil lettering.**
- **Warm wood shadow hue guard:** Never wrap warm honey-oak/ochre/amber shadows (`h0` ~`15°–65°`) backward through red/magenta into rusty maroon (`hue_shift_ramp()` drifts warm shadows subtly toward deep burnt umber/espresso ~`26°` with bounded delta `<= 10°`).
- **Sibling font scale & hazard margin:** Use one consistent bitmap font scale across sibling faces on the same prop and maintain `>= 2 px` quiet margin around lettering free of hazard stickers or warning stripes.
- **Lid-to-body pitch matching:** Prohibit unpropped lid angle mismatches `> 2°` over closed solid boxes — either seat lids flush at the exact shared wall pitch or model a recessed dark interior cavity plus an explicit prop rod.
- **Narrow slat fasteners:** On `<= 3–4 px` narrow wood slats, use low-contrast muted warm-brown/bronze `1 px` fastener dots (`<= 20–25%` luminance drop below local wood tone) rather than near-black dots or full-width grey bolt bands that read like holes or bisect the board.
- **Perimeter-rib + center-stencil quiet zone:** On industrial ribbed props (dumpsters, bins, containers), flank a centered flat front decal bay with 3D vertical ribs outside `>= 2 px` quiet margins and run full evenly-spaced vertical ribs across the rear wall (differentiating the back via hinge drip AO/accents instead of duplicating front bay text).

---

## 5. Alpha-Cutout Binary Rules

All transparent cutouts (foliage, curtains, scalloped tarps, thin grates, antennas, filigree) **must use strictly binary alpha**:
- **Alpha values allowed:** ONLY **`0`** (fully transparent) or **`255`** (fully opaque).
- **Zero semi-transparent pixels** (`1–254` forbidden!) — soft brush edges cause sorting artifacts, white halos, and blurry rendering in Minecraft/Blockbench.
- **Blender Preview Material Rule:** Use `ShaderNodeMath` with operation `'GREATER_THAN'` and threshold `0.5` feeding `Principled BSDF.Alpha`, plus `mat.surface_render_method = 'DITHERED'` (Blender 5.3) and `tex_node.interpolation = 'Closest'`.
- **Where observed in references:**
  - Boxwood hedges & top bumps (urban props sheet).
  - Reddish-plum crossed shrub cards (urban props sheet).
  - Palm fronds, cypress cones, desert sagebrush, lavender spikes (desert RV porch diorama, rooftop terrace, coastal villa, white veranda gazebo).
  - Tied-back white gazebo curtains & scalloped carport valance (desert RV porch diorama, white veranda gazebo).
  - Fine wire/antenna silhouettes where full 3D cubes would feel chunky.

---

## 6. Anti-Z-Fighting Discipline

Coplanar overlapping faces flicker severely under Minecraft's depth buffer and Eevee shadows. Enforce strict normal-axis separation:

- **Minimum separation for decals, trim strips, posters, license plates, stickers, rugs:** **`>= 0.005` to `0.02` BB units** (`0.0003–0.00125 m`).
- **Preferred practical offset:**
  - Small flat decals / license plates / wall signage: **`0.01–0.02u`** off parent surface.
  - Floor rugs / thin mats / concrete stepping overlays: **`0.02–0.05u`** above deck/floor.
  - Exterior trim / window frames / shutter overlays: **`0.05–0.25u`** for crisp cast shadows and zero flicker.
- **Forbidden:** Two visible coplanar faces occupying the same plane within **`< 0.004` BB units** (`0.00025 m`). Always offset along the outward face normal or delete/inset the occluded face behind.

---

## 7. Profile Split (`free` Hybrid vs `cube_only`)

Choose the target profile BEFORE modeling geometry so exports remain native and clean:

| Criteria | `free` (Hybrid `cube` + `mesh`) | `cube_only` (Pure Rotated `cube`) |
| :--- | :--- | :--- |
| **Target Engines / Formats** | Blockbench Generic / GLTF / OBJ / Blender renders / custom mods supporting arbitrary meshes | **Java Edition 1.21.11+ JSON** (arbitrary XYZ rotations), **Bedrock `.geo.json`**, **ModelEngine / BetterModel** |
| **Allowed Primitives** | Both `cube` and arbitrary `mesh` (quads/tris/prisms/cylinders) | **Strictly `cube` elements** (axis-aligned or rotated around `origin`) + thin flat planes (`size == 0` on one axis) for cutouts |
| **When to Choose** | Curved/faceted **supercars**, **octagonal umbrella/gazebo canopies**, **parabolic satellite dishes**, **pitched shingled roofs with dormers**, **circular radial grates**, **catenary sagging wires**, beveled fenders | **Commercial/retail buildings**, **modular urban props** (trash bins, dumpsters, benches, kiosks, signs, hedges), **rigged entities/mobs**, **vanilla-compatible resource packs** |
| **Reference Examples** | Yellow & red supercars, desert RV dish/roof, rooftop terrace / coastal villa / white veranda gazebo canopies & palm curves | Commercial buildings & store interiors sheet, 13/14 urban street props & hedges |

> **Hybrid Best Practice:** Even in `free` mode, keep structural orthogonal cores (walls, counters, trailer boxes, crates, posts) as clean `cube` elements and reserve `mesh` only for compound angles, cones, cylinders, and curved aerodynamic shells.

---

## 8. Blockbench Technical Coordinate Reference

- **Scale:** `1 block = 16 BB units = 1.0 m` (`1u = 0.0625 m`).
- **Right-Handed World Axes (Y-Up):**
  - **`+X`** = **East** (Right when facing North; Left when looking at the model's front `+Z` face)
  - **`+Y`** = **Up** (Elevation above ground plane `Y = 0`)
  - **`+Z`** = **South** (Canonical model **Front** — vehicles/doors/faces point toward `+Z` unless spec says otherwise; Note: Blockbench default facing convention places character face toward `-Z` in Java item/entity space while Generic/Bedrock viewer front varies — verify front marker in project metadata and keep `+Z` South consistent across our pipeline!)
- **Rotation Convention:**
  - Pivot around element/group **`origin: [x, y, z]`** in BB units.
  - Euler rotation order: **`ZYX`** (applied intrinsically in Blockbench / converted carefully to Blender Z-up right-handed coords via explicit axis mapping!).
- **Blender Mapping Reminder (`Y-up` BB ↔ `Z-up` Blender):**
  - When importing/rendering in Blender (`+X` Right, `+Y` Forward/Back, `+Z` Up), always use a single canonical transform function (`bb_to_blender`) inside the converter/renderer — never mix ad-hoc swaps per script.
