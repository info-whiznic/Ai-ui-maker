# AI Facade Render Maker

Turn a plain 3D-model screenshot (SketchUp etc.) into photorealistic facade renders
with **Stable Diffusion + ControlNet** (canny edges and/or depth keep the geometry exact).

## Features
- **AI gives options**: one render per selected style preset (dusk / day / night / golden hour / overcast), with optional multiple variations each.
- **You can change things**: add your own prompt edits, tune structure strength, steps, guidance, control type.
- **Customize**: pick colour + texture for walls, soffit, frames, gate, side wall; railing and ground type; extras (car, people, plants, swing…). API: `custom` JSON field.
- **Reference image**: upload a photo of a real material (stone, wood, plaster); IP-Adapter copies its look, ControlNet keeps the geometry. Strength slider 0-1.
- **Regions**: paint up to 3 areas on your image (brush or rectangle) and give each its own reference photo and strength, e.g. stone on the front wall, wood on the gate. Uses IP-Adapter attention masks; overrides the single global reference. API: `ref_N` + `mask_N` (white = area) + `scale_N`, N=1..3.
- **Live tracking**: renders run as background jobs with a progress bar, step count, ETA, queue position, live results and Cancel. A History strip keeps the last 50 renders (view them, or "Apply settings" to restore). API: `POST /api/generate` -> `job_id`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `GET /api/history`.
- **Match score** under every result (`app/scoring.py`):
  - *Structure %*: Canny edges of your model vs the output, F1 with a 2px tolerance, measured only around the building. ~100 = identical layout, 55-70 = good render, under 35 = geometry drifted. (Self = 100, good render = 63, a different building = 24, noise = 4.)
  - *Color %*: dominant-colour (Lab) distance between the output and your reference photo (inside each painted region when regions are used). Shows n/a when no reference is given. dE 0 = 100%, dE 50+ = 0%.
  Scores are relative guides for comparing options, not a pixel-exact "match percentage".
- **Depth map**: Canny + Depth together hold the 3D layout (balcony overhang, recessed ground floor). Both maps are shown in the UI after a render. See `examples/depth_map.png`.
- **Upscale 2x** (on by default): Swin2SR super-resolution, tiled so big images fit in memory; left = plain enlargement, right = upscaled: `examples/upscale_before_after.png`. Change the model with `SR_MODEL`.
- **Colour combinations**: 6 palettes (warm beige + black + wood, modern white + charcoal, terracotta + cream, sage + cream, grey concrete + wood, champagne + navy). Tick several and the AI makes one option per combo, with the same seed so only the palette changes (`examples/color_combinations_same_seed.png`). Anything you set in Customize (e.g. a texture) overrides that part of the combo. API: `combos=beige_black,white_charcoal`.
- **Objects (inpainting)**: click *Edit objects* on a result, choose an object (swing, seating, planters, table, lights, decor, car, or custom text) and style, paint where it goes, press *Add object*. Only the painted area is redrawn (crop around the mask, inpaint at the model's native size, feathered blend-back), so the rest of the render stays untouched. Results appear under "Object edits" and can be edited again. API: `POST /api/inpaint` (`source`, `mask`, `obj`, `style`, `color`, `extra`).
  **Tested limitation:** with SD 1.5 inpainting on CPU the model did *not* draw a swing in 3 attempts (456px and 712px renders, long and short prompts, guidance 7.5-9.5); it extended the background texture instead (`examples/object_inpaint_swing_*_before_after.png`). The blending itself is clean. Expect better results from SDXL inpainting on a GPU at 1024px, larger painted areas, or compositing a real photo of the object and only harmonising it.
- **Object photo placement (reliable)**: in the Objects panel choose *Use my object photo*, upload a photo of the real swing/sofa/etc. (transparent PNG, or a plain background that is cut out automatically), paint the spot, pick an anchor (stands on floor / hangs from above / centre). The app scales it to the painted box, matches colours to the scene, adds a shadow, and optionally runs a light AI pass to blend the lighting. The object is guaranteed to appear, unlike pure AI drawing. API: `POST /api/place_object`.
- **Spec export**: the *Spec* button on a result downloads a Markdown brief (palette with names and hex, materials per part, lighting setup hints, extras, AI settings, scores, prompt) to recreate the look in V-Ray / Lumion / D5. API: `GET /api/export/{job_id}/{index}`.
- **Jobs survive restarts**: finished jobs are served from `outputs/history.json` after a server restart (running/queued jobs are still lost).
- **Exact texture paste (no AI)**: Objects panel -> *Paste an exact texture / pattern*: upload e.g. a crop of your jaali gate panel and paint the gate; it is pasted exactly (stretch or tile) with the render's own light and shadow kept on it. See `examples/texture_and_text_before_after.png` (real render, gate pattern from the reference).
- **Real text (no AI)**: *Add real text* renders a name plate such as "Moliya Family" (font, colour, raised/engraved/flat/glow) auto-sized into the painted box. Stable Diffusion can't spell, this can.
- **Object library**: save an object photo once ("Save to library as"), reuse it from the *Saved objects* list.
- **Before/after slider**, **favourites (star) + side-by-side compare**, and **saved setups** (palette, styles, materials, settings; stored in your browser).
- **Refine**: click "Refine this" on an option to lock its seed, edit the prompt, and re-render the same composition.

## Select, swap and export tools (no AI needed)

![click-select, material, sky swap on a real SketchUp screenshot](examples/select_material_sky.png)

- **Click-to-select surfaces.** In the Objects editor or the Regions editor press *Select surface* and click a wall, gate or glass. *Tolerance* grabs nearby shades, *merge* bridges thin outlines and window bars, *all similar areas* picks every wall facet at once; *Deselect surface* subtracts. Works on flat SketchUp-style colours; on photoreal renders with strong gradients raise tolerance or finish with the brush.
- **Material library.** 19 generated materials (plaster, concrete, brick, wood, stone, travertine, marble, tile, jaali screen) plus your own saved textures. Select a surface, pick a material, press Apply: pasted exactly, keeping the scene's light and shadow. It is a flat tile, not perspective-corrected, so use it on mostly frontal faces.
- **Sky and environment swap.** Sky is detected automatically (smooth area connected to the top edge, checked against the sky colour at the image sides) and replaced by a clear day, dusk, golden hour, overcast or night sky, or your own sky photo; the building is relit to match (strength slider). It does not add reflections in the glass.
- **Auto-tune.** Set *Auto-tune* to try 3 or 5 candidates per wanted image (different seeds plus slightly different structure/reference strength). Each is scored (mean of structure and colour match) and only the best is kept, labelled "best of N". It multiplies render time by N, so it is meant for a GPU or Colab.
- **SketchUp export script.** `tools/sketchup_export.rb` (also at `/api/sketchup_script`) adds *Extensions > AI Facade Export*: sharp PNGs of the current view or every Scene, optional straight-on front elevation, shadows off. Syntax-checked only; I could not run it inside SketchUp.
- **Easier to use.** The sidebar starts in simple mode (advanced controls behind a checkbox), a 3-step guide, drag-and-drop or paste an image, Ctrl+Enter to generate, and *Quick draft* for a fast low-quality preview.

### Second round: perspective, glass, exact selection, workflow

![perspective brick on the side wall, dusk sky with glass reflection and window glow](examples/perspective_glass.png)

- **Perspective-correct materials.** Tick *Perspective-correct* in the texture mode (corners are found automatically from your selection) or press *Pick the 4 corners myself* and click the corners clockwise from top-left. The material is warped onto that quad with the scene's shading kept. Automatic corners are only as good as the selection: a ragged selection gives a bad quad, so use the manual corners then.
- **Glass: reflections and warm glow.** Select the panes, then *Glass* mode: reflect a chosen sky in the glass, light the windows warm from inside (each pane slightly different), and add a soft halo. It is a 2D effect (no real reflections of the surroundings).
- **Better selection.** *Undo / Redo* (8 steps) in both editors. *Saved surfaces*: name a selection ("Front walls", "Windows") and load it later on the same view. *AI select (SAM)* is an optional engine for photoreal images; it downloads `facebook/sam-vit-base` (~375 MB) on first use and I have **not** run it on a real model, so treat it as untested.
- **SketchUp ID pass (exact materials).** `tools/sketchup_idpass.rb` paints every material in its own saturated colour for the same camera and writes a legend. Give the PNG (and legend) to *Select surface* and a click selects the whole material exactly, by hue so SketchUp's shading does not matter. Selection by ID pass is tested with synthetic images; the Ruby script is syntax-checked only, not run inside SketchUp.
- **Projects and edit history.** Group renders into projects (stored in your browser) and filter the history; the Objects editor shows the chain of edits behind the image you are editing, with *Step back*.
- **Compare and export.** *Slide compare* for any two favourites, a one-page client **PDF** per render, and spec briefs with V-Ray / Lumion / D5 material hints (naming hints, not imported materials).

### Third round: matching, sun, scatter, sharing

![uploaded massing sketch: select the timber block, swap sky, oak, sun and shadow](examples/massing_model_tools.png)

- **Auto material match.** *Suggest best match* ranks the library against your selected surface, or against a photo of a material you upload (colour plus texture: detail, direction, pattern density). It then tints the chosen material to the surface colour (*Tint material to a colour*). On photos of library-like materials the right one is in the top 3; on flat-coloured SketchUp faces there is no texture to read, so treat the suggestions as a starting point.
- **Glass: sky + street.** *Reflection shows: Sky + street* mirrors the render's own ground strip below a horizon and gives each pane a slightly different slice. Still a 2D effect.
- **Sun and shadows.** Pick a sky style (or set direction, height, softness) and the building's shadow is cast on the ground with a lit facade side. It is a 2D approximation for front-on views: no geometry is known. Overcast and night cast nothing. Set the *ground line* where the building meets the ground.
- **Scatter + packs.** Import a zip of photos (people, plants, cars) into a category, paint a footpath or lawn, and place N copies sized by depth (larger toward the bottom of the painted area). No cut-out photos ship with the app; bring your own.
- **Server-side projects.** Projects now live on the server (`outputs/projects`), so any browser sees them. Old browser-only projects migrate automatically.
- **Client review link.** *Share* on a render, or *Share favourites with client*, creates an unguessable link (`/review/<token>`) where the client sees the options, votes, comments and drags a before/after slider. It works without `APP_PASSWORD`; everything else stays locked, including raw `/outputs`. Treat the link as semi-private: anyone who has it can comment.
- **Look packs.** *Export* / *Import* next to Saved setups share your setups as a JSON file.
- **Fixes found while testing.** Changing the input photo no longer silently drops the reference photo; chained edits with *Upscale 2×* no longer double the image forever (edits stop upscaling past 2600 px); auto sky detection now stops at outlines, so pale skies no longer merge into white walls.

### Fourth round: depth lighting, rooms, starter set, auto looks, revisions, decks

![depth lighting, night with room glow, starter people and tree](examples/depth_room_starter.png)

- **Depth lighting.** *Depth lighting* mode estimates depth with the DPT model (real run on CPU: ~20 s for a 450 px image) and shades each face by its angle to the sun, plus slight darkening of creases. The effect is subtle on flat SketchUp faces and stronger on recesses and fins. The sky is left alone. The result depends on the depth model, which can misjudge glass and thin fins.
- **Room behind the windows.** *Hint of a room behind each window* gives every selected pane a lit ceiling, back wall, darker floor and a lamp, each different. It is a painted hint, not a modelled interior, and only as good as your glass selection (leaky selections glow the walls too).
- **Edge blending.** *Edge softness* feathers the border of a pasted material; *Edge contact shadow* darkens a thin band just inside it so it does not look cut out.
- **Starter set.** *Install starter set* adds 11 stylised trees, plants, people and cars that the app draws itself (no third-party images, no licence issues). They are simple shapes for massing and early concepts; import real photo packs for final images.
- **Auto: 5 looks + client link.** One click renders 5 different palette and lighting combinations with your settings, ranks them by match score and publishes the best on a client review link (the client never sees scores). Under the hood this is the new `pairs` and `auto_review` options of `/api/generate`.
- **Revision rounds.** Clients can tick *change request* on a comment. You see open requests under *Client links*, use one as a prompt, render, star the new results and publish them as a **new version on the same link** (older versions stay viewable by the client; open requests are marked done).
- **Presentation deck.** *Download deck (PDF)* turns your starred renders into a multi-page PDF: cover, one page per option (render, model, palette, materials, scores), and a summary page.

## Run
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload            # needs an NVIDIA GPU (8GB+ recommended)
MOCK=1 uvicorn app.main:app --reload     # UI/flow test, no GPU or model download
```
Open http://localhost:8000. 
## Free GPU (Google Colab)
Open `colab_notebook.ipynb` in Colab ([open from GitHub](https://colab.research.google.com/github/info-whiznic/Ai-ui-maker/blob/claude/epic-ptolemy-x10bf4/colab_notebook.ipynb); a private repo can't be opened this way, so upload the file instead). Set the runtime to **T4 GPU**, choose the engine in cell 4, then **Run all**. The last cell prints a public `trycloudflare.com` link to the app.
Private repo: add a Colab secret `GITHUB_TOKEN`. Optional `HF_TOKEN` avoids download rate limits. Kaggle works the same way (enable GPU + Internet).
`DEFAULT_ENGINE=sd15|sdxl` sets the engine the UI starts on.

## Engines (pick in the UI)
| Engine | Models | VRAM | Size |
|---|---|---|---|
| `sd15` | Realistic Vision 5.1 + ControlNet 1.1 canny/depth | 6-8GB | 768px |
| `sdxl` (default) | RealVisXL 4.0 + diffusers SDXL ControlNet canny/depth + fp16-fix VAE | 12GB+ | 1024px |

Override with env vars: `BASE_MODEL`, `CANNY_MODEL`, `DEPTH_MODEL` (SD1.5) and `SDXL_BASE_MODEL`, `SDXL_CANNY_MODEL`, `SDXL_DEPTH_MODEL`, `SDXL_VAE`.
Tip for SDXL: use Canny + Depth together and structure strength ~0.8-1.0.

## Layout
`app/pipeline.py` ControlNet pipeline · `app/presets.py` styles/prompts · `app/main.py` API · `static/index.html` UI

## Example (real render, SD 1.5 + Canny + style reference, CPU, 640px, 20 steps, ~2.5 min)
Input (auto-cropped) | Canny edges used by ControlNet | Output with the "Match reference (Moliya look)" preset

<img src="examples/input_cropped.png" width="220"> <img src="examples/canny_edges.png" width="220"> <img src="examples/output_reference_preset_sd15_cpu.png" width="220">

Closer results: use SDXL on a GPU, Canny + Depth, a reference render as the style reference (strength ~0.5), and add the jaali gate / name plate in an editor afterwards.

![Match scores](examples/match_scores_screenshot.png)

## Tested tips (SD 1.5, CPU, same model/seed/prompt; scores vs your reference render)
| Setup | Structure | Color | Result |
|---|---|---|---|
| One global style reference | 63 | 85 | Best overall balance |
| Regions: gate + sky/trees + window-facade crop, 640px | 56 | 78 | Closer trees, sky and gate; walls turn pale grey |
| Regions: gate + sky/trees only, 896px | 57 | 68 | Crisp geometry, good sky/trees, but the gate's jaali pattern spreads over the whole facade (see `examples/gate_sky_regions_896px.png`) |
| Same, with 3 leak fixes (gate 0.4, tight jaali crop, pattern negatives) | 50 | 68 | Pattern leak gone, clean walls, good sky/trees; but walls stay pale cream-green (not beige) and the gate loses its jaali detail (`examples/gate_sky_regions_896px_fixed.png`) |
| Gate 0.6 + tight jaali crop + beige-combo wording in the prompt, 896px | 56 | 78 | Best region result: no leak, sand-textured cream plaster walls, crisp geometry; gate jaali still faint, walls cream not warm beige (`examples/gate_sky_regions_896px_gate06_beige.png`) |
| Regions + plaster wall region 0.75 | 60 | 81 | Speckled stone walls |
| Regions + plaster wall region 0.35 | 56 | 79 | Green mosaic walls: **don't use a wall region**, set wall colour/texture with the Customize panel instead |


## Tests
```bash
pip install pytest httpx
pytest -q tests        # mock mode, no GPU needed (21 tests: presets, scoring, depth regression, compositing, texture/text/library, inpaint/place/export/history APIs, job persistence, password, upload limit)
```


## Deploy and share
```bash
docker compose up --build            # NVIDIA GPU + nvidia-container-toolkit; http://localhost:8000
```
| Env var | Meaning |
|---|---|
| `DEFAULT_ENGINE` | `sd15` or `sdxl` |
| `APP_PASSWORD` | require a password for everything (HTTP Basic, any username). Use HTTPS in front of it. |
| `MAX_UPLOAD_MB` | upload size limit (default 25) |
| `RETENTION_DAYS` | delete renders older than N days at startup (0 = keep) |
| `HF_TOKEN`, `HF_HOME` | Hugging Face token / model cache folder |

The Docker files are written but have **not been built or run** (no Docker daemon was available while developing). The same image should work on any GPU host (RunPod, Vast.ai, a cloud VM). CI (`.github/workflows/tests.yml`) runs the tests on every push and PR. Jobs are saved to `outputs/jobs/`; after a restart finished jobs are still available and interrupted ones are marked as such.

## Matching a reference render (finishing pass)
`app/finish.py` + `/api/match_reference` + `tools/compose_match_reference.py`: after the AI render, paste the real jaali gate, add the real name-plate text, take sky and side trees from the reference, grade colours to it, add glass reflections, arch LED glow and wet road. On the Moliya test (CPU SD1.5): colour match 63 → 87 %, structure 63 → 58 % (trees cover part of the edges). See `examples/match_reference_input_ai_final_reference.jpg` (input | AI | finished | reference). Remaining gaps: glass panes, hallucinated car, balcony swing, exact arch shapes — need a GPU/SDXL run.

Second pass: openings are now exact pointed-arch shapes (`finish.pointed_arch`) turned into dark reflective glass with black frames and mullions (`dark_glass`), each arch gets its own LED outline (`glow_outline`, no merging), and unwanted objects such as a hallucinated car are painted out (`remove_region`). Colour match 87 %, structure 56 %.

Third pass: `finish.lock_structure` softly re-draws input edges the render lost, lifting structure 56 → 63.5 % (colour 88.6 %). Full strength reaches 67 % but leaves visible line artefacts, so 0.7 is the default.

### Auto-detect arches + Match-reference UI
`finish.detect_arches` / `POST /api/detect_arches` find pointed arch openings automatically; `/api/match_reference` takes `arches=1` (dark glass + per-arch glow) and `remove_boxes` (paint out an object). In the UI: Edit objects → mode **Match a reference look**, with a *Preview arch detection* button that outlines what it found. Limits: may miss arches whose outline is faint or not on the same sill line; round or flat arches are not detected.

### Draggable arches and before/after slider
Edit objects → mode **Match a reference look** → *Detect arches → drag to fix* (or *+ Arch*): arches appear on the picture. With the **Arches** tool drag one to move it, drag its white corner dot to resize, drag on empty space to add one, double-click (or Delete key) to remove. Choose "my arches (drag to adjust)" and run. Every edit result now has a **Before/after** button with a draggable divider that compares against the picture you edited.

### Round 4: styles, materials, live preview
- **Styles:** 10 architecture styles (minimalist, colonial, Mediterranean, brutalist, tropical, Scandinavian, industrial, art deco, neoclassical, contemporary) next to the mood presets, and *+ Add my own style* (name, description, things to avoid) saved on the server.
- **Materials:** 12 new procedural textures (corten, zinc, louvres, terrazzo, slate, laterite, fluted oak, timber planks, fibre-cement panels, zellige, hexagon tile).
- **Match a reference:** live preview, recipes (save/load settings), drag a box on the reference to choose its sky, reflective ground strip, and a plain-language note whenever a step did nothing. Balcony starter objects: swing chair and pot plants. A first-visit guide (`? Guide` button).

### Texture colour options
In the Texture mode: pick a material (31 now) or upload a photo, then change its colour with quick colour swatches, a colour picker + strength (tint), hue turn, saturation, brightness and contrast. A small preview shows the change before you apply it.

### Round 5
- **Gate and name-plate boxes** (blue and green) are placed and dragged like arches; the gate is pasted from a box you drag on the reference thumbnail ("pick the gate"), the plate gets real text.
- **Glass style:** dark, *reflection only* (keeps real windows visible) or outline glow only.
- **Click-to-place:** photo mode → pick a saved object → *Click spots on the picture* → *Place at spots* (instant, no AI; stands-on or hangs-from the spot). Starter set now includes a swing chair and pot plants.
- **Undo edit** button and Ctrl+Z; **Compare** button on any two results (side by side + slider).
- **Style icons** on every style chip (hover for the prompt) and **Fill from a picture**: measures colours, sky, greenery, light, symmetry and line direction of a building photo and writes a style description you can edit.
- **Phones:** single-column layout, larger touch targets.


## Deploying with Vercel + a GPU host
The page can be hosted on Vercel while renders run on a GPU server. Step-by-step and settings: [DEPLOY.md](DEPLOY.md).
Licences of the models: [LICENSES.md](LICENSES.md).
