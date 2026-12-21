# Known issues (multi-image test round)

Tested on: SketchUp facade, massing sketch, the Moliya reference, 14 example renders, plus edge cases
(grayscale, RGBA, 40 px, pure white, pure noise). 275 tool-by-image checks: **0 crashes**.

## Found and fixed
| # | Problem | Cause | Fix |
|---|---------|-------|-----|
| 1 | Palm leaf appeared in the sky of other images | the reference's cleanest "sky" window still contained a leaf | sky patch rejects green pixels and shrinks the window until clean |
| 2 | Pale halo / blue fringe along building edges after a sky swap | anti-aliased edge pixels stayed outside the sky mask | sky mask grown by 2 px |
| 3 | Reference trees pasted on top of a wide/cropped building | no free space beside the building | foliage step is skipped when there is no room |
| 4 | Structure score fell 63 → 56 after finishing | glass bars, trees, road blur hid input edges | glass follows the model's own lines; `lock_structure` re-draws lost edges (63.5) |
| 5 | CLIP cut the prompt at 77 tokens | long preset text | `fit_prompt` + UI warning |
| 6 | Hallucinated car, merged arch glow, wooden-slat glass | AI render | `remove_region`, `pointed_arch`, `dark_glass`, `glow_outline` |

## Still open
1. Arches are now auto-detected (`finish.detect_arches`: arch-outline matching on the edge map, keeps the biggest row sharing a sill line). Tested: SketchUp facade finds 3 of 5 (misses the leftmost arch and the low door arch), the AI render finds all 5 but a little wide (shrunk 10 % inside the trim). Gate and name-plate positions in `tools/compose_match_reference.py` are still hand-fitted.
2. `lock_structure` at high strength leaves visible lines (stairs through glass, speckles on the gate); default 0.7 is a compromise.
3. Real AI render quality is capped on CPU/SD1.5 (structure 63 %, wooden-looking gate, no wet road, no swing). Needs a GPU / SDXL run.
4. Grade-to-reference tints neutral massing sketches brown/grey; lower `grade` for sketches.
5. Dark neighbour blocks can be mistaken for sky or building by `auto_sky` on busy skylines.
6. Not run on real hardware: SketchUp scripts, SDXL, auto-tune, SAM, Docker build.
7. ~~No UI for `/api/match_reference`~~ done: Objects panel, mode "Match a reference look" (reference upload, sky, trees, grade, arch detection preview, wet road, remove a painted object).

## Round-arch building test (7-storey apartment render)
- Sky detection and sky swap worked first time (31 % sky, dusk swap clean).
- **Auto arch detection gave confident wrong boxes** (brick strips and pilasters fit the outline). Rejected heuristics: coverage, band density. Fix: manual fallback - draw a rough box over each opening, choose "my boxes -> round/pointed arches" (`finish.arches_from_boxes`). Click-select leaks on soft-shaded recesses (tol 12 -> 1.3 %), so boxes are the reliable path.
- Detector now also knows round arches (`kind=round`), tried only if no pointed row is found.

## Round 4 (items 2-10)
- Arch detection now requires the inside of an opening to differ from the wall around it, and caps opening height at 1/3 of the picture. On the brick apartment image it now returns nothing instead of wrong boxes; its round arches are still not found automatically (use the Arches tool). SketchUp: 3 of 5, AI render: 3 of 5.
- Gate auto-detection was tried and dropped: vertical-bar density finds the right height but the wrong width, so it is not shipped.
- Added: reflective ground strip, balcony starter objects (swing chair, pot plants), recipes, live preview, sky picker, plain-language notes on every step, a guided tour, 10 architecture styles + "my styles", 12 new materials.

## Round 5
- Arch ranking now puts openings with clear contrast first: the AI render now finds 5 of 5 pointed arches (was 3). The SketchUp facade still finds 3 of 5. The brick apartment image's small round arches are still missed (large pilaster look-alikes win); use the Arches tool.
- Style from picture only measures colour, light, greenery, symmetry and line direction. It cannot name materials or shapes; add those yourself.
- Phone layout checked for page overflow in an iPhone emulation only, not on a real phone.

## Simple-flow test (upload + one style, real CPU SD1.5, 20 steps, no reference, no colours set)
| Input | Style | Structure | Result |
|---|---|---|---|
| Massing sketch | Brutalist | 78 % | Best case: layout and trees kept, believable raw concrete. Grass strips turned to concrete; sky very dark. |
| SketchUp facade | Mediterranean | 49 % | Layout kept, but glass arches became wooden doors, the gate became wood, the name plate vanished, everything got an orange wash and a swimming pool appeared. |
| Brick apartment | Art deco | 42 % | Layout kept, but the style repainted the building: red brick strips became white and gold, sky went brown, dark gate turned gold. |

Issues: (1) a style alone overrides the input's own colours and materials; set colours/materials or add a reference image to keep them. (2) Glass reads as wood or doors without a "glass" instruction. (3) Text on the model (name plates) is lost. (4) Unrequested objects appear (pool, car). (5) The structure score drops when a style changes materials even if the layout is right, so 40-50 % can still be a good layout. (6) Each CPU render takes 3.5-6 min; a GPU is needed for real use. Mock mode ran 13 image types x all 16 styles with no crash.

## Simple-flow issues: what was done

| # | Issue | Fix | Status |
|---|---|---|---|
| 1 | Style overrides the model's own colours | **Keep my model's colours** slider (`finish.colour_lock`: render keeps its light/detail, chroma pulled back from the input; sky excluded). On the real apartment/Art-deco render the pink brick strips and cream walls return and the gold wash fades | fixed (slider default 0 = off) |
| 2 | Glass becomes wood/doors | **Keep glass arches as glass** (`finish.glass_lock`): arches are found in render and input, wood-coloured pixels inside them become dark glass with a thin frame (checked on the SketchUp render: all 5 arches fixed, apartment/massing untouched). Also: styles ask for "clear glass windows with thin dark frames"; **Clean result** adds negatives (wooden doors on windows) | fixed on the SketchUp case; the outer small arch can be missed on other images (manual Arches tool is the fallback). Frame lines lower Structure score by ~2–5 points |
| 3 | Text / name plate lost | **Restore from original** mode in the Objects panel (paint the area; copied back from the model, feathered) | fixed for the painted area |
| 4 | Unrequested pool/car | **Clean result** negatives (pool, car, people, stray text, extra buildings), on by default | reduced |
| 5 | Structure score drops when only materials change | New **Layout** score (coarse edges, wider tolerance): the three real renders score 87–100 while Structure says 42–78 | fixed (Structure kept as the strict number) |
| 6 | CPU renders take 3.5–6 min | Estimated time under Generate (measured s/step after the first real render). Real speed-up needs a GPU / the Colab notebook | explained, not removable on CPU |

## Round 6: items 2-5 from "What is pending?"
| # | Item | Result |
|---|---|---|
| 2 | Name plate / gate lost automatically | **Not solved.** I tried auto-finding smoothed-away detail (edge density input vs render): it picked glass bottoms, a bush and the balcony door, not the plate/gate, so I removed it rather than ship it. Restore from original (paint the area) stays the fix. Next real step would be OCR/plate detection |
| 3 | Glass-lock edge cases | Glass is now clipped to the sill of the nearest detected arch (no spill onto the bush). Small outer arches can still be missed |
| 4 | Gold/orange wash, sky | Keep my colours now also pulls the sky toward the model's sky (60 % of the slider) and is **on at 60 % by default**. On the SketchUp render the orange wash is gone and the sky is blue again; the apartment's gold trim remains (it is trim, not a wash) |
| 5 | Massing structure 78.3 -> 73.5 | Looked at it: layout is unchanged (100). The new render has a darker sky, a concrete lawn and more ground texture, i.e. normal run-to-run variation (about ±5 on this score) from the changed prompt, not a defect |

## Round 7: preserve-exactly mode and licence check
- **Preserve my model exactly** (`app/preserve.py`, `/api/preserve`): no AI. Sky swap, sun/ground shadow, glass reflections on detected arches, light polish. Checked on the SketchUp model: name plate, gate, colours all stay. Honest limits: the result is your model better lit, **not photoreal**; relighting for dusk/golden shifts facade colours (70 % of building pixels unchanged at relight 35 %; lower the slider for more exactness, 89 % for the day look); needs a visible sky; glass reflections only where arches are detected.
- **Licence check** (`app/licenses.py`, `/api/licenses`, in-app Licences button, `LICENSES.md`, `tools/check_licenses.py`): 13 models re-read live from Hugging Face, all allow commercial use; 8 carry OpenRAIL use restrictions. Models set through environment variables are flagged "not verified". Not legal advice.

## Round 8: items 5-13
| # | Item | What was built | Honest limits |
|---|---|---|---|
| 5 | Photoreal finish without repainting | Preserve mode option "AI redraws the sky" and "AI adds trees": inpainting only outside the building, then your building pixels are pasted back (98 % unchanged in the mock check) | Only run in mock mode here: the inpainting model is large and needs a GPU; real quality unverified |
| 6 | Per-surface materials in one pass | Objects > "Materials on several saved surfaces at once" (`/api/apply_materials`) | Uses saved surfaces drawn on that image size; no AI |
| 7 | Wet ground, people, cars, plants | Preserve extras (wet reflective strip; library objects on the ground band) | People/cars/plants need the starter set or your own library |
| 8 | Plate and gate recovery | **Protect: always put back** (`/api/protect`, `app/protect.py`): paint once, every later styled render gets that area back with the original's detail in the render's own tone (checked on the SketchUp gate: perforated screen returns, stays dark) | Manual painting once per model; not automatic detection |
| 9 | Per-part colour lock | **Protect: keep my colours here**: colour lock only inside the painted area | same |
| 10 | Missed arches | Row completion: narrower end arches next to a found group are added (left outer arch now found on the SketchUp render, 5 of 5) | The SketchUp *input* still yields 3 (weak contrast); glass lock uses render + input together |
| 11 | Result sheet | PDF sheet now has before/after, plain-language scores and a "what was changed" list | |
| 12 | Upload check | Warnings for small, blurry, line-less, cut-off, no-sky, odd-shaped pictures, shown on upload | Heuristics; thresholds tuned on 3 images |
| 13 | Client style packs | Styles carry a client name, are grouped by client, and export/import as pack files | |

## Real AI-sky check (SketchUp input, "golden", SD1.5 inpainting, CPU, 27 steps, ~5 min)
- Building: 100 % of pixels unchanged (pasted back). Passed.
- Sky: came out a bright daytime blue with clouds, **not golden hour** — the prompt does not steer the colour enough. **Fixed (round 9):** after the AI draws the sky it is re-coloured to the look's palette (`preserve.grade_sky`), keeping the AI's cloud shapes. Checked on the saved real result for golden, dusk, night and day; not re-run through the model.
- Faint seam at the far right edge and clouds behind the side wall. Open.

## Mobile upload (round 9)
- Added: "Take a photo" button (phone camera, `capture=environment`), phone photos shrunk to 3000 px before upload, upload check now warns about tilt, too dark, glare/burnt-out, and photos of a screen; one-tap Straighten (`/api/straighten`, up to 15°).
- Tested with a Pixel-7-sized browser and synthetic tilted images only. Not tested on a real phone, with real screen photos, or HEIC files (Safari normally converts to JPEG on upload; a raw HEIC would be rejected).
- Straighten fixes tilt only, not perspective (a photo taken from below or at an angle still has converging walls): retake square-on.

## Day-to-night video (round 9)
- `/api/walkthrough` + "Day-to-night video" button: day, golden, dusk, night from Preserve frames, cross-faded with a slow push-in; GIF (640 px, ~10 MB for 6 s) and MP4 (full width, ~1.4 MB, needs ffmpeg: added to Dockerfile and Modal image). About 10 s on CPU. No AI, no usage charge.
- Limitation: the building itself is only dimmed, not lit. At "night" there are no glowing windows or lamps, so it reads as a dim day facade under a night sky. Window glow / lamp light would be the next step.
- Not tested on a real phone or in Safari (MP4 autoplay needs muted + playsinline, which is set).

## Pilot, round 9 (4 models, real CPU, no GPU renders)
Models: SketchUp screenshot (wide), apartment render, white massing sketch (700x525), the Moliya reference render. Steps run through the real API: upload check, Preserve (day/golden/dusk/night, autocrop), arch detection, day-to-night video, phone simulation (3 deg tilt + dimmed) with Straighten.
Not covered: styled AI renders (hours on CPU), SDXL, real phones, real customers' files. Only 3 of these are building models; the 4th is a finished render.

| Model | Preserve (4 looks) | Video | Result |
|---|---|---|---|
| SketchUp wide | 8.6 s | 1.0 s | shape kept 100 %, 3 arches glass-lit |
| Apartment | 11.2 s | 7.5 s | shape kept 100 %, 3 arches |
| Massing sketch | 2.1 s | 1.8 s | shape kept 100 %, no arches (correct) |
| Moliya render | 8.8 s | 6.2 s | shape kept 100 %, 6 arches |

Broke and fixed:
1. **Massing sketch got "glass reflections on 3 arched openings"** (false arches on stairs / roof lines of the auto-cropped picture). Fixed: arches that overlap each other sideways are rejected, and Preserve only adds glass reflections when 3 or more arches are found.
2. **"17 % / 1 % unchanged" at dusk/night looked like damage.** It is the lighting changing colours on purpose. Labels now also say "shape kept 100 %", and the PDF sheet explains the lower number.
3. **Straighten and the upload check disagreed** (different image sizes: one found 3 deg, the other 0 deg; one had the wrong sign on a tree-heavy render). Both now use one measurement that ignores the outer 6 % of the frame. Re-checked on 4 images at -4, -2, 3 and 5 deg: within 0.4 deg.

Still open:
- Night looks like a dim day facade (no window glow or lamps).
- Arch count on the apartment is 3, though more arches are visible; glass lighting covers only those found.
- Tilt not found on the wide SketchUp screenshot once dimmed (building is a small part of the frame); perspective sketches (massing) give no tilt at all, which is right.
- Massing sketch input: Preserve at "night" keeps 0.9 % of pixels because a white building is turned dark grey. It is what a night look should do, but it is a strong change.

## Gate and name-plate suggestion (round 9, item 8)
- Two edge/colour heuristics failed on all 4 test pictures (picked jali panels, bushes, stair lines). Replaced by CLIP (`openai/clip-vit-base-patch32`, MIT) scoring windows over the ground-floor band: `app/parts.py`, `/api/suggest_parts`, button "Suggest gate & name plate" in the Protect panel (paints the areas; the user checks and presses Protect).
- Results: SketchUp "Sweet Home": gate right, plate right (box slightly tall). Moliya render: plate right (box a bit wide), gate found (box grown to the whole door; not re-checked after the last size cap). Apartment: left arched door as "gate", the small house-number plate as "plate" (both plausible). Massing sketch: nothing suggested (correct).
- ~15-20 s per picture on CPU (about 60 s with the model's first load); needs internet once to download the ~600 MB model. Not tested on GPU. Always a suggestion: the plate often has a box bigger than the lettering.
- The browser button was only checked for loading without errors in mock mode (the model is not run there); the paint-on-canvas step has not been clicked through.

## Small arches on the SketchUp input (round 9, item 9)
- Cause: the two end arches (a smaller left one, the door arch on the right) have outlines only partly visible, so their outline match scored 0.09-0.12 against a 0.08 limit.
- Fix: a second chance in `finish._detect_kind`: weaker matches (up to 0.15) may only complete a row of arches already found (same sill line, similar size, next to the row, not overlapping) and must differ clearly from the wall (contrast 14+).
- Result: SketchUp input 3 of 5 -> 5 of 5; apartment input 6; massing sketch still 0. The boxes sit roughly on the openings (left box a bit short, right box covers the arch top as well as the door): good enough for glass lighting, check by eye before relying on exact edges.

## Branding (round 10)
- Added `app/brand.py`, `/api/brand` (GET/POST), `/api/brand/logo`, `/api/review/{token}/logo`, a Branding panel in the sidebar, branded review page, PDF sheet and deck cover.
- Checked in a browser (mock mode) and by rendering the PDF pages; 3 new tests (validation, per-user separation, public review uses the owner's brand).
- Not done: custom fonts, a branded login screen, a custom domain for review links (they use the server's address), branding the video/GIF, per-project (not per-user) branding. A very small or low-contrast logo is shown as uploaded: no automatic checks.
- Accent colour is applied to the review page header bar, buttons and the PDF accent bar; text colour on buttons switches to white for dark accents.

## Night glow, strictness, handles (round 10)
- **Night/dusk lights** (`app/lights.py`, slider "window glow and lamps"): windows that look like glass (neutral/bluish, solid blocks) glow from inside with a soft spill on the wall; bright warm spots already in the picture bloom. Works best on flat-glass models (SketchUp: all 5 arches lit). On finished renders with reflective glass (Moliya) and small-window facades (apartment) it finds few or no panes, so little changes. Also used for the night frame of the video. Not AI: it will not invent lamps that are not there.
- **Detection strictness** slider (default 50 % = previous behaviour) for arches (Preserve glass, `/api/detect_arches`) and gate/plate suggestions. Not strictly monotonic on every picture (arch kind auto-choice can flip): on the SketchUp crop 0-100 % gave 5,5,5,3,4 arches.
- **Draggable boxes**: the gate/plate suggestion now shows editable boxes (move, resize), then "Paint these boxes". Checked with a scripted drag in mock mode only.

- Branding profiles: the auto-review link made at the end of a Generate run uses the default branding (profile is not passed to background jobs); create the link by hand to use a profile. Link address is only stored, not verified.
- Fixed: the branding screen's JavaScript had been dropped by an earlier edit; restored with profiles.
- Not built: metric/imperial units (nothing in the app shows real-world sizes yet).
