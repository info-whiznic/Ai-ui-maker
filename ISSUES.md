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
