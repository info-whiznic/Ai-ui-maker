# AI Facade Render Maker

Turn a plain 3D-model screenshot (SketchUp etc.) into photorealistic facade renders
with **Stable Diffusion + ControlNet** (canny edges and/or depth keep the geometry exact).

## Features
- **AI gives options**: one render per selected style preset (dusk / day / night / golden hour / overcast), with optional multiple variations each.
- **You can change things**: add your own prompt edits, tune structure strength, steps, guidance, control type.
- **Refine**: click "Refine this" on an option to lock its seed, edit the prompt, and re-render the same composition.

## Run
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload            # needs an NVIDIA GPU (8GB+ recommended)
MOCK=1 uvicorn app.main:app --reload     # UI/flow test, no GPU or model download
```
Open http://localhost:8000. Env vars: `BASE_MODEL`, `CANNY_MODEL`, `DEPTH_MODEL` (default SD 1.5 Realistic Vision + ControlNet 1.1).

## Layout
`app/pipeline.py` ControlNet pipeline · `app/presets.py` styles/prompts · `app/main.py` API · `static/index.html` UI
