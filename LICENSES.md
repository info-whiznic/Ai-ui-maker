# Licences of the models and code this app uses

_Summary, not legal advice. Source of each licence: the model's Hugging Face page._

**Every model checked allows commercial use. 8 of them carry OpenRAIL use restrictions that you and your customers must follow.**

## Models (downloaded on first use)

| Model | Used for | Licence | Commercial use | Conditions |
|---|---|---|---|---|
| `SG161222/Realistic_Vision_V5.1_noVAE` | SD1.5 render model (default engine) | CreativeML OpenRAIL-M | yes | Commercial use of the model and of images made with it is allowed, free of charge. You must NOT use it for the restricted uses in the licence's Attachment A (e.g. illegal use, harming minors, deceptive disinformation, harassment, medical advice). If you redistribute the model files you must pass the same restrictions on and include the licence. Read the model page too: authors can add their own request on top, e.g. about reselling the model itself. |
| `lllyasviel/control_v11p_sd15_canny` | Keeps your model's outlines (SD1.5) | OpenRAIL | yes | Responsible-AI licence: commercial use allowed, with use restrictions that follow the model.  |
| `lllyasviel/control_v11f1p_sd15_depth` | Keeps your model's depth (SD1.5) | OpenRAIL | yes | Responsible-AI licence: commercial use allowed, with use restrictions that follow the model.  |
| `stable-diffusion-v1-5/stable-diffusion-inpainting` | Inpainting (add objects, SD1.5) | CreativeML OpenRAIL-M | yes | Commercial use of the model and of images made with it is allowed, free of charge. You must NOT use it for the restricted uses in the licence's Attachment A (e.g. illegal use, harming minors, deceptive disinformation, harassment, medical advice). If you redistribute the model files you must pass the same restrictions on and include the licence.  |
| `SG161222/RealVisXL_V4.0` | SDXL render model | CreativeML OpenRAIL++-M | yes | Same terms as OpenRAIL-M (SDXL generation). Commercial use allowed; Attachment A use restrictions apply; keep the licence if you redistribute. Read the model page for author terms. |
| `diffusers/controlnet-canny-sdxl-1.0` | Keeps outlines (SDXL) | CreativeML OpenRAIL++-M | yes | Same terms as OpenRAIL-M (SDXL generation). Commercial use allowed; Attachment A use restrictions apply; keep the licence if you redistribute.  |
| `diffusers/controlnet-depth-sdxl-1.0-small` | Keeps depth (SDXL) | CreativeML OpenRAIL++-M | yes | Same terms as OpenRAIL-M (SDXL generation). Commercial use allowed; Attachment A use restrictions apply; keep the licence if you redistribute.  |
| `madebyollin/sdxl-vae-fp16-fix` | SDXL image decoder | MIT | yes | Permissive: keep the copyright notice if you redistribute.  |
| `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` | Inpainting (SDXL) | CreativeML OpenRAIL++-M | yes | Same terms as OpenRAIL-M (SDXL generation). Commercial use allowed; Attachment A use restrictions apply; keep the licence if you redistribute.  |
| `Intel/dpt-hybrid-midas` | Depth maps | Apache-2.0 | yes | Permissive: keep the licence and notices if you redistribute.  |
| `caidas/swin2SR-classical-sr-x2-64` | 2x upscaling | Apache-2.0 | yes | Permissive: keep the licence and notices if you redistribute.  |
| `facebook/sam-vit-base` | Click-to-select surfaces (SAM option) | Apache-2.0 | yes | Permissive: keep the licence and notices if you redistribute.  |
| `h94/IP-Adapter` | Reference-photo guidance | Apache-2.0 | yes | Permissive: keep the licence and notices if you redistribute.  |

## Your responsibilities

- Your customers' uploaded models stay on this server: nothing is sent to an outside service while rendering (model files are downloaded once from Hugging Face).
- OpenRAIL licences forbid certain uses (Attachment A). Put them in your customer terms of use.
- The image generator here runs with the built-in safety checker switched off (it misfires on architecture). You are responsible for what customers generate.
- Images you make are yours to use; the licences claim no rights over outputs.
- If you ship model files inside a Docker image or download link you are REDISTRIBUTING them: include each licence text and pass on the use restrictions.
- Models fetched at runtime keep their own licence; a model changed later by the publisher may change its terms, so re-run tools/check_licenses.py before each release.

## Code libraries

- FastAPI, Uvicorn, python-multipart: MIT / BSD / Apache-2.0
- Pillow: MIT-CMU (HPND)
- NumPy: BSD-3-Clause
- OpenCV (headless): Apache-2.0
- PyTorch: BSD-style
- diffusers, transformers, accelerate, safetensors: Apache-2.0

Re-verify with `python tools/check_licenses.py` before each release.
