"""Licence check for every model the app can download, built from the ACTUAL model ids in use.

The licence tags below were read from each model's Hugging Face page (tools/check_licenses.py re-checks them live).
A model id changed through an environment variable is reported as "not verified": you must check that one yourself.
This is a summary to help you decide, not legal advice."""
from . import pipeline

OPENRAIL_M = ("CreativeML OpenRAIL-M", True,
              "Commercial use of the model and of images made with it is allowed, free of charge. You must NOT use it for the "
              "restricted uses in the licence's Attachment A (e.g. illegal use, harming minors, deceptive disinformation, "
              "harassment, medical advice). If you redistribute the model files you must pass the same restrictions on and include the licence.")
OPENRAIL_PP = ("CreativeML OpenRAIL++-M", True,
               "Same terms as OpenRAIL-M (SDXL generation). Commercial use allowed; Attachment A use restrictions apply; keep the licence if you redistribute.")
OPENRAIL = ("OpenRAIL", True, "Responsible-AI licence: commercial use allowed, with use restrictions that follow the model.")

# model id -> (licence name, commercial use allowed, plain-language conditions, role in the app)
KNOWN = {
    "SG161222/Realistic_Vision_V5.1_noVAE": (*OPENRAIL_M, "SD1.5 render model (default engine)", "Read the model page too: authors can add their own request on top, e.g. about reselling the model itself."),
    "lllyasviel/control_v11p_sd15_canny": (*OPENRAIL, "Keeps your model's outlines (SD1.5)", ""),
    "lllyasviel/control_v11f1p_sd15_depth": (*OPENRAIL, "Keeps your model's depth (SD1.5)", ""),
    "stable-diffusion-v1-5/stable-diffusion-inpainting": (*OPENRAIL_M, "Inpainting (add objects, SD1.5)", ""),
    "SG161222/RealVisXL_V4.0": (*OPENRAIL_PP, "SDXL render model", "Read the model page for author terms."),
    "diffusers/controlnet-canny-sdxl-1.0": (*OPENRAIL_PP, "Keeps outlines (SDXL)", ""),
    "diffusers/controlnet-depth-sdxl-1.0-small": (*OPENRAIL_PP, "Keeps depth (SDXL)", ""),
    "madebyollin/sdxl-vae-fp16-fix": ("MIT", True, "Permissive: keep the copyright notice if you redistribute.", "SDXL image decoder", ""),
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1": (*OPENRAIL_PP, "Inpainting (SDXL)", ""),
    "Intel/dpt-hybrid-midas": ("Apache-2.0", True, "Permissive: keep the licence and notices if you redistribute.", "Depth maps", ""),
    "caidas/swin2SR-classical-sr-x2-64": ("Apache-2.0", True, "Permissive: keep the licence and notices if you redistribute.", "2x upscaling", ""),
    "facebook/sam-vit-base": ("Apache-2.0", True, "Permissive: keep the licence and notices if you redistribute.", "Click-to-select surfaces (SAM option)", ""),
    "h94/IP-Adapter": ("Apache-2.0", True, "Permissive: keep the licence and notices if you redistribute.", "Reference-photo guidance", ""),
}
# each value: (licence, commercial ok, terms, role in the app, optional note)

CODE = [
    ("FastAPI, Uvicorn, python-multipart", "MIT / BSD / Apache-2.0"), ("Pillow", "MIT-CMU (HPND)"), ("NumPy", "BSD-3-Clause"),
    ("OpenCV (headless)", "Apache-2.0"), ("PyTorch", "BSD-style"), ("diffusers, transformers, accelerate, safetensors", "Apache-2.0"),
]


def _row(mid, v):
    lic, ok, terms, role = v[0], v[1], v[2], v[3]
    note = v[4] if len(v) > 4 else ""
    return {"id": mid, "licence": lic, "commercial": ok, "terms": terms, "role": role, "note": note, "verified": True}


def used_models():
    ids = []
    for eng in pipeline.ENGINES.values():
        for k, v in eng.items():
            if isinstance(v, str) and "/" in v and k in ("base", "canny", "depth", "vae", "inpaint") and v not in ids:
                ids.append(v)
    for extra in ("Intel/dpt-hybrid-midas", pipeline.SR_MODEL, "facebook/sam-vit-base", "h94/IP-Adapter"):
        if extra not in ids:
            ids.append(extra)
    return ids


def report():
    rows = []
    for mid in used_models():
        if mid in KNOWN:
            rows.append(_row(mid, KNOWN[mid]))
        else:
            rows.append({"id": mid, "licence": "unknown", "commercial": None, "terms": "This model was set through an environment variable. "
                         "Read its licence on its Hugging Face page before using it commercially.", "role": "custom model", "note": "", "verified": False})
    unknown = [r for r in rows if not r["verified"]]
    restricted = [r for r in rows if r["licence"].startswith("CreativeML") or r["licence"] == "OpenRAIL"]
    return {
        "models": rows, "code": [{"name": n, "licence": l} for n, l in CODE],
        "summary": ("Every model checked allows commercial use." if not unknown else f"{len(unknown)} model(s) are not verified: check them yourself.")
                   + f" {len(restricted)} of them carry OpenRAIL use restrictions that you and your customers must follow.",
        "all_commercial_ok": all(r["commercial"] for r in rows),
        "responsibilities": [
            "Your customers' uploaded models stay on this server: nothing is sent to an outside service while rendering (model files are downloaded once from Hugging Face).",
            "OpenRAIL licences forbid certain uses (Attachment A). Put them in your customer terms of use.",
            "The image generator here runs with the built-in safety checker switched off (it misfires on architecture). You are responsible for what customers generate.",
            "Images you make are yours to use; the licences claim no rights over outputs.",
            "If you ship model files inside a Docker image or download link you are REDISTRIBUTING them: include each licence text and pass on the use restrictions.",
            "Models fetched at runtime keep their own licence; a model changed later by the publisher may change its terms, so re-run tools/check_licenses.py before each release.",
        ],
        "disclaimer": "Summary, not legal advice. Source of each licence: the model's Hugging Face page.",
    }
