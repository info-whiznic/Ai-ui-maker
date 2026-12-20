import io, json, random, time, uuid
from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import pipeline
from .presets import BASE, EXTRAS, NEGATIVE, PRESETS, TEXTURES, build_custom

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

app = FastAPI(title="AI Facade Render Maker")
app.mount("/outputs", StaticFiles(directory=OUT), name="outputs")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/config")
def config():
    return {"mock": pipeline.MOCK, "base": BASE, "negative": NEGATIVE,
            "engines": {k: {"label": v["label"], "steps": v["steps"], "guidance": v["guidance"]} for k, v in pipeline.ENGINES.items()},
            "textures": list(TEXTURES), "extras": EXTRAS,
            "presets": {k: v["label"] for k, v in PRESETS.items()}}


@app.post("/api/generate")
async def generate(
    image: UploadFile = File(None),
    source_id: str = Form(""),          # reuse a previously uploaded model image (for refine/regenerate)
    prompt: str = Form(""),             # your edits, added on top of the preset
    negative: str = Form(NEGATIVE),
    presets: str = Form("dusk,day,golden"),  # one option per preset -> "AI gives options"
    per_preset: int = Form(1),
    modes: str = Form("canny"),         # canny | depth | canny,depth
    reference: UploadFile = File(None),  # photo of the exact material/texture to copy
    use_ref: int = Form(0),             # 1 = apply the saved reference of this source
    ref_scale: float = Form(0.6),       # 0 = ignore reference, 1 = follow it strongly
    # up to 3 regions: a reference photo + a painted mask (white = where it applies) + strength
    ref_1: UploadFile = File(None), mask_1: UploadFile = File(None), scale_1: float = Form(0.7),
    ref_2: UploadFile = File(None), mask_2: UploadFile = File(None), scale_2: float = Form(0.7),
    ref_3: UploadFile = File(None), mask_3: UploadFile = File(None), scale_3: float = Form(0.7),
    custom: str = Form("{}"),           # JSON: colours / textures / extras per building part
    engine: str = Form("sd15"),         # sd15 | sdxl
    steps: int = Form(0),               # 0 = engine default
    guidance: float = Form(0),
    control_scale: float = Form(1.0),
    seed: int = Form(-1),               # fixed seed => keep the same composition while editing prompt
):
    if image is not None and image.filename:
        sid = uuid.uuid4().hex[:10]
        Image.open(io.BytesIO(await image.read())).convert("RGB").save(OUT / f"{sid}_input.png")
    elif source_id and (OUT / f"{source_id}_input.png").exists():
        sid = source_id
    else:
        raise HTTPException(400, "Upload an input image first.")

    if engine not in pipeline.ENGINES:
        raise HTTPException(400, "Unknown engine")
    if reference is not None and reference.filename:
        Image.open(io.BytesIO(await reference.read())).convert("RGB").save(OUT / f"{sid}_ref.png")
    ref_img = Image.open(OUT / f"{sid}_ref.png") if use_ref and (OUT / f"{sid}_ref.png").exists() else None
    regions = []
    for r, m, sc in ((ref_1, mask_1, scale_1), (ref_2, mask_2, scale_2), (ref_3, mask_3, scale_3)):
        if r is not None and r.filename and m is not None and m.filename:
            mi = Image.open(io.BytesIO(await m.read())).convert("L")
            if mi.getextrema()[1] < 16:      # nothing painted -> skip
                continue
            regions.append({"ref": Image.open(io.BytesIO(await r.read())).convert("RGB"),
                            "mask": mi, "scale": max(0.0, min(sc, 1.0))})
    src = Image.open(OUT / f"{sid}_input.png")
    mode_list = [m for m in modes.split(",") if m in ("canny", "depth")] or ["canny"]
    keys = [p for p in presets.split(",") if p in PRESETS] or ["dusk"]
    per_preset = max(1, min(per_preset, 4))
    try:
        custom_txt = build_custom(json.loads(custom or "{}"))
    except Exception:
        raise HTTPException(400, "Bad custom JSON")

    options, maps_url = [], {}
    for key in keys:
        full = f"{prompt.strip()}, {custom_txt}, {PRESETS[key]['prompt']}, {BASE}".replace(", , ", ", ").strip(", ")
        seeds = [seed if seed >= 0 else random.randint(0, 2**31 - 1) + i
                 for i in range(per_preset)]
        if seed >= 0:
            seeds = [seed + i for i in range(per_preset)]
        maps, imgs, used = pipeline.generate(
            src, full, negative, mode_list, per_preset, seeds,
            steps=steps, guidance=guidance, control_scale=control_scale, engine=engine,
            reference=ref_img, regions=[dict(r) for r in regions], ref_scale=max(0.0, min(ref_scale, 1.0)))
        for m, im in maps.items():
            name = f"{sid}_{m}.png"; im.save(OUT / name); maps_url[m] = f"/outputs/{name}"
        for im, s in zip(imgs, used):
            name = f"{sid}_{key}_{s}_{uuid.uuid4().hex[:6]}.png"
            im.save(OUT / name)
            options.append({"preset": key, "label": PRESETS[key]["label"],
                            "seed": s, "url": f"/outputs/{name}", "prompt": full})
    return {"source_id": sid, "options": options, "control_maps": maps_url}
