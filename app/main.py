import io, json, os, random, threading, time, uuid
from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import pipeline, scoring
from .presets import BASE, COMBOS, OBJECTS, OBJECT_NEGATIVE, object_prompt, EXTRAS, NEGATIVE, PRESETS, TEXTURES, build_custom, merge_custom

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

app = FastAPI(title="AI Facade Render Maker")
JOBS = {}                     # job_id -> state (in memory)
GPU_LOCK = threading.Lock()   # one render at a time; extra jobs wait as "queued"
HISTORY = OUT / "history.json"
_hist_lock = threading.Lock()
app.mount("/outputs", StaticFiles(directory=OUT), name="outputs")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/config")
def config():
    return {"mock": pipeline.MOCK, "default_engine": os.getenv("DEFAULT_ENGINE", "sdxl"), "base": BASE, "negative": NEGATIVE,
            "engines": {k: {"label": v["label"], "steps": v["steps"], "guidance": v["guidance"]} for k, v in pipeline.ENGINES.items()},
            "objects": {k: {"label": v["label"], "styles": list(v["styles"])} for k, v in OBJECTS.items()},
            "combos": {k: {"label": v["label"], "swatch": v["swatch"]} for k, v in COMBOS.items()},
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
    upscale: int = Form(1),             # 1 = 2x super-resolution after rendering (sharper)
    autocrop: int = Form(1),            # 1 = crop to a portrait around the building (like the reference render)
    combos: str = Form(""),             # comma list of colour-combination presets; one option per combo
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
    if autocrop:
        box = pipeline.auto_crop_box(src)
        for r in regions:
            if r["mask"].size == src.size:
                r["mask"] = r["mask"].crop(box)
        src = src.crop(box)
    mode_list = [m for m in modes.split(",") if m in ("canny", "depth")] or ["canny"]
    keys = [p for p in presets.split(",") if p in PRESETS] or ["dusk"]
    per_preset = max(1, min(per_preset, 4))
    try:
        custom_dict = json.loads(custom or "{}")
        build_custom(custom_dict)                      # validate
    except Exception:
        raise HTTPException(400, "Bad custom JSON")
    combo_keys = [c for c in combos.split(",") if c in COMBOS] or [""]   # "" = no combo (use Customize only)

    settings = {"prompt": prompt, "negative": negative, "presets": ",".join(keys), "combos": ",".join(c for c in combo_keys if c), "per_preset": per_preset,
                "modes": ",".join(mode_list), "engine": engine, "steps": steps, "guidance": guidance,
                "control_scale": control_scale, "seed": seed, "custom": custom, "ref_scale": ref_scale,
                "used_reference": ref_img is not None, "regions": len(regions)}
    eff_steps = steps or pipeline.ENGINES[engine]["steps"]
    settings["upscale"] = upscale
    job = {"id": uuid.uuid4().hex[:10], "source_id": sid, "status": "queued", "done": 0.0,
           "total": float(len(keys) * len(combo_keys) * per_preset * eff_steps), "options": [], "control_maps": {},
           "error": None, "cancel": False, "created": time.time(), "started": None,
           "finished": None, "settings": settings, "stage": "Waiting for GPU"}
    JOBS[job["id"]] = job
    threading.Thread(target=_run_job, daemon=True, args=(
        job, src, keys, prompt, custom_dict, combo_keys, negative, mode_list, per_preset, seed, steps, guidance,
        control_scale, engine, ref_img, regions, ref_scale, upscale)).start()
    return {"job_id": job["id"], "source_id": sid}


def _run_job(job, src, keys, prompt, custom_dict, combo_keys, negative, mode_list, per_preset, seed, steps, guidance,
             control_scale, engine, ref_img, regions, ref_scale, upscale=0):
    sid = job["source_id"]

    def progress(n):
        if job["cancel"]:
            raise InterruptedError("cancelled")
        job["done"] = min(job["done"] + n, job["total"])

    try:
        with GPU_LOCK:
            if job["cancel"]:
                raise InterruptedError("cancelled")
            job["status"], job["started"] = "running", time.time()
            for key in keys:
              seeds = [seed + i if seed >= 0 else random.randint(0, 2**31 - 1) for i in range(per_preset)]  # same seeds for every combo => comparable
              for ck in combo_keys:
                combo = COMBOS.get(ck)
                job["stage"] = f"Rendering {PRESETS[key]['label']}" + (f" · {combo['label']}" if combo else "")
                custom_txt = build_custom(merge_custom(combo, custom_dict) if combo else custom_dict)
                full = f"{prompt.strip()}, {custom_txt}, {PRESETS[key]['prompt']}, {BASE}".replace(", , ", ", ").strip(", ")
                maps, imgs, used = pipeline.generate(
                    src, full, negative, mode_list, per_preset, seeds,
                    steps=steps, guidance=guidance, control_scale=control_scale, engine=engine,
                    reference=ref_img, regions=[dict(r) for r in regions],
                    ref_scale=max(0.0, min(ref_scale, 1.0)), progress=progress)
                for m, im in maps.items():
                    name = f"{sid}_{m}.png"; im.save(OUT / name); job["control_maps"][m] = f"/outputs/{name}"
                for im, sd in zip(imgs, used):   # options appear in the UI as soon as each finishes
                    name = f"{sid}_{key}_{sd}_{uuid.uuid4().hex[:6]}.png"
                    col, col_detail = scoring.color_score(im, ref_img, regions)
                    struct = scoring.structure_score(src, im)      # scored before upscaling (same grid as the control map)
                    if upscale:
                        job["stage"] = "Upscaling 2x"
                        im = pipeline.upscale(im)
                    im.save(OUT / name)
                    job["options"].append({"preset": key, "label": PRESETS[key]["label"] + (" · " + combo["label"] if combo else ""), "combo": ck, "swatch": combo["swatch"] if combo else [], "seed": sd,
                                           "url": f"/outputs/{name}", "prompt": full,
                                           "structure": struct,
                                           "color": col, "color_detail": col_detail})
        job["status"], job["done"], job["stage"] = "done", job["total"], "Finished"
    except InterruptedError:
        job["status"], job["stage"] = "cancelled", "Cancelled"
    except Exception as e:  # surface model-download / CUDA errors in the UI
        job["status"], job["error"], job["stage"] = "error", f"{type(e).__name__}: {e}", "Failed"
    job["finished"] = time.time()
    if job["options"]:
        with _hist_lock:
            hist = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
            hist.insert(0, {"id": job["id"], "source_id": sid, "time": job["finished"],
                            "status": job["status"], "seconds": round(job["finished"] - job["started"], 1),
                            "settings": job["settings"], "options": job["options"]})
            HISTORY.write_text(json.dumps(hist[:50]))


def _public(job):
    d = {k: v for k, v in job.items() if k != "cancel"}
    queued = [j for j in JOBS.values() if j["status"] == "queued" and j["created"] < job["created"]]
    d["queue_position"] = len(queued) + 1 if job["status"] == "queued" else 0
    d["elapsed"] = round((job["finished"] or time.time()) - job["started"], 1) if job["started"] else 0
    return d


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    return _public(JOBS[job_id])


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    JOBS[job_id]["cancel"] = True
    return {"ok": True}


@app.get("/api/history")
def history():
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else []


@app.post("/api/inpaint")
async def inpaint_object(
    source: str = Form(...),               # an image previously produced by this app, e.g. /outputs/abc.png
    mask: UploadFile = File(...),          # white = where the object goes (any size; resized to the image)
    obj: str = Form("swing"), style: str = Form(""), color: str = Form(""), extra: str = Form(""),
    variations: int = Form(1), seed: int = Form(-1), strength: float = Form(0.99),
    engine: str = Form("sd15"), steps: int = Form(0), guidance: float = Form(0),
    upscale: int = Form(0),
):
    name = Path(source).name                                   # no path traversal: only files in outputs/
    if not (OUT / name).is_file() or not name.lower().endswith((".png", ".jpg", ".jpeg")):
        raise HTTPException(400, "Unknown source image")
    if engine not in pipeline.ENGINES:
        raise HTTPException(400, "Unknown engine")
    if obj not in OBJECTS:
        raise HTTPException(400, "Unknown object")
    img = Image.open(OUT / name).convert("RGB")
    mk = Image.open(io.BytesIO(await mask.read())).convert("L")
    if mk.getextrema()[1] < 16:
        raise HTTPException(400, "Paint the area where the object should go first.")
    variations = max(1, min(variations, 4))
    seeds = [seed + i if seed >= 0 else random.randint(0, 2**31 - 1) for i in range(variations)]
    prompt = object_prompt(obj, style, color, extra)
    eff = steps or pipeline.ENGINES[engine]["steps"]
    label = f"{OBJECTS[obj]['label']}" + (f" · {style}" if style and obj != "custom" else "")
    job = {"id": uuid.uuid4().hex[:10], "source_id": name, "status": "queued", "done": 0.0,
           "total": float(variations * eff * max(0.1, min(strength, 1.0))), "options": [], "control_maps": {},
           "error": None, "cancel": False, "created": time.time(), "started": None, "finished": None,
           "settings": {"kind": "inpaint", "object": obj, "style": style, "color": color, "extra": extra,
                        "engine": engine, "source": name},
           "stage": "Waiting for GPU"}
    JOBS[job["id"]] = job

    def run():
        def progress(n):
            if job["cancel"]:
                raise InterruptedError("cancelled")
            job["done"] = min(job["done"] + n, job["total"])
        try:
            with GPU_LOCK:
                if job["cancel"]:
                    raise InterruptedError("cancelled")
                job["status"], job["started"], job["stage"] = "running", time.time(), f"Adding {label}"
                outs = pipeline.inpaint(img, mk, prompt, OBJECT_NEGATIVE, engine, steps, guidance, strength,
                                        seeds, progress, label)
                for im, sd in zip(outs, seeds):
                    if upscale:
                        job["stage"] = "Upscaling 2x"; im = pipeline.upscale(im)
                    fn = f"{uuid.uuid4().hex[:10]}_obj_{sd}.png"; im.save(OUT / fn)
                    job["options"].append({"preset": "inpaint", "kind": "inpaint", "label": label, "seed": sd,
                                           "url": f"/outputs/{fn}", "prompt": prompt, "structure": None,
                                           "color": None, "color_detail": [], "swatch": []})
            job["status"], job["done"], job["stage"] = "done", job["total"], "Finished"
        except InterruptedError:
            job["status"], job["stage"] = "cancelled", "Cancelled"
        except Exception as e:
            job["status"], job["error"], job["stage"] = "error", f"{type(e).__name__}: {e}", "Failed"
        job["finished"] = time.time()
        if job["options"]:
            with _hist_lock:
                hist = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
                hist.insert(0, {"id": job["id"], "source_id": "", "time": job["finished"], "status": job["status"],
                                "seconds": round(job["finished"] - job["started"], 1), "settings": job["settings"],
                                "options": job["options"]})
                HISTORY.write_text(json.dumps(hist[:50]))
    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job["id"]}
