import io, json, os, random, threading, time, uuid
from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageFilter

from . import glass as glassmod, materials, pipeline, scoring, segment, sky as skymod, warp
from .presets import BASE, COMBOS, LIGHTING, OBJECTS, OBJECT_NEGATIVE, object_prompt, EXTRAS, NEGATIVE, PRESETS, TEXTURES, build_custom, merge_custom

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

app = FastAPI(title="AI Facade Render Maker")
JOBS = {}                     # job_id -> state (in memory)
GPU_LOCK = threading.Lock()   # one render at a time; extra jobs wait as "queued"
HISTORY = OUT / "history.json"
_hist_lock = threading.Lock()
JOBDIR = OUT / "jobs"; JOBDIR.mkdir(exist_ok=True)
LIBDIR = OUT / "library"; LIBDIR.mkdir(exist_ok=True)
APP_PASSWORD = os.getenv("APP_PASSWORD", "")                 # set to require a password (HTTP Basic, any username)
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "25"))
RETENTION_DAYS = float(os.getenv("RETENTION_DAYS", "0"))     # 0 = keep everything


def _persist(job):
    """Write job state to disk so finished jobs (and the fact that one was interrupted) survive a restart."""
    try:
        (JOBDIR / f"{job['id']}.json").write_text(json.dumps({k: v for k, v in job.items() if k != "cancel"}))
    except Exception:
        pass


def _restore_jobs():
    files = sorted(JOBDIR.glob("*.json"), key=lambda f: f.stat().st_mtime)[-100:]
    for f in files:
        try:
            j = json.loads(f.read_text())
        except Exception:
            continue
        if j.get("status") in ("queued", "running"):        # the server died mid-job
            j["status"], j["stage"], j["error"] = "error", "Interrupted", "Interrupted by a server restart. Run it again."
            j["finished"] = time.time()
        j["cancel"] = False
        JOBS[j["id"]] = j


def _cleanup_old():
    if RETENTION_DAYS <= 0:
        return
    cutoff = time.time() - RETENTION_DAYS * 86400
    for f in OUT.iterdir():
        if f.is_file() and f.name != "history.json" and f.suffix in (".png", ".jpg") and f.stat().st_mtime < cutoff:
            f.unlink(missing_ok=True)


@app.middleware("http")
async def guard(request, call_next):
    from fastapi.responses import JSONResponse, Response
    if APP_PASSWORD:
        import base64, secrets
        ok = False
        h = request.headers.get("authorization", "")
        if h.lower().startswith("basic "):
            try:
                pw = base64.b64decode(h[6:]).decode().split(":", 1)[-1]
                ok = secrets.compare_digest(pw, APP_PASSWORD)
            except Exception:
                ok = False
        if not ok:
            return Response("Password required", 401, headers={"WWW-Authenticate": 'Basic realm="AI Facade Render Maker"'})
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_UPLOAD_MB * 1024 * 1024:
        return JSONResponse({"detail": f"Upload too large (max {MAX_UPLOAD_MB:g} MB)"}, status_code=413)
    return await call_next(request)


_restore_jobs(); _cleanup_old()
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
    tune: int = Form(1),                # auto-tune: try this many candidates per wanted image, keep the best-scoring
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
    src.save(OUT / f"{sid}_crop.png")                      # for the before/after slider
    mode_list = [m for m in modes.split(",") if m in ("canny", "depth")] or ["canny"]
    keys = [p for p in presets.split(",") if p in PRESETS] or ["dusk"]
    per_preset = max(1, min(per_preset, 4))
    tune = max(1, min(tune, 6))
    try:
        custom_dict = json.loads(custom or "{}")
        build_custom(custom_dict)                      # validate
    except Exception:
        raise HTTPException(400, "Bad custom JSON")
    combo_keys = [c for c in combos.split(",") if c in COMBOS] or [""]   # "" = no combo (use Customize only)

    settings = {"prompt": prompt, "negative": negative, "presets": ",".join(keys), "combos": ",".join(c for c in combo_keys if c), "per_preset": per_preset,
                "modes": ",".join(mode_list), "engine": engine, "steps": steps, "guidance": guidance,
                "control_scale": control_scale, "seed": seed, "custom": custom, "ref_scale": ref_scale,
                "used_reference": ref_img is not None, "regions": len(regions), "tune": tune}
    eff_steps = steps or pipeline.ENGINES[engine]["steps"]
    settings["upscale"] = upscale
    job = {"id": uuid.uuid4().hex[:10], "source_id": sid, "status": "queued", "done": 0.0,
           "total": float(len(keys) * len(combo_keys) * per_preset * tune * eff_steps), "options": [], "control_maps": {},
           "error": None, "cancel": False, "created": time.time(), "started": None,
           "finished": None, "settings": settings, "stage": "Waiting for GPU",
           "input_url": f"/outputs/{sid}_crop.png"}
    JOBS[job["id"]] = job; _persist(job)
    threading.Thread(target=_run_job, daemon=True, args=(
        job, src, keys, prompt, custom_dict, combo_keys, negative, mode_list, per_preset, seed, steps, guidance,
        control_scale, engine, ref_img, regions, ref_scale, upscale, tune)).start()
    return {"job_id": job["id"], "source_id": sid}


def overall(struct, col):
    """Single ranking number: mean of structure and colour match (just structure when there is no reference)."""
    vals = [v for v in (struct, col) if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def tune_params(i, tune, control_scale, ref_scale):
    """Candidate i of the auto-tune: candidate 0 uses your settings, later ones nudge structure/reference strength."""
    if tune <= 1 or i == 0:
        return control_scale, ref_scale
    steps = [(0.0, 0.0), (0.15, 0.0), (-0.15, 0.1), (0.1, -0.1), (-0.1, 0.15), (0.2, 0.1)]
    dc, dr = steps[i % len(steps)]
    return max(0.3, min(control_scale + dc, 1.5)), max(0.1, min(ref_scale + dr, 1.0))


def emit(job, c, key, ck, combo, full, sid, upscale, custom_dict, tried):
    im = c["im"]
    name = f"{sid}_{key}_{c['seed']}_{uuid.uuid4().hex[:6]}.png"
    if upscale:
        job["stage"] = "Upscaling 2x"
        im = pipeline.upscale(im)
    im.save(OUT / name)
    opt = {"preset": key, "label": PRESETS[key]["label"] + (" · " + combo["label"] if combo else ""), "combo": ck,
           "swatch": combo["swatch"] if combo else [], "materials": merge_custom(combo, custom_dict) if combo else custom_dict,
           "seed": c["seed"], "url": f"/outputs/{name}", "prompt": full, "structure": c["struct"],
           "color": c["col"], "color_detail": c["col_detail"]}
    if tried > 1:
        opt["tuned"] = {"tried": tried, "control_scale": round(c["cs"], 2), "ref_scale": round(c["rs"], 2), "score": round(c["score"], 1)}
    job["options"].append(opt)


def _run_job(job, src, keys, prompt, custom_dict, combo_keys, negative, mode_list, per_preset, seed, steps, guidance,
             control_scale, engine, ref_img, regions, ref_scale, upscale=0, tune=1):
    sid = job["source_id"]

    def progress(n):
        if job["cancel"]:
            raise InterruptedError("cancelled")
        job["done"] = min(job["done"] + n, job["total"])

    try:
        with GPU_LOCK:
            if job["cancel"]:
                raise InterruptedError("cancelled")
            job["status"], job["started"] = "running", time.time(); _persist(job)
            for key in keys:
              n_cand = per_preset * tune
              seeds = [seed + i if seed >= 0 else random.randint(0, 2**31 - 1) for i in range(n_cand)]  # same seeds for every combo => comparable
              for ck in combo_keys:
                combo = COMBOS.get(ck)
                job["stage"] = f"Rendering {PRESETS[key]['label']}" + (f" · {combo['label']}" if combo else "")
                custom_txt = build_custom(merge_custom(combo, custom_dict) if combo else custom_dict)
                full = f"{prompt.strip()}, {custom_txt}, {PRESETS[key]['prompt']}, {BASE}".replace(", , ", ", ").strip(", ")
                cands = []
                for ci, sd0 in enumerate(seeds):
                    cs, rs = tune_params(ci, tune, control_scale, ref_scale)
                    if tune > 1:
                        job["stage"] = f"Auto-tune {ci + 1}/{n_cand} · {PRESETS[key]['label']}" + (f" · {combo['label']}" if combo else "")
                    maps, imgs, used = pipeline.generate(
                        src, full, negative, mode_list, 1, [sd0],
                        steps=steps, guidance=guidance, control_scale=cs, engine=engine,
                        reference=ref_img, regions=[dict(r) for r in regions],
                        ref_scale=max(0.0, min(rs, 1.0)), progress=progress)
                    for m, im in maps.items():
                        name = f"{sid}_{m}.png"; im.save(OUT / name); job["control_maps"][m] = f"/outputs/{name}"
                    im, sd = imgs[0], used[0]
                    col, col_detail = scoring.color_score(im, ref_img, regions)
                    struct = scoring.structure_score(src, im)      # scored before upscaling (same grid as the control map)
                    cands.append({"im": im, "seed": sd, "col": col, "col_detail": col_detail, "struct": struct, "cs": cs, "rs": rs,
                                  "score": overall(struct, col)})
                    if tune == 1:                                 # options appear in the UI as soon as each finishes
                        emit(job, cands.pop(), key, ck, combo, full, sid, upscale, custom_dict, 1)
                if tune > 1:
                    best = sorted(cands, key=lambda c: -c["score"])[:per_preset]
                    for c in best:
                        emit(job, c, key, ck, combo, full, sid, upscale, custom_dict, n_cand)
        job["status"], job["done"], job["stage"] = "done", job["total"], "Finished"
    except InterruptedError:
        job["status"], job["stage"] = "cancelled", "Cancelled"
    except Exception as e:  # surface model-download / CUDA errors in the UI
        job["status"], job["error"], job["stage"] = "error", f"{type(e).__name__}: {e}", "Failed"
    job["finished"] = time.time(); _persist(job)
    if job["options"]:
        with _hist_lock:
            hist = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
            hist.insert(0, {"id": job["id"], "source_id": sid, "input_url": job.get("input_url", ""), "time": job["finished"],
                            "status": job["status"], "seconds": round(job["finished"] - job["started"], 1),
                            "settings": job["settings"], "options": job["options"]})
            HISTORY.write_text(json.dumps(hist[:50]))


def _public(job):
    d = {k: v for k, v in job.items() if k != "cancel"}
    queued = [j for j in JOBS.values() if j.get("status") == "queued" and j.get("created", 0) < job.get("created", 0)]
    d["queue_position"] = len(queued) + 1 if job.get("status") == "queued" else 0
    d["elapsed"] = round((job.get("finished") or time.time()) - job["started"], 1) if job.get("started") else 0
    d.setdefault("control_maps", {}); d.setdefault("options", []); d.setdefault("stage", "")
    return d


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in JOBS:
        h = next((x for x in _read_history() if x["id"] == job_id), None)   # finished jobs survive a restart
        if not h:
            raise HTTPException(404, "Unknown job")
        return {"id": h["id"], "source_id": h.get("source_id", ""), "status": h["status"], "done": 1, "total": 1,
                "options": h["options"], "control_maps": {}, "error": None, "settings": h["settings"],
                "stage": "Finished", "queue_position": 0, "elapsed": h.get("seconds", 0), "from_history": True}
    return _public(JOBS[job_id])


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    JOBS[job_id]["cancel"] = True
    return {"ok": True}


def _read_history():
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else []


@app.get("/api/history")
def history():
    return _read_history()


def _start_simple_job(settings, total, stage, work):
    """Shared runner for object edits. work(progress) -> list of (PIL image, seed, label, prompt)."""
    job = {"id": uuid.uuid4().hex[:10], "source_id": settings.get("source", ""), "status": "queued", "done": 0.0,
           "total": float(max(total, 1)), "options": [], "control_maps": {}, "error": None, "cancel": False,
           "created": time.time(), "started": None, "finished": None, "settings": settings, "stage": "Waiting for GPU"}
    JOBS[job["id"]] = job; _persist(job)

    def progress(n):
        if job["cancel"]:
            raise InterruptedError("cancelled")
        job["done"] = min(job["done"] + n, job["total"])

    def run():
        try:
            with GPU_LOCK:
                if job["cancel"]:
                    raise InterruptedError("cancelled")
                job["status"], job["started"], job["stage"] = "running", time.time(), stage; _persist(job)
                for im, sd, label, prompt in work(progress, job):
                    fn = f"{uuid.uuid4().hex[:10]}_obj_{sd}.png"; im.save(OUT / fn)
                    job["options"].append({"preset": "inpaint", "kind": "inpaint", "label": label, "seed": sd,
                                           "url": f"/outputs/{fn}", "prompt": prompt, "structure": None,
                                           "color": None, "color_detail": [], "swatch": [], "materials": {}})
            job["status"], job["done"], job["stage"] = "done", job["total"], "Finished"
        except InterruptedError:
            job["status"], job["stage"] = "cancelled", "Cancelled"
        except Exception as e:
            job["status"], job["error"], job["stage"] = "error", f"{type(e).__name__}: {e}", "Failed"
        job["finished"] = time.time(); _persist(job)
        if job["options"]:
            with _hist_lock:
                hist = _read_history()
                hist.insert(0, {"id": job["id"], "source_id": "", "time": job["finished"], "status": job["status"],
                                "seconds": round(job["finished"] - (job["started"] or job["finished"]), 1),
                                "settings": job["settings"], "options": job["options"]})
                HISTORY.write_text(json.dumps(hist[:50]))
    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job["id"]}


def _load_source(source: str):
    name = Path(source).name                                   # no path traversal: only files in outputs/
    if not (OUT / name).is_file() or not name.lower().endswith((".png", ".jpg", ".jpeg")):
        raise HTTPException(400, "Unknown source image")
    return name, Image.open(OUT / name).convert("RGB")


async def _read_mask(mask: UploadFile):
    mk = Image.open(io.BytesIO(await mask.read())).convert("L")
    if mk.getextrema()[1] < 16:
        raise HTTPException(400, "Paint the area where the object should go first.")
    return mk


@app.post("/api/inpaint")
async def inpaint_object(
    source: str = Form(...),               # an image previously produced by this app, e.g. /outputs/abc.png
    mask: UploadFile = File(...),          # white = where the object goes (any size; resized to the image)
    obj: str = Form("swing"), style: str = Form(""), color: str = Form(""), extra: str = Form(""),
    variations: int = Form(1), seed: int = Form(-1), strength: float = Form(0.99),
    engine: str = Form("sd15"), steps: int = Form(0), guidance: float = Form(0), upscale: int = Form(0),
):
    name, img = _load_source(source)
    if engine not in pipeline.ENGINES:
        raise HTTPException(400, "Unknown engine")
    if obj not in OBJECTS:
        raise HTTPException(400, "Unknown object")
    mk = await _read_mask(mask)
    variations = max(1, min(variations, 4))
    seeds = [seed + i if seed >= 0 else random.randint(0, 2**31 - 1) for i in range(variations)]
    prompt = object_prompt(obj, style, color, extra)
    eff = steps or pipeline.ENGINES[engine]["steps"]
    label = OBJECTS[obj]["label"] + (f" · {style}" if style and obj != "custom" else "")

    def work(progress, job):
        outs = pipeline.inpaint(img, mk, prompt, OBJECT_NEGATIVE, engine, steps, guidance, strength, seeds, progress, label)
        for im, sd in zip(outs, seeds):
            yield (pipeline.upscale(im) if upscale else im), sd, label, prompt
    return _start_simple_job({"kind": "inpaint", "object": obj, "style": style, "color": color, "extra": extra,
                              "engine": engine, "source": name}, variations * eff * max(0.1, min(strength, 1.0)),
                             f"Adding {label}", work)


@app.post("/api/place_object")
async def place_object(
    source: str = Form(...), mask: UploadFile = File(...),
    photo: UploadFile = File(None),        # photo of the real object (PNG with transparency is best; plain background also works)
    library_id: str = Form(""),            # or a saved object from the library
    save_as: str = Form(""),               # give a name to also save this object (cut-out) to the library
    anchor: str = Form("bottom"),          # bottom = stands on a floor, top = hangs from above, center
    scale: float = Form(1.0), shadow: int = Form(1), match: float = Form(0.5),
    harmonize: int = Form(1),              # 1 = light AI pass so lighting/edges blend into the scene
    harmonize_strength: float = Form(0.35), engine: str = Form("sd15"), steps: int = Form(0), upscale: int = Form(0),
):
    name, img = _load_source(source)
    if engine not in pipeline.ENGINES:
        raise HTTPException(400, "Unknown engine")
    mk = await _read_mask(mask)
    if library_id:
        lf = LIBDIR / f"{Path(library_id).name}.png"
        if not lf.is_file():
            raise HTTPException(400, "Unknown library object")
        ph = Image.open(lf)
    elif photo is not None and photo.filename:
        ph = Image.open(io.BytesIO(await photo.read()))
    else:
        raise HTTPException(400, "Upload an object photo or choose one from the library.")
    anchor = anchor if anchor in ("bottom", "top", "center") else "bottom"
    eff = steps or pipeline.ENGINES[engine]["steps"]
    hs = max(0.15, min(harmonize_strength, 0.6))

    def work(progress, job):
        job["stage"] = "Cutting out and placing object"
        cut = pipeline.cutout(ph)
        if save_as.strip() and not library_id:
            _library_save(save_as, cut)
        comp, alpha = pipeline.composite_object(img, cut, mk, anchor, bool(shadow), max(0.0, min(match, 1.0)), scale)
        if harmonize and not pipeline.MOCK:
            job["stage"] = "Blending lighting (AI)"
            grow = alpha.filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.GaussianBlur(4))   # object + a margin
            comp = pipeline.inpaint(comp, grow, "the same object, realistic photo, natural light and shadows, high detail",
                                    OBJECT_NEGATIVE, engine, steps, 0, hs, [0], progress, "object")[0]
        else:
            progress(job["total"])
        yield (pipeline.upscale(comp) if upscale else comp), 0, "Your object photo", "composited photo"
    return _start_simple_job({"kind": "inpaint", "object": "photo", "anchor": anchor, "engine": engine, "source": name},
                             eff * hs + 1, "Placing object", work)


def _color_label(h):
    from .presets import color_name
    return f"{color_name(h)} ({h})"


TARGET_HINTS = {
    "vray": ("V-Ray", {"walls": "VRayMtl, diffuse + bump from plaster/stone map", "ceiling": "VRayMtl, wood or plaster diffuse",
                       "frames": "VRayMtl, reflect 0.6 glossy 0.7 (powder-coated metal)", "gate": "VRayMtl, reflect 0.7 glossy 0.6, perforated opacity map",
                       "compound": "VRayMtl, rough diffuse + bump", "railing": "VRayMtl glass, IOR 1.52, refract white", "ground": "VRayMtl, reflect 0.4, bump"}),
    "lumion": ("Lumion", {"walls": "Plaster / Stone material, set colour + texture", "ceiling": "Wood or Plaster",
                          "frames": "Metal (Painted)", "gate": "Metal (Painted) + custom opacity", "compound": "Concrete / Plaster",
                          "railing": "Glass (Clear)", "ground": "Asphalt / Paving, enable reflection"}),
    "d5": ("D5 Render", {"walls": "PBR Plaster/Stone: base colour + roughness 0.8", "ceiling": "PBR Wood",
                         "frames": "PBR Metal: metallic 0.8, roughness 0.35", "gate": "PBR Metal + opacity map", "compound": "PBR Concrete",
                         "railing": "Glass: transmission 1, IOR 1.5", "ground": "PBR Asphalt, wet: roughness 0.25"}),
}


def build_spec(h, o, target="generic"):
    """Markdown spec sheet for recreating a chosen option in V-Ray / Lumion / D5 / Enscape."""
    st, mat = h["settings"], o.get("materials") or {}
    names = {"walls": "Main facade walls", "ceiling": "Soffit / underside of balcony", "frames": "Window & door frames",
             "gate": "Main gate", "compound": "Side compound wall", "railing": "Balcony railing", "ground": "Ground / road"}
    L = [f"# Render spec: {o['label']}", "", f"_Concept generated by AI Facade Render Maker (seed {o['seed']}). Use as a brief for the final render._", ""]
    L += ["## Look & lighting", f"- Style preset: **{PRESETS.get(o.get('preset'), {}).get('label', o.get('preset', ''))}**",
          f"- Lighting setup: {LIGHTING.get(o.get('preset'), 'n/a')}", ""]
    L += ["## Palette", *([f"- {_color_label(c)}" for c in o.get("swatch", [])] or ["- (no combination selected)"]), ""]
    L += ["## Materials by part"]
    rows = 0
    for k, label in names.items():
        v = mat.get(k)
        if not v:
            continue
        bits = [v] if isinstance(v, str) else [(_color_label(v["color"]) if v.get("color") else ""),
                                               TEXTURES.get(v.get("texture", ""), v.get("texture", "")), v.get("material", "")]
        L.append(f"- **{label}:** " + ", ".join(b for b in bits if b)); rows += 1
    if not rows:
        L.append("- (kept as in the 3D model)")
    if target in TARGET_HINTS:
        L += ["", f"## {TARGET_HINTS[target][0]} material names", *[f"- {part}: {name}" for part, name in TARGET_HINTS[target][1].items() if mat.get(part)]]
    L += ["", "## Extras / objects", *([f"- {EXTRAS[e]}" for e in mat.get("extras", []) if e in EXTRAS] or ["- none"]), ""]
    L += ["## AI settings used", f"- Engine: {st.get('engine', '')}, steps: {st.get('steps') or 'default'}, "
          f"control: {st.get('modes', '')}, structure strength: {st.get('control_scale', '')}",
          f"- Reference photo used: {st.get('used_reference', False)}, painted regions: {st.get('regions', 0)}", ""]
    if o.get("structure") is not None:
        L += ["## Match scores", f"- Structure: {o['structure']}%", f"- Colour vs reference: {o['color'] if o.get('color') is not None else 'n/a'}%", ""]
    L += ["## Prompt used", "```", o.get("prompt", ""), "```", "",
          "## Notes for the final render", "- Text and patterns (name plate, jaali gate) must be modelled/textured in the 3D scene; the AI cannot reproduce them reliably.",
          "- Geometry in the 3D model is the source of truth; this concept only guides colours, materials and mood."]
    return "\n".join(L)


@app.get("/api/export/{job_id}/{index}")
def export_spec(job_id: str, index: int, target: str = "generic"):
    h = next((x for x in _read_history() if x["id"] == job_id), None)
    if not h and job_id in JOBS:
        j = JOBS[job_id]; h = {"settings": j["settings"], "options": j["options"]}
    if not h or not (0 <= index < len(h["options"])):
        raise HTTPException(404, "Unknown render")
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(build_spec(h, h["options"][index], target), media_type="text/markdown",
                             headers={"Content-Disposition": f'attachment; filename="render_spec_{job_id}_{index}.md"'})


# ---------- object library (cut-outs you reuse) ----------
def _slug(name):
    import re
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or uuid.uuid4().hex[:8]


def _library_save(name, cut):
    lid = _slug(name)
    cut.save(LIBDIR / f"{lid}.png")
    (LIBDIR / f"{lid}.json").write_text(json.dumps({"id": lid, "name": name.strip()}))
    return lid


@app.get("/api/library")
def library_list():
    items = []
    for f in sorted(LIBDIR.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if (LIBDIR / f"{d['id']}.png").is_file():
            items.append({"id": d["id"], "name": d["name"], "url": f"/outputs/library/{d['id']}.png"})
    return items


@app.post("/api/library")
async def library_add(name: str = Form(...), photo: UploadFile = File(...)):
    cut = pipeline.cutout(Image.open(io.BytesIO(await photo.read())))
    return {"id": _library_save(name, cut)}


@app.delete("/api/library/{lid}")
def library_delete(lid: str):
    lid = Path(lid).name
    for ext in ("png", "json"):
        (LIBDIR / f"{lid}.{ext}").unlink(missing_ok=True)
    return {"ok": True}


# ---------- exact texture paste and real text (no AI) ----------
@app.post("/api/apply_texture")
async def apply_texture(
    source: str = Form(...), mask: UploadFile = File(...), texture: UploadFile = File(None), material_id: str = Form(""),
    mode: str = Form("fit"), scale: float = Form(1.0), blend: float = Form(1.0), keep_shading: float = Form(0.8),
    upscale: int = Form(0), perspective: int = Form(0), quad: str = Form(""),
):
    name, img = _load_source(source)
    mk = await _read_mask(mask)
    corners = None
    if quad:
        try:
            corners = json.loads(quad); assert len(corners) == 4 and all(len(c) == 2 for c in corners)
            corners = [[float(a) * img.width, float(b) * img.height] for a, b in corners]   # sent as 0..1 fractions
        except Exception:
            raise HTTPException(400, "quad must be 4 [x,y] corners as 0..1 fractions")
        perspective = 1
    if material_id:
        tex = _material_image(material_id)
    elif texture is not None and texture.filename:
        tex = Image.open(io.BytesIO(await texture.read()))
    else:
        raise HTTPException(400, "Choose a material from the library or upload a texture image.")
    mode = mode if mode in ("fit", "tile") else "fit"

    def work(progress, job):
        if perspective:
            out = warp.apply_texture_persp(img, mk, tex, corners, 3.0 / max(scale, 0.2), keep_shading, blend)
        else:
            out = pipeline.apply_texture(img, mk, tex, mode, scale, blend, keep_shading)
        progress(job["total"])
        yield (pipeline.upscale(out) if upscale else out), 0, "Your texture", f"texture pasted ({'perspective' if perspective else mode})"
    return _start_simple_job({"kind": "inpaint", "object": "texture", "source": name}, 1, "Applying texture", work)


@app.post("/api/add_text")
async def add_text(
    source: str = Form(...), mask: UploadFile = File(...), text: str = Form(...),
    font: str = Form("Serif"), color: str = Form("#282828"), style: str = Form("raised"),
    align: str = Form("center"), upscale: int = Form(0),
):
    name, img = _load_source(source)
    mk = await _read_mask(mask)
    if not text.strip() or len(text) > 120:
        raise HTTPException(400, "Enter the text (up to 120 characters).")
    c = color.lstrip("#")
    try:
        rgb = tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        raise HTTPException(400, "Bad colour")
    style = style if style in ("flat", "raised", "engraved", "glow") else "raised"
    align = align if align in ("left", "center", "right") else "center"

    def work(progress, job):
        out = pipeline.add_text(img, mk, text, font, rgb, style, align)
        progress(job["total"])
        yield (pipeline.upscale(out) if upscale else out), 0, "Text", text
    return _start_simple_job({"kind": "inpaint", "object": "text", "source": name}, 1, "Adding text", work)


# ---------- click-to-select surfaces ----------
@app.post("/api/segment")
async def api_segment(
    x: float = Form(...), y: float = Form(...), source: str = Form(""), image: UploadFile = File(None),
    tol: float = Form(14.0), bridge: int = Form(5), contiguous: int = Form(1),
    engine: str = Form("color"), idpass: UploadFile = File(None), legend: UploadFile = File(None),
):
    """Click a wall/gate/glass and get back a mask of that surface (RGBA PNG, white where selected)."""
    import hashlib
    from fastapi.responses import Response
    if idpass is not None and idpass.filename:           # exact material selection from a SketchUp ID pass
        idimg = Image.open(io.BytesIO(await idpass.read())).convert("RGB")
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise HTTPException(400, "x and y must be between 0 and 1")
        m, frac = segment.select_by_id(idimg, x, y)
        res = _mask_png(m, frac)
        if legend is not None and legend.filename:
            try:
                import colorsys
                lg = json.loads(await legend.read()); a = np.array(idimg); h, w = a.shape[:2]
                r, g, b = a[min(h - 1, int(y * h)), min(w - 1, int(x * w))] / 255.0
                hh = colorsys.rgb_to_hsv(r, g, b)[0]
                best = min(lg.items(), key=lambda kv: min(abs(colorsys.rgb_to_hsv(*[int(kv[0][i:i + 2], 16) / 255 for i in (1, 3, 5)])[0] - hh),
                                                         1 - abs(colorsys.rgb_to_hsv(*[int(kv[0][i:i + 2], 16) / 255 for i in (1, 3, 5)])[0] - hh)))
                res.headers["X-Material"] = best[1].encode("ascii", "ignore").decode()
            except Exception:
                pass
        return res
    if image is not None and image.filename:
        data = await image.read(); img = Image.open(io.BytesIO(data)).convert("RGB"); key = hashlib.md5(data).hexdigest()
    elif source:
        name, img = _load_source(source); key = f"{name}:{(OUT / name).stat().st_mtime_ns}"
    else:
        raise HTTPException(400, "Send an image or a source.")
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise HTTPException(400, "x and y must be between 0 and 1")
    if engine == "sam" and not pipeline.MOCK:
        try:
            m, frac = segment.select_sam(img, x, y)
        except Exception as e:
            raise HTTPException(400, f"AI selection unavailable ({type(e).__name__}: {e}). Use the colour engine.")
    else:
        m, frac = segment.select_surface(img, x, y, max(2.0, min(tol, 60.0)), max(0, min(bridge, 15)), bool(contiguous), key=key)
    return _mask_png(m, frac)


def _mask_png(m, frac):
    from fastapi.responses import Response
    rgba = Image.new("RGBA", m.size, (255, 255, 255, 0)); rgba.putalpha(m)
    buf = io.BytesIO(); rgba.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"X-Selected-Pct": f"{frac * 100:.1f}"})


# ---------- sky & environment swap ----------
@app.get("/api/skies")
def api_skies():
    return skymod.catalog()


@app.post("/api/sky_mask")
async def api_sky_mask(source: str = Form(...), tol: int = Form(5)):
    name, img = _load_source(source)
    m, frac = segment.auto_sky(img, max(2, min(tol, 14)))
    return _mask_png(m, frac)


@app.post("/api/sky_swap")
async def api_sky_swap(
    source: str = Form(...), style: str = Form("day"), sky_photo: UploadFile = File(None), mask: UploadFile = File(None),
    relight: float = Form(0.6), tol: int = Form(5), upscale: int = Form(0),
):
    name, img = _load_source(source)
    custom = Image.open(io.BytesIO(await sky_photo.read())) if sky_photo is not None and sky_photo.filename else None
    if custom is None and style not in skymod.SKIES:
        raise HTTPException(400, "Unknown sky style")
    if mask is not None and mask.filename:               # your own selection (e.g. clicked sky), else automatic
        mk = await _read_mask(mask)
    else:
        mk, frac = segment.auto_sky(img, max(2, min(tol, 14)))
        if frac < 0.01:
            raise HTTPException(400, "Could not find a sky at the top of this image. Use the Select surface tool and click the sky.")
    relight = max(0.0, min(relight, 1.0))

    def work(progress, job):
        out = skymod.swap_sky(img, mk, style, custom, relight)
        progress(job["total"])
        yield (pipeline.upscale(out) if upscale else out), 0, "Sky: " + (skymod.SKIES[style][0] if custom is None else "your photo"), "sky swap"
    return _start_simple_job({"kind": "inpaint", "object": "sky", "source": name}, 1, "Swapping sky", work)


# ---------- material library ----------
MATDIR = OUT / "materials"; MATDIR.mkdir(exist_ok=True)


def _material_image(mid):
    mid = Path(mid).name
    if mid in materials.MATERIALS:
        return materials.make_material(mid, 512)
    f = MATDIR / f"{mid}.png"
    if f.is_file():
        return Image.open(f).convert("RGB")
    raise HTTPException(400, "Unknown material")


@app.get("/api/materials")
def api_materials():
    mine = []
    for f in sorted(MATDIR.glob("*.json")):
        try:
            d = json.loads(f.read_text())
            if (MATDIR / f"{d['id']}.png").is_file():
                mine.append({"id": d["id"], "label": d["name"], "category": "My materials"})
        except Exception:
            pass
    return materials.catalog() + mine


@app.get("/api/materials/{mid}.png")
def api_material_preview(mid: str):
    from fastapi.responses import Response
    im = _material_image(mid).resize((128, 128))
    buf = io.BytesIO(); im.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.post("/api/materials")
async def api_material_add(name: str = Form(...), photo: UploadFile = File(...)):
    mid = "my-" + _slug(name)
    im = Image.open(io.BytesIO(await photo.read())).convert("RGB")
    im.thumbnail((1024, 1024)); im.save(MATDIR / f"{mid}.png")
    (MATDIR / f"{mid}.json").write_text(json.dumps({"id": mid, "name": name.strip()}))
    return {"id": mid}


@app.delete("/api/materials/{mid}")
def api_material_delete(mid: str):
    mid = Path(mid).name
    for ext in ("png", "json"):
        (MATDIR / f"{mid}.{ext}").unlink(missing_ok=True)
    return {"ok": True}


# ---------- SketchUp export script ----------
@app.get("/api/sketchup_script")
def sketchup_script(which: str = "export"):
    f = ROOT / "tools" / ("sketchup_idpass.rb" if which == "idpass" else "sketchup_export.rb")
    if not f.is_file():
        raise HTTPException(404, "Script missing")
    return FileResponse(f, filename=("facade_ai_idpass.rb" if which == "idpass" else "facade_ai_export.rb"), media_type="text/plain")


# ---------- glass reflections + interior glow ----------
@app.post("/api/glass")
async def api_glass(
    source: str = Form(...), mask: UploadFile = File(...), style: str = Form("day"), reflect: float = Form(0.4),
    glow: float = Form(0.0), bloom: float = Form(0.5), upscale: int = Form(0),
):
    name, img = _load_source(source)
    mk = await _read_mask(mask)
    if style not in skymod.SKIES:
        raise HTTPException(400, "Unknown sky style")
    reflect, glow, bloom = (max(0.0, min(v, 1.0)) for v in (reflect, glow, bloom))

    def work(progress, job):
        out = glassmod.glass_effect(img, mk, style, reflect, glow, bloom)
        progress(job["total"])
        yield (pipeline.upscale(out) if upscale else out), 0, "Glass", f"glass reflect {reflect} glow {glow}"
    return _start_simple_job({"kind": "inpaint", "object": "glass", "source": name}, 1, "Glass & lighting", work)


# ---------- named surfaces (saved selections) ----------
SURFDIR = OUT / "surfaces"; SURFDIR.mkdir(exist_ok=True)


@app.get("/api/surfaces")
def surfaces_list():
    out = []
    for f in sorted(SURFDIR.glob("*.json")):
        try:
            d = json.loads(f.read_text())
            if (SURFDIR / f"{d['id']}.png").is_file():
                out.append(d)
        except Exception:
            pass
    return out


@app.post("/api/surfaces")
async def surfaces_save(name: str = Form(...), mask: UploadFile = File(...)):
    mk = await _read_mask(mask)
    sid = _slug(name)
    mk.save(SURFDIR / f"{sid}.png")
    (SURFDIR / f"{sid}.json").write_text(json.dumps({"id": sid, "name": name.strip(), "size": list(mk.size)}))
    return {"id": sid}


@app.get("/api/surfaces/{sid}.png")
def surfaces_get(sid: str):
    f = SURFDIR / f"{Path(sid).name}.png"
    if not f.is_file():
        raise HTTPException(404, "Unknown surface")
    return _mask_png(Image.open(f).convert("L"), 0.0)


@app.delete("/api/surfaces/{sid}")
def surfaces_delete(sid: str):
    for ext in ("png", "json"):
        (SURFDIR / f"{Path(sid).name}.{ext}").unlink(missing_ok=True)
    return {"ok": True}


# ---------- client presentation sheet (PDF) ----------
@app.get("/api/sheet/{job_id}/{index}")
def sheet(job_id: str, index: int):
    from PIL import ImageDraw, ImageFont
    from fastapi.responses import Response
    h = next((x for x in _read_history() if x["id"] == job_id), None)
    if not h and job_id in JOBS:
        j = JOBS[job_id]; h = {"settings": j["settings"], "options": j["options"], "input_url": j.get("input_url", "")}
    if not h or not (0 <= index < len(h["options"])):
        raise HTTPException(404, "Unknown render")
    o = h["options"][index]
    W, H = 1754, 1240
    pg = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(pg)
    def font(sz):
        for f in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(f, sz)
            except Exception:
                pass
        return ImageFont.load_default()
    d.text((60, 40), "Facade concept", fill=(20, 20, 20), font=font(44))
    d.text((60, 100), f"{o['label']}  ·  seed {o['seed']}", fill=(90, 90, 90), font=font(24))
    render = Image.open(OUT / Path(o["url"]).name).convert("RGB"); render.thumbnail((900, 1000))
    pg.paste(render, (60, 160))
    x0 = 60 + render.width + 50; y = 160
    inp = h.get("input_url") or ""
    if inp and (OUT / Path(inp).name).is_file():
        im = Image.open(OUT / Path(inp).name).convert("RGB"); im.thumbnail((360, 440))
        d.text((x0, y), "Your 3D model", fill=(90, 90, 90), font=font(20)); pg.paste(im, (x0, y + 30)); y += im.height + 70
    d.text((x0, y), "Palette", fill=(90, 90, 90), font=font(20)); y += 30
    for i, c in enumerate(o.get("swatch", [])[:6]):
        d.rectangle((x0 + i * 70, y, x0 + i * 70 + 60, y + 60), fill=c, outline=(160, 160, 160))
    y += 85
    names = {"walls": "Walls", "ceiling": "Soffit", "frames": "Frames", "gate": "Gate", "compound": "Side wall", "railing": "Railing", "ground": "Ground"}
    d.text((x0, y), "Materials", fill=(90, 90, 90), font=font(20)); y += 30
    for k, lab in names.items():
        v = (o.get("materials") or {}).get(k)
        if v:
            t = v if isinstance(v, str) else ", ".join(b for b in (_color_label(v["color"]) if v.get("color") else "", v.get("texture", ""), v.get("material", "")) if b)
            d.text((x0, y), f"{lab}: {t}"[:46], fill=(30, 30, 30), font=font(20)); y += 28
    if o.get("structure") is not None:
        y += 12; d.text((x0, y), f"Structure match {o['structure']}%   Colour match {o['color'] if o.get('color') is not None else 'n/a'}%", fill=(30, 30, 30), font=font(20))
    d.text((60, H - 50), "AI concept for presentation. Final materials and geometry per the 3D model.", fill=(130, 130, 130), font=font(18))
    buf = io.BytesIO(); pg.save(buf, "PDF", resolution=150)
    return Response(buf.getvalue(), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="concept_{job_id}_{index}.pdf"'})
