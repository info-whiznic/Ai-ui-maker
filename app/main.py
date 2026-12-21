import io, json, os, random, threading, time, uuid
from pathlib import Path
from fastapi import FastAPI, File, Form, Request, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import cv2

from . import accounts, brand as brandmod, terms, protect as protectmod, preserve as preservemod, edges as edgemod, finish as finishmod, glass as glassmod, matchmat, materials, relight as relightmod, shadows, starter, pipeline, scoring, segment, sky as skymod, warp
from . import presets as presetmod
from .presets import CLEAN_NEG, BASE, COMBOS, LIGHTING, OBJECTS, OBJECT_NEGATIVE, object_prompt, EXTRAS, NEGATIVE, PRESETS, TEXTURES, build_custom, merge_custom

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = Path(os.getenv("OUTPUT_DIR") or ROOT / "outputs")  # point at a persistent volume when running in a container
OUT_ROOT.mkdir(parents=True, exist_ok=True)
from .userdir import CURRENT_USER, UserPath, all_user_dirs, user_base
OUT = UserPath(OUT_ROOT)      # the signed-in user's own folder (the shared folder when nobody is signed in)

app = FastAPI(title="AI Facade Render Maker")
JOBS = {}                     # job_id -> state (in memory)
# one job per GPU at a time (pipeline.device_slot); extra jobs wait as "queued"
HISTORY = UserPath(OUT_ROOT, "history.json", leaf=True)
_hist_lock = threading.Lock()
JOBDIR = UserPath(OUT_ROOT, "jobs")
LIBDIR = UserPath(OUT_ROOT, "library")
presetmod.configure(lambda uid: user_base(OUT_ROOT, uid) / "custom_styles.json")
APP_PASSWORD = os.getenv("APP_PASSWORD", "")                 # set to require a password (HTTP Basic, any username)
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "25"))
RETENTION_DAYS = float(os.getenv("RETENTION_DAYS", "0"))     # 0 = keep everything


def _spawn(fn, args):
    """Run a background job in a thread that keeps the signed-in user's folder."""
    import contextvars
    ctx = contextvars.copy_context()
    threading.Thread(target=ctx.run, args=(fn, *args), daemon=True).start()


def _persist(job):
    """Write job state to disk so finished jobs (and the fact that one was interrupted) survive a restart."""
    try:
        (JOBDIR / f"{job['id']}.json").write_text(json.dumps({k: v for k, v in job.items() if k != "cancel"}))
    except Exception:
        pass


def _restore_jobs():
    for d in all_user_dirs(OUT_ROOT):
        jd = d / "jobs"
        if not jd.is_dir():
            continue
        for f in sorted(jd.glob("*.json"), key=lambda f: f.stat().st_mtime)[-100:]:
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
    for d in all_user_dirs(OUT_ROOT):
        for f in d.iterdir():
            if f.is_file() and f.name != "history.json" and f.suffix in (".png", ".jpg") and f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)


import hashlib, hmac
TOKEN_SECRET = os.getenv("TOKEN_SECRET") or hashlib.sha256(("facade-token|" + APP_PASSWORD).encode()).hexdigest()
TOKEN_DAYS = float(os.getenv("TOKEN_DAYS", "30"))
CORS_ORIGINS = [o.strip().rstrip("/") for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip() and o.strip() != "*"]
_login_hits = {}


def make_token(days=None):
    exp = int(time.time() + 86400 * (days or TOKEN_DAYS))
    return f"{exp}.{hmac.new(TOKEN_SECRET.encode(), str(exp).encode(), hashlib.sha256).hexdigest()[:32]}"


def check_token(t):
    try:
        exp, sig = t.split(".", 1)
        good = hmac.new(TOKEN_SECRET.encode(), exp.encode(), hashlib.sha256).hexdigest()[:32]
        return hmac.compare_digest(sig, good) and int(exp) > time.time()
    except Exception:
        return False


def _authed(request):
    """True when no password is set, or the request carries the password (Basic) or a valid login token (Bearer)."""
    if not APP_PASSWORD:
        return True
    import base64
    h = request.headers.get("authorization", "")
    if h.lower().startswith("bearer "):
        return check_token(h[7:].strip())
    if h.lower().startswith("basic "):
        try:
            return hmac.compare_digest(base64.b64decode(h[6:]).decode().split(":", 1)[-1], APP_PASSWORD)
        except Exception:
            return False
    return False


ACCOUNTS_ON = os.getenv("ACCOUNTS", "0") == "1"
ALLOW_SIGNUP = os.getenv("ALLOW_SIGNUP", "1") == "1"
ADMIN_EMAILS = {e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()}
ACC = accounts.Accounts(OUT_ROOT / "accounts.db") if ACCOUNTS_ON else None      # tests may set this
accounts.PLANS_FILE = OUT_ROOT / "plans.json" if ACCOUNTS_ON else None
_basic_cache = {}


def _identify(request):
    """(authenticated, user id). With accounts the id picks the user's own folder; otherwise it is '' (shared folder)."""
    if ACC is not None:
        h = request.headers.get("authorization", "")
        uid = None
        if h.lower().startswith("bearer "):
            uid = accounts.read_user_token(TOKEN_SECRET, h[7:].strip())
        elif h.lower().startswith("basic "):
            try:
                import base64
                em, pw = base64.b64decode(h[6:]).decode().split(":", 1)
                key = hashlib.sha256(f"{em}|{pw}".encode()).hexdigest()
                hit = _basic_cache.get(key)
                if hit and hit[1] > time.time():
                    uid = hit[0]
                else:
                    uid = ACC.authenticate(em, pw)
                    if uid: _basic_cache[key] = (uid, time.time() + 60)
            except Exception:
                uid = None
        if uid is None and request.cookies.get("facade_session"):
            uid = accounts.read_user_token(TOKEN_SECRET, request.cookies["facade_session"])
        if uid and ACC.get(uid) and not ACC.get(uid)["disabled"]:
            return True, uid
        return False, ""
    return _authed(request), ""


PUBLIC_PATHS = ("/i18n.js", "/api/login", "/api/signup", "/api/auth_required", "/api/health", "/config.js", "/sw.js", "/terms", "/api/billing/webhook")


@app.middleware("http")
async def guard(request, call_next):
    from fastapi.responses import JSONResponse, Response
    path = request.url.path
    public = (path.startswith("/review/") or path.startswith("/lang/") or (path.startswith("/api/review/") and path != "/api/review/")
              or path in PUBLIC_PATHS or request.method == "OPTIONS" or (ACC is not None and path == "/"))
    ok, uid = _identify(request)
    CURRENT_USER.set(uid)
    if not public and not ok:
        hdr = {} if (ACC is not None or request.headers.get("origin") or request.headers.get("authorization", "").lower().startswith("bearer ")) \
            else {"WWW-Authenticate": 'Basic realm="AI Facade Render Maker"'}     # no browser popup for cross-site / token / account clients
        return Response("Sign in required", 401, headers=hdr)
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_UPLOAD_MB * 1024 * 1024:
        return JSONResponse({"detail": f"Upload too large (max {MAX_UPLOAD_MB:g} MB)"}, status_code=413)
    return await call_next(request)


if CORS_ORIGINS:        # added after `guard`, so it wraps it: preflights and 401/413 answers also carry the CORS headers
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["Content-Disposition"], max_age=600)


@app.get("/api/health")
def api_health():
    return {"ok": True, "mock": pipeline.MOCK, "gpus": len(pipeline.device_ids()), "queued": sum(1 for j in JOBS.values() if j.get("status") == "queued"),
            "running": sum(1 for j in JOBS.values() if j.get("status") == "running")}


@app.get("/api/auth_required")
def api_auth_required(request: Request):
    ok, _ = _identify(request)
    return {"required": bool(APP_PASSWORD) or ACC is not None, "authed": ok, "accounts": ACC is not None, "signup": ACC is not None and ALLOW_SIGNUP}


def _rate_limit(request):
    ip = request.client.host if request.client else "?"
    now = time.time(); hits = [t for t in _login_hits.get(ip, []) if now - t < 60]
    if len(hits) >= 10:
        raise HTTPException(429, "Too many attempts. Wait a minute.")
    _login_hits[ip] = hits + [now]


def _session_response(request, uid, extra=None):
    from fastapi.responses import JSONResponse
    tok = accounts.make_user_token(TOKEN_SECRET, uid, TOKEN_DAYS)
    r = JSONResponse({"token": tok, "days": TOKEN_DAYS, **(extra or {})})
    r.set_cookie("facade_session", tok, max_age=int(TOKEN_DAYS * 86400), httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return r


@app.post("/api/login")
async def api_login(request: Request, password: str = Form(""), email: str = Form("")):
    """Password (single-password mode) or email + password (accounts) -> signed token (also set as a cookie)."""
    _rate_limit(request)
    if ACC is not None:
        uid = ACC.authenticate(email, password)
        if not uid:
            raise HTTPException(401, "Wrong email or password")
        return _session_response(request, uid)
    if APP_PASSWORD and not hmac.compare_digest(password, APP_PASSWORD):
        raise HTTPException(401, "Wrong password")
    return {"token": make_token(), "days": TOKEN_DAYS}


@app.post("/api/signup")
async def api_signup(request: Request, email: str = Form(...), password: str = Form(...), accept_terms: int = Form(0)):
    if ACC is None or not ALLOW_SIGNUP:
        raise HTTPException(403, "Sign-up is closed. Ask the owner for an account.")
    _rate_limit(request)
    try:
        uid = ACC.create(email, password, bool(accept_terms), admin=email.strip().lower() in ADMIN_EMAILS)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _session_response(request, uid)


@app.post("/api/logout")
def api_logout():
    from fastapi.responses import JSONResponse
    r = JSONResponse({"ok": True}); r.delete_cookie("facade_session"); return r


@app.get("/terms")
def terms_page():
    from fastapi.responses import HTMLResponse
    return HTMLResponse(terms.terms_html(os.getenv("OPERATOR_NAME", "the service operator")))


def _me():
    if ACC is None or not CURRENT_USER.get():
        return None
    u = ACC.get(CURRENT_USER.get())
    if not u:
        return None
    lim = ACC.limit(u); used = ACC.used(u["id"])
    return {"email": u["email"], "plan": u["plan"], "plan_label": accounts.plans().get(u["plan"], {}).get("label", u["plan"]), "admin": bool(u["is_admin"]),
            "used": round(used, 1), "limit": lim, "remaining": None if lim is None else round(max(0.0, lim - used), 1), "month": ACC.month(),
            "plans": {k: {kk: vv for kk, vv in v.items() if kk != "stripe_price"} for k, v in accounts.plans().items()}, "billing": bool(os.getenv("STRIPE_SECRET_KEY"))}


@app.get("/api/me")
def api_me():
    m = _me()
    return m if m is not None else {"accounts": False}


def _charge(units, what="render"):
    """Count AI images against the user's monthly plan. 402 when the allowance is used up (no-AI tools are never counted)."""
    if ACC is None or not CURRENT_USER.get() or units <= 0:
        return 0.0
    ok, used, lim = ACC.can_use(CURRENT_USER.get(), units)
    if not ok:
        raise HTTPException(402, f"Your {ACC.get(CURRENT_USER.get())['plan']} plan allows {lim:g} AI images a month and you have used {used:g}. "
                                 f"This {what} needs {units:g}. Upgrade your plan, or use Preserve mode (free, no AI).")
    ACC.charge(CURRENT_USER.get(), units)
    return float(units)


def _refund(units):
    if ACC is not None and CURRENT_USER.get() and units > 0:
        ACC.refund(CURRENT_USER.get(), units)


def _admin_only():
    m = _me()
    if not m or not m["admin"]:
        raise HTTPException(403, "Admins only")


@app.get("/api/admin/users")
def api_admin_users():
    _admin_only()
    return [{**u, "used": round(ACC.used(u["id"]), 1)} for u in ACC.users()]


@app.get("/api/admin/plans")
def api_admin_plans_get():
    _admin_only()
    return {"plans": accounts.plans(), "stripe_configured": bool(os.getenv("STRIPE_SECRET_KEY"))}


@app.post("/api/admin/plans")
def api_admin_plans_set(plans: str = Form(...)):
    """Replace the plan list (ids, names, AI images per month, price text, Stripe price id). Takes effect at once for everyone."""
    _admin_only()
    try:
        return {"plans": accounts.save_plans(json.loads(plans))}
    except (ValueError, json.JSONDecodeError) as e:
        raise HTTPException(400, str(e) if isinstance(e, ValueError) else "That is not a valid plan list.")


@app.post("/api/admin/plan")
def api_admin_plan(email: str = Form(...), plan: str = Form(...)):
    _admin_only()
    u = ACC.by_email(email)
    if not u or plan not in accounts.plans():
        raise HTTPException(400, "Unknown user or plan")
    ACC.set_plan(u["id"], plan)
    return {"ok": True}


@app.post("/api/billing/checkout")
def api_checkout(plan: str = Form(...)):
    """Start a Stripe Checkout subscription. Needs STRIPE_SECRET_KEY and STRIPE_PRICE_<PLAN> (not exercised against live Stripe)."""
    import urllib.request, urllib.parse, urllib.error
    key = os.getenv("STRIPE_SECRET_KEY", ""); price = (accounts.plans().get(plan, {}).get("stripe_price") or os.getenv("STRIPE_PRICE_" + plan.upper(), ""))
    u = ACC.get(CURRENT_USER.get()) if ACC is not None and CURRENT_USER.get() else None
    if not u or not key or not price or plan not in accounts.plans() or plan == "free":
        raise HTTPException(400, "Billing is not set up for this plan.")
    base = os.getenv("PUBLIC_APP_URL", "").rstrip("/")
    data = urllib.parse.urlencode({"mode": "subscription", "line_items[0][price]": price, "line_items[0][quantity]": 1,
                                   "success_url": base + "/?billing=success", "cancel_url": base + "/?billing=cancel",
                                   "client_reference_id": u["id"], "customer_email": u["email"], "metadata[plan]": plan}).encode()
    req = urllib.request.Request("https://api.stripe.com/v1/checkout/sessions", data=data, method="POST",
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/x-www-form-urlencoded"})
    try:
        return {"url": json.load(urllib.request.urlopen(req, timeout=20))["url"]}
    except urllib.error.HTTPError as e:
        raise HTTPException(502, "Stripe refused the request: " + e.read().decode()[:200])
    except Exception as e:
        raise HTTPException(502, f"Could not reach Stripe: {e}")


@app.post("/api/billing/webhook")
async def api_stripe_webhook(request: Request):
    secret = os.getenv("STRIPE_WEBHOOK_SECRET", "")
    body = await request.body()
    if ACC is None or not secret or not accounts.stripe_verify(body, request.headers.get("stripe-signature", ""), secret):
        raise HTTPException(400, "Bad signature")
    ev = json.loads(body); obj = (ev.get("data") or {}).get("object") or {}
    if ev.get("type") == "checkout.session.completed" and obj.get("client_reference_id"):
        plan = (obj.get("metadata") or {}).get("plan", "")
        if plan in accounts.plans() and ACC.get(obj["client_reference_id"]):
            ACC.set_plan(obj["client_reference_id"], plan, obj.get("customer"))
    elif ev.get("type") in ("customer.subscription.deleted",) and obj.get("customer"):
        with ACC._db() as c:
            r = c.execute("SELECT id FROM users WHERE stripe_customer=?", (obj["customer"],)).fetchone()
        if r: ACC.set_plan(r["id"], "free")
    return {"received": True}


_restore_jobs(); _cleanup_old()


@app.get("/outputs/{name:path}")
def outputs_file(name: str):
    """Files of the signed-in user's own folder (renders, library, materials). No path tricks."""
    base = Path(str(OUT)).resolve()
    f = (base / name).resolve()
    if base not in f.parents or not f.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(f, headers={"Cache-Control": "private, max-age=3600"})



@app.get("/config.js")
def config_js():
    """Same-origin default: the page talks to the server it came from. On a static host this file sets `apiBase`."""
    from fastapi.responses import Response
    return Response("window.APP_CONFIG = window.APP_CONFIG || { apiBase: \"\" };\n", media_type="application/javascript")


@app.get("/i18n.js")
def i18n_js():
    return FileResponse(ROOT / "static" / "i18n.js", media_type="application/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/lang/{name}")
def lang_file(name: str):
    f = ROOT / "static" / "lang" / Path(name).name
    if f.suffix != ".json" or not f.is_file():
        raise HTTPException(404, "No such language")
    return FileResponse(f, media_type="application/json", headers={"Cache-Control": "no-cache"})


@app.get("/sw.js")
def sw_js():
    return FileResponse(ROOT / "static" / "sw.js", media_type="application/javascript", headers={"Service-Worker-Allowed": "/"})


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


def _sec_per_step():
    """Measured seconds per denoising step from the last real renders (None before the first one)."""
    try:
        for h in (json.loads(HISTORY.read_text()) if HISTORY.exists() else []):
            if h.get("sec_per_step"):
                return h["sec_per_step"]
    except Exception:
        pass
    return None


@app.get("/api/config")
def config():
    return {"mock": pipeline.MOCK, "default_engine": os.getenv("DEFAULT_ENGINE", "sdxl"), "base": BASE, "negative": NEGATIVE,
            "sec_per_step": _sec_per_step(),
            "engines": {k: {"label": v["label"], "steps": v["steps"], "guidance": v["guidance"]} for k, v in pipeline.ENGINES.items()},
            "objects": {k: {"label": v["label"], "styles": list(v["styles"])} for k, v in OBJECTS.items()},
            "combos": {k: {"label": v["label"], "swatch": v["swatch"]} for k, v in COMBOS.items()},
            "textures": list(TEXTURES), "extras": EXTRAS,
            "presets": {k: v["label"] for k, v in PRESETS.items()}, "style_prompts": {k: v["prompt"] for k, v in PRESETS.items()}, "style_clients": {k: v.get("client", "") for k, v in PRESETS.items() if k.startswith("my_")}, "style_groups": {"mood": [k for k in PRESETS if not k.startswith(("st_", "my_"))],
                "architecture": [k for k in PRESETS if k.startswith("st_")], "mine": [k for k in PRESETS if k.startswith("my_")]}}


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
    pairs: str = Form(""),              # explicit "preset:combo,preset:combo" list instead of every preset x combo
    auto_review: int = Form(0),         # 1 = when done, publish the best options as a client review link
    review_title: str = Form("Facade concepts"),
    keep_colors: float = Form(0),       # 0-1: pull the render's colours back toward the input model's own colours
    glass_lock: int = Form(1),          # 1 = openings that are arches/glass in the model are redrawn as glass if the AI made them wood
    clean: int = Form(1),               # 1 = extra negatives: no wooden-door glass, pools, cars, people, stray text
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
    plan = []
    for pr in (pairs.split(",") if pairs else []):
        k, _, c = pr.partition(":")
        if k in PRESETS and (c in COMBOS or c == ""):
            plan.append((k, c))
    plan = plan[:12]
    if plan:
        keys = list(dict.fromkeys(k for k, _ in plan)); combo_keys = list(dict.fromkeys(c for _, c in plan))
    else:
        plan = [(k, c) for k in keys for c in combo_keys]

    charged = _charge(len(plan) * per_preset * tune, "render")
    settings = {"prompt": prompt, "negative": negative, "presets": ",".join(keys), "combos": ",".join(c for c in combo_keys if c), "per_preset": per_preset,
                "modes": ",".join(mode_list), "engine": engine, "steps": steps, "guidance": guidance,
                "control_scale": control_scale, "seed": seed, "custom": custom, "ref_scale": ref_scale,
                "used_reference": ref_img is not None, "regions": len(regions), "tune": tune,
                "keep_colors": keep_colors, "clean": clean, "glass_lock": glass_lock}
    eff_steps = steps or pipeline.ENGINES[engine]["steps"]
    settings["upscale"] = upscale
    job = {"id": uuid.uuid4().hex[:10], "source_id": sid, "status": "queued", "done": 0.0,
           "total": float(len(plan) * per_preset * tune * eff_steps), "options": [], "control_maps": {},
           "error": None, "cancel": False, "created": time.time(), "started": None, "owner": CURRENT_USER.get(), "charged": charged,
           "finished": None, "settings": settings, "stage": "Waiting for GPU",
           "input_url": f"/outputs/{sid}_crop.png", "opts": {"keep_colors": max(0.0, min(keep_colors, 1.0)), "clean": bool(clean), "glass_lock": bool(glass_lock)}}
    JOBS[job["id"]] = job; _persist(job)
    _spawn(_run_job, (
        job, src, keys, prompt, custom_dict, combo_keys, negative, mode_list, per_preset, seed, steps, guidance,
        control_scale, engine, ref_img, regions, ref_scale, upscale, tune, plan, review_title if auto_review else ""))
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
           "seed": c["seed"], "url": f"/outputs/{name}", "prompt": full, "structure": c["struct"], "layout": c.get("layout"),
           "color": c["col"], "color_detail": c["col_detail"]}
    if c.get("dropped"):
        opt["prompt_dropped"] = c["dropped"]                  # phrases that did not fit the model's 77-token limit
    if tried > 1:
        opt["tuned"] = {"tried": tried, "control_scale": round(c["cs"], 2), "ref_scale": round(c["rs"], 2), "score": round(c["score"], 1)}
    job["options"].append(opt)


def _run_job(job, src, keys, prompt, custom_dict, combo_keys, negative, mode_list, per_preset, seed, steps, guidance,
             control_scale, engine, ref_img, regions, ref_scale, upscale=0, tune=1, plan=None, review_title=""):
    sid = job["source_id"]
    plan = plan or [(k, c) for k in keys for c in combo_keys]

    def progress(n):
        if job["cancel"]:
            raise InterruptedError("cancelled")
        job["done"] = min(job["done"] + n, job["total"])

    try:
        with pipeline.device_slot():
            if job["cancel"]:
                raise InterruptedError("cancelled")
            job["status"], job["started"] = "running", time.time(); _persist(job)
            n_cand = per_preset * tune
            seeds = [seed + i if seed >= 0 else random.randint(0, 2**31 - 1) for i in range(n_cand)]  # same seeds for every look => comparable
            for key, ck in plan:
              if True:
                combo = COMBOS.get(ck)
                job["stage"] = f"Rendering {PRESETS[key]['label']}" + (f" · {combo['label']}" if combo else "")
                custom_txt = build_custom(merge_custom(combo, custom_dict) if combo else custom_dict)
                full = f"{prompt.strip()}, {custom_txt}, {PRESETS[key]['prompt']}, {PRESETS[key].get('base', BASE)}".replace(", , ", ", ").strip(", ")
                cands = []
                for ci, sd0 in enumerate(seeds):
                    cs, rs = tune_params(ci, tune, control_scale, ref_scale)
                    if tune > 1:
                        job["stage"] = f"Auto-tune {ci + 1}/{n_cand} · {PRESETS[key]['label']}" + (f" · {combo['label']}" if combo else "")
                    neg_all = negative + (", " + PRESETS[key]["negative"] if PRESETS[key].get("negative") else "") + (", " + CLEAN_NEG if job.get("opts", {}).get("clean") else "")
                    maps, imgs, used = pipeline.generate(
                        src, full, neg_all, mode_list, 1, [sd0],
                        steps=steps, guidance=guidance, control_scale=cs, engine=engine,
                        reference=ref_img, regions=[dict(r) for r in regions],
                        ref_scale=max(0.0, min(rs, 1.0)), progress=progress)
                    for m, im in maps.items():
                        name = f"{sid}_{m}.png"; im.save(OUT / name); job["control_maps"][m] = f"/outputs/{name}"
                    im, sd = imgs[0], used[0]
                    kc = job.get("opts", {}).get("keep_colors", 0)
                    if kc > 0:
                        im = finishmod.colour_lock(im, src, kc, sky_strength=kc * 0.6)
                    glass_n = 0
                    if job.get("opts", {}).get("glass_lock") and not pipeline.MOCK:
                        im, glass_n = finishmod.glass_lock(im, src)
                    pm = protectmod.load(OUT, sid)
                    if pm:
                        im, _ = protectmod.apply(im, src, pm)
                    col, col_detail = scoring.color_score(im, ref_img, regions)
                    struct = scoring.structure_score(src, im)      # scored before upscaling (same grid as the control map)
                    lay = scoring.layout_score(src, im)
                    cands.append({"im": im, "seed": sd, "col": col, "col_detail": col_detail, "struct": struct, "layout": lay, "cs": cs, "rs": rs,
                                  "score": overall(struct, col), "dropped": list(pipeline.LAST_PROMPT.get("dropped", [])) if not pipeline.MOCK else []})
                    if tune == 1:                                 # options appear in the UI as soon as each finishes
                        emit(job, cands.pop(), key, ck, combo, full, sid, upscale, custom_dict, 1)
                if tune > 1:
                    best = sorted(cands, key=lambda c: -c["score"])[:per_preset]
                    for c in best:
                        emit(job, c, key, ck, combo, full, sid, upscale, custom_dict, n_cand)
        job["status"], job["done"], job["stage"] = "done", job["total"], "Finished"
        if review_title and job["options"]:
            best = sorted(job["options"], key=lambda o: -overall(o.get("structure"), o.get("color")))[:8]
            job["review"] = _make_review(review_title, [{"url": o["url"], "label": o["label"]} for o in best], job.get("input_url", ""), "")["url"]
    except InterruptedError:
        job["status"], job["stage"] = "cancelled", "Cancelled"
    except Exception as e:  # surface model-download / CUDA errors in the UI
        job["status"], job["error"], job["stage"] = "error", f"{type(e).__name__}: {e}", "Failed"
    job["finished"] = time.time(); _persist(job)
    if job["status"] in ("error", "cancelled") and not job["options"]:
        _refund(job.get("charged", 0))                      # nothing was delivered: give the allowance back
    if job["options"]:
        with _hist_lock:
            hist = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
            hist.insert(0, {"id": job["id"], "source_id": sid, "input_url": job.get("input_url", ""), "time": job["finished"],
                            "status": job["status"], "seconds": round(job["finished"] - job["started"], 1),
                            "sec_per_step": (round((job["finished"] - job["started"]) / job["total"], 2)
                                             if job["status"] == "done" and job["total"] and not pipeline.MOCK else None),
                            "settings": job["settings"], "options": job["options"]})
            HISTORY.write_text(json.dumps(hist[:50]))


def _public(job):
    d = {k: v for k, v in job.items() if k != "cancel"}
    queued = [j for j in JOBS.values() if j.get("status") == "queued" and j.get("created", 0) < job.get("created", 0)]
    d["queue_position"] = len(queued) + 1 if job.get("status") == "queued" else 0
    d["elapsed"] = round((job.get("finished") or time.time()) - job["started"], 1) if job.get("started") else 0
    d.setdefault("control_maps", {}); d.setdefault("options", []); d.setdefault("stage", "")
    return d


def _own_job(job_id):
    """The job, if it belongs to the signed-in user (404 otherwise: other users' jobs are invisible)."""
    j = JOBS.get(job_id)
    if j is None or j.get("owner", "") != CURRENT_USER.get():
        raise HTTPException(404, "Unknown job")
    return j


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in JOBS:
        h = next((x for x in _read_history() if x["id"] == job_id), None)   # finished jobs survive a restart
        if not h:
            raise HTTPException(404, "Unknown job")
        return {"id": h["id"], "source_id": h.get("source_id", ""), "status": h["status"], "done": 1, "total": 1,
                "options": h["options"], "control_maps": {}, "error": None, "settings": h["settings"],
                "stage": "Finished", "queue_position": 0, "elapsed": h.get("seconds", 0), "from_history": True}
    return _public(_own_job(job_id))


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    _own_job(job_id)["cancel"] = True
    return {"ok": True}


def _read_history():
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else []


@app.get("/api/history")
def history():
    return _read_history()


def _start_simple_job(settings, total, stage, work, charged=0.0):
    """Shared runner for object edits. work(progress) -> list of (PIL image, seed, label, prompt)."""
    job = {"id": uuid.uuid4().hex[:10], "source_id": settings.get("source", ""), "status": "queued", "done": 0.0,
           "total": float(max(total, 1)), "options": [], "control_maps": {}, "error": None, "cancel": False,
           "created": time.time(), "started": None, "owner": CURRENT_USER.get(), "charged": charged, "finished": None, "settings": settings, "stage": "Waiting for GPU"}
    JOBS[job["id"]] = job; _persist(job)

    def progress(n):
        if job["cancel"]:
            raise InterruptedError("cancelled")
        job["done"] = min(job["done"] + n, job["total"])

    def run():
        try:
            with pipeline.device_slot():
                if job["cancel"]:
                    raise InterruptedError("cancelled")
                job["status"], job["started"], job["stage"] = "running", time.time(), stage; _persist(job)
                for im, sd, label, prompt in work(progress, job):
                    fn = f"{uuid.uuid4().hex[:10]}_obj_{sd}.png"; im.save(OUT / fn)
                    job["options"].append({"preset": "inpaint", "kind": "inpaint", "label": label, "seed": sd,
                                           "url": f"/outputs/{fn}", "prompt": prompt, "structure": None,
                                           "color": None, "color_detail": [], "swatch": [], "materials": {},
                                           "before": f"/outputs/{settings['source']}" if settings.get("source") else None,
                                           "notes": list(job.get("notes", []))})
            job["status"], job["done"], job["stage"] = "done", job["total"], "Finished"
        except InterruptedError:
            job["status"], job["stage"] = "cancelled", "Cancelled"
        except Exception as e:
            job["status"], job["error"], job["stage"] = "error", f"{type(e).__name__}: {e}", "Failed"
        job["finished"] = time.time(); _persist(job)
        if job["status"] in ("error", "cancelled") and not job["options"]:
            _refund(job.get("charged", 0))
        if job["options"]:
            with _hist_lock:
                hist = _read_history()
                hist.insert(0, {"id": job["id"], "source_id": "", "time": job["finished"], "status": job["status"],
                                "seconds": round(job["finished"] - (job["started"] or job["finished"]), 1),
                                "settings": job["settings"], "options": job["options"]})
                HISTORY.write_text(json.dumps(hist[:50]))
    _spawn(run, ())
    return {"job_id": job["id"]}


MAX_EDIT_SIDE = 2600        # edits stop upscaling past this size so chained edits cannot explode the image


def _maybe_up(im, upscale):
    return pipeline.upscale(im) if upscale and max(im.size) <= MAX_EDIT_SIDE else im


def _load_source(source: str):
    name = Path(source).name                                   # no path traversal: only files in outputs/
    if not (OUT / name).is_file() or not name.lower().endswith((".png", ".jpg", ".jpeg")):
        raise HTTPException(400, "Unknown source image")
    try:
        im = Image.open(OUT / name)
        if max(im.size) > 8000:
            raise HTTPException(400, "This image is too large to edit further. Start from a fresh render.")
        return name, im.convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "This image is too large or unreadable to edit. Start from a fresh render.")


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
    charged = _charge(variations, "object edit")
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
                             f"Adding {label}", work, charged)


@app.post("/api/place_object")
async def place_object(
    source: str = Form(...), mask: UploadFile = File(...),
    photo: UploadFile = File(None),        # photo of the real object (PNG with transparency is best; plain background also works)
    library_id: str = Form(""),            # or a saved object from the library
    save_as: str = Form(""),               # give a name to also save this object (cut-out) to the library
    category: str = Form("Other"),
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
            _library_save(save_as, cut, category)
        comp, alpha = pipeline.composite_object(img, cut, mk, anchor, bool(shadow), max(0.0, min(match, 1.0)), scale)
        if harmonize and not pipeline.MOCK:
            job["stage"] = "Blending lighting (AI)"
            grow = alpha.filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.GaussianBlur(4))   # object + a margin
            comp = pipeline.inpaint(comp, grow, "the same object, realistic photo, natural light and shadows, high detail",
                                    OBJECT_NEGATIVE, engine, steps, 0, hs, [0], progress, "object")[0]
        else:
            progress(job["total"])
        yield _maybe_up(comp, upscale), 0, "Your object photo", "composited photo"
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
        j = _own_job(job_id); h = {"settings": j["settings"], "options": j["options"]}
    if not h or not (0 <= index < len(h["options"])):
        raise HTTPException(404, "Unknown render")
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(build_spec(h, h["options"][index], target), media_type="text/markdown",
                             headers={"Content-Disposition": f'attachment; filename="render_spec_{job_id}_{index}.md"'})


# ---------- object library (cut-outs you reuse) ----------
def _slug(name):
    import re
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or uuid.uuid4().hex[:8]


def _library_save(name, cut, category="Other"):
    lid = _slug(name)
    cut.save(LIBDIR / f"{lid}.png")
    (LIBDIR / f"{lid}.json").write_text(json.dumps({"id": lid, "name": name.strip(), "category": category.strip()[:30] or "Other"}))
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
            items.append({"id": d["id"], "name": d["name"], "category": d.get("category", "Other"), "url": f"/outputs/library/{d['id']}.png"})
    return items


@app.post("/api/library")
async def library_add(name: str = Form(...), photo: UploadFile = File(...), category: str = Form("Other")):
    cut = pipeline.cutout(Image.open(io.BytesIO(await photo.read())))
    return {"id": _library_save(name, cut, category)}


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
    tint: str = Form(""), tint_strength: float = Form(0.8),
    hue: float = Form(0.0), sat: float = Form(1.0), bright: float = Form(1.0), contrast: float = Form(1.0),
    feather: float = Form(1.5), edge_shadow: float = Form(0.0),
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
    if tint:
        try:
            tc = tint.lstrip("#"); tex = matchmat.recolor(tex, tuple(int(tc[i:i + 2], 16) for i in (0, 2, 4)), max(0.0, min(tint_strength, 1.0)))
        except Exception:
            raise HTTPException(400, "Bad tint colour")
    if hue or sat != 1.0 or bright != 1.0 or contrast != 1.0:        # colour tweaks on top of the material / photo
        tex = matchmat.adjust(tex, max(-180.0, min(hue, 180.0)), max(0.0, min(sat, 2.5)), max(0.3, min(bright, 1.8)), max(0.4, min(contrast, 1.8)))

    def work(progress, job):
        if perspective:
            out = warp.apply_texture_persp(img, mk, tex, corners, 3.0 / max(scale, 0.2), keep_shading, blend)
        else:
            out = pipeline.apply_texture(img, mk, tex, mode, scale, blend, keep_shading)
        if feather > 2.0 or edge_shadow > 0:
            out = edgemod.edge_blend(img, out, mk, max(0.0, min(feather, 20.0)), max(0.0, min(edge_shadow, 1.0)))
        progress(job["total"])
        yield _maybe_up(out, upscale), 0, "Your texture", f"texture pasted ({'perspective' if perspective else mode})"
    return _start_simple_job({"kind": "inpaint", "object": "texture", "source": name}, 1, "Applying texture", work)


@app.get("/api/licenses")
def api_licenses():
    from . import licenses
    return licenses.report()


def _auto_scatter(img, category, count, seed, lo, hi):
    """Drop library objects of one category on the ground band (bottom of the picture), bigger when lower. Returns (image, placed)."""
    import random as _r
    from PIL import ImageOps, ImageDraw
    cuts = []
    for f in sorted(LIBDIR.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if d.get("category") == category and (LIBDIR / f"{d['id']}.png").is_file():
            cuts.append(Image.open(LIBDIR / f"{d['id']}.png").convert("RGBA"))
    if not cuts:
        return img, 0
    rnd = _r.Random(seed); W, H = img.size; out = img
    pts = sorted(((int(rnd.uniform(0.06, 0.94) * W), int(rnd.uniform(0.86, 0.97) * H)) for _ in range(count)), key=lambda p: p[1])
    for x, y in pts:
        cut = rnd.choice(cuts); h = int(H * (lo + (hi - lo) * (y / H - 0.86) / 0.11)); w = max(4, int(h * cut.width / max(cut.height, 1)))
        ob = ImageOps.mirror(cut) if rnd.random() < 0.5 else cut
        box = Image.new("L", img.size, 0); ImageDraw.Draw(box).rectangle((x - w // 2, y - h, x + w // 2, y), fill=255)
        out, _ = pipeline.composite_object(out, ob, box, "bottom", True, 0.5, 1.0)
    return out, len(pts)


@app.post("/api/preserve")
async def api_preserve(
    image: UploadFile = File(None), source_id: str = Form(""),
    looks: str = Form("day,golden,dusk"), relight: float = Form(0.35), shadow: int = Form(1),
    glass: float = Form(0.3), polish: float = Form(0.25), autocrop: int = Form(0), upscale: int = Form(0),
    ai_sky: int = Form(0), ai_trees: int = Form(0), lights: float = Form(0.8), strict: float = Form(0.5), engine: str = Form("sd15"), wet: float = Form(0.0), people: int = Form(0), cars: int = Form(0), plants: int = Form(0), seed: int = Form(7),
):
    """Preserve-exactly mode: no AI repaint. Sky, light, shadow and glass reflections change; the building's pixels stay."""
    if image is not None and image.filename:
        sid = uuid.uuid4().hex[:10]
        Image.open(io.BytesIO(await image.read())).convert("RGB").save(OUT / f"{sid}_input.png")
    elif source_id and (OUT / f"{Path(source_id).name}_input.png").exists():
        sid = Path(source_id).name
    else:
        raise HTTPException(400, "Upload an input image first.")
    src = Image.open(OUT / f"{sid}_input.png").convert("RGB")
    if max(src.size) > 4000:
        src.thumbnail((4000, 4000), Image.LANCZOS)
    if autocrop:
        src = src.crop(pipeline.auto_crop_box(src))
    src.save(OUT / f"{sid}_crop.png")
    wanted = [k for k in looks.split(",") if k in skymod.SKIES][:5] or ["day"]
    charged = _charge(len(wanted) * (int(bool(ai_sky)) + int(bool(ai_trees))), "AI sky/trees") if (ai_sky or ai_trees) else 0.0

    def work(progress, job):
        for k in wanted:
            if (ai_sky or ai_trees) and engine in pipeline.ENGINES:
                job["stage"] = f"AI sky/trees · {skymod.SKIES[k][0]}"
                base, info0 = preservemod.ai_environment(src, k, bool(ai_sky), bool(ai_trees), engine, seed, progress=progress)
                out, info = preservemod.preserve(base, k, 0.0 if ai_sky else relight, bool(shadow), max(0.0, min(glass, 1.0)),
                                                 max(0.0, min(polish, 1.0)), keep_sky=bool(ai_sky), lights=max(0.0, min(lights, 1.0)), strict=max(0.0, min(strict, 1.0)))
                info["notes"] = [n for n in info0["notes"] if "unchanged" not in n] + [n for n in info["notes"] if "unchanged" not in n]
                same, shift = preservemod.fidelity(src, out, preservemod.building_mask(src))
                info.update({"fidelity": same, "shift": shift}); info["notes"].append(f"{same:g}% of the building's pixels are unchanged.")
            else:
                out, info = preservemod.preserve(src, k, relight, bool(shadow), max(0.0, min(glass, 1.0)), max(0.0, min(polish, 1.0)), lights=max(0.0, min(lights, 1.0)), strict=max(0.0, min(strict, 1.0)))
            notes = list(info["notes"])
            for cat, n_, lo_, hi_ in (("Plants", plants, 0.06, 0.12), ("Cars", cars, 0.05, 0.08), ("People", people, 0.07, 0.10)):
                if n_ > 0:
                    out, put = _auto_scatter(out, cat, min(n_, 12), seed, lo_, hi_)
                    notes.append(f"{put} {cat.lower()} placed on the ground." if put else f"No {cat.lower()} in your library: Objects panel > Install starter set.")
            if wet > 0:
                out = finishmod.add_reflection_ground(out, 0.12, max(0.0, min(wet, 1.0))); notes.append("Wet reflective ground added below the picture.")
            job["notes"] = notes
            progress(job["total"] / len(wanted))
            lay = scoring.layout_score(src, out)     # lighting changes colours on purpose, so "pixels unchanged" falls at dusk/night: say what stays put
            yield _maybe_up(out, upscale), 0, f"Preserved · {skymod.SKIES[k][0]} · {info['fidelity']:g}% unchanged · shape kept {lay:.0f}%", "preserve-exactly (no AI repaint)"
    steps_ = pipeline.ENGINES[engine]["steps"] if engine in pipeline.ENGINES else 25
    res = _start_simple_job({"kind": "preserve", "object": "preserve", "source": f"{sid}_crop.png", "looks": ",".join(wanted)},
                            len(wanted) * ((ai_sky + ai_trees) * steps_ if (ai_sky or ai_trees) else 1), "Preserving your model", work, charged)
    return {"job_id": res["job_id"] if isinstance(res, dict) and "job_id" in res else res, "source_id": sid}


@app.post("/api/walkthrough")
def api_walkthrough(image: UploadFile = File(None), source_id: str = Form(""), looks: str = Form("day,golden,dusk,night"),
                    relight: float = Form(0.35), seconds: float = Form(6.0), width: int = Form(960),
                    branded: int = Form(0), profile: str = Form("")):
    """Short time-of-day clip from Preserve-exactly frames (no AI, no GPU, no usage charge). GIF always, MP4 when ffmpeg is installed."""
    from . import walkthrough
    if image is not None and image.filename:
        sid = uuid.uuid4().hex[:10]
        Image.open(io.BytesIO(image.file.read())).convert("RGB").save(OUT / f"{sid}_input.png")
    elif source_id and (OUT / f"{Path(source_id).name}_input.png").exists():
        sid = Path(source_id).name
    else:
        raise HTTPException(400, "Upload an input image first.")
    src = Image.open(OUT / f"{sid}_input.png").convert("RGB")
    wanted = [k for k in looks.split(",") if k in skymod.SKIES][:6] or ["day", "golden", "dusk"]
    fps = 12; width = max(480, min(int(width), 1600))
    per = max(3, min(24, round(max(2.0, min(seconds, 20.0)) * fps / (len(wanted) if len(wanted) > 1 else 1))))
    keys = walkthrough.key_frames(src, wanted, max(0.0, min(relight, 1.0)), width)
    frames = walkthrough.build_frames(keys, per)
    if branded:
        _use_profile(profile)
        br, logo = _brand_now()
        frames = walkthrough.brand_frames(frames, br, logo)
    name = f"{sid}_walk_{uuid.uuid4().hex[:5]}"
    made = walkthrough.save(frames, OUT / name, fps)
    return {"source_id": sid, "frames": len(frames), "seconds": round(len(frames) / fps, 1), "gif": f"/outputs/{name}.gif",
            "mp4": f"/outputs/{name}.mp4" if ".mp4" in made else None, "looks": wanted}


@app.post("/api/suggest_parts")
def api_suggest_parts(source_id: str = Form(...), strict: float = Form(0.5)):
    """Where the gate and the name plate probably are on this model (CLIP scoring, a few seconds on CPU). A suggestion to confirm."""
    from . import parts
    sid = Path(source_id).name
    f = OUT / f"{sid}_crop.png"
    if not f.exists():
        f = OUT / f"{sid}_input.png"
    if not f.exists():
        raise HTTPException(400, "Unknown model. Generate or Preserve once first.")
    img = Image.open(f).convert("RGB"); W, H = img.size
    try:
        found = parts.suggest(img, max(0.0, min(strict, 1.0)))
    except Exception as e:
        raise HTTPException(503, f"Could not load the detection model ({str(e)[:120]}). It needs internet once to download.")
    for p_ in found:
        x, y, w, h = p_["box"]; p_["rel"] = [x / W, y / H, w / W, h / H]
    return {"parts": found, "width": W, "height": H}


@app.post("/api/protect")
async def api_protect(source_id: str = Form(...), kind: str = Form("exact"), mask: UploadFile = File(...), append: int = Form(1)):
    """Remember an area of your model (name plate, gate, trim colour) so every later render keeps it."""
    sid = Path(source_id).name
    if not (OUT / f"{sid}_input.png").exists():
        raise HTTPException(400, "Unknown model. Generate once first.")
    mk = await _read_mask(mask)
    try:
        protectmod.save(OUT, sid, kind, mk, bool(append))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "protected": sorted(protectmod.load(OUT, sid))}


@app.get("/api/protect/{source_id}")
def api_protect_status(source_id: str):
    return {"protected": sorted(protectmod.load(OUT, Path(source_id).name))}


@app.delete("/api/protect/{source_id}")
def api_protect_clear(source_id: str, kind: str = ""):
    protectmod.clear(OUT, Path(source_id).name, kind or None)
    return {"ok": True}


@app.post("/api/restore")
async def restore(source: str = Form(...), original: str = Form(...), mask: UploadFile = File(...),
                  feather: float = Form(3.0), upscale: int = Form(0)):
    """Bring a painted area back exactly as in the original model (lost name plate, gate, text, a window...)."""
    name, img = _load_source(source)
    _, orig = _load_source(original)
    mk = await _read_mask(mask)

    def work(progress, job):
        out = finishmod.restore_from_original(img, orig, mk, max(0.0, min(feather, 15.0)))
        progress(job["total"])
        yield _maybe_up(out, upscale), 0, "Restored from original", "area restored from your model"
    return _start_simple_job({"kind": "inpaint", "object": "restore", "source": name}, 1, "Restoring", work)


@app.post("/api/apply_materials")
async def apply_materials(source: str = Form(...), plan: str = Form(...), blend: float = Form(1.0), keep_shading: float = Form(0.8),
                          feather: float = Form(1.5), upscale: int = Form(0)):
    """Several saved surfaces, each with its own material, in ONE pass (walls, roof, floor, gate...).
    plan = JSON [{"surface": id, "material": id, "scale": 1.0, "tint": "#rrggbb" (optional), "hue": 0, "sat": 1, "bright": 1}]"""
    name, img = _load_source(source)
    try:
        items = json.loads(plan); assert isinstance(items, list) and 1 <= len(items) <= 12
    except Exception:
        raise HTTPException(400, "plan must be a JSON list of 1-12 {surface, material} items")
    jobs = []
    for it in items:
        sf = SURFDIR / f"{Path(str(it.get('surface', ''))).name}.png"
        if not sf.is_file():
            raise HTTPException(400, f"Unknown saved surface: {it.get('surface')}")
        tex = _material_image(str(it.get("material", "")))
        if it.get("tint"):
            try:
                tc = str(it["tint"]).lstrip("#"); tex = matchmat.recolor(tex, tuple(int(tc[i:i + 2], 16) for i in (0, 2, 4)), 0.8)
            except Exception:
                raise HTTPException(400, "Bad tint colour")
        h, sa, br = float(it.get("hue", 0)), float(it.get("sat", 1)), float(it.get("bright", 1))
        if h or sa != 1.0 or br != 1.0:
            tex = matchmat.adjust(tex, max(-180.0, min(h, 180.0)), max(0.0, min(sa, 2.5)), max(0.3, min(br, 1.8)), 1.0)
        jobs.append((Image.open(sf).convert("L"), tex, float(it.get("scale", 1.0))))

    def work(progress, job):
        out = img
        for k, (mk, tex, sc) in enumerate(jobs):
            mk2 = mk.resize(out.size, Image.LANCZOS)
            nxt = pipeline.apply_texture(out, mk2, tex, "tile", sc, max(0.0, min(blend, 1.0)), max(0.0, min(keep_shading, 1.0)))
            if feather > 2.0:
                nxt = edgemod.edge_blend(out, nxt, mk2, max(0.0, min(feather, 20.0)), 0.0)
            out = nxt
            progress(job["total"] / len(jobs))
        yield _maybe_up(out, upscale), 0, f"{len(jobs)} surfaces re-textured", "materials on several surfaces"
    return _start_simple_job({"kind": "inpaint", "object": "materials", "source": name}, len(jobs), "Applying materials", work)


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
        yield _maybe_up(out, upscale), 0, "Text", text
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
        yield _maybe_up(out, upscale), 0, "Sky: " + (skymod.SKIES[style][0] if custom is None else "your photo"), "sky swap"
    return _start_simple_job({"kind": "inpaint", "object": "sky", "source": name}, 1, "Swapping sky", work)


# ---------- material library ----------
MATDIR = UserPath(OUT_ROOT, "materials")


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
    env: str = Form("sky"), horizon: float = Form(0.6), room: int = Form(0),
):
    name, img = _load_source(source)
    mk = await _read_mask(mask)
    if style not in skymod.SKIES:
        raise HTTPException(400, "Unknown sky style")
    reflect, glow, bloom = (max(0.0, min(v, 1.0)) for v in (reflect, glow, bloom))

    def work(progress, job):
        out = glassmod.glass_effect(img, mk, style, reflect, glow, bloom, env=env if env in ('sky', 'scene') else 'sky', horizon=horizon, room=bool(room))
        progress(job["total"])
        yield _maybe_up(out, upscale), 0, "Glass", f"glass reflect {reflect} glow {glow}"
    return _start_simple_job({"kind": "inpaint", "object": "glass", "source": name}, 1, "Glass & lighting", work)


# ---------- named surfaces (saved selections) ----------
SURFDIR = UserPath(OUT_ROOT, "surfaces")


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


# ---------- before / after comparison (PNG or PDF) ----------
def _compare_page(before, after, title, br, logo, sub=""):
    from PIL import ImageDraw, ImageFont
    def font(sz):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", sz)
        except Exception:
            return ImageFont.load_default()
    H = 1100; top = 150; bot = 70
    def fit(im):
        k = H / im.height; return im.resize((max(1, round(im.width * k)), H), Image.LANCZOS)
    a, b = fit(before.convert("RGB")), fit(after.convert("RGB"))
    gap = 40; W = a.width + b.width + gap * 3
    pg = Image.new("RGB", (W, top + H + bot), "white"); d = ImageDraw.Draw(pg)
    _brand_header(pg, br, logo, font)
    d.text((gap, 34), title[:50] or "Before / after", fill=(20, 20, 20), font=font(40))
    if sub:
        d.text((gap, 90), sub[:90], fill=(110, 110, 110), font=font(22))
    pg.paste(a, (gap, top)); pg.paste(b, (gap * 2 + a.width, top))
    for x, lab in ((gap, "Your model"), (gap * 2 + a.width, "Concept render")):
        w = d.textlength(lab, font=font(24)); d.rectangle((x + 12, top + 12, x + 32 + w, top + 52), fill=(0, 0, 0)); d.text((x + 22, top + 16), lab, fill=(255, 255, 255), font=font(24))
    d.text((gap, top + H + 20), br["footer"] or "AI concept for presentation. Final materials and geometry per the 3D model.", fill=(130, 130, 130), font=font(18))
    if br["contact"]:
        w = d.textlength(br["contact"], font=font(18)); d.text((W - gap - w, top + H + 20), br["contact"], fill=brandmod.rgb(br["accent"]), font=font(18))
    return pg


@app.get("/api/compare")
def api_compare(url: str, fmt: str = "png", profile: str = ""):
    """Your model next to the render as one branded picture (png) or one-page PDF: easy to send or print."""
    from fastapi.responses import Response
    _use_profile(profile)
    found = _find_options([url])
    if not found:
        raise HTTPException(404, "That result was not found in your history.")
    h, o = found[0]
    bf = h.get("input_url") or o.get("before") or ""
    if not bf or not (OUT / Path(bf).name).is_file():
        raise HTTPException(404, "There is no 'before' picture for this result.")
    br, logo = _brand_now()
    pg = _compare_page(Image.open(OUT / Path(bf).name), Image.open(OUT / Path(o["url"]).name), "Before / after", br, logo, o.get("label", ""))
    buf = io.BytesIO()
    if fmt == "pdf":
        pg.save(buf, "PDF", resolution=150); return Response(buf.getvalue(), media_type="application/pdf", headers={"Content-Disposition": 'attachment; filename="before_after.pdf"'})
    pg.save(buf, "PNG"); return Response(buf.getvalue(), media_type="image/png", headers={"Content-Disposition": 'attachment; filename="before_after.png"'})


# ---------- client presentation sheet (PDF) ----------
@app.get("/api/sheet/{job_id}/{index}")
def sheet(job_id: str, index: int, profile: str = ""):
    from fastapi.responses import Response
    _use_profile(profile)
    h = next((x for x in _read_history() if x["id"] == job_id), None)
    if not h and job_id in JOBS:
        j = _own_job(job_id); h = {"settings": j["settings"], "options": j["options"], "input_url": j.get("input_url", "")}
    if not h or not (0 <= index < len(h["options"])):
        raise HTTPException(404, "Unknown render")
    pg = _sheet_page(h, h["options"][index])
    buf = io.BytesIO(); pg.save(buf, "PDF", resolution=150)
    return Response(buf.getvalue(), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="concept_{job_id}_{index}.pdf"'})


# ---------- auto material match ----------
@app.post("/api/match_material")
async def api_match_material(source: str = Form(...), mask: UploadFile = File(None), reference: UploadFile = File(None)):
    """Rank library materials against a reference photo of a material, or against the selected surface."""
    try:
        if reference is not None and reference.filename:
            tgt_img = Image.open(io.BytesIO(await reference.read())).convert("RGB"); d = matchmat.describe(tgt_img)
        else:
            name, img = _load_source(source)
            if mask is None or not mask.filename:
                raise HTTPException(400, "Select a surface (or upload a reference photo of the material) first.")
            mk = await _read_mask(mask); d = matchmat.describe(img, mk)
    except ValueError as e:
        raise HTTPException(400, str(e))
    lab = np.array([[d["lab"]]], np.float32).astype(np.uint8)
    import cv2
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[0, 0]
    labels = {m["id"]: m["label"] for m in materials.catalog()}
    return {"target": "#%02x%02x%02x" % tuple(int(v) for v in rgb),
            "suggestions": [{"id": k, "label": labels.get(k, k), "score": sc, "delta_e": de} for k, sc, de in matchmat.suggest(d, 3)]}


# ---------- sun & shadows ----------
@app.get("/api/sun_presets")
def sun_presets():
    return {k: {"azimuth": v[0], "elevation": v[1], "softness": v[2], "strength": v[3]} for k, v in shadows.SUN_BY_SKY.items()}


@app.post("/api/sun")
async def api_sun(
    source: str = Form(...), style: str = Form(""), azimuth: float = Form(35), elevation: float = Form(55),
    softness: float = Form(0.3), strength: float = Form(0.5), ground_y: float = Form(0.88), light: float = Form(0.5),
    mask: UploadFile = File(None), upscale: int = Form(0),
):
    """Cast the building's shadow on the ground and light the facade to suit the sky. `style` loads that sky's defaults."""
    name, img = _load_source(source)
    tint = (255, 248, 235)
    if style:
        if style not in shadows.SUN_BY_SKY:
            raise HTTPException(400, "Unknown sky style")
        azimuth, elevation, softness, strength, tint = shadows.SUN_BY_SKY[style]
    if mask is not None and mask.filename:
        sk = await _read_mask(mask)
    else:
        sk, _ = segment.auto_sky(img, 5)

    def work(progress, job):
        out = shadows.apply_sun(img, sk, azimuth, elevation, softness, strength, ground_y, light, tint)
        progress(job["total"])
        yield _maybe_up(out, upscale), 0, "Sun & shadows", f"sun az {azimuth:g} el {elevation:g}"
    return _start_simple_job({"kind": "inpaint", "object": "sun", "source": name}, 1, "Casting shadows", work)


# ---------- library: categories, packs, scatter ----------
import zipfile as _zip


@app.post("/api/library/pack")
async def library_pack(pack: UploadFile = File(...), category: str = Form("Other")):
    """Import a zip of PNG/JPG photos (trees, people, cars...) as cut-outs. Max 40 images, 8 MB each."""
    data = await pack.read()
    try:
        z = _zip.ZipFile(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "Upload a .zip file of images")
    added = []
    for info in z.infolist()[:200]:
        n = Path(info.filename).name
        if info.is_dir() or not n.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) or info.file_size > 8 * 1024 * 1024:
            continue
        if len(added) >= 40:
            break
        try:
            cut = pipeline.cutout(Image.open(io.BytesIO(z.read(info))))
            added.append(_library_save(Path(n).stem.replace("_", " "), cut, category))
        except Exception:
            continue
    if not added:
        raise HTTPException(400, "No usable images found in the zip")
    return {"added": added}


@app.post("/api/scatter")
async def api_scatter(
    source: str = Form(...), mask: UploadFile = File(...), library_id: str = Form(...), count: int = Form(6),
    min_height: float = Form(0.05), max_height: float = Form(0.12), seed: int = Form(-1), shadow: int = Form(1),
    flip: int = Form(1), match: float = Form(0.5),
):
    """Place several copies of a library object inside the painted area. Objects lower in the area are drawn larger
    (depth-aware scale) and nearer ones are drawn on top."""
    name, img = _load_source(source)
    mk = await _read_mask(mask)
    lf = LIBDIR / f"{Path(library_id).name}.png"
    if not lf.is_file():
        raise HTTPException(400, "Unknown library object")
    count = max(1, min(count, 40))
    lo, hi = sorted((max(0.02, min(min_height, 0.6)), max(0.02, min(max_height, 0.6))))
    cut = Image.open(lf).convert("RGBA")

    def work(progress, job):
        import random as _r
        from PIL import ImageOps, ImageDraw
        rnd = _r.Random(seed if seed >= 0 else None)
        m = np.array(mk.resize(img.size)) > 127
        ys, xs = np.where(m)
        y0, y1 = int(ys.min()), int(ys.max())
        pts = sorted(((int(xs[i]), int(ys[i])) for i in rnd.sample(range(len(xs)), min(count * 3, len(xs)))), key=lambda p: p[1])
        pts = pts[:count] if len(pts) <= count else sorted(rnd.sample(pts, count), key=lambda p: p[1])
        out = img
        for x, y in pts:
            t = (y - y0) / max(y1 - y0, 1)
            h = int(img.height * (lo + (hi - lo) * t))
            ar = cut.width / max(cut.height, 1); w = max(4, int(h * ar))
            ob = ImageOps.mirror(cut) if (flip and rnd.random() < 0.5) else cut
            box = Image.new("L", img.size, 0)
            ImageDraw.Draw(box).rectangle((x - w // 2, y - h, x + w // 2, y), fill=255)
            out, _ = pipeline.composite_object(out, ob, box, "bottom", bool(shadow), max(0.0, min(match, 1.0)), 1.0)
            progress(job["total"] / max(len(pts), 1))
        yield out, 0, f"{len(pts)} placed", "scatter"
    return _start_simple_job({"kind": "inpaint", "object": "scatter", "source": name}, 1, "Placing objects", work)


# ---------- server-side projects ----------
PROJDIR = UserPath(OUT_ROOT, "projects")


def _proj_read(pid):
    f = PROJDIR / f"{Path(pid).name}.json"
    if not f.is_file():
        raise HTTPException(404, "Unknown project")
    return json.loads(f.read_text())


def _proj_write(d):
    (PROJDIR / f"{d['id']}.json").write_text(json.dumps(d))


@app.get("/api/projects")
def projects_list():
    out = []
    for f in sorted(PROJDIR.glob("*.json"), key=lambda p: p.stat().st_mtime):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    return out


@app.post("/api/projects")
def projects_create(name: str = Form(...), notes: str = Form("")):
    name = name.strip()[:80]
    if not name:
        raise HTTPException(400, "Give the project a name")
    pid = _slug(name)
    if (PROJDIR / f"{pid}.json").exists():
        return _proj_read(pid)
    d = {"id": pid, "name": name, "notes": notes[:2000], "created": time.time(), "jobs": []}
    _proj_write(d); return d


@app.post("/api/projects/{pid}/jobs")
def projects_add_job(pid: str, job_id: str = Form(...)):
    d = _proj_read(pid)
    if job_id not in d["jobs"]:
        d["jobs"].append(job_id[:40])
    _proj_write(d); return d


@app.post("/api/projects/{pid}/notes")
def projects_notes(pid: str, notes: str = Form("")):
    d = _proj_read(pid); d["notes"] = notes[:2000]; _proj_write(d); return d


@app.delete("/api/projects/{pid}")
def projects_delete(pid: str):
    (PROJDIR / f"{Path(pid).name}.json").unlink(missing_ok=True)
    return {"ok": True}


# ---------- client review links ----------
REVDIR = UserPath(OUT_ROOT, "reviews")
REVINDEX = OUT_ROOT / "review_index"; REVINDEX.mkdir(exist_ok=True)      # token -> owner, so public links find the right folder


def _rev_read(token):
    tok = Path(token).name
    ix = REVINDEX / tok
    if ix.is_file():
        CURRENT_USER.set(ix.read_text().strip())          # public link: work in the owner's folder for the rest of this request
    f = REVDIR / f"{tok}.json"
    if not f.is_file() or len(Path(token).name) != 20:
        raise HTTPException(404, "This review link does not exist")
    d = json.loads(f.read_text())
    _use_profile(d.get("profile", ""))                    # the client sees the branding this review was created with
    return d


def _rev_write(d):
    (REVDIR / f"{d['token']}.json").write_text(json.dumps(d))


def _clean_options(opts):
    clean = []
    for o in opts:
        fn = Path(str(o.get("url", ""))).name
        if not (OUT / fn).is_file() or not fn.lower().endswith((".png", ".jpg", ".jpeg")):
            raise HTTPException(400, "Unknown image in options")
        clean.append({"file": fn, "label": str(o.get("label", ""))[:80]})
    return clean


def _make_review(title, opts, input_url="", intro="", profile=""):
    clean = _clean_options(opts)
    inp = Path(input_url).name if input_url else ""
    d = {"token": uuid.uuid4().hex[:20], "title": title[:120], "intro": intro[:1000], "options": clean, "versions": [],
         "input": inp if inp and (OUT / inp).is_file() else "", "comments": [], "votes": {}, "created": time.time(), "profile": brandmod.slug(profile)}
    _rev_write(d)
    (REVINDEX / d["token"]).write_text(CURRENT_USER.get())
    return {"token": d["token"], "url": f"/review/{d['token']}"}


@app.post("/api/review/")
async def review_create(title: str = Form("Facade concepts"), options: str = Form(...), input_url: str = Form(""), intro: str = Form(""), profile: str = Form("")):
    """options: JSON list of {url,label}. Creates an unguessable link a client can open without the password."""
    try:
        opts = json.loads(options)
        assert isinstance(opts, list) and 1 <= len(opts) <= 12
    except Exception:
        raise HTTPException(400, "Send 1-12 options as JSON")
    _use_profile(profile)
    return _make_review(title, opts, input_url, intro, BRAND_PROFILE.get())


def _rev_version(d, v):
    """v: index into earlier versions, or None/len(versions) for the current one."""
    vs = d.get("versions", [])
    if v is None or v >= len(vs):
        return {"options": d["options"], "note": d.get("note", ""), "created": d.get("updated", d["created"])}
    return vs[max(v, 0)]


BRANDDIR = UserPath(OUT_ROOT, "brand")
import contextvars as _cv
BRAND_PROFILE = _cv.ContextVar("brand_profile", default="")      # which branding profile this request uses ("" = the default one)


def _brand_now():
    pr = BRAND_PROFILE.get()
    br = brandmod.load(BRANDDIR, pr)
    return br, (brandmod.logo_image(BRANDDIR, pr) if br["has_logo"] else None)


def _use_profile(profile):
    """Pick a saved branding profile for this request; an unknown name falls back to the default branding."""
    sl = brandmod.slug(profile)
    if sl and sl != "default" and not (brandmod.logo_path(BRANDDIR, sl).with_suffix(".json")).is_file():
        sl = ""
    BRAND_PROFILE.set(sl)


@app.get("/api/brand")
def api_brand_get(profile: str = ""):
    return brandmod.load(BRANDDIR, profile)


@app.get("/api/brand/profiles")
def api_brand_profiles():
    return {"profiles": [{"id": "", "name": "Default"}] + brandmod.list_profiles(BRANDDIR)}


@app.post("/api/brand")
async def api_brand_set(company: str = Form(""), tagline: str = Form(""), accent: str = Form(""), contact: str = Form(""), footer: str = Form(""),
                        link_base: str = Form(""), profile: str = Form(""), profile_name: str = Form(""),
                        logo: UploadFile = File(None), remove_logo: int = Form(0)):
    data = await logo.read() if logo is not None and logo.filename else None
    if data and len(data) > 4 * 1024 * 1024:
        raise HTTPException(413, "Logo is too large (max 4 MB).")
    if profile and not brandmod.slug(profile):
        raise HTTPException(400, "Give the profile a name (letters or digits).")
    n = len(brandmod.list_profiles(BRANDDIR))
    if brandmod.slug(profile) not in ("", "default") and n >= 20 and not any(p["id"] == brandmod.slug(profile) for p in brandmod.list_profiles(BRANDDIR)):
        raise HTTPException(400, "At most 20 branding profiles.")
    try:
        return brandmod.save(BRANDDIR, {"company": company, "tagline": tagline, "accent": accent, "contact": contact, "footer": footer, "link_base": link_base,
                                        "name": profile_name or profile}, data, bool(remove_logo), profile)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "The logo could not be read as a picture (use PNG, JPG or WebP).")


@app.delete("/api/brand/profile/{profile}")
def api_brand_profile_delete(profile: str):
    if not brandmod.delete_profile(BRANDDIR, profile):
        raise HTTPException(400, "The default branding cannot be deleted.")
    return {"ok": True}


@app.get("/api/brand/logo")
def api_brand_logo(profile: str = ""):
    f = brandmod.logo_path(BRANDDIR, profile)
    if not f.is_file():
        raise HTTPException(404, "No logo")
    return FileResponse(f, media_type="image/png", headers={"Cache-Control": "no-cache"})


@app.get("/api/review/{token}/logo")
def review_logo(token: str):
    _rev_read(token)                         # also switches to the owner's folder (and branding profile) for this public request
    f = brandmod.logo_path(BRANDDIR, BRAND_PROFILE.get())
    if not f.is_file():
        raise HTTPException(404, "No logo")
    return FileResponse(f, media_type="image/png", headers={"Cache-Control": "no-cache"})


@app.get("/review/{token}")
def review_page(token: str):
    _rev_read(token)
    return FileResponse(ROOT / "static" / "review.html")


def _public_brand(token):
    b = brandmod.load(BRANDDIR, BRAND_PROFILE.get())
    return {"company": b["company"], "tagline": b["tagline"], "accent": b["accent"], "contact": b["contact"], "footer": b["footer"], "link_base": b["link_base"],
            "logo_url": f"/api/review/{token}/logo" if b["has_logo"] else ""}


@app.get("/api/review/{token}")
def review_data(token: str, v: int = -1):
    d = _rev_read(token)
    nv = len(d.get("versions", []))
    cur = nv if v < 0 or v > nv else v
    ver = _rev_version(d, cur)
    return {"title": d["title"], "intro": d["intro"], "has_input": bool(d["input"]), "version": cur, "versions": nv + 1, "note": ver.get("note", ""),
            "options": [{"label": o["label"], "url": f"/api/review/{token}/image/{i}?v={cur}"} for i, o in enumerate(ver["options"])],
            "comments": d["comments"][-100:], "votes": d["votes"], "brand": _public_brand(token)}


@app.get("/api/review/{token}/image/{i}")
def review_image(token: str, i: int, v: int = -1):
    d = _rev_read(token)
    if i == -1 and d["input"]:
        return FileResponse(OUT / d["input"])
    ver = _rev_version(d, None if v < 0 else v)
    if not (0 <= i < len(ver["options"])):
        raise HTTPException(404, "No such image")
    return FileResponse(OUT / ver["options"][i]["file"])


_rev_lock = threading.Lock()


@app.post("/api/review/{token}/comment")
def review_comment(token: str, name: str = Form("Client"), text: str = Form(...), option: int = Form(-1), kind: str = Form("comment")):
    text = text.strip()
    if not text or len(text) > 500:
        raise HTTPException(400, "Write a comment (up to 500 characters)")
    with _rev_lock:
        d = _rev_read(token)
        if len(d["comments"]) >= 200:
            raise HTTPException(400, "Too many comments on this link")
        d["comments"].append({"name": name.strip()[:40] or "Client", "text": text, "option": option, "time": time.time(),
                              "kind": "change" if kind == "change" else "comment", "version": len(d.get("versions", [])), "resolved": False})
        _rev_write(d)
    return {"ok": True}


@app.post("/api/review/{token}/vote")
def review_vote(token: str, option: int = Form(...), voter: str = Form("Client")):
    with _rev_lock:
        d = _rev_read(token)
        if not (0 <= option < len(d["options"])):
            raise HTTPException(400, "No such option")
        d["votes"][voter.strip()[:40] or "Client"] = option
        _rev_write(d)
    return {"ok": True, "votes": d["votes"]}


# ---------- owner side of review links (password protected, unlike /api/review/<token>) ----------
@app.get("/api/reviews")
def reviews_list():
    out = []
    for f in sorted(REVDIR.glob("*.json"), key=lambda p: -p.stat().st_mtime):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        reqs = [dict(c, index=i) for i, c in enumerate(d["comments"]) if c.get("kind") == "change" and not c.get("resolved")]
        out.append({"token": d["token"], "url": f"/review/{d['token']}", "title": d["title"], "created": d["created"],
                    "versions": len(d.get("versions", [])) + 1, "options": len(d["options"]), "comments": len(d["comments"]),
                    "votes": d["votes"], "requests": reqs})
    return out


@app.post("/api/reviews/{token}/version")
def reviews_new_version(token: str, options: str = Form(...), note: str = Form("")):
    """Publish a revised set on the same link; the earlier set stays viewable as the previous version."""
    try:
        opts = json.loads(options); assert isinstance(opts, list) and 1 <= len(opts) <= 12
    except Exception:
        raise HTTPException(400, "Send 1-12 options as JSON")
    clean = _clean_options(opts)
    with _rev_lock:
        d = _rev_read(token)
        d.setdefault("versions", []).append({"options": d["options"], "note": d.get("note", ""), "created": d.get("updated", d["created"])})
        d["options"], d["note"], d["updated"], d["votes"] = clean, note[:300], time.time(), {}
        for c in d["comments"]:
            if c.get("kind") == "change":
                c["resolved"] = True                            # the new version answers the open requests
        _rev_write(d)
    return {"versions": len(d["versions"]) + 1}


@app.post("/api/reviews/{token}/resolve")
def reviews_resolve(token: str, index: int = Form(...)):
    with _rev_lock:
        d = _rev_read(token)
        if not (0 <= index < len(d["comments"])):
            raise HTTPException(400, "No such comment")
        d["comments"][index]["resolved"] = True; _rev_write(d)
    return {"ok": True}


@app.delete("/api/reviews/{token}")
def reviews_delete(token: str):
    (REVDIR / f"{Path(token).name}.json").unlink(missing_ok=True); (REVINDEX / Path(token).name).unlink(missing_ok=True)
    return {"ok": True}


# ---------- depth lighting, starter library, multi-page deck ----------
@app.post("/api/relight")
async def api_relight(
    source: str = Form(...), azimuth: float = Form(35), elevation: float = Form(45), strength: float = Form(0.6),
    ambient: float = Form(0.55), mask: UploadFile = File(None), upscale: int = Form(0),
):
    """Light the facade from the real depth of the picture (normals from a depth model). Needs the depth model on first use."""
    name, img = _load_source(source)
    sk = await _read_mask(mask) if mask is not None and mask.filename else segment.auto_sky(img, 5)[0]

    def work(progress, job):
        job["stage"] = "Estimating depth"
        depth = pipeline.depth_map(img)
        out = relightmod.relight(img, depth, max(-90, min(azimuth, 90)), elevation, max(0.0, min(strength, 1.0)), max(0.1, min(ambient, 0.95)), sky_mask=sk)
        progress(job["total"])
        yield _maybe_up(out, upscale), 0, "Depth lighting", f"relight az {azimuth:g} el {elevation:g}"
    return _start_simple_job({"kind": "inpaint", "object": "relight", "source": name}, 1, "Lighting from depth", work)


@app.post("/api/library/starter")
def library_starter():
    """Install the app's own stylised trees, plants, people and cars as library cut-outs."""
    added = [_library_save(n, im, cat) for n, cat, im in starter.starter_set()]
    return {"added": added}


def _find_options(urls):
    found = []
    pool = _read_history() + [{"settings": j["settings"], "options": j["options"], "input_url": j.get("input_url", ""), "id": j["id"]} for j in JOBS.values()]
    for u in urls:
        fn = Path(u).name
        for h in pool:
            o = next((o for o in h["options"] if Path(o["url"]).name == fn), None)
            if o:
                found.append((h, o)); break
    return found


def _brand_header(pg, br, logo, fnt):
    """Accent bar across the top, the logo at the top right and the company name under the title area."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(pg); W = pg.width
    d.rectangle((0, 0, W, 14), fill=brandmod.rgb(br["accent"]))
    if logo is not None:
        lg = logo.copy(); lg.thumbnail((360, 110), Image.LANCZOS)
        pg.paste(lg, (W - 60 - lg.width, 34), lg)
    if br["company"]:
        w = d.textlength(br["company"], font=fnt(22))
        if logo is None:
            d.text((W - 60 - w, 44), br["company"], fill=brandmod.rgb(br["accent"]), font=fnt(22))
        else:
            d.text((W - 60 - w, 34 + min(110, logo.height) + 8), br["company"], fill=(90, 90, 90), font=fnt(20))


def _sheet_page(h, o):
    from PIL import ImageDraw, ImageFont
    W, H = 1754, 1240
    br, logo = _brand_now()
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
    inp = h.get("input_url") or o.get("before") or ""
    if inp and (OUT / Path(inp).name).is_file():
        im = Image.open(OUT / Path(inp).name).convert("RGB"); im.thumbnail((330, 380))
        d.text((x0, y), "Your 3D model", fill=(90, 90, 90), font=font(20)); pg.paste(im, (x0, y + 30)); y += im.height + 70
    if o.get("swatch"):
        d.text((x0, y), "Palette", fill=(90, 90, 90), font=font(20)); y += 30
        for i, c in enumerate(o.get("swatch", [])[:6]):
            d.rectangle((x0 + i * 70, y, x0 + i * 70 + 60, y + 60), fill=c, outline=(160, 160, 160))
        y += 85
    names = {"walls": "Walls", "ceiling": "Soffit", "frames": "Frames", "gate": "Gate", "compound": "Side wall", "railing": "Railing", "ground": "Ground"}
    if any((o.get("materials") or {}).get(k) for k in names):
        d.text((x0, y), "Materials", fill=(90, 90, 90), font=font(20)); y += 30
    for k, lab in names.items():
        v = (o.get("materials") or {}).get(k)
        if v:
            t = v if isinstance(v, str) else ", ".join(b for b in (_color_label(v["color"]) if v.get("color") else "", v.get("texture", ""), v.get("material", "")) if b)
            d.text((x0, y), f"{lab}: {t}"[:46], fill=(30, 30, 30), font=font(20)); y += 28
    from .sheet_text import plain_scores, what_changed
    import textwrap
    def para(text, indent=""):
        nonlocal y
        for k, line in enumerate(textwrap.wrap(text, 58)):
            d.text((x0 + (0 if k == 0 else 16), y), (indent if k == 0 else "") + line, fill=(30, 30, 30), font=font(18)); y += 24
    y += 14; d.text((x0, y), "How close to your model", fill=(90, 90, 90), font=font(20)); y += 30
    for t, sent in plain_scores(o) or [("", "Edited image: scores apply to full renders only.")]:
        para((t + ": " if t else "") + sent)
    y += 10; d.text((x0, y), "What was changed", fill=(90, 90, 90), font=font(20)); y += 30
    for t in what_changed(o)[:6]:
        para(t, "- ")
    _brand_header(pg, br, logo, font)
    d.text((60, H - 50 if not br["contact"] else H - 76), br["footer"] or "AI concept for presentation. Final materials and geometry per the 3D model.", fill=(130, 130, 130), font=font(18))
    if br["contact"]:
        d.text((60, H - 46), br["contact"], fill=brandmod.rgb(br["accent"]), font=font(18))
    return pg


def _deck_pages(pairs, title):
    from PIL import ImageDraw, ImageFont
    W, H = 1754, 1240
    def font(sz):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", sz)
        except Exception:
            return ImageFont.load_default()
    br, logo = _brand_now(); acc = brandmod.rgb(br["accent"])
    cover = Image.new("RGB", (W, H), (24, 26, 31)); d = ImageDraw.Draw(cover)
    d.rectangle((0, 0, W, 14), fill=acc)
    d.text((100, 480), title[:60], fill=(240, 240, 240), font=font(72)); d.text((100, 590), f"{len(pairs)} concept option(s)", fill=brandmod.on_dark(acc), font=font(32))
    if logo is not None:
        lg = logo.copy(); lg.thumbnail((420, 160), Image.LANCZOS); cover.paste(lg, (100, 100), lg)
    if br["company"]:
        d.text((100, 700), br["company"], fill=(240, 240, 240), font=font(36))
    if br["tagline"]:
        d.text((100, 752), br["tagline"][:90], fill=(170, 175, 185), font=font(26))
    if br["contact"]:
        d.text((100, H - 90), br["contact"], fill=brandmod.on_dark(acc), font=font(24))
    first = Image.open(OUT / Path(pairs[0][1]["url"]).name).convert("RGB"); first.thumbnail((620, 700)); cover.paste(first, (W - first.width - 100, (H - first.height) // 2))
    pages = [cover] + [_sheet_page(h, o) for h, o in pairs]
    summ = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(summ); d.text((60, 40), "Summary", fill=(20, 20, 20), font=font(44))
    y = 130
    for i, (h, o) in enumerate(pairs):
        t = Image.open(OUT / Path(o["url"]).name).convert("RGB"); t.thumbnail((160, 110)); summ.paste(t, (60, y))
        sc = f"structure {o['structure']}%  colour {o['color'] if o.get('color') is not None else 'n/a'}%" if o.get("structure") is not None else ""
        d.text((250, y + 10), f"{i + 1}. {o['label']}", fill=(30, 30, 30), font=font(26)); d.text((250, y + 52), sc, fill=(110, 110, 110), font=font(20))
        y += 130
        if y > H - 150:
            break
    return pages + [summ]


@app.post("/api/deck")
async def api_deck(urls: str = Form(...), title: str = Form("Facade concepts"), profile: str = Form("")):
    """Multi-page PDF: cover, one page per option (render, model, palette, materials, scores), summary."""
    from fastapi.responses import Response
    try:
        ul = json.loads(urls); assert isinstance(ul, list) and 1 <= len(ul) <= 12
    except Exception:
        raise HTTPException(400, "Send 1-12 image urls as JSON")
    _use_profile(profile)
    found = _find_options(ul)
    if not found:
        raise HTTPException(404, "Those renders were not found in the history")
    pages = _deck_pages(found, title)
    buf = io.BytesIO(); pages[0].save(buf, "PDF", resolution=150, save_all=True, append_images=pages[1:])
    return Response(buf.getvalue(), media_type="application/pdf", headers={"Content-Disposition": 'attachment; filename="concept_deck.pdf"'})


# ---------- match a render to a reference look ----------
def _match_params(**kw):
    """Validate the match-reference form values once, for both the job and the live preview."""
    if kw["arch_kind"] not in ("auto", "pointed", "round", "box_round", "box_pointed", "shape"):
        raise HTTPException(400, "arch_kind must be auto, pointed, round, box_round, box_pointed or shape")
    def lst(key, conv, msg, n):
        try:
            return [conv(b) for b in json.loads(kw[key] or "[]")][:n]
        except Exception:
            raise HTTPException(400, msg)
    kw["lamp_pts"] = lst("lamps", lambda p: (float(p[0]), float(p[1])), "lamps must be a JSON list of [x, y] fractions", 12)
    kw["arch_list"] = lst("arch_boxes", lambda b: tuple(float(v) for v in b[:4]), "arch_boxes must be a JSON list of [x, y, w, h] pixel boxes", 20)
    kw["remove_list"] = lst("remove_boxes", lambda b: tuple(int(v) for v in b), "remove_boxes must be a JSON list of [x0, y0, x1, y1] pixel boxes", 6)
    try:
        sb = json.loads(kw.get("sky_box") or "null")
        kw["sky_rect"] = tuple(max(0.0, min(1.0, float(v))) for v in sb) if sb else None
    except Exception:
        raise HTTPException(400, "sky_box must be [x0, y0, x1, y1] as fractions of the reference")
    def box(key, n):
        try:
            v = json.loads(kw.get(key) or "null")
            return tuple(float(x) for x in v[:n]) if v else None
        except Exception:
            raise HTTPException(400, f"{key} must be a list of {n} numbers")
    kw["gate_rect"], kw["gate_ref_rect"], kw["plate_rect"] = box("gate_box", 4), box("gate_ref_box", 4), box("plate_box", 4)
    if kw.get("glass_style") not in ("dark", "reflect", "none"):
        raise HTTPException(400, "glass_style must be dark, reflect or none")
    return kw


def _apply_match(img, ref, P, gls=None, soff=None, scale=1.0):
    """Run the finishing steps. Returns (image, steps, notes); notes say, in plain words, why a step did nothing.
    scale resizes pixel boxes when img is a reduced preview."""
    out = img; steps, notes = [], []
    sc = lambda b: tuple(v * scale for v in b)
    if P["swap_sky"]:
        cover = float((np.array(segment.auto_sky(out, 5)[0]) > 127).mean())
        if cover < 0.02:
            notes.append("Sky: no sky was found in this picture (is it cropped, or fully covered?), so it was left alone.")
        else:
            patch = None
            if P["sky_rect"] and P["sky_rect"][2] > P["sky_rect"][0] + 0.01 and P["sky_rect"][3] > P["sky_rect"][1] + 0.01:
                r = P["sky_rect"]; patch = ref.crop((int(r[0] * ref.width), int(r[1] * ref.height), int(r[2] * ref.width), int(r[3] * ref.height)))
            out, q = finishmod.sky_from_reference(out, ref, 0.2, patch=patch); steps.append("sky")
            if patch is None and q < 0.9:
                notes.append("Sky: the reference has no clean sky area (trees or buildings cover it), so a small piece was stretched. Pick the sky yourself on the reference thumbnail.")
    if P["foliage"]:
        out, k = finishmod.add_foliage_from_reference(out, ref)
        if k == 0.0: notes.append("Trees: there is no free space beside the building (it fills the picture), so no trees were added.")
        else: steps.append("foliage")
    if P["grade"] > 0:
        out = finishmod.grade_to_reference(out, ref, max(0.0, min(P["grade"], 1.0))); steps.append("grade")
    if P["arches"]:
        if P["arches"] == 3:
            ms = finishmod.arches_exact(out.size, [sc(b) for b in P["arch_list"]], "pointed" if P["arch_kind"] == "pointed" else "round")
            if not ms: notes.append("Arches: none are placed yet. Detect or add some with the Arches tool.")
        elif P["arches"] == 2 and gls is not None:
            ms = finishmod.arch_hulls(gls) if P["arch_kind"] == "shape" else finishmod.arches_from_boxes(gls, "pointed" if P["arch_kind"] == "box_pointed" else "round")
            if not ms: notes.append("Arches: the painted areas were too small or too wide to turn into arches.")
        else:
            bx, kd = finishmod.detect_arches(out, kind=P["arch_kind"] if P["arch_kind"] in ("pointed", "round") else "auto", return_kind=True)
            ms = finishmod.arch_masks(out, bx, kd) if bx else []
            if not ms: notes.append("Arches: none found automatically (soft shading or textured walls hide the outline). Use 'Detect arches → drag to fix' or draw them.")
        gs = P.get("glass_style", "dark")
        for m in ms:
            if gs == "dark": out = finishmod.dark_glass(out, m)
            elif gs == "reflect": out = finishmod.reflect_glass(out, m)
        for m in ms: out = finishmod.glow_outline(out, m, strength=0.8)
        if ms: steps.append(f"{len(ms)} arches ({'dark glass' if gs == 'dark' else 'reflection only' if gs == 'reflect' else 'outline only'} + glow)")
    if P.get("gate_rect"):
        gx, gy, gw, gh = sc(P["gate_rect"]); gm = Image.new("L", out.size, 0); ImageDraw.Draw(gm).rectangle((gx, gy, gx + gw, gy + gh), fill=255)
        if P.get("gate_ref_rect") and P["gate_ref_rect"][2] > P["gate_ref_rect"][0] + 0.01:
            r = P["gate_ref_rect"]; tex = ref.crop((int(r[0] * ref.width), int(r[1] * ref.height), int(r[2] * ref.width), int(r[3] * ref.height)))
            out = pipeline.apply_texture(out, gm, tex, "fit", 1.0, 1.0, 0.35); steps.append("gate pasted from the reference")
        else:
            notes.append("Gate: a gate box is placed but no gate area was picked on the reference, so it was left alone.")
    if P.get("plate_rect") and P.get("plate_text"):
        px, py, pw, ph = sc(P["plate_rect"]); pm = Image.new("L", out.size, 0); ImageDraw.Draw(pm).rectangle((px, py, px + pw, py + ph), fill=255)
        out = pipeline.add_text(out, pm, P["plate_text"], "Serif", (46, 46, 50), "raised", "center"); steps.append("name plate text")
    if P["remove_list"]:
        for b in P["remove_list"]: out = finishmod.remove_region(out, tuple(int(v) for v in sc(b)))
        steps.append("removed object")
    if P["road"] > 0:
        by = P["base_y"]
        out = finishmod.wet_road(out, by, max(0.0, min(P["road"], 1.0))); steps.append("wet road")
    if soff is not None:
        out = finishmod.add_downlights(out, soff, max(1, min(P["downlights"], 20))); steps.append("downlights")
    if gls is not None and P["trim"]:
        out = finishmod.add_trim_glow(out, gls); steps.append("trim glow")
    if P["lamp_pts"]:
        out = finishmod.add_wall_lamps(out, P["lamp_pts"]); steps.append("lamps")
    if P["reflect_pad"] > 0:
        out = finishmod.add_reflection_ground(out, min(P["reflect_pad"], 0.4)); steps.append("reflective ground added below")
    if not steps and not notes: notes.append("Nothing was switched on.")
    return out, steps, notes


@app.post("/api/match_reference")
async def api_match_reference(
    source: str = Form(...), reference: UploadFile = File(...),
    grade: float = Form(0.7), swap_sky: int = Form(1), foliage: int = Form(1), road: float = Form(0.0), base_y: float = Form(0.9),
    downlights: int = Form(0), soffit: UploadFile = File(None), glass: UploadFile = File(None), trim: int = Form(0),
    lamps: str = Form("[]"), upscale: int = Form(0), arches: int = Form(0), arch_kind: str = Form("auto"), arch_boxes: str = Form("[]"),
    remove_boxes: str = Form("[]"), sky_box: str = Form("null"), reflect_pad: float = Form(0.0),
    glass_style: str = Form("dark"), gate_box: str = Form("null"), gate_ref_box: str = Form("null"), plate_box: str = Form("null"), plate_text: str = Form(""),
):
    """Pull a render toward a reference image: sky, side foliage, colour grade, arches, wet road and more.
    The result lists in plain words which steps ran and why any did nothing."""
    name, img = _load_source(source)
    ref = Image.open(io.BytesIO(await reference.read())).convert("RGB")
    soff = await _read_mask(soffit) if soffit is not None and soffit.filename and downlights > 0 else None
    gls = await _read_mask(glass) if glass is not None and glass.filename and (trim or arches == 2) else None
    P = _match_params(grade=grade, swap_sky=swap_sky, foliage=foliage, road=road, base_y=base_y, downlights=downlights, trim=trim, lamps=lamps,
                      arches=arches, arch_kind=arch_kind, arch_boxes=arch_boxes, remove_boxes=remove_boxes, sky_box=sky_box, reflect_pad=reflect_pad,
                      glass_style=glass_style, gate_box=gate_box, gate_ref_box=gate_ref_box, plate_box=plate_box, plate_text=plate_text)

    def work(progress, job):
        out, steps, notes = _apply_match(img, ref, P, gls, soff)
        job["notes"] = notes
        progress(job["total"])
        yield _maybe_up(out, upscale), 0, "Matched to reference", "match reference: " + ", ".join(steps)
    return _start_simple_job({"kind": "inpaint", "object": "match", "source": name}, 1, "Matching the reference", work)


@app.post("/api/match_preview")
async def api_match_preview(
    source: str = Form(...), reference: UploadFile = File(...),
    grade: float = Form(0.7), swap_sky: int = Form(1), foliage: int = Form(1), road: float = Form(0.0), base_y: float = Form(0.9),
    arches: int = Form(0), arch_kind: str = Form("auto"), arch_boxes: str = Form("[]"), sky_box: str = Form("null"), reflect_pad: float = Form(0.0),
    glass: UploadFile = File(None), glass_style: str = Form("dark"), gate_box: str = Form("null"), gate_ref_box: str = Form("null"), plate_box: str = Form("null"), plate_text: str = Form(""),
):
    """Fast, small preview of the same steps (no job, no GPU): used for the live preview while toggling options."""
    name, img = _load_source(source)
    ref = Image.open(io.BytesIO(await reference.read())).convert("RGB")
    k = min(1.0, 640.0 / max(img.size)); small = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k)))) if k < 1 else img
    rk = min(1.0, 800.0 / max(ref.size)); ref = ref.resize((max(1, int(ref.width * rk)), max(1, int(ref.height * rk)))) if rk < 1 else ref
    gls = (await _read_mask(glass)).resize(small.size) if glass is not None and glass.filename and arches == 2 else None
    P = _match_params(grade=grade, swap_sky=swap_sky, foliage=foliage, road=road, base_y=base_y, downlights=0, trim=0, lamps="[]",
                      arches=arches, arch_kind=arch_kind, arch_boxes=arch_boxes, remove_boxes="[]", sky_box=sky_box, reflect_pad=reflect_pad,
                      glass_style=glass_style, gate_box=gate_box, gate_ref_box=gate_ref_box, plate_box=plate_box, plate_text=plate_text)
    out, steps, notes = _apply_match(small, ref, P, gls, None, scale=k)
    fn = f"prev_{uuid.uuid4().hex[:8]}.jpg"; out.save(OUT / fn, quality=82)
    return {"url": f"/outputs/{fn}", "steps": steps, "notes": notes}


@app.post("/api/detect_arches")
async def api_detect_arches(source: str = Form(...), arch_kind: str = Form("auto"), strict: float = Form(0.5)):
    """Find pointed-arch openings in a picture: boxes [x, y, w, h] in pixels, left to right."""
    name, img = _load_source(source)
    if arch_kind not in ("auto", "pointed", "round", "box_round", "box_pointed", "shape"):
        raise HTTPException(400, "arch_kind must be auto, pointed, round, box_round, box_pointed or shape")
    boxes, kind = finishmod.detect_arches(img, kind=arch_kind, return_kind=True, strict=max(0.0, min(strict, 1.0)))
    return {"count": len(boxes), "boxes": boxes, "kind": kind, "size": list(img.size)}


@app.post("/api/apply_look")
async def api_apply_look(image: UploadFile = File(...), from_url: str = Form(...), ref_scale: float = Form(0.7), autocrop: int = Form(1)):
    """Render ANOTHER view of the same building (side, rear, other angle) with the same look as a finished result: the same style, colours,
    materials, engine and seed, plus the finished render as the reference picture so materials and tone carry over."""
    import inspect
    found = _find_options([from_url])
    if not found:
        raise HTTPException(404, "That result was not found in your history.")
    h, o = found[0]; st = h.get("settings") or {}
    if o.get("kind") in ("preserve", "inpaint") or st.get("kind") in ("preserve", "object"):
        raise HTTPException(400, "Choose a finished AI render of the front view (not an edited or Preserve image).")
    fp = OUT / Path(o["url"]).name
    if not fp.is_file():
        raise HTTPException(404, "The render file is missing.")
    args = {}
    for name, prm in inspect.signature(generate).parameters.items():
        d = prm.default
        args[name] = getattr(d, "default", None) if hasattr(d, "default") else d
    ref = UploadFile(file=io.BytesIO(fp.read_bytes()), filename="front.png")
    key = o.get("preset") or (st.get("presets") or "dusk").split(",")[0]
    args.update(image=image, source_id="", reference=ref, use_ref=1, ref_scale=max(0.0, min(ref_scale, 1.0)), autocrop=autocrop,
                prompt=st.get("prompt", ""), negative=st.get("negative") or NEGATIVE, presets=key, per_preset=1, tune=1,
                combos=(o.get("combo") or st.get("combos", "").split(",")[0] or ""), modes=st.get("modes", "canny"), custom=st.get("custom", "{}") or "{}",
                engine=st.get("engine", "sd15"), steps=int(st.get("steps") or 0), guidance=float(st.get("guidance") or 0), control_scale=float(st.get("control_scale") or 1.0),
                seed=int(o.get("seed") if o.get("seed") is not None else st.get("seed", -1)), keep_colors=float(st.get("keep_colors") or 0),
                glass_lock=int(st.get("glass_lock", 1)), clean=int(st.get("clean", 1)), pairs="", auto_review=0, upscale=int(bool(st.get("upscale", 1))))
    return await generate(**args)


@app.post("/api/style_from_image_ai")
async def api_style_from_image_ai(image: UploadFile = File(...)):
    """Smarter draft than /api/style_from_image: also names the architectural style, materials and mood (CLIP; one-time model download)."""
    from . import stylefrom
    try:
        im = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "This file could not be read as a picture.")
    try:
        return stylefrom.describe(im)
    except Exception as e:
        raise HTTPException(503, f"Could not load the analysis model ({str(e)[:120]}). It needs internet once to download.")


@app.post("/api/styles")
def api_add_style(label: str = Form(...), prompt: str = Form(...), negative: str = Form(""), replace_base: int = Form(1), client: str = Form("")):
    """Save your own style (name + description) so it shows up next to the built-in ones."""
    try:
        key = presetmod.add_custom(label, prompt, negative, bool(replace_base), client)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"key": key, "label": PRESETS[key]["label"]}


@app.get("/api/styles/pack")
def api_style_pack(client: str = ""):
    from fastapi.responses import Response
    data = presetmod.export_pack(client.strip())
    fn = "styles_" + (presetmod._re.sub(r"[^a-z0-9]+", "_", client.lower()).strip("_") or "all") + ".json"
    return Response(json.dumps(data, indent=1), media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{fn}"'})


@app.post("/api/styles/pack")
async def api_style_pack_import(pack: UploadFile = File(...), client: str = Form("")):
    try:
        n = presetmod.import_pack(json.loads((await pack.read()).decode("utf-8", "replace")), client.strip() or None)
    except (ValueError, json.JSONDecodeError) as e:
        raise HTTPException(400, str(e) or "This is not a style pack file.")
    return {"added": n}


@app.post("/api/check_image")
async def api_check_image(image: UploadFile = File(...)):
    from . import checks
    try:
        return checks.check_image(Image.open(io.BytesIO(await image.read())))
    except Exception:
        raise HTTPException(400, "This file could not be read as a picture.")


@app.post("/api/straighten")
async def api_straighten(image: UploadFile = File(...), degrees: float = Form(None)):
    """Level a tilted phone photo. Without `degrees` the tilt is measured automatically."""
    from . import checks
    from fastapi.responses import Response
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(await image.read()))).convert("RGB")
    except Exception:
        raise HTTPException(400, "This file could not be read as a picture.")
    if degrees is None:
        degrees = checks.estimate_tilt_image(im) or 0.0
    degrees = max(-15.0, min(15.0, float(degrees)))
    out = io.BytesIO(); checks.straighten(im, degrees).save(out, "JPEG", quality=93)
    return Response(out.getvalue(), media_type="image/jpeg", headers={"X-Straightened-Degrees": str(round(degrees, 1))})


@app.delete("/api/styles/{key}")
def api_delete_style(key: str):
    if not presetmod.delete_custom(key):
        raise HTTPException(404, "Only your own styles can be deleted")
    return {"ok": True}


@app.post("/api/place_spots")
async def api_place_spots(
    source: str = Form(...), spots: str = Form(...), library_id: str = Form(""), photo: UploadFile = File(None),
    anchor: str = Form("bottom"), shadow: int = Form(1), match: float = Form(0.5), upscale: int = Form(0),
):
    """Drop one object at each clicked spot. spots = JSON [[x, y, height], ...] as fractions of the picture:
    (x, y) is where the object stands (or hangs from) and height is its size as a fraction of picture height. No AI pass: instant."""
    name, img = _load_source(source)
    try:
        pts = [(float(a), float(b), float(c)) for a, b, c in json.loads(spots)][:20]
        assert pts
    except Exception:
        raise HTTPException(400, "spots must be a non-empty JSON list of [x, y, height] fractions")
    if library_id:
        lf = LIBDIR / f"{Path(library_id).name}.png"
        if not lf.is_file():
            raise HTTPException(400, "Unknown library object")
        ph = Image.open(lf)
    elif photo is not None and photo.filename:
        ph = Image.open(io.BytesIO(await photo.read()))
    else:
        raise HTTPException(400, "Choose an object from the library or upload a photo.")
    anchor = anchor if anchor in ("bottom", "top", "center") else "bottom"

    def work(progress, job):
        cut = pipeline.cutout(ph); bb = cut.getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox() or (0, 0, cut.width, cut.height)
        asp = (bb[2] - bb[0]) / max(1, bb[3] - bb[1]); out = img
        for fx, fy, fh in pts:
            h = max(8, int(max(0.02, min(fh, 0.9)) * img.height)); w = max(8, int(h * asp)); cx, cy = fx * img.width, fy * img.height
            box = (int(cx - w / 2), int(cy - h) if anchor == "bottom" else int(cy) if anchor == "top" else int(cy - h / 2))
            m = Image.new("L", img.size, 0); ImageDraw.Draw(m).rectangle((box[0], box[1], box[0] + w, box[1] + h), fill=255)
            out, _ = pipeline.composite_object(out, cut, m, anchor, bool(shadow), max(0.0, min(match, 1.0)), 1.0)
        progress(job["total"])
        yield _maybe_up(out, upscale), 0, f"{len(pts)} object(s) placed", "placed objects at clicked spots"
    return _start_simple_job({"kind": "inpaint", "object": "spots", "source": name}, 1, "Placing objects", work)


@app.post("/api/style_from_image")
async def api_style_from_image(image: UploadFile = File(...)):
    """Describe a building picture as a style: palette, light, greenery, symmetry, openings. You edit the text before saving."""
    try:
        im = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read that picture")
    return presetmod.describe_image(im)


@app.post("/api/style_from_board")
async def api_style_from_board(images: list[UploadFile] = File(...)):
    """Several pictures of the same kind of architecture (saved pins, photos) -> one merged style + the most typical picture."""
    ims = []
    for f in images[:12]:
        try:
            ims.append(Image.open(io.BytesIO(await f.read())).convert("RGB"))
        except Exception:
            continue
    if len(ims) < 2:
        raise HTTPException(400, "Choose at least two readable pictures.")
    return presetmod.describe_board(ims)
