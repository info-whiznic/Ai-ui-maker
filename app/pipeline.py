"""ControlNet + Stable Diffusion wrapper (canny and/or depth) with a CPU-free MOCK mode."""
import os
import time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageOps

MOCK = os.getenv("MOCK", "0") == "1"
ENGINES = {
    "sd15": {
        "label": "Stable Diffusion 1.5 (fast, 6-8GB VRAM)",
        "base": os.getenv("BASE_MODEL", "SG161222/Realistic_Vision_V5.1_noVAE"),
        "canny": os.getenv("CANNY_MODEL", "lllyasviel/control_v11p_sd15_canny"),
        "depth": os.getenv("DEPTH_MODEL", "lllyasviel/control_v11f1p_sd15_depth"),
        "size": 768, "steps": 28, "guidance": 7.5,
        "ip_sub": "models", "ip_weight": os.getenv("IP_WEIGHT_SD15", "ip-adapter-plus_sd15.bin"),
        "inpaint": os.getenv("INPAINT_SD15", "stable-diffusion-v1-5/stable-diffusion-inpainting"), "inpaint_size": 512,
    },
    "sdxl": {
        "label": "SDXL (better realism, 12GB+ VRAM)",
        "base": os.getenv("SDXL_BASE_MODEL", "SG161222/RealVisXL_V4.0"),
        "canny": os.getenv("SDXL_CANNY_MODEL", "diffusers/controlnet-canny-sdxl-1.0"),
        "depth": os.getenv("SDXL_DEPTH_MODEL", "diffusers/controlnet-depth-sdxl-1.0-small"),
        "vae": os.getenv("SDXL_VAE", "madebyollin/sdxl-vae-fp16-fix"),
        "size": 1024, "steps": 30, "guidance": 6.0,
        "ip_sub": "sdxl_models", "ip_weight": os.getenv("IP_WEIGHT_SDXL", "ip-adapter-plus_sdxl_vit-h.bin"),
        "inpaint": os.getenv("INPAINT_SDXL", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"), "inpaint_size": 1024,
    },
}

_pipes = {}
_depth_estimator = None

# ---- GPU slots: one job per GPU at a time; several GPUs run several jobs in parallel ----
import contextlib, queue, threading as _threading
_tl = _threading.local()
_slots = None
_slots_lock = _threading.Lock()


def device_ids():
    """GPU ids to schedule on: GPU_DEVICES="0,1", else every CUDA GPU (max GPU_MAX), else one CPU/GPU-less slot [None].
    In MOCK mode MOCK_SLOTS (default 1) fake slots exist so the scheduling can be tested."""
    env = os.getenv("GPU_DEVICES", "").strip()
    if env:
        return [int(x) for x in env.split(",") if x.strip().isdigit()] or [None]
    if MOCK:
        return list(range(max(1, int(os.getenv("MOCK_SLOTS", "1")))))
    try:
        import torch
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return list(range(min(n, int(os.getenv("GPU_MAX", "8"))))) or [None]
    except Exception:
        return [None]


def _get_slots():
    global _slots
    with _slots_lock:
        if _slots is None:
            _slots = queue.Queue()
            for d in device_ids():
                _slots.put(d)
        return _slots


def reset_slots():
    global _slots
    with _slots_lock:
        _slots = None


@contextlib.contextmanager
def device_slot():
    """Wait for a free GPU, run on it, give it back. Inside, current_dev() says which one."""
    q = _get_slots(); d = q.get()
    _tl.dev = d
    try:
        yield d
    finally:
        _tl.dev = None
        q.put(d)


def current_dev():
    return getattr(_tl, "dev", None)


def _offload(pipe):
    d = current_dev()
    if d is None:
        pipe.enable_model_cpu_offload()
    else:
        try:
            pipe.enable_model_cpu_offload(gpu_id=d)
        except TypeError:
            pipe.enable_model_cpu_offload(device=f"cuda:{d}")


def _drop_device(cache):
    d = current_dev()
    for k in [k for k in cache if k[0] == d]:
        del cache[k]


def fit(img: Image.Image, max_side: int = 768) -> Image.Image:
    """Resize to a multiple of 8 so SD accepts it."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = max_side / max(w, h)
    w, h = int(w * s) // 8 * 8, int(h * s) // 8 * 8
    return img.resize((w, h), Image.LANCZOS)


def auto_crop_box(img: Image.Image, ratio=0.8, margin=0.18):
    """Crop box (l, t, r, b) around the building: portrait 4:5, centred on the non-sky columns of the upper half."""
    a = np.array(img.convert("RGB")).astype(int)
    h, w = a.shape[:2]
    sky = a[..., 2] > a[..., 0] + 40                       # blue sky pixels
    cols = np.where(~sky[: int(h * 0.55)].all(0))[0]       # columns containing building in the upper half
    if len(cols) < 10:
        return (0, 0, w, h)
    cx, bw = (cols.min() + cols.max()) / 2, (cols.max() - cols.min()) * (1 + 2 * margin)
    cw = max(bw, h * ratio)                                # at least full height at 4:5
    ch = min(h, cw / ratio)
    cw = ch * ratio
    l = int(min(max(cx - cw / 2, 0), max(w - cw, 0)))
    return (l, 0, int(min(l + cw, w)), int(ch))


def canny_map(img: Image.Image, low=80, high=180) -> Image.Image:
    g = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    e = cv2.Canny(g, low, high)
    return Image.fromarray(np.stack([e] * 3, -1))


def depth_map(img: Image.Image) -> Image.Image:
    global _depth_estimator
    if MOCK:
        return ImageOps.grayscale(img).convert("RGB")
    if _depth_estimator is None:
        from transformers import pipeline
        _depth_estimator = pipeline("depth-estimation", model="Intel/dpt-hybrid-midas")
    d = np.array(_depth_estimator(img)["depth"]).astype(np.float32)  # float: uint8 math overflows on NumPy 2
    d = (255 * (d - d.min()) / (d.max() - d.min() + 1e-6)).astype(np.uint8)
    return Image.fromarray(np.stack([d] * 3, -1))


def _get_pipe(engine, modes, use_ref=False):
    key = (current_dev(), engine, tuple(modes), use_ref)
    if key in _pipes:
        return _pipes[key]
    import torch
    from diffusers import (AutoencoderKL, ControlNetModel, StableDiffusionControlNetPipeline,
                           StableDiffusionXLControlNetPipeline, UniPCMultistepScheduler)
    cfg = ENGINES[engine]
    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32
    nets = [ControlNetModel.from_pretrained(cfg[m], torch_dtype=dtype) for m in modes]
    kw = dict(controlnet=nets if len(nets) > 1 else nets[0], torch_dtype=dtype)
    if engine == "sdxl":
        kw["vae"] = AutoencoderKL.from_pretrained(cfg["vae"], torch_dtype=dtype)  # avoids NaN/black images in fp16
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(cfg["base"], **kw)
    else:
        pipe = StableDiffusionControlNetPipeline.from_pretrained(cfg["base"], safety_checker=None, **kw)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    if use_ref:  # reference-image adapter (IP-Adapter) must load before CPU offload
        pipe.load_ip_adapter("h94/IP-Adapter", subfolder=cfg["ip_sub"], weight_name=cfg["ip_weight"])
    if cuda:
        _offload(pipe)
        if engine == "sdxl":
            pipe.enable_vae_tiling()
    _drop_device(_pipes)  # keep only one pipeline in memory per GPU
    _pipes[key] = pipe
    return pipe


def fit_prompt(prompt, tokenizer, limit=75):
    """CLIP reads only the first 77 tokens; anything after is silently ignored. Keep whole comma-separated phrases in
    order until the budget is full and return (fitted_prompt, [dropped phrases])."""
    chunks = [c.strip() for c in prompt.split(",") if c.strip()]
    kept, dropped, used = [], [], 1
    for c in chunks:
        n = len(tokenizer(c, add_special_tokens=False).input_ids) + 1          # +1 for the comma
        if used + n <= limit:
            kept.append(c); used += n
        else:
            dropped.append(c)
    return ", ".join(kept), dropped


LAST_PROMPT = {"used": "", "dropped": []}


def generate(src: Image.Image, prompt: str, negative: str, modes, n: int, seeds,
             steps=None, guidance=None, control_scale=1.0, engine="sd15",
             reference=None, ref_scale=0.6, regions=None, progress=None):
    """Return (control_maps, images, seeds_used).

    regions: optional list of {"ref": PIL, "mask": PIL 'L' (white = area), "scale": 0..1}.
    Each reference only affects its own masked area (IP-Adapter attention masks).
    When regions are given they replace the single global `reference`.
    """
    regions = regions or []
    progress = progress or (lambda n: None)   # progress(units): called as steps complete; may raise to cancel
    cfg = ENGINES[engine]
    steps = steps or cfg["steps"]
    guidance = guidance or cfg["guidance"]
    src = fit(src, cfg["size"])
    maps = {}
    if "canny" in modes:
        maps["canny"] = canny_map(src)
    if "depth" in modes:
        maps["depth"] = depth_map(src)

    if reference is not None:
        reference = ImageOps.exif_transpose(reference).convert("RGB")
    if regions:
        reference = None
        for r in regions:  # soft edges so materials blend instead of cutting hard
            r["ref"] = ImageOps.exif_transpose(r["ref"]).convert("RGB")
            r["mask"] = r["mask"].convert("L").resize(src.size, Image.LANCZOS).filter(ImageFilter.GaussianBlur(3))

    if MOCK:  # tint the edge/depth map so the UI flow can be tested without a GPU
        out = []
        for i, s in enumerate(seeds):
            base = ImageOps.colorize(ImageOps.grayscale(src), "#1b2a49", "#f4d9a8")
            im = Image.blend(src, base, 0.35 + 0.1 * (i % 3))
            if reference is not None:  # visible proof the reference is wired through
                avg = reference.resize((1, 1), Image.LANCZOS).resize(im.size)
                im = Image.blend(im, avg, ref_scale * 0.5)
            for r in regions:  # each reference's average colour only inside its own mask
                avg = r["ref"].resize((1, 1), Image.LANCZOS).resize(im.size)
                im = Image.composite(Image.blend(im, avg, 0.25 + 0.5 * r["scale"]), im, r["mask"])
            for _ in range(5):  # simulate step progress so the UI tracking can be tested
                time.sleep(0.15)
                progress(steps / 5)
            out.append(im)
        return maps, out, seeds

    import torch
    pipe = _get_pipe(engine, modes, reference is not None or bool(regions))
    extra = {}
    if regions:
        from diffusers.image_processor import IPAdapterMaskProcessor
        w, h = src.size
        m = IPAdapterMaskProcessor().preprocess([r["mask"] for r in regions], height=h, width=w)
        masks = [m.reshape(1, m.shape[0], m.shape[2], m.shape[3])]
        pipe.set_ip_adapter_scale([[float(r["scale"]) for r in regions]])  # one scale per image-mask pair
        extra = {"ip_adapter_image": [[r["ref"] for r in regions]],
                 "cross_attention_kwargs": {"ip_adapter_masks": masks}}
    elif reference is not None:
        pipe.set_ip_adapter_scale(float(ref_scale))
        extra = {"ip_adapter_image": reference}
    ctrl = [maps[m] for m in modes]
    multi = len(ctrl) > 1
    prompt, dropped = fit_prompt(prompt, pipe.tokenizer)
    LAST_PROMPT.update(used=prompt, dropped=dropped)
    images = []
    for sd in seeds:  # one image per seed: reproducible and low-VRAM friendly
        r = pipe(prompt=prompt, negative_prompt=negative,
                 image=ctrl if multi else ctrl[0],
                 num_inference_steps=steps, guidance_scale=guidance,
                 controlnet_conditioning_scale=[control_scale] * len(ctrl) if multi else control_scale,
                 generator=torch.Generator("cpu").manual_seed(int(sd)),
                 callback_on_step_end=lambda _p, _i, _t, kw: (progress(1), kw)[1], **extra)
        images.append(r.images[0])
    return maps, images, seeds


_sr = {}
SR_MODEL = os.getenv("SR_MODEL", "caidas/swin2SR-classical-sr-x2-64")


def upscale(img: Image.Image, tile=256, pad=16) -> Image.Image:
    """2x super-resolution (Swin2SR), tiled so large images fit in memory. MOCK: plain resize."""
    if MOCK:
        return img.resize((img.width * 2, img.height * 2), Image.LANCZOS)
    import torch
    from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor
    gd = current_dev()
    if gd not in _sr:
        dev = (f"cuda:{gd}" if gd is not None else "cuda") if torch.cuda.is_available() else "cpu"
        _sr[gd] = dict(proc=Swin2SRImageProcessor.from_pretrained(SR_MODEL), dev=dev,
                       model=Swin2SRForImageSuperResolution.from_pretrained(SR_MODEL).eval().to(dev))
    proc, model, dev = _sr[gd]["proc"], _sr[gd]["model"], _sr[gd]["dev"]
    sc = model.config.upscale
    img = img.convert("RGB")
    W, H = img.size
    out = Image.new("RGB", (W * sc, H * sc))
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + tile + pad, W), min(y + tile + pad, H)
            px = proc(img.crop((x0, y0, x1, y1)), return_tensors="pt")["pixel_values"].to(dev)
            with torch.no_grad():
                r = model(pixel_values=px).reconstruction.squeeze(0).clamp(0, 1).cpu()
            t = Image.fromarray((r.permute(1, 2, 0).numpy() * 255).round().astype("uint8"))
            t = t.crop((0, 0, (x1 - x0) * sc, (y1 - y0) * sc))              # drop the model's padding
            cx, cy = (x - x0) * sc, (y - y0) * sc
            cw, ch = min(tile, W - x) * sc, min(tile, H - y) * sc
            out.paste(t.crop((cx, cy, cx + cw, cy + ch)), (x * sc, y * sc))
    return out


_inp = {}


def _get_inpaint_pipe(engine):
    ikey = (current_dev(), engine)
    if ikey in _inp:
        return _inp[ikey]
    import torch
    from diffusers import AutoPipelineForInpainting
    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32
    kw = {"torch_dtype": dtype}
    if engine == "sdxl":
        kw["variant"] = "fp16" if cuda else None
    pipe = AutoPipelineForInpainting.from_pretrained(ENGINES[engine]["inpaint"], **{k: v for k, v in kw.items() if v is not None})
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if cuda:
        _offload(pipe)
    _drop_device(_inp); _drop_device(_pipes)   # one big model in memory at a time, per GPU
    _inp[ikey] = pipe
    return pipe


def inpaint(img: Image.Image, mask: Image.Image, prompt: str, negative: str, engine="sd15", steps=None,
            guidance=None, strength=0.99, seeds=(0,), progress=None, label="object"):
    """Redraw only the masked area ('inpaint masked only'): crop around the mask with context, run the
    inpainting model at its native size so small objects get full detail, then blend back with a soft edge."""
    from PIL import ImageDraw
    progress = progress or (lambda n: None)
    cfg = ENGINES[engine]
    steps = steps or cfg["steps"]
    guidance = guidance or cfg["guidance"]
    img = ImageOps.exif_transpose(img).convert("RGB")
    mask = mask.convert("L").resize(img.size, Image.LANCZOS)
    box = mask.point(lambda v: 255 if v > 127 else 0).getbbox()
    if not box:
        raise ValueError("Paint the area where the object should go first.")
    W, H = img.size
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    ctx = max(int(side * 1.6), 320)                       # context around the object so it matches the scene
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    bw, bh = min(ctx, W), min(ctx, H)
    l = min(max(cx - bw // 2, 0), W - bw); t = min(max(cy - bh // 2, 0), H - bh)
    cbox = (l, t, l + bw, t + bh)
    crop, mcrop = img.crop(cbox), mask.crop(cbox)
    tgt = cfg["inpaint_size"]
    sc = tgt / max(bw, bh)
    rw, rh = max(64, int(bw * sc) // 8 * 8), max(64, int(bh * sc) // 8 * 8)
    crop_r = crop.resize((rw, rh), Image.LANCZOS)
    mask_r = mcrop.resize((rw, rh), Image.LANCZOS).filter(ImageFilter.GaussianBlur(2))
    soft = mcrop.filter(ImageFilter.GaussianBlur(max(2, side // 40)))   # feathered blend-back mask
    results = []
    if MOCK:
        for i, sd in enumerate(seeds):
            for _ in range(4):
                time.sleep(0.1); progress(steps / 4)
            out = img.copy(); d = ImageDraw.Draw(out)
            hue = [(224, 164, 88), (76, 175, 120), (90, 150, 230), (200, 90, 120)][i % 4]
            d.ellipse(box, fill=hue, outline=(255, 255, 255), width=3)
            d.text((x0 + 6, y0 + 6), label[:18], fill=(0, 0, 0))
            results.append(out)
        return results
    import torch
    pipe = _get_inpaint_pipe(engine)
    for sd in seeds:
        r = pipe(prompt=prompt, negative_prompt=negative, image=crop_r, mask_image=mask_r, width=rw, height=rh,
                 num_inference_steps=steps, guidance_scale=guidance, strength=float(strength),
                 generator=torch.Generator("cpu").manual_seed(int(sd)),
                 callback_on_step_end=lambda _p, _i, _t, kw: (progress(1), kw)[1]).images[0]
        patch = r.resize((bw, bh), Image.LANCZOS)
        out = img.copy(); out.paste(patch, (l, t), soft)
        results.append(out)
    return results


def cutout(photo: Image.Image) -> Image.Image:
    """RGBA cut-out of an object photo. Uses the photo's own alpha if it has one, else GrabCut on a plain background."""
    if photo.mode in ("RGBA", "LA") and np.array(photo.convert("RGBA"))[..., 3].min() < 250:
        return photo.convert("RGBA")
    rgb = np.array(photo.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = 512 / max(h, w) if max(h, w) > 512 else 1.0
    small = cv2.resize(rgb, (int(w * scale), int(h * scale))) if scale < 1 else rgb.copy()
    sh, sw = small.shape[:2]
    m = np.zeros((sh, sw), np.uint8)
    mx, my = max(2, sw // 50), max(2, sh // 50)
    rect = (mx, my, sw - 2 * mx, sh - 2 * my)
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(small, m, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    except cv2.error:
        fg = np.full((sh, sw), 255, np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    a = Image.fromarray(fg).resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(1.2))
    out = photo.convert("RGB").convert("RGBA"); out.putalpha(a)
    return out


def composite_object(img: Image.Image, obj: Image.Image, mask: Image.Image, anchor="bottom",
                     shadow=True, match=0.5, scale=1.0):
    """Place an RGBA object inside the painted box. anchor: bottom (stands on floor) | top (hangs) | center.
    Returns (composite, object_alpha_mask_in_image_coords)."""
    img = img.convert("RGB")
    W, H = img.size
    mask = mask.convert("L").resize(img.size, Image.LANCZOS)
    box = mask.point(lambda v: 255 if v > 127 else 0).getbbox()
    if not box:
        raise ValueError("Paint the area where the object should go first.")
    obj = obj.convert("RGBA")
    bb = obj.getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox()
    if bb:
        obj = obj.crop(bb)
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0
    s = min(bw / obj.width, bh / obj.height) * max(0.2, min(scale, 1.5))
    ow, oh = max(2, int(obj.width * s)), max(2, int(obj.height * s))
    obj = obj.resize((ow, oh), Image.LANCZOS)
    ox = bx0 + (bw - ow) // 2
    oy = {"bottom": by1 - oh, "top": by0, "center": by0 + (bh - oh) // 2}.get(anchor, by1 - oh)
    ox, oy = max(0, min(ox, W - ow)), max(0, min(oy, H - oh))
    # colour match: pull the object's colour statistics toward the surrounding scene (match = 0..1)
    if match > 0:
        pad = max(ow, oh) // 2
        ring = np.array(img.crop((max(ox - pad, 0), max(oy - pad, 0), min(ox + ow + pad, W), min(oy + oh + pad, H)))).reshape(-1, 3)
        a = np.array(obj.getchannel("A")) > 128
        o_rgb = np.array(obj.convert("RGB")).astype(np.float32)
        lab_o = cv2.cvtColor(o_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_r = cv2.cvtColor(ring.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        if a.sum() > 10:
            mo, so = lab_o[a].mean(0), lab_o[a].std(0) + 1e-3
            mr, sr = lab_r.mean(0), lab_r.std(0) + 1e-3
            tgt = (lab_o - mo) * (np.clip(sr / so, 0.6, 1.4) * 0.5 + 0.5) + mr * 0.6 + mo * 0.4  # gentle transfer
            lab_n = lab_o * (1 - match) + tgt * match
            o_rgb = cv2.cvtColor(np.clip(lab_n, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
        obj = Image.merge("RGBA", (*Image.fromarray(o_rgb.astype(np.uint8)).split(), obj.getchannel("A")))
    out = img.copy()
    if shadow:
        sh = Image.new("L", img.size, 0)
        d = ImageDraw.Draw(sh)
        if anchor == "bottom":   # contact shadow on the floor under the object
            d.ellipse((ox + ow * 0.08, oy + oh - max(4, oh // 14), ox + ow * 0.92, oy + oh + max(4, oh // 14)), fill=150)
        else:                    # soft drop shadow offset to the lower-right
            d.bitmap((ox + max(3, ow // 25), oy + max(3, oh // 25)), obj.getchannel("A").point(lambda v: v // 3), fill=255)
        sh = sh.filter(ImageFilter.GaussianBlur(max(2, ow // 25)))
        out = Image.composite(Image.new("RGB", img.size, (10, 10, 14)), out, sh.point(lambda v: int(v * 0.55)))
    out.paste(obj.convert("RGB"), (ox, oy), obj.getchannel("A"))
    full_a = Image.new("L", img.size, 0); full_a.paste(obj.getchannel("A"), (ox, oy))
    return out, full_a


# ---------- Exact texture paste and real text (no AI, deterministic) ----------
FONT_FILES = {
    "Sans": ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"],
    "Sans bold": ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "Arial Bold.ttf"],
    "Serif": ["DejaVuSerif.ttf", "LiberationSerif-Regular.ttf", "Times New Roman.ttf"],
    "Serif bold": ["DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf"],
    "Italic": ["DejaVuSerif-Italic.ttf", "LiberationSerif-Italic.ttf", "DejaVuSans-Oblique.ttf"],
    "Mono": ["DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"],
}


def _font(name, size):
    from PIL import ImageFont
    for f in FONT_FILES.get(name, FONT_FILES["Sans"]):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _mask_box(mask, size):
    mask = mask.convert("L").resize(size, Image.LANCZOS)
    box = mask.point(lambda v: 255 if v > 127 else 0).getbbox()
    if not box:
        raise ValueError("Paint the area first.")
    return mask, box


def apply_texture(img, mask, tex, mode="fit", scale=1.0, blend=1.0, keep_shading=0.8):
    """Paste an exact texture/pattern (e.g. a jaali panel photo) into the painted area.
    mode: fit = stretch to the painted box | tile = repeat at `scale` x box width.
    keep_shading (0-1) re-applies the render's own light/shadow so the pasted texture sits in the scene."""
    img = img.convert("RGB")
    mask, (x0, y0, x1, y1) = _mask_box(mask, img.size)
    bw, bh = x1 - x0, y1 - y0
    tex = tex.convert("RGB")
    if mode == "tile":
        tw = max(8, int(bw * max(0.05, scale) / 3)); th = max(8, int(tex.height * tw / tex.width))
        tile = tex.resize((tw, th), Image.LANCZOS)
        layer = Image.new("RGB", (bw, bh))
        for yy in range(0, bh, th):
            for xx in range(0, bw, tw):
                layer.paste(tile, (xx, yy))
    else:
        layer = tex.resize((bw, bh), Image.LANCZOS)
    region = img.crop((x0, y0, x1, y1))
    if keep_shading > 0:
        lum = np.array(ImageOps.grayscale(region)).astype(np.float32)
        lum = cv2.GaussianBlur(lum, (0, 0), max(2, bw / 60))
        shade = np.clip(lum / max(lum.mean(), 1.0), 0.55, 1.45)
        shade = 1 + (shade - 1) * float(keep_shading)
        layer = Image.fromarray(np.clip(np.array(layer).astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8))
    soft = mask.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(1.2)).point(lambda v: int(v * max(0.0, min(blend, 1.0))))
    out = img.copy()
    out.paste(layer, (x0, y0), soft)
    return out


def add_text(img, mask, text, font="Serif", color=(40, 40, 40), style="raised", align="center", spacing=1.1):
    """Render real text inside the painted box (auto-sized). style: flat | raised | engraved | glow."""
    img = img.convert("RGB")
    mask, (x0, y0, x1, y1) = _mask_box(mask, img.size)
    bw, bh = x1 - x0, y1 - y0
    text = text.strip() or " "
    draw0 = ImageDraw.Draw(Image.new("L", (4, 4)))
    lo, hi = 6, max(8, bh)
    while lo < hi:                                   # largest font size that fits the box
        mid = (lo + hi + 1) // 2
        f = _font(font, mid)
        bb = draw0.multiline_textbbox((0, 0), text, font=f, spacing=int(mid * (spacing - 1)), align=align)
        if bb[2] - bb[0] <= bw * 0.96 and bb[3] - bb[1] <= bh * 0.96:
            lo = mid
        else:
            hi = mid - 1
    f = _font(font, lo)
    bb = draw0.multiline_textbbox((0, 0), text, font=f, spacing=int(lo * (spacing - 1)), align=align)
    tx = x0 + (bw - (bb[2] - bb[0])) // 2 - bb[0]
    ty = y0 + (bh - (bb[3] - bb[1])) // 2 - bb[1]
    kw = dict(font=f, spacing=int(lo * (spacing - 1)), align=align)
    layer = Image.new("L", img.size, 0)
    ImageDraw.Draw(layer).multiline_text((tx, ty), text, fill=255, **kw)
    off = max(1, lo // 18)
    out = img.copy()

    def put(alpha, rgb, dx=0, dy=0, blur=0, op=1.0):
        a = layer.transform(layer.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy)) if (dx or dy) else layer
        if blur:
            a = a.filter(ImageFilter.GaussianBlur(blur))
        a = a.point(lambda v: int(v * op))
        return Image.composite(Image.new("RGB", img.size, rgb), out, a)
    if style == "raised":
        out = put(layer, (10, 10, 12), off, off, off, 0.55)           # drop shadow
        out = put(layer, (255, 255, 255), -max(1, off // 2), -max(1, off // 2), 0, 0.35)   # top-left highlight
    elif style == "engraved":
        out = put(layer, (255, 255, 255), off, off, 0, 0.35)          # light lip below
        out = put(layer, (0, 0, 0), -max(1, off // 2), -max(1, off // 2), 0, 0.45)
    elif style == "glow":
        out = put(layer, color, 0, 0, max(3, lo // 8), 0.9)
    out = put(layer, tuple(color), 0, 0, 0, 1.0)
    return out
