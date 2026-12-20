"""ControlNet + Stable Diffusion wrapper (canny and/or depth) with a CPU-free MOCK mode."""
import os
import time
import numpy as np
import cv2
from PIL import Image, ImageFilter, ImageOps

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
    key = (engine, tuple(modes), use_ref)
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
        pipe.enable_model_cpu_offload()
        if engine == "sdxl":
            pipe.enable_vae_tiling()
    _pipes.clear()  # keep only one pipeline in memory
    _pipes[key] = pipe
    return pipe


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
    if not _sr:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _sr.update(proc=Swin2SRImageProcessor.from_pretrained(SR_MODEL), dev=dev,
                   model=Swin2SRForImageSuperResolution.from_pretrained(SR_MODEL).eval().to(dev))
    proc, model, dev = _sr["proc"], _sr["model"], _sr["dev"]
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
    if engine in _inp:
        return _inp[engine]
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
        pipe.enable_model_cpu_offload()
    _inp.clear(); _pipes.clear()   # one big model in memory at a time
    _inp[engine] = pipe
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
