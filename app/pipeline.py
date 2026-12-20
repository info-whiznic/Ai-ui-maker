"""ControlNet + Stable Diffusion wrapper (canny and/or depth) with a CPU-free MOCK mode."""
import os
import numpy as np
import cv2
from PIL import Image, ImageOps

MOCK = os.getenv("MOCK", "0") == "1"
ENGINES = {
    "sd15": {
        "label": "Stable Diffusion 1.5 (fast, 6-8GB VRAM)",
        "base": os.getenv("BASE_MODEL", "SG161222/Realistic_Vision_V5.1_noVAE"),
        "canny": os.getenv("CANNY_MODEL", "lllyasviel/control_v11p_sd15_canny"),
        "depth": os.getenv("DEPTH_MODEL", "lllyasviel/control_v11f1p_sd15_depth"),
        "size": 768, "steps": 28, "guidance": 7.5,
    },
    "sdxl": {
        "label": "SDXL (better realism, 12GB+ VRAM)",
        "base": os.getenv("SDXL_BASE_MODEL", "SG161222/RealVisXL_V4.0"),
        "canny": os.getenv("SDXL_CANNY_MODEL", "diffusers/controlnet-canny-sdxl-1.0"),
        "depth": os.getenv("SDXL_DEPTH_MODEL", "diffusers/controlnet-depth-sdxl-1.0-small"),
        "vae": os.getenv("SDXL_VAE", "madebyollin/sdxl-vae-fp16-fix"),
        "size": 1024, "steps": 30, "guidance": 6.0,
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
    d = np.array(_depth_estimator(img)["depth"])
    d = (255 * (d - d.min()) / (d.max() - d.min() + 1e-6)).astype(np.uint8)
    return Image.fromarray(np.stack([d] * 3, -1))


def _get_pipe(engine, modes):
    key = (engine, tuple(modes))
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
    if cuda:
        pipe.enable_model_cpu_offload()
        if engine == "sdxl":
            pipe.enable_vae_tiling()
    _pipes.clear()  # keep only one pipeline in memory
    _pipes[key] = pipe
    return pipe


def generate(src: Image.Image, prompt: str, negative: str, modes, n: int, seeds,
             steps=None, guidance=None, control_scale=1.0, engine="sd15"):
    """Return (control_maps, images, seeds_used)."""
    cfg = ENGINES[engine]
    steps = steps or cfg["steps"]
    guidance = guidance or cfg["guidance"]
    src = fit(src, cfg["size"])
    maps = {}
    if "canny" in modes:
        maps["canny"] = canny_map(src)
    if "depth" in modes:
        maps["depth"] = depth_map(src)

    if MOCK:  # tint the edge/depth map so the UI flow can be tested without a GPU
        out = []
        for i, s in enumerate(seeds):
            base = ImageOps.colorize(ImageOps.grayscale(src), "#1b2a49", "#f4d9a8")
            out.append(Image.blend(src, base, 0.35 + 0.1 * (i % 3)))
        return maps, out, seeds

    import torch
    pipe = _get_pipe(engine, modes)
    ctrl = [maps[m] for m in modes]
    multi = len(ctrl) > 1
    images = []
    for sd in seeds:  # one image per seed: reproducible and low-VRAM friendly
        r = pipe(prompt=prompt, negative_prompt=negative,
                 image=ctrl if multi else ctrl[0],
                 num_inference_steps=steps, guidance_scale=guidance,
                 controlnet_conditioning_scale=[control_scale] * len(ctrl) if multi else control_scale,
                 generator=torch.Generator("cpu").manual_seed(int(sd)))
        images.append(r.images[0])
    return maps, images, seeds
