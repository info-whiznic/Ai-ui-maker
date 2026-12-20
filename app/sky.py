"""Sky & environment swap: replace the sky behind the building and (optionally) relight the building to match.
Procedural skies, no downloads; or supply your own sky photo."""
import cv2
import numpy as np
from PIL import Image, ImageFilter

# style -> (label, top RGB, horizon RGB, cloud strength, cloud RGB, building brightness, building tint RGB)
SKIES = {
    "day":      ("Clear blue day",   (46, 124, 214), (176, 214, 245), 0.55, (255, 255, 255), 1.00, (255, 255, 255)),
    "dusk":     ("Dusk / blue hour", (24, 42, 96),   (240, 150, 110), 0.35, (255, 190, 160), 0.86, (255, 205, 170)),
    "golden":   ("Golden hour",      (96, 140, 200), (255, 196, 120), 0.45, (255, 220, 170), 0.95, (255, 220, 170)),
    "overcast": ("Overcast",         (150, 156, 164), (205, 208, 212), 0.8, (235, 237, 240), 0.92, (225, 230, 238)),
    "night":    ("Night",            (6, 10, 28),    (36, 48, 86),    0.0,  (60, 70, 100),  0.55, (140, 165, 230)),
}


def _noise(rng, w, h, scale, octaves=5):
    out = np.zeros((h, w), np.float32); amp, tot = 1.0, 0.0
    for o in range(octaves):
        gw, gh = max(2, int(scale * 2 ** o)), max(2, int(scale * 2 ** o * h / w))
        out += amp * cv2.resize(rng.random((gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= 0.5
    return out / tot


def make_sky(style, size, seed=3):
    w, h = size; rng = np.random.default_rng(seed)
    _, top, hor, cl, ccol, _, _ = SKIES[style]
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None] ** 0.8
    sky = np.array(top, np.float32) * (1 - t) + np.array(hor, np.float32) * t
    sky = np.repeat(sky, w, axis=1)
    if cl > 0:
        n = _noise(rng, w, h, 3.0, 5); c = np.clip((n - 0.5) * 3.2, 0, 1) * cl
        c *= np.clip(1.15 - t[..., 0], 0.25, 1)
        sky = sky * (1 - c[..., None]) + np.array(ccol, np.float32) * c[..., None]
    if style == "night":
        stars = (rng.random((h, w)) > 0.9993).astype(np.float32)
        stars = cv2.GaussianBlur(stars, (0, 0), 0.9) * 14 * (1 - t[..., 0])
        sky += stars[..., None] * 255
    return Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))


def swap_sky(img, mask, style="day", custom=None, relight=0.6, feather=1.5, seed=3):
    """mask: 'L' white = sky. style from SKIES, or `custom` (a PIL sky photo, cover-fitted)."""
    img = img.convert("RGB"); W, H = img.size
    if custom is not None:
        c = custom.convert("RGB"); s = max(W / c.width, H / c.height)
        c = c.resize((int(c.width * s) + 1, int(c.height * s) + 1), Image.LANCZOS)
        sky = c.crop((0, 0, W, H))
        bright, tint = 1.0, (255, 255, 255)
    else:
        sky = make_sky(style, (W, H), seed); bright, tint = SKIES[style][5], SKIES[style][6]
    m = mask.convert("L").resize((W, H)).filter(ImageFilter.GaussianBlur(feather))
    a = np.array(img).astype(np.float32)
    if relight > 0:
        if custom is not None:                       # tint from the photo's mean colour, keep brightness
            mean = np.array(sky).reshape(-1, 3).mean(0); tint = tuple(mean * 255 / max(mean.max(), 1)); bright = 1.0
        t = np.array(tint, np.float32) / 255.0
        factor = (1 - relight) + relight * (t * bright)
        keep = 1 - np.array(m).astype(np.float32)[..., None] / 255.0
        a = a * (1 + (factor - 1) * keep)
    m3 = np.array(m).astype(np.float32)[..., None] / 255.0
    out = a * (1 - m3) + np.array(sky).astype(np.float32) * m3
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def catalog():
    return [{"id": k, "label": v[0]} for k, v in SKIES.items()]
