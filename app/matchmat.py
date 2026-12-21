"""Suggest the library material that best matches a surface (or a reference photo of a material)."""
import cv2
import numpy as np
from PIL import Image

from . import materials


def describe(img, mask=None):
    """Colour (mean Lab) and texture descriptors of an image region."""
    a = np.array(img.convert("RGB").resize((192, 192)) if mask is None else img.convert("RGB"))
    if mask is not None:
        m = np.array(mask.convert("L").resize(img.size)) > 127
        ys, xs = np.where(m)
        if len(ys) < 50:
            raise ValueError("selection too small")
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        a = cv2.resize(a, (192, 192), interpolation=cv2.INTER_AREA); m = cv2.resize(m.astype(np.uint8), (192, 192), interpolation=cv2.INTER_NEAREST) > 0
    else:
        m = np.ones((192, 192), bool)
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    mean = lab[m].mean(0)
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 3)
    mi = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0     # ignore outlines at the selection border
    if mi.sum() < 400:
        mi = m
    contrast = float(hp[mi].std())                                      # how much fine detail
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (gx * gx)[mi].mean(), (gy * gy)[mi].mean(), (gx * gy)[mi].mean()
    tr = jxx + jyy + 1e-6
    aniso = float(np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / tr)        # 0 = isotropic, 1 = strongly directional (wood, slats)
    edges = float((cv2.Canny(a, 60, 140)[mi] > 0).mean())               # pattern density (brick, tile, stone)
    return {"lab": mean, "contrast": contrast, "aniso": aniso, "edges": edges}


_cache = {}


def _lib(user_dir=None):
    if "d" not in _cache:
        _cache["d"] = {k: describe(materials.make_material(k, 192)) for k in materials.MATERIALS}
    return _cache["d"]


def suggest(target, top=3, color_weight=1.0):
    """target: describe() output. Returns [(material_id, score 0..100, de)] best first. Colour is scored after allowing a tint,
    so only texture decides mostly; the colour term still breaks ties."""
    out = []
    for k, d in _lib().items():
        de = float(np.linalg.norm(target["lab"] - d["lab"]))
        tex = (abs(target["contrast"] - d["contrast"]) / 12.0 + abs(target["aniso"] - d["aniso"]) * 1.2 + abs(target["edges"] - d["edges"]) * 8.0)
        dist = tex + color_weight * de / 40.0
        out.append((k, dist, de))
    out.sort(key=lambda t: t[1])
    return [(k, round(100 * float(np.exp(-dist)), 1), round(de, 1)) for k, dist, de in out[:top]]


def recolor(tex, target_rgb, strength=0.8):
    """Shift the material's mean colour toward target_rgb (keeps its pattern/contrast)."""
    a = cv2.cvtColor(np.array(tex.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    t = cv2.cvtColor(np.array([[target_rgb]], np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    shift = (t - a.reshape(-1, 3).mean(0)) * float(strength)
    a += shift
    return Image.fromarray(cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB))


def adjust(tex, hue=0.0, sat=1.0, bright=1.0, contrast=1.0):
    """Colour-adjust a material: hue turn (-180..180 degrees), saturation, brightness and contrast multipliers."""
    a = np.array(tex.convert("RGB"))
    if abs(hue) > 0.5 or abs(sat - 1) > 0.01:
        h = cv2.cvtColor(a, cv2.COLOR_RGB2HSV).astype(np.float32)
        h[..., 0] = (h[..., 0] + hue / 2.0) % 180; h[..., 1] = np.clip(h[..., 1] * sat, 0, 255)
        a = cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2RGB)
    f = a.astype(np.float32)
    if abs(contrast - 1) > 0.01: f = (f - f.mean()) * contrast + f.mean()
    f *= bright
    return Image.fromarray(np.clip(f, 0, 255).astype(np.uint8))
