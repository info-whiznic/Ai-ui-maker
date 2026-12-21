"""Protected areas: parts of YOUR model that every render must keep (name plate, gate, trim colour, brick strips).
Painted once per model; applied automatically after each AI render.
  exact  : the original's detail (text, lattice) is put back, in the render's own light and tone
  colour : the original's colours are put back inside the area, the render keeps its own detail"""
import cv2
import numpy as np
from PIL import Image, ImageFilter

from . import finish

KINDS = ("exact", "colour")


def _path(out_dir, sid, kind):
    return out_dir / f"{sid}_protect_{kind}.png"


def save(out_dir, sid, kind, mask, append=True):
    if kind not in KINDS:
        raise ValueError("kind must be exact or colour")
    m = np.array(mask.convert("L")) > 127
    if m.sum() < 20:
        raise ValueError("Paint the area first.")
    f = _path(out_dir, sid, kind)
    if append and f.is_file():
        old = Image.open(f).convert("L").resize(mask.size, Image.NEAREST)
        m |= np.array(old) > 127
    Image.fromarray(m.astype(np.uint8) * 255).save(f)


def load(out_dir, sid):
    res = {}
    for k in KINDS:
        f = _path(out_dir, sid, k)
        if f.is_file():
            res[k] = Image.open(f).convert("L")
    return res


def clear(out_dir, sid, kind=None):
    for k in (KINDS if not kind else (kind,)):
        _path(out_dir, sid, k).unlink(missing_ok=True)


def restore_tone(out, src, mask, feather=2):
    """Original detail back inside the mask, but lit like the render around it."""
    out = out.convert("RGB"); W, H = out.size
    s = np.array(src.convert("RGB").resize((W, H), Image.LANCZOS))
    m0 = np.array(mask.convert("L").resize((W, H), Image.BILINEAR)) > 127
    if m0.sum() < 20:
        return out
    k = max(5, W // 40)
    ring = cv2.dilate(m0.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    ring &= ~m0
    lo = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2LAB).astype(np.float32)
    ls = cv2.cvtColor(s, cv2.COLOR_RGB2LAB).astype(np.float32)
    res = lo.copy()
    n, lbl = cv2.connectedComponents(m0.astype(np.uint8))
    for c in range(1, n):
        reg = lbl == c
        # tone of what the render drew in this area (e.g. dark wood): keep that tone, add the original's structure
        mo, ms_ = lo[reg][:, 0].mean(), ls[reg][:, 0].mean()
        new = ls.copy()
        new[..., 0] = np.clip(mo + (ls[..., 0] - ms_) * 0.85, 0, 255)
        new[..., 1:] = 0.3 * ls[..., 1:] + 0.7 * lo[reg][:, 1:].mean(0)
        res[reg] = new[reg]
    res = np.clip(res, 0, 255).astype(np.uint8)
    full = Image.fromarray(cv2.cvtColor(res, cv2.COLOR_LAB2RGB))
    soft = Image.fromarray(m0.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(full, out, soft)


def colour_in_mask(out, src, mask, strength=1.0):
    locked = finish.colour_lock(out, src, strength, sky_mask=Image.new("L", out.size, 0))
    soft = mask.convert("L").resize(out.size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(2))
    return Image.composite(locked, out.convert("RGB"), soft)


def apply(out, src, masks):
    """Apply every saved protected area. Returns (image, number of kinds applied)."""
    n = 0
    if "colour" in masks:
        out = colour_in_mask(out, src, masks["colour"]); n += 1
    if "exact" in masks:
        out = restore_tone(out, src, masks["exact"]); n += 1
    return out, n
