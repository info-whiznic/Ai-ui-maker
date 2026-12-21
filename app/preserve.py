"""Preserve-exactly mode: the building is NOT repainted by the AI.

Every pixel of your model stays; only the environment around it and the light on it change:
  sky swap  ->  sun & ground shadows  ->  glass reflections on detected glass openings  ->  light polish.
No GPU and no diffusion model are involved, so it is fast and cannot invent doors, plates or colours.
`fidelity` reports how much of the building is still pixel-identical to the input."""
import cv2
import numpy as np
from PIL import Image

from . import finish, lights as lights_mod, segment, shadows, sky as skymod, glass as glassmod


_ARCH_CACHE = {}


def _arches_cached(img, strict=0.5):
    """Arch detection is the slow part (seconds) and identical for every look of the same picture: remember the last few."""
    import hashlib
    key = (img.size, hashlib.md5(img.convert("RGB").tobytes()).hexdigest(), round(strict, 2))
    if key not in _ARCH_CACHE:
        if len(_ARCH_CACHE) >= 4:
            _ARCH_CACHE.pop(next(iter(_ARCH_CACHE)))
        boxes, kind = finish.detect_arches(img, return_kind=True, strict=strict)
        if len(boxes) < 3:          # a real arched facade has a row of 3+; one or two matches are usually stairs, roof lines or trim
            boxes, kind = [], None
        _ARCH_CACHE[key] = (boxes, kind)
    return _ARCH_CACHE[key]


def building_mask(img, sky_mask=None):
    """1 = building/ground area (not sky)."""
    sm = sky_mask if sky_mask is not None else segment.auto_sky(img)[0]
    m = np.array(sm.resize(img.size, Image.NEAREST)) < 128
    return cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def fidelity(src, out, mask=None, tol=24):
    """Share (0-100) of building pixels that moved by less than `tol` per channel, and the mean colour shift."""
    a = np.array(src.convert("RGB").resize(out.size, Image.LANCZOS)).astype(np.int16)
    b = np.array(out.convert("RGB")).astype(np.int16)
    m = mask if mask is not None else np.ones(a.shape[:2], bool)
    if m.shape != a.shape[:2]:
        m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(out.size, Image.NEAREST)) > 0
    if m.sum() == 0:
        return 0.0, 0.0
    d = np.abs(a - b).max(2)[m]
    return round(float((d < tol).mean() * 100), 1), round(float(d.mean()), 1)


def preserve(img, look="day", relight=0.35, shadow=True, glass=0.3, polish=0.25, keep_sky=False, lights=0.0, strict=0.5):
    """Returns (image, info dict). `relight` 0 keeps the facade colours untouched, 1 matches the sky's mood fully."""
    img = img.convert("RGB")
    info = {"notes": []}
    sk, frac = segment.auto_sky(img, 5)
    if keep_sky:
        out = img.copy()
    elif frac < 0.01:
        info["notes"].append("No sky found at the top, so the sky was kept. Use the Objects panel (Swap sky) and click the sky.")
        out = img.copy()
    else:
        out = skymod.swap_sky(img, sk, look, None, max(0.0, min(relight, 1.0)))
        info["notes"].append(f"Sky replaced ({skymod.SKIES[look][0]}), facade relit {int(relight * 100)}%.")
    if shadow and frac >= 0.01 and look in shadows.SUN_BY_SKY:
        az, el, soft, st, tint = shadows.SUN_BY_SKY[look]
        out = shadows.apply_sun(out, sk, az, el, soft, st * 0.8, 0.88, 0.35, tint)
        info["notes"].append("Sun and ground shadow added.")
    if glass > 0:
        try:
            boxes, kind = _arches_cached(img, strict)
        except Exception:
            boxes, kind = [], None
        if boxes:
            union = np.zeros(img.size[::-1], np.uint8)
            for m in finish.arch_masks(img, boxes, kind):
                union |= (m > 0).astype(np.uint8)
            out = glassmod.glass_effect(out, Image.fromarray(union * 255), look if look in skymod.SKIES else "day", glass, 0.0, 0.3)
            info["notes"].append(f"Glass reflections on {len(boxes)} arched openings.")
    if lights > 0 and look in ("night", "dusk"):
        try:
            out, ln = lights_mod.apply(out, look, lights, sk if frac >= 0.01 else None, None, src=img)
            info["notes"] += ln
        except Exception:
            pass
    if polish > 0:      # gentle local contrast, nothing is repainted
        a = np.array(out).astype(np.float32)
        blur = cv2.GaussianBlur(a, (0, 0), 6)
        a = np.clip(a + (a - blur) * polish, 0, 255)
        out = Image.fromarray(a.astype(np.uint8))
    bm = building_mask(img, sk if frac >= 0.01 else None) if frac >= 0.01 else None
    same, shift = fidelity(img, out, bm)
    info.update({"fidelity": same, "shift": shift})
    info["notes"].append(f"{same:g}% of the building's pixels are unchanged (average colour shift {shift:g}/255).")
    return out, info


SKY_PROMPT = {
    "day": "photorealistic clear blue sky with soft white cumulus clouds, natural daylight",
    "golden": "photorealistic golden hour sky, warm glowing clouds, low sun, soft orange and blue gradient",
    "dusk": "photorealistic blue hour dusk sky, deep blue to orange horizon, thin clouds",
    "overcast": "photorealistic overcast sky, soft grey layered clouds, diffuse light",
    "night": "photorealistic night sky, deep blue, a few stars, faint city glow at the horizon",
}


def grade_sky(img, sky_mask, look, strength=None):
    """The inpainting model follows the look's colour only weakly (a "golden hour" prompt came back plain blue). Re-colour the sky to
    the look's palette (top -> horizon gradient) and keep the AI's own cloud shapes as light/dark detail on top."""
    strength = {"day": 0.35, "overcast": 0.8}.get(look, 0.92) if strength is None else strength
    W, H = img.size
    m = (np.array(sky_mask.resize((W, H), Image.NEAREST)) > 127) if not isinstance(sky_mask, np.ndarray) else sky_mask.astype(bool)
    if m.sum() < 100 or strength <= 0:
        return img
    a = np.array(img.convert("RGB")).astype(np.float32)
    mf = m.astype(np.float32)
    k = max(15, (min(W, H) // 6) | 1)
    low = np.stack([cv2.GaussianBlur(a[..., c] * mf, (0, 0), k / 3) for c in range(3)], -1)
    wgt = cv2.GaussianBlur(mf, (0, 0), k / 3)[..., None]
    low = low / np.maximum(wgt, 1e-3)
    detail = a - low                                           # cloud shapes: signed light/dark around the local mean
    _, top, hor, _, _, _, _ = skymod.SKIES[look]
    ys = np.where(m.any(1))[0]; y0, y1 = ys.min(), ys.max()
    t = np.clip((np.arange(H, dtype=np.float32) - y0) / max(1, y1 - y0), 0, 1)[:, None, None] ** 0.8
    target = np.array(top, np.float32) * (1 - t) + np.array(hor, np.float32) * t
    target = np.repeat(target, W, axis=1)
    lum = lambda x: x @ np.array([0.299, 0.587, 0.114], np.float32)
    # clouds keep their own brightness pattern but take the look's colour: bright cloud parts glow warm, shadows stay deep
    graded = target + detail * 0.9
    out = a * (1 - strength * mf[..., None]) + graded * (strength * mf[..., None])
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def ai_environment(img, look="day", sky=True, trees=False, engine="sd15", seed=7, progress=None):
    """Preserve mode with AI only OUTSIDE the building: the sky (and optionally tree rows beside the building) are redrawn
    by the inpainting model, then your original building pixels are pasted back on top so they cannot change.
    Needs the inpainting model (GPU recommended). Returns (image, notes)."""
    from . import pipeline
    img = img.convert("RGB"); W, H = img.size
    sk, frac = segment.auto_sky(img, 5)
    notes = []
    base = img
    tree_m = None
    sky_m = np.array(sk.resize((W, H), Image.NEAREST)) > 127
    if sky and frac >= 0.01:
        m = cv2.erode(sky_m.astype(np.uint8), np.ones((5, 5), np.uint8))   # stay 2 px off the building outline
        base = pipeline.inpaint(base, Image.fromarray(m * 255), SKY_PROMPT.get(look, SKY_PROMPT["day"]) + ", seamless, no buildings, no text",
                                "building, house, wall, text, watermark, people, frame", engine, seeds=(seed,), progress=progress, label="sky")[0]
        base = grade_sky(base, m.astype(bool), look)
        notes.append(f"Sky redrawn by AI ({look}) and colour-matched to the look.")
    elif sky:
        notes.append("No sky found at the top, so the sky was kept.")
    if trees:
        x0, x1, y0, y1 = finish.building_box(img, sk)
        m = np.zeros((H, W), np.uint8)
        pad = int(0.02 * W)
        m[int(H * 0.45):int(H * 0.93), :max(0, x0 - pad)] = 1
        m[int(H * 0.45):int(H * 0.93), min(W, x1 + pad):] = 1
        m &= (~sky_m).astype(np.uint8)
        if m.sum() > 400:
            tree_m = m
            base = pipeline.inpaint(base, Image.fromarray(m * 255), "mature green trees and garden shrubs, photorealistic foliage, natural light",
                                    "building, house, wall, text, car, people", engine, seeds=(seed + 1,), progress=progress, label="trees")[0]
            notes.append("Trees redrawn by AI beside the building.")
        else:
            notes.append("No free space beside the building for trees.")
    # paste the building back: everything that is not sky (and not the tree strips) comes from the original
    allowed = cv2.erode(sky_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if tree_m is not None:
        allowed |= (tree_m > 0)
    soft = cv2.GaussianBlur(allowed.astype(np.float32), (0, 0), 1.0)[..., None]
    out = np.array(base.convert("RGB").resize((W, H))).astype(np.float32) * soft + np.array(img).astype(np.float32) * (1 - soft)
    out = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    same, shift = fidelity(img, out, building_mask(img, sk) if frac >= 0.01 else None)
    notes.append(f"{same:g}% of the building's pixels are unchanged (building pasted back from your model).")
    return out, {"notes": notes, "fidelity": same, "shift": shift}
