"""Preserve-exactly mode: the building is NOT repainted by the AI.

Every pixel of your model stays; only the environment around it and the light on it change:
  sky swap  ->  sun & ground shadows  ->  glass reflections on detected glass openings  ->  light polish.
No GPU and no diffusion model are involved, so it is fast and cannot invent doors, plates or colours.
`fidelity` reports how much of the building is still pixel-identical to the input."""
import cv2
import numpy as np
from PIL import Image

from . import finish, segment, shadows, sky as skymod, glass as glassmod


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


def preserve(img, look="day", relight=0.35, shadow=True, glass=0.3, polish=0.25):
    """Returns (image, info dict). `relight` 0 keeps the facade colours untouched, 1 matches the sky's mood fully."""
    img = img.convert("RGB")
    info = {"notes": []}
    sk, frac = segment.auto_sky(img, 5)
    if frac < 0.01:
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
            boxes, kind = finish.detect_arches(img, return_kind=True)
        except Exception:
            boxes, kind = [], None
        if boxes:
            union = np.zeros(img.size[::-1], np.uint8)
            for m in finish.arch_masks(img, boxes, kind):
                union |= (m > 0).astype(np.uint8)
            out = glassmod.glass_effect(out, Image.fromarray(union * 255), look if look in skymod.SKIES else "day", glass, 0.0, 0.3)
            info["notes"].append(f"Glass reflections on {len(boxes)} arched openings.")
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
