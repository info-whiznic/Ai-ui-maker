"""Evening and night lighting for Preserve mode: windows glow from inside, the glow spills a little on the wall around them, and lamps
that are already in the picture bloom. No AI; the building's shape is not touched."""
import cv2
import numpy as np
from PIL import Image

from . import glass as glassmod

WARM = np.array([255, 196, 120], np.float32)


def window_mask(img, sky_mask=None, arch_union=None):
    """Panes that look like glass: neutral-to-bluish, medium-dark, solid blocks of a sensible size, not sky. Returns bool (H, W)."""
    a = np.array(img.convert("RGB")); H, W = a.shape[:2]
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    lum = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    r, b = a[..., 0].astype(int), a[..., 2].astype(int)
    m = (hsv[..., 1] < 70) & (lum > 25) & (lum < 135) & (b >= r - 6)
    if sky_mask is not None:
        sm = np.array(sky_mask.resize((W, H), Image.NEAREST)) > 127
        m &= ~cv2.dilate(sm.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros((H, W), bool)
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if ar < 0.0004 * H * W or ar > 0.12 * H * W or w > 0.6 * W:
            continue
        if ar / float(w * h) < 0.65:             # glass panes fill their box; walls with holes and shadows do not
            continue
        out |= lbl == i
    if arch_union is not None:
        out |= arch_union.astype(bool)
    return out


def lamp_points(img, sky_mask=None):
    """Small, very bright, warm blobs already in the picture (downlights, wall lamps)."""
    a = np.array(img.convert("RGB")).astype(np.float32); H, W = a.shape[:2]
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    m = (lum > 235) & (a[..., 0] >= a[..., 2] - 5)
    if sky_mask is not None:
        m &= ~(np.array(sky_mask.resize((W, H), Image.NEAREST)) > 127)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    pts = []
    for i in range(1, n):
        if 4 <= st[i][4] <= 0.0008 * H * W:
            pts.append((float(cen[i][0]), float(cen[i][1])))
    return pts[:60]


def apply(img, look, strength=0.8, sky_mask=None, arch_union=None, src=None):
    """Windows glow + wall spill + lamp bloom. Returns (image, notes). Only for dusk and night looks."""
    notes = []
    if strength <= 0 or look not in ("night", "dusk"):
        return img, notes
    k = strength * (1.0 if look == "night" else 0.6)
    src = src if src is not None else img                      # find panes and lamps in the ORIGINAL colours, light the relit picture
    wm = window_mask(src, sky_mask, arch_union)
    out = img
    if wm.sum() > 200:
        out = glassmod.glass_effect(out, Image.fromarray(wm.astype(np.uint8) * 255), look, 0.15, min(1.0, 0.95 * k), 0.9, room=True)
        n = cv2.connectedComponents(wm.astype(np.uint8), connectivity=8)[0] - 1
        notes.append(f"Windows lit from inside ({n} panes).")
        # spill: a soft warm wash on the wall just outside the glass
        a = np.array(out).astype(np.float32); H, W = a.shape[:2]
        halo = cv2.GaussianBlur(wm.astype(np.float32), (0, 0), max(6, W / 55)) * (~wm)
        a += halo[..., None] * WARM * 0.22 * k
        out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    pts = lamp_points(src, sky_mask)
    if pts:
        a = np.array(out).astype(np.float32); H, W = a.shape[:2]
        from . import finish
        a += finish._glow((H, W), pts, max(6, W / 80), (255, 214, 150), 0.6 * k)
        out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        notes.append(f"{len(pts)} lamps given a soft glow.")
    return out, notes
