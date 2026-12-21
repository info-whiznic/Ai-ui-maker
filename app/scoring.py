"""Match scores for a finished render.

structure: how well the input model's edge layout survives in the output (0-100).
    Typical: ~100 = identical layout, 55-70 = good render, <35 = geometry has drifted.
    Canny edges of both images; F1 with a small pixel tolerance, measured only around the building
    (area near the input's edges) so trees/sky/texture elsewhere are not punished.
color: how close the output's colours are to a target (0-100): each region's own reference photo
    (inside its painted mask), else the global reference photo. None when no reference is used.
"""
import cv2
import numpy as np
from PIL import Image


def _edges(img: Image.Image, size):
    g = cv2.cvtColor(np.array(img.convert("RGB").resize(size, Image.LANCZOS)), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.5), 80, 180) > 0


def _dil(m, px):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def structure_score(src: Image.Image, out: Image.Image, tol=2, area=12) -> float:
    size = out.size
    e_in, e_out = _edges(src, size), _edges(out, size)
    if e_in.sum() == 0 or e_out.sum() == 0:
        return 0.0
    region = _dil(e_in, area)
    recall = (e_in & _dil(e_out, tol)).sum() / e_in.sum()
    eo = e_out & region
    precision = (eo & _dil(e_in, tol)).sum() / max(eo.sum(), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return round(float(100 * f1), 1)


def layout_score(src: Image.Image, out: Image.Image) -> float:
    """Where the big shapes sit (0-100). Unlike `structure`, it ignores fine texture and tolerates small shifts, so a
    re-textured building (brick -> white) still scores high as long as walls, openings and roofline are in place."""
    size = (256, int(256 * out.size[1] / out.size[0]))
    def grid(im):
        g = cv2.cvtColor(np.array(im.convert("RGB").resize(size, Image.LANCZOS)), cv2.COLOR_RGB2GRAY)
        e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 2.0), 40, 110) > 0
        return e
    a, b = grid(src), grid(out)
    if a.sum() == 0 or b.sum() == 0:
        return 0.0
    tol = 6
    recall = (a & _dil(b, tol)).sum() / a.sum()
    precision = (b & _dil(a, tol)).sum() / b.sum()
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return round(float(100 * min(1.0, f1 * 1.15)), 1)


def _palette(rgb_pixels, k=5):
    """Dominant colours in Lab with their weights."""
    px = rgb_pixels.reshape(-1, 3)
    if len(px) > 6000:
        px = px[np.random.default_rng(0).choice(len(px), 6000, replace=False)]
    lab = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    k = min(k, len(lab))
    if k < 1:
        return None, None
    _, lbl, cen = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                             cv2.KMEANS_PP_CENTERS)
    w = np.bincount(lbl.ravel(), minlength=k) / len(lbl)
    cen = cen * np.array([100 / 255, 1, 1], dtype=np.float32)  # OpenCV 8-bit Lab -> real L*; a,b offset is shared
    return cen, w


def _delta_e(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def palette_score(target_rgb: np.ndarray, out_rgb: np.ndarray) -> float:
    """Weighted distance from each target colour to its nearest output colour: dE 0 -> 100, dE 50+ -> 0."""
    tc, tw = _palette(target_rgb)
    oc, _ = _palette(out_rgb)
    if tc is None or oc is None:
        return 0.0
    de = (_delta_e(tc, oc).min(1) * tw).sum()
    return round(float(max(0.0, 100 - de * 2)), 1)


def color_score(out: Image.Image, reference=None, regions=None):
    """Returns (score or None, detail list)."""
    out = out.convert("RGB")
    out.thumbnail((256, 256))   # same scale as the 128px reference palettes
    o = np.array(out)
    detail = []
    if regions:
        for i, r in enumerate(regions, 1):
            m = np.array(r["mask"].convert("L").resize(out.size, Image.LANCZOS)) > 127
            if m.sum() < 50:
                continue
            ref = np.array(r["ref"].convert("RGB").resize((128, 128)))
            detail.append({"area": i, "score": palette_score(ref, o[m])})
    elif reference is not None:
        detail.append({"area": 0, "score": palette_score(np.array(reference.convert("RGB").resize((128, 128))), o)})
    if not detail:
        return None, []
    return round(float(sum(d["score"] for d in detail) / len(detail)), 1), detail
