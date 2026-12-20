"""Perspective-correct material paste: the texture is warped onto the four corners of a surface."""
import cv2
import numpy as np
from PIL import Image


def order_quad(pts):
    p = np.array(pts, np.float32).reshape(4, 2)
    s, d = p.sum(1), np.diff(p, axis=1)[:, 0]
    return np.array([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]], np.float32)   # TL, TR, BR, BL


def auto_quad(mask):
    """Best 4-corner outline of the white area: polygon fit of its convex hull, else the rotated bounding box."""
    m = (np.array(mask.convert("L")) > 127).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        raise ValueError("empty mask")
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    per = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.12, 24):
        ap = cv2.approxPolyDP(hull, eps * per, True)
        if len(ap) == 4:
            return order_quad(ap)
    return order_quad(cv2.boxPoints(cv2.minAreaRect(hull)))


def apply_texture_persp(img, mask, tex, quad=None, tiles_across=3.0, keep_shading=0.8, blend=1.0):
    img = img.convert("RGB"); W, H = img.size
    mask = mask.convert("L").resize((W, H))
    q = order_quad(quad) if quad is not None else auto_quad(mask)
    top, bot = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
    lef, rig = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
    cw = 1200; ch = int(np.clip(cw * ((lef + rig) / 2) / max((top + bot) / 2, 1), 200, 4000))
    tex = tex.convert("RGB"); tw = max(16, int(cw / max(tiles_across, 0.5))); th = max(16, int(tex.height * tw / tex.width))
    tile = np.array(tex.resize((tw, th), Image.LANCZOS))
    flat = np.tile(tile, (ch // th + 1, cw // tw + 1, 1))[:ch, :cw]
    M = cv2.getPerspectiveTransform(np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32), q)
    layer = cv2.warpPerspective(flat, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    a = np.array(img).astype(np.float32)
    mk = np.array(mask).astype(np.float32) / 255.0
    if keep_shading > 0:
        lum = cv2.GaussianBlur(a.mean(2), (0, 0), max(2, W / 120))
        ref = max(float((lum * mk).sum() / max(mk.sum(), 1)), 1.0)
        shade = 1 + (np.clip(lum / ref, 0.55, 1.45) - 1) * float(keep_shading)
        layer *= shade[..., None]
    soft = cv2.GaussianBlur(mk, (0, 0), 1.2)[..., None] * max(0.0, min(blend, 1.0))
    out = a * (1 - soft) + np.clip(layer, 0, 255) * soft
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
