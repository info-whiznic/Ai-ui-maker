"""Soften the border of a pasted material: feathered edge plus a thin contact-shadow band just inside it."""
import cv2
import numpy as np
from PIL import Image


def edge_blend(before, after, mask, feather=2.0, occlusion=0.0):
    """before/after: same-size images (after = result of the paste). mask: 'L' area that was edited."""
    before = before.convert("RGB"); after = after.convert("RGB").resize(before.size)
    W, H = before.size
    m = np.array(mask.convert("L").resize((W, H))).astype(np.float32) / 255.0
    f = float(max(feather, 0.0))
    alpha = cv2.GaussianBlur(m, (0, 0), f) if f > 0.3 else m
    b, a = np.array(before).astype(np.float32), np.array(after).astype(np.float32)
    out = b * (1 - alpha[..., None]) + a * alpha[..., None]
    if occlusion > 0:
        r = max(2.0, f * 2 + 2)
        inner = cv2.GaussianBlur(cv2.erode((m > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(max(1, r // 2))).astype(np.float32), (0, 0), r / 2)
        band = np.clip(alpha - inner, 0, 1)                       # strongest right at the border, inside the pasted area
        out *= (1 - float(occlusion) * 0.4 * band)[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
