"""Depth-based lighting: normals from a depth map, then a directional light + ambient occlusion-ish shading."""
import cv2
import numpy as np
from PIL import Image


def normals_from_depth(depth, strength=2.0):
    """depth: HxW float, larger = nearer. Returns HxWx3 unit normals (x right, y down, z toward the viewer)."""
    d = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), max(2.0, depth.shape[1] / 90))   # 8-bit depth has steps: smooth them out
    d = d / max(float(d.max() - d.min()), 1e-6) * min(depth.shape)     # scale so slopes are comparable across sizes
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    n = np.dstack([-gx * strength, -gy * strength, np.ones_like(d)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def relight(img, depth, azimuth=35, elevation=45, strength=0.6, ambient=0.55, tint=(255, 248, 235), sky_mask=None, ao=0.3):
    """Shade faces by their angle to the sun. azimuth -90..90 (+ = light from the right), elevation 3..85 deg.
    Flat faces keep their brightness; faces turned toward the sun brighten, away darken. sky_mask pixels are left alone."""
    img = img.convert("RGB"); W, H = img.size
    dep = cv2.GaussianBlur(np.array(depth.convert("L").resize((W, H))).astype(np.float32), (0, 0), max(2.0, W / 120))
    n = normals_from_depth(dep)
    az, el = np.radians(azimuth), np.radians(np.clip(elevation, 3, 85))
    L = np.array([np.sin(az) * np.cos(el), -np.sin(el), np.cos(az) * np.cos(el)], np.float32)     # y down: light comes from above
    L /= np.linalg.norm(L)
    lam = np.clip((n * L).sum(2), 0, 1)
    flat = float(np.clip(L[2], 0, 1))                                            # a flat, front-facing wall (normal = +z)
    shade = (ambient + (1 - ambient) * lam) / (ambient + (1 - ambient) * flat + 1e-6)
    shade = 1 + (shade - 1) * float(strength)
    if ao > 0:                                                                   # darken creases: depth lower than its neighbourhood
        local = cv2.GaussianBlur(dep, (0, 0), max(4, W / 40))
        crease = np.clip((local - dep) / 30.0, 0, 1)
        shade *= 1 - ao * crease * strength
    warm = np.array(tint, np.float32) / 255
    a = np.array(img).astype(np.float32)
    out = a * shade[..., None] * (1 - 0.15 * strength + 0.15 * strength * warm[None, None, :])
    if sky_mask is not None:
        sk = np.array(sky_mask.convert("L").resize((W, H))).astype(np.float32)[..., None] / 255
        out = out * (1 - sk) + a * sk
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
