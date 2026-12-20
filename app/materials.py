"""Procedural material library: tileable-looking swatches you can paste onto any selected surface.
No downloads, no AI: each material is generated with NumPy/OpenCV so it works offline and is exactly reproducible."""
import cv2
import numpy as np
from PIL import Image

# id -> (label, category, kind, base colour, accent colour)
MATERIALS = {
    "plaster_white":  ("White plaster", "Plaster", "plaster", "#ece8e0", "#d9d4ca"),
    "plaster_beige":  ("Beige plaster", "Plaster", "plaster", "#d8c3a5", "#c6ad8c"),
    "plaster_grey":   ("Grey plaster", "Plaster", "plaster", "#9a9c9f", "#85888c"),
    "plaster_terra":  ("Terracotta plaster", "Plaster", "plaster", "#c1704f", "#a85c3d"),
    "concrete":       ("Board-formed concrete", "Concrete", "concrete", "#9c9a96", "#7f7d79"),
    "concrete_light": ("Light concrete", "Concrete", "concrete", "#bdbab3", "#a3a09a"),
    "brick_red":      ("Red brick", "Brick", "brick", "#a5533c", "#cfc6b8"),
    "brick_white":    ("White-washed brick", "Brick", "brick", "#e4dfd6", "#c9c3b8"),
    "wood_oak":       ("Oak cladding", "Wood", "wood", "#b98b5a", "#8c6238"),
    "wood_walnut":    ("Walnut cladding", "Wood", "wood", "#6b4a32", "#4a3120"),
    "wood_teak":      ("Teak slats", "Wood", "slats", "#a8763f", "#5d3d1e"),
    "stone_grey":     ("Grey stacked stone", "Stone", "stone", "#7d7d80", "#4d4d50"),
    "stone_sand":     ("Sandstone", "Stone", "stone", "#c9a97a", "#8f7650"),
    "travertine":     ("Travertine", "Stone", "travertine", "#d9c7a6", "#bba784"),
    "marble_white":   ("White marble", "Marble", "marble", "#efefee", "#8a8d94"),
    "marble_black":   ("Black marble", "Marble", "marble", "#2a2a2d", "#c8c0a8"),
    "tile_white":     ("White tiles", "Tile", "tile", "#f1f1ef", "#c9c9c6"),
    "tile_dark":      ("Charcoal tiles", "Tile", "tile", "#3b3d42", "#222428"),
    "jaali":          ("Jaali screen (diamond)", "Pattern", "jaali", "#7b7d82", "#2a2c30"),
}


def _rgb(h):
    h = h.lstrip("#"); return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def _noise(rng, size, scale, octaves=3):
    out = np.zeros((size, size), np.float32); amp = 1.0; tot = 0
    for o in range(octaves):
        n = max(2, int(size / (scale / (2 ** o))))
        g = rng.random((n, n)).astype(np.float32)
        out += amp * cv2.resize(g, (size, size), interpolation=cv2.INTER_CUBIC); tot += amp; amp *= 0.5
    return out / tot


def _mix(a, b, t):                       # t: HxW 0..1
    return a[None, None, :] * (1 - t[..., None]) + b[None, None, :] * t[..., None]


def make_material(mid, size=512, seed=7):
    label, cat, kind, c1, c2 = MATERIALS[mid]
    rng = np.random.default_rng(seed); a, b = _rgb(c1), _rgb(c2)
    S = size
    fine = _noise(rng, S, 6, 2)
    if kind == "plaster":
        img = _mix(a, b, _noise(rng, S, 90, 3) * 0.7 + fine * 0.3)
        img *= (0.96 + 0.08 * _noise(rng, S, 3, 1))[..., None]
    elif kind == "concrete":
        img = _mix(a, b, _noise(rng, S, 120, 4))
        pits = (rng.random((S, S)) > 0.9985).astype(np.float32); pits = cv2.GaussianBlur(pits, (0, 0), 1.4) * 6
        img *= (1 - np.clip(pits, 0, 0.5))[..., None]
        for y in range(0, S, S // 4):                       # shuttering seams
            img[y:y + 2] *= 0.82
    elif kind == "brick":
        bh, bw = S // 12, S // 5; img = np.zeros((S, S, 3), np.float32); img[:] = b   # b = mortar
        for r in range(12):
            off = (bw // 2) if r % 2 else 0
            for cx in range(-1, 7):
                x0, y0 = cx * bw + off, r * bh
                tone = 0.82 + 0.3 * rng.random()
                col = a * tone + (rng.random(3).astype(np.float32) - .5) * 14
                img[y0 + 2:y0 + bh - 2, max(0, x0 + 2):max(0, x0 + bw - 2)] = col
        img *= (0.93 + 0.14 * fine)[..., None]
    elif kind in ("wood", "slats"):
        pw = S // (8 if kind == "wood" else 14); img = np.zeros((S, S, 3), np.float32)
        for i in range(S // pw + 1):
            x0 = i * pw; tone = 0.8 + 0.4 * rng.random()
            grain = _noise(rng, S, 3, 1)[:, :pw] * 0.4 + cv2.resize(_noise(rng, S, 60, 2)[:1, :pw].repeat(S, 0), (pw, S)) * 0.2
            g = np.sin((np.arange(S)[:, None] * 0.03) + grain * 9) * 0.5 + 0.5
            seg = _mix(a, b, g * 0.6)[:, :pw] * tone
            img[:, x0:x0 + pw] = seg[:, :S - x0 if x0 + pw > S else pw]
            img[:, x0:x0 + 2] *= 0.35 if kind == "slats" else 0.6
        if kind == "slats":
            img[:, :] *= 0.9
    elif kind == "stone":
        pts = rng.random((60, 2)) * S; yy, xx = np.mgrid[0:S, 0:S]
        d = np.stack([(xx - px) ** 2 + (yy - py) ** 2 for px, py in pts]); idx = d.argmin(0)
        srt = np.sort(d, axis=0); edge = np.sqrt(srt[1]) - np.sqrt(srt[0])
        tone = rng.random(60).astype(np.float32)[idx] * 0.6 + 0.2
        img = _mix(a, a * 0.55 + b * 0.0, tone) * (0.85 + 0.3 * fine)[..., None]
        img = img * np.clip(edge / 7.0, 0.35, 1.0)[..., None]
    elif kind == "travertine":
        bands = np.sin(np.arange(S)[:, None] * 0.09 + _noise(rng, S, 40, 2) * 6) * 0.5 + 0.5
        img = _mix(a, b, bands * 0.7 + fine * 0.3)
        holes = (_noise(rng, S, 7, 1) > 0.93).astype(np.float32); img *= (1 - 0.35 * cv2.GaussianBlur(holes, (0, 0), 1.2))[..., None]
        for y in range(0, S, S // 3):
            img[y:y + 2] *= 0.85
    elif kind == "marble":
        t = _noise(rng, S, 150, 5); v = np.abs(np.sin((np.arange(S)[None, :] * 0.5 + np.arange(S)[:, None]) * 0.012 + t * 12))
        veins = np.clip(1 - v * 6, 0, 1) ** 2
        img = _mix(a, b, veins * 0.8 + fine * 0.08)
    elif kind == "tile":
        n = 4; ts = S // n; img = np.zeros((S, S, 3), np.float32); img[:] = b
        for i in range(n):
            for j in range(n):
                img[i * ts + 3:(i + 1) * ts - 3, j * ts + 3:(j + 1) * ts - 3] = a * (0.97 + 0.06 * rng.random())
        img *= (0.97 + 0.06 * fine)[..., None]
    else:                                                   # jaali: perforated diamond screen
        img = np.zeros((S, S, 3), np.float32); img[:] = a
        n = 8; cell = S / n; yy, xx = np.mgrid[0:S, 0:S]
        u = (xx / cell) % 1.0 - 0.5; v = (yy / cell) % 1.0 - 0.5
        hole = (np.abs(u) + np.abs(v)) < 0.32; hole2 = (np.abs(u - 0.5 + (u > 0) * 1.0) + np.abs(v - 0.5 + (v > 0) * 1.0)) < 0.12
        m = (hole | hole2).astype(np.float32)[..., None]
        img = img * (1 - m) + b * m; img *= (0.96 + 0.06 * fine)[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def catalog():
    return [{"id": k, "label": v[0], "category": v[1]} for k, v in MATERIALS.items()]
