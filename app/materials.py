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
    "corten":         ("Corten weathering steel", "Metal", "corten", "#9a4a22", "#5a2a14"),
    "zinc_grey":      ("Standing-seam zinc", "Metal", "seam", "#8d9399", "#5e646a"),
    "louvre_black":   ("Black metal louvres", "Metal", "louvre", "#2b2d30", "#0e0f10"),
    "terrazzo":       ("Terrazzo", "Stone", "terrazzo", "#e3dccf", "#8f8479"),
    "slate":          ("Dark slate", "Stone", "slate", "#4a4e54", "#2c2f33"),
    "laterite":       ("Laterite stone", "Stone", "laterite", "#b5603a", "#7e3c22"),
    "fluted_oak":     ("Fluted oak panel", "Wood", "fluted", "#b98b5a", "#7e5a34"),
    "herringbone":    ("Staggered timber planks", "Wood", "herring", "#a97c4e", "#6d4a29"),
    "panel_white":    ("White fibre-cement panels", "Panel", "panel", "#eeeeec", "#c4c4c0"),
    "panel_charcoal": ("Charcoal fibre-cement panels", "Panel", "panel", "#45484d", "#2a2c30"),
    "zellige":        ("Zellige glazed tile", "Tile", "zellige", "#2f6f73", "#1e4a4d"),
    "hex_tile":       ("Hexagon tile", "Tile", "hex", "#d8d2c4", "#a79f90"),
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
    elif kind == "corten":
        rust = _noise(rng, S, 60, 4); streak = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=40)
        img = _mix(a, b, np.clip(rust * 0.7 + streak * 1.6 - 0.2, 0, 1)); img *= (0.9 + 0.2 * fine)[..., None]
    elif kind == "seam":
        img = _mix(a, b, _noise(rng, S, 200, 2) * 0.35); n = 8; w = S // n
        for i in range(n): img[:, i * w:i * w + 2] *= 0.55; img[:, i * w + 2:i * w + 5] *= 1.12
    elif kind == "louvre":
        img = np.zeros((S, S, 3), np.float32); n = 24; h = S // n
        for i in range(n):
            img[i * h:(i + 1) * h] = a * (1.15 - 0.3 * np.linspace(0, 1, h)[:, None, None]); img[i * h + h - 3:(i + 1) * h] = b
    elif kind == "terrazzo":
        img = np.zeros((S, S, 3), np.float32); img[:] = a * (0.97 + 0.05 * fine)[..., None]
        cols = [b, _rgb("#c1704f"), _rgb("#5a6b73"), _rgb("#d9b25a")]
        for _ in range(420):
            cx, cy = rng.integers(0, S, 2); r = int(rng.integers(3, 11)); poly = np.array([(cx + r * np.cos(t) * rng.uniform(.6, 1.2), cy + r * np.sin(t) * rng.uniform(.6, 1.2)) for t in np.linspace(0, 6.28, 7)[:-1]], np.int32)
            cv2.fillPoly(img, [poly], tuple(float(v) for v in cols[int(rng.integers(0, 4))] * rng.uniform(.85, 1.1)))
    elif kind == "slate":
        lay = np.sin(np.arange(S)[:, None] * 0.35 + _noise(rng, S, 30, 2) * 4) * 0.5 + 0.5
        img = _mix(a, b, lay * 0.5 + fine * 0.4)
        for y in range(0, S, S // 8): img[y:y + 2] *= 0.7
    elif kind == "laterite":
        pits = (_noise(rng, S, 10, 2) > 0.62).astype(np.float32); img = _mix(a, b, _noise(rng, S, 40, 4) * 0.8 + fine * 0.2)
        img *= (1 - 0.45 * cv2.GaussianBlur(pits, (0, 0), 2.0))[..., None]
        for y in range(0, S, S // 6): img[y:y + 2] *= 0.6
        for x in range(0, S, S // 4): img[:, x:x + 2] *= 0.75
    elif kind == "fluted":
        n = 28; w = S / n; x = np.arange(S)[None, :]; ph = (x % w) / w
        shade = 0.72 + 0.4 * np.sin(ph * np.pi); grain = np.sin(np.arange(S)[:, None] * 0.04 + _noise(rng, S, 25, 2) * 7) * 0.5 + 0.5
        img = _mix(a, b, grain * 0.5) * np.repeat(shade[..., None], 3, -1)
    elif kind == "herring":
        img = np.zeros((S, S, 3), np.float32); pw, pl = S // 16, S // 4
        for r in range(-1, 20):
            for c in range(-1, 20):
                x0, y0 = c * pw * 2 + (pw if r % 2 else 0), r * pw
                tone = 0.8 + 0.4 * rng.random(); poly = np.array([(x0, y0), (x0 + pl, y0 + pl) if False else (x0 + pw * 2, y0), (x0 + pw * 2, y0 + pw), (x0, y0 + pw)], np.int32)
                cv2.fillPoly(img, [poly], tuple(float(v) for v in _mix(a, b, np.full((1, 1), 0.4 * rng.random(), np.float32))[0, 0] * tone)); cv2.polylines(img, [poly], True, (30, 22, 14), 1)
    elif kind == "panel":
        img = _mix(a, a * 0.97, _noise(rng, S, 120, 2)) * (0.98 + 0.04 * fine)[..., None]; n = 3; w = S // n
        for i in range(n + 1):
            img[max(0, i * w - 2):i * w + 2] = b; img[:, max(0, i * w - 2):i * w + 2] = b
        for i in range(n):
            for j in range(n):
                for y in (i * w + 12, (i + 1) * w - 12):
                    for x in (j * w + 12, (j + 1) * w - 12): cv2.circle(img, (int(x), int(y)), 3, tuple(float(v) for v in b * 0.7), -1)
    elif kind == "zellige":
        n = 8; ts = S // n; img = np.zeros((S, S, 3), np.float32); img[:] = b * 0.7
        for i in range(n):
            for j in range(n):
                var = _mix(a, a * 1.35, np.full((1, 1), rng.random(), np.float32))[0, 0] * rng.uniform(.88, 1.1)
                cv2.rectangle(img, (j * ts + 2, i * ts + 2), ((j + 1) * ts - 2, (i + 1) * ts - 2), tuple(float(v) for v in var), -1)
        img *= (0.9 + 0.2 * _noise(rng, S, 14, 2))[..., None]
    elif kind == "hex":
        img = np.zeros((S, S, 3), np.float32); img[:] = b; r = S / 8; dx, dy = r * 1.732, r * 1.5
        for row in range(-1, 12):
            for col in range(-1, 10):
                cx = col * dx + (dx / 2 if row % 2 else 0); cy = row * dy
                poly = np.array([(cx + (r - 3) * np.cos(np.pi / 6 + k * np.pi / 3), cy + (r - 3) * np.sin(np.pi / 6 + k * np.pi / 3)) for k in range(6)], np.int32)
                cv2.fillPoly(img, [poly], tuple(float(v) for v in a * rng.uniform(.94, 1.05)))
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
