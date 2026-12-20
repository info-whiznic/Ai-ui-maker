"""Glass reflections and warm interior glow for selected window areas (no AI)."""
import cv2
import numpy as np
from PIL import Image
from .sky import make_sky


def glass_effect(img, mask, style="day", reflect=0.4, glow=0.0, bloom=0.5, seed=5, env="sky", horizon=0.55, room=False):
    img = img.convert("RGB"); W, H = img.size
    mk = cv2.GaussianBlur(np.array(mask.convert("L").resize((W, H))).astype(np.float32) / 255.0, (0, 0), 1.0)[..., None]
    a = np.array(img).astype(np.float32)
    out = a.copy()
    if reflect > 0:
        sky = np.array(make_sky(style, (W, H), seed)).astype(np.float32)
        if env == "scene":
            # surroundings: sky above the horizon, the render's own street/ground strip (mirrored, darker) below it
            hy = int(np.clip(horizon, 0.3, 0.8) * H)
            strip = a[int(H * 0.86):int(H * 0.97)]
            ground = cv2.resize(strip[::-1], (W, H - hy), interpolation=cv2.INTER_AREA) * 0.8
            sky[hy:] = ground
        sky = cv2.GaussianBlur(sky, (0, 0), 6)
        if env == "scene":                                                       # each pane sees a slightly different slice
            n0, lbl0 = cv2.connectedComponents((mk[..., 0] > 0.5).astype(np.uint8), connectivity=8)
            rr = np.random.default_rng(seed + 1); shifted = sky.copy()
            for i in range(1, n0):
                sel = lbl0 == i
                shifted[sel] = np.roll(sky, int(rr.integers(-W // 8, W // 8)), axis=1)[sel]
            sky = shifted
        grad = np.linspace(0.75, 1.15, H, dtype=np.float32)[:, None, None]       # brighter toward the horizon
        refl = sky * grad
        keep = 0.45                                                                # keep some of the original pane (frames, depth)
        mixed = a * keep + refl * (1 - keep)
        out = out * (1 - mk * reflect) + mixed * mk * reflect
    if glow > 0:
        n, lbl = cv2.connectedComponents((mk[..., 0] > 0.5).astype(np.uint8), connectivity=8)
        rng = np.random.default_rng(seed)
        lit = np.zeros((H, W), np.float32)
        for i in range(1, n):
            lit[lbl == i] = 0.55 + 0.45 * rng.random()                              # each pane lit a little differently
        yy = np.linspace(1.0, 0.7, H, dtype=np.float32)[:, None]
        warm = np.array([255, 196, 120], np.float32)
        layer = (lit * yy)[..., None] * warm
        if room:                                                                    # a hint of an interior behind each pane
            for i in range(1, n):
                ys, xs = np.where(lbl == i)
                if len(ys) < 30:
                    continue
                x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                pw, ph = x1 - x0, y1 - y0
                v = np.zeros((ph, pw, 3), np.float32)
                vy = np.linspace(0, 1, ph, dtype=np.float32)[:, None, None]
                v[:] = np.array([255, 214, 160], np.float32) * (1.0 - 0.45 * vy)           # lit ceiling/wall fading to a darker floor
                v[: max(2, ph // 8)] *= 1.25                                                # ceiling light band
                inset = 0.12 + 0.12 * rng.random()
                bx0, bx1 = int(pw * inset), int(pw * (1 - inset)); by0, by1 = int(ph * 0.18), int(ph * 0.78)
                v[by0:by1, bx0:bx1] *= 0.82                                                 # back wall, slightly darker
                v[by1:, :] *= 0.6                                                           # floor
                lx, ly = int(pw * (0.25 + 0.5 * rng.random())), int(ph * 0.3)
                cv2.circle(v, (lx, ly), max(2, pw // 7), (255, 240, 210), -1)               # a lamp
                v = cv2.GaussianBlur(v, (0, 0), max(1.0, pw / 40))
                sel = (lbl[y0:y1, x0:x1] == i)
                sub = layer[y0:y1, x0:x1]; sub[sel] = v[sel] * lit[y0:y1, x0:x1][sel][:, None]
        g = (mk * glow)
        out = out * (1 - g) + (out * 0.25 + layer * 0.95) * g
        if bloom > 0:
            halo = cv2.GaussianBlur((lit * yy)[..., None] * warm * np.float32(1.0), (0, 0), max(3, W / 90)) * (1 - mk) * glow * bloom * 0.6
            out = 255 - (255 - np.clip(out, 0, 255)) * (255 - np.clip(halo, 0, 255)) / 255      # screen blend
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
