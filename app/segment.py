"""Click-to-select surfaces: colour-similarity region growing that stops at strong edges.
Works best on flat-shaded model screenshots (SketchUp etc.); also usable on renders with a higher tolerance."""
import cv2
import numpy as np
from PIL import Image

MAX_SIDE = 1400          # work at this size for speed, then scale the mask back up
_cache = {}              # small LRU of the per-image preprocessing (Lab + edges)


def _prep(key, img: Image.Image):
    if key in _cache:
        _cache[key] = _cache.pop(key)           # mark as recently used
        return _cache[key]
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    small = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    smooth = cv2.medianBlur(small, 5)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.0), 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8)) > 0
    _cache[key] = (lab, edges, s)
    while len(_cache) > 4:
        _cache.pop(next(iter(_cache)))
    return _cache[key]


def select_surface(img: Image.Image, x: float, y: float, tol: float = 14.0, bridge: int = 5,
                   contiguous: bool = True, key=None):
    """x, y are 0..1 fractions of the image. Returns (mask 'L' at the original size, selected fraction 0..1).
    bridge: pixels of thin outline/window-bar to merge across (0 = stop at every outline, using edge detection).
    contiguous: False selects every area of a similar colour in the whole image (e.g. all wall facets)."""
    W, H = img.size
    lab, edges, s = _prep(key or id(img), img)
    h, w = lab.shape[:2]
    cx, cy = int(min(max(x, 0), 1) * (w - 1)), int(min(max(y, 0), 1) * (h - 1))
    r = 2
    patch = lab[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1].reshape(-1, 3)
    seed = np.median(patch, axis=0)
    d = lab - seed
    dist = np.sqrt(0.5 * d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)   # lightness counts less: shaded faces stay selected
    sel = dist < float(tol)
    if bridge <= 0:
        sel &= ~edges                                           # stop at every outline
    else:
        k = int(bridge) * 2 + 1
        sel = cv2.morphologyEx(sel.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    if contiguous:
        n, lbl = cv2.connectedComponents(sel.astype(np.uint8), connectivity=4)
        if not sel[cy, cx]:                                     # click landed on an outline: use the nearest selectable pixel
            ys, xs = np.where(sel[max(cy - 4, 0):cy + 5, max(cx - 4, 0):cx + 5])
            if len(xs) == 0:
                return Image.new("L", (W, H), 0), 0.0
            k = np.argmin((xs - 4) ** 2 + (ys - 4) ** 2)
            cx, cy = max(cx - 4, 0) + xs[k], max(cy - 4, 0) + ys[k]
        sel = lbl == lbl[cy, cx]
    m = sel.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))        # fill speckle and thin gaps
    # drop specks smaller than 0.02% of the image
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= max(12, 0.0002 * h * w):
            keep[lbl == i] = 255
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))                          # cover the outline pixels at the border
    out = Image.fromarray(keep).resize((W, H), Image.NEAREST)
    return out, float((keep > 0).mean())


def auto_sky(img: Image.Image, tol: int = 5):
    """Find the sky: the smooth region connected to the top edge (works on gradients, since colour is
    compared with the neighbouring pixel, not with one fixed colour). Returns (mask 'L', fraction)."""
    w0, h0 = img.size
    s = min(1.0, 900 / max(w0, h0))
    small = img.convert("RGB").resize((max(8, int(w0 * s)), max(8, int(h0 * s))), Image.BILINEAR) if s < 1 else img.convert("RGB")
    a = cv2.GaussianBlur(np.array(small), (0, 0), 1.2)
    h, w = a.shape[:2]
    out = np.zeros((h, w), np.uint8)
    # outlines are barriers: pale skies next to white walls would otherwise merge with them
    edges = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 25, 70)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0
    for sx in np.linspace(0.05, 0.95, 7):                       # seeds along the top edge
        seed = (int(sx * (w - 1)), 1)
        if out[seed[1], seed[0]] or edges[seed[1], seed[0]]:
            continue
        m = np.zeros((h + 2, w + 2), np.uint8)
        m[1:-1, 1:-1][edges] = 1                                # barrier value 1
        cv2.floodFill(a.copy(), m, seed, (0, 0, 0), (tol,) * 3, (tol,) * 3, 4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8))
        out |= (m[1:-1, 1:-1] == 2).astype(np.uint8) * 255
    # reject anything whose colour differs from the sky seen at the image sides on the same row (roofs, walls)
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    edge_cols = np.r_[0:max(2, w // 25), w - max(2, w // 25):w]
    ref = np.zeros((h, 3), np.float32); have = np.zeros(h, bool)
    for y in range(h):
        cols = edge_cols[out[y, edge_cols] > 0]
        if len(cols):
            ref[y] = np.median(lab[y, cols], axis=0); have[y] = True
    if have.any():
        idx = np.where(have)[0]
        for c in range(3):
            ref[:, c] = np.interp(np.arange(h), idx, ref[idx, c])
        d = np.sqrt(((lab - ref[:, None, :]) ** 2).sum(-1))
        out = (out > 0) & (d < 16)
        out = out.astype(np.uint8) * 255
        # keep only what is still connected to the top edge
        n, lbl = cv2.connectedComponents((out > 0).astype(np.uint8), connectivity=4)
        keep = np.unique(lbl[0][lbl[0] > 0])
        out = (np.isin(lbl, keep) * 255).astype(np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = cv2.dilate(out, np.ones((3, 3), np.uint8))
    frac = float((out > 0).mean())
    return Image.fromarray(out).resize((w0, h0), Image.NEAREST), frac


def select_by_id(idimg: Image.Image, x: float, y: float, hue_tol: float = 2.0):
    """SketchUp ID pass: every material was painted a different saturated hue. Selecting by hue ignores the
    light/shadow shading SketchUp still applies to the flat colours. Returns (mask 'L' at the ID image size, fraction)."""
    a = np.array(idimg.convert("RGB")); h, w = a.shape[:2]
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    px, py = min(w - 1, max(0, int(x * w))), min(h - 1, max(0, int(y * h)))
    if hsv[py, px, 1] < 90 or hsv[py, px, 2] < 40:
        return Image.new("L", (w, h), 0), 0.0              # clicked background / outline / unpainted
    hh = hsv[..., 0].astype(np.int16); d = np.abs(hh - int(hsv[py, px, 0])); d = np.minimum(d, 180 - d)
    sel = (d <= hue_tol) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 40)
    sel = cv2.morphologyEx(sel.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return Image.fromarray(sel * 255), float(sel.mean())


_sam = {}


def select_sam(img: Image.Image, x: float, y: float):
    """Optional AI segmenter (Segment Anything, point prompt). Downloads facebook/sam-vit-base on first use (~375 MB)."""
    import torch
    from transformers import SamModel, SamProcessor
    if "m" not in _sam:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _sam["m"] = SamModel.from_pretrained("facebook/sam-vit-base").to(dev).eval()
        _sam["p"] = SamProcessor.from_pretrained("facebook/sam-vit-base"); _sam["d"] = dev
    w, h = img.size
    inp = _sam["p"](img.convert("RGB"), input_points=[[[x * w, y * h]]], return_tensors="pt").to(_sam["d"])
    with torch.no_grad():
        out = _sam["m"](**inp)
    masks = _sam["p"].image_processor.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][0]
    best = int(out.iou_scores.cpu()[0, 0].argmax())
    m = masks[best].numpy().astype(np.uint8) * 255
    return Image.fromarray(m), float((m > 0).mean())
