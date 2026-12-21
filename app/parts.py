"""Suggest the parts people want kept exactly: the main gate and the name plate.
Windows slid over the ground-floor band are scored with CLIP (a small image+text model, MIT licence, runs on CPU in seconds)
against 'gate', 'name plate' and 'something else' descriptions. The result is a suggestion the user confirms and can repaint."""
import numpy as np
from PIL import Image

from . import finish, segment

MODEL = "openai/clip-vit-base-patch32"
LABELS = {
    "gate": ["a photo of a main entrance gate of a house", "a photo of a large metal gate with a pattern"],
    "plate": ["a photo of a house name plate with lettering", "a photo of a small sign with written text on a wall"],
    "other": ["a photo of a plain wall", "a photo of a window", "a photo of plants and a garden", "a photo of a balcony",
              "a photo of the ground and steps", "a photo of a car", "a photo of a column", "a photo of a tree"],
}
MIN_SCORE = 0.6
_clip = {}


def _load():
    if not _clip:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = CLIPModel.from_pretrained(MODEL).eval().to(dev); p = CLIPProcessor.from_pretrained(MODEL)
        names = [l for k in LABELS for l in LABELS[k]]
        with torch.no_grad():
            t = m.get_text_features(**p(text=names, return_tensors="pt", padding=True).to(dev))
            t = getattr(t, "pooler_output", t); t = t / t.norm(dim=-1, keepdim=True)
        _clip.update(m=m, p=p, t=t, dev=dev, kinds=[k for k in LABELS for _ in LABELS[k]])
    return _clip


def _band(img, sk):
    x0, x1, yt, yb = finish.building_box(img, sk)
    g = np.array(img.convert("L")).mean(1)
    while yb > yt + 40 and g[yb - 1] < 30:          # a black strip under the picture is not the building
        yb -= 1
    return x0, x1, int(yt + 0.58 * (yb - yt)), yb


def windows(x0, x1, y0, y1, limit=420):
    bw = x1 - x0; out = []
    for step in (0.75, 1.0, 1.4):
        out = []
        for ww in (0.07, 0.12, 0.18, 0.28):
            for ar in (0.5, 1.0, 2.0, 3.5):                 # height = width / ar
                cw = int(ww * bw); ch = int(cw / ar)
                if ch < 10 or ch > 0.6 * (y1 - y0) or cw < 10:
                    continue
                for x in range(x0, x1 - cw + 1, max(6, int(cw * step))):
                    for y in range(y0, y1 - ch + 1, max(6, int(ch * step))):
                        out.append((x, y, cw, ch))
        if len(out) <= limit:
            break
    return out


def suggest(img, strict=0.5):
    """[{kind: 'gate'|'plate', box: [x, y, w, h], score}] in image pixels; at most one of each, only when CLIP is fairly sure."""
    import torch
    img = img.convert("RGB"); W, H = img.size
    s = min(1.0, 900.0 / max(W, H))
    sm = img.resize((int(W * s), int(H * s)), Image.LANCZOS) if s < 1 else img
    sk, _ = segment.auto_sky(sm, 5)
    x0, x1, y0, y1 = _band(sm, sk)
    if x1 - x0 < 60 or y1 - y0 < 40:
        return []
    cands = windows(x0, x1, y0, y1)
    if not cands:
        return []
    c = _load(); sc = []
    with torch.no_grad():
        for i in range(0, len(cands), 64):
            crops = [sm.crop((x, y, x + w, y + h)) for x, y, w, h in cands[i:i + 64]]
            f = c["m"].get_image_features(**c["p"](images=crops, return_tensors="pt").to(c["dev"]))
            f = getattr(f, "pooler_output", f); f = f / f.norm(dim=-1, keepdim=True)
            sc.append((100 * f @ c["t"].T).softmax(-1).cpu())
    sc = torch.cat(sc).numpy()
    out = []
    for kind in ("gate", "plate"):
        p = sc[:, [i for i, k in enumerate(c["kinds"]) if k == kind]].sum(1)
        b = int(p.argmax())
        if p[b] < MIN_SCORE + 0.3 * (strict - 0.5):          # strict 0.5 = 0.6; lenient finds more, strict only the sure ones
            continue
        x, y, w, h = cands[b]
        if kind == "gate":              # a gate is bigger than one window: join the neighbouring windows that also say "gate"
            x2, y2 = x + w, y + h; base = w * h
            for j in np.argsort(-p):
                if p[j] < 0.75 * p[b]:
                    break
                a, bb, cw, ch = cands[j]
                if min(x2, a + cw) > max(x, a) and min(y2, bb + ch) > max(y, bb):
                    nx, ny, nx2, ny2 = min(x, a), min(y, bb), max(x2, a + cw), max(y2, bb + ch)
                    if (nx2 - nx) * (ny2 - ny) <= 2.0 * base:          # grow to the whole gate, but not into the balcony above it
                        x, y, x2, y2 = nx, ny, nx2, ny2
            w, h = x2 - x, y2 - y
        out.append({"kind": kind, "box": [int(v / s) for v in (x, y, w, h)], "score": round(float(p[b]), 2)})
    return out
