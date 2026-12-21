"""Style builder: turn a reference picture into a style (name, description, palette) the user can edit and save.
Palette = the building's dominant colours (sky and ground edges ignored). Tags = CLIP scoring against short vocabularies."""
import colorsys

import cv2
import numpy as np
from PIL import Image

from . import segment

STYLES = ["modern minimalist", "traditional Indian haveli", "gothic pointed-arch", "art deco", "brutalist concrete", "mediterranean villa",
          "colonial", "contemporary luxury", "classic European", "tropical resort", "industrial loft", "neo-classical"]
MATERIALS = ["exposed red brick", "smooth white plaster", "natural stone cladding", "timber wood slats", "glass curtain wall", "black metal frames",
             "terracotta", "raw concrete", "polished marble", "decorative jali screen", "warm beige textured plaster", "grey metal gate", "glass railing"]
MOODS = ["golden hour", "night with warm lights", "bright clear daylight", "overcast soft light", "blue hour dusk"]

_NAMES = {"white": (245, 245, 240), "off-white": (230, 225, 210), "cream": (240, 225, 190), "beige": (214, 190, 150), "sand": (205, 175, 125), "tan": (190, 150, 105),
          "terracotta": (190, 95, 65), "brick red": (160, 70, 55), "brown": (110, 75, 50), "dark brown": (60, 40, 30), "charcoal": (55, 58, 62),
          "black": (20, 20, 22), "grey": (140, 142, 145), "light grey": (200, 202, 205), "olive green": (100, 110, 60), "green": (70, 130, 80),
          "teal": (40, 110, 110), "blue": (70, 110, 180), "navy": (30, 45, 90), "gold": (205, 165, 70), "orange": (225, 140, 60), "pink": (225, 160, 170), "maroon": (110, 35, 45)}


def colour_name(rgb):
    return min(_NAMES, key=lambda n: sum((a - b) ** 2 for a, b in zip(_NAMES[n], rgb)))


def palette(img, k=5):
    """Dominant colours of the building itself: [{hex, name, share}] largest first. Sky and a dark bottom strip are left out."""
    img = img.convert("RGB")
    try:                                              # the building only: trees and street beside it would colour the palette
        from . import finish
        x0, x1, yt, yb = finish.building_box(img)
        if x1 - x0 > 0.2 * img.size[0] and yb - yt > 0.3 * img.size[1]:
            img = img.crop((x0, yt, x1, yb))
    except Exception:
        pass
    w0, h0 = img.size
    s = 220.0 / max(w0, h0); sm = img.resize((max(8, int(w0 * s)), max(8, int(h0 * s))), Image.BOX)
    a = np.array(sm); h, w = a.shape[:2]
    try:
        sk, _ = segment.auto_sky(sm, 5); keep = np.array(sk.resize((w, h), Image.NEAREST)) < 128
    except Exception:
        keep = np.ones((h, w), bool)
    keep[int(h * 0.94):] = False
    px = a[keep].astype(np.float32)
    if len(px) < 50:
        px = a.reshape(-1, 3).astype(np.float32)
    _, lbl, cen = cv2.kmeans(px, min(8, len(px)), None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lbl.ravel(), minlength=len(cen)) / len(lbl)
    out, used = [], []
    for i in np.argsort(-share):
        c = tuple(int(v) for v in cen[i]); nm = colour_name(c)
        if nm in used or share[i] < 0.03:
            continue
        used.append(nm); out.append({"hex": "#%02x%02x%02x" % c, "name": nm, "share": round(float(share[i]), 2)})
        if len(out) >= k:
            break
    return out


def _rank(img, labels, template, topk, floor):
    import torch
    from . import parts
    c = parts._load()
    with torch.no_grad():
        t = c["m"].get_text_features(**c["p"](text=[template.format(l) for l in labels], return_tensors="pt", padding=True).to(c["dev"]))
        t = getattr(t, "pooler_output", t); t = t / t.norm(dim=-1, keepdim=True)
        f = c["m"].get_image_features(**c["p"](images=[img.convert("RGB")], return_tensors="pt").to(c["dev"]))
        f = getattr(f, "pooler_output", f); f = f / f.norm(dim=-1, keepdim=True)
        p = (100 * f @ t.T).softmax(-1)[0].cpu().numpy()
    order = np.argsort(-p)[:topk]
    return [(labels[i], float(p[i])) for i in order if p[i] >= floor or i == order[0]]


def describe(img):
    """{label, prompt, palette, tags}: a draft style for the user to edit."""
    pal = palette(img)
    st = _rank(img, STYLES, "a photo of a {} building facade", 1, 0.0)[0][0]
    mats = [m for m, _ in _rank(img, MATERIALS, "a building facade with {}", 3, 0.12)]
    mood = _rank(img, MOODS, "a building photographed in {}", 1, 0.0)[0][0]
    names = ", ".join(p["name"] for p in pal[:4])
    prompt = f"{st} facade, {', '.join(mats)}, colour palette of {names}, {mood}, photorealistic architectural photography"
    return {"label": st.title(), "prompt": prompt, "palette": pal, "tags": {"style": st, "materials": mats, "mood": mood}}
