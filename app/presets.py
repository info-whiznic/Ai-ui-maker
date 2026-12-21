"""Style presets: each one becomes a different 'option' the AI can propose."""

BASE = ("photorealistic architectural exterior render, front elevation, "
        "modern Indian residential facade, textured plaster walls, glass railing, "
        "black framed arched windows, hanging planters, landscaped garden, "
        "8k, ultra detailed, vray, sharp focus")

NEGATIVE = ("lowres, blurry, cartoon, sketch, 3d software screenshot, wireframe, "
            "distorted geometry, extra floors, warped windows, text artifacts, "
            "watermark, oversaturated, deformed")

_BUILTIN_PRESETS = {
    "reference": {
        "label": "Match reference (Moliya look)",
        "prompt": "three storey house facade at dusk, clear deep blue evening sky, tall green trees on both sides, "
                  "beige sand plaster walls, large glass arched windows with thin black frames, "
                  "warm glowing LED outline around the arches, wood soffit under balcony with downlights, "
                  "glass balcony railing with hanging green creeper plants, laser-cut metal jaali gate, "
                  "plants at entrance, wet road reflections",
        "negative": "all walls wooden, wood panel walls, solid wooden windows, dark night, brown monochrome, "
                    "interior, close-up",
    },
    "dusk": {
        "label": "Warm dusk",
        "prompt": "blue hour dusk sky, warm LED cove lights and wall washers glowing, "
                  "wet reflective road, lush green trees on both sides",
    },
    "day": {
        "label": "Bright day",
        "prompt": "clear sunny day, blue sky with soft clouds, natural daylight, "
                  "crisp shadows, green trees, clean concrete road",
    },
    "night": {
        "label": "Night",
        "prompt": "night scene, dark sky, warm architectural lighting, glowing windows, "
                  "spotlights on facade, wet street reflections",
    },
    "golden": {
        "label": "Golden hour",
        "prompt": "golden hour sunset, warm low sun, long soft shadows, orange-pink sky, "
                  "glowing facade, tall trees",
    },
    "overcast": {
        "label": "Soft overcast",
        "prompt": "overcast soft light, muted sky, even illumination, calm mood, "
                  "fresh greenery, damp street",
    },
}


# ---------- Custom materials / colours ----------
COLOR_NAMES = {
    "#9caf88": "sage green", "#f2e6d0": "warm cream", "#c25b3a": "burnt terracotta", "#2b3a55": "deep navy",
    "#f5deb3": "light beige", "#d2a679": "sandy beige", "#c8956d": "warm terracotta beige",
    "#a0522d": "terracotta brown", "#8b5a2b": "chocolate brown", "#ffffff": "pure white",
    "#e8e4dc": "off-white cream", "#9e9e9e": "mid grey", "#4a4a4a": "charcoal grey",
    "#111111": "matte black", "#6b8e23": "olive green", "#2e5d4b": "deep green",
    "#1f3a5f": "navy blue", "#7aa5c8": "sky blue", "#b22222": "brick red",
    "#d4a017": "mustard yellow", "#c9a66b": "champagne gold", "#d98880": "dusty pink",
}

# Architecture styles: they REPLACE the default Indian-facade base text (key "base") so the style is not fought by it.
_GEN = "photorealistic architectural exterior render, front elevation, 8k, ultra detailed, vray, sharp focus, clear glass windows with thin dark frames"
CLEAN_NEG = "wooden doors on windows, swimming pool, car, people, text artifacts, extra buildings"
STYLES = {
    "st_minimal": {"label": "Style · Modern minimalist", "base": _GEN,
        "prompt": "modern minimalist house, clean white and light-grey volumes, flat roof, large frameless glass, thin black steel frames, no ornament, simple landscaping",
        "negative": "ornate, decorative arches, clutter, columns"},
    "st_colonial": {"label": "Style · Classic colonial", "base": _GEN,
        "prompt": "classic colonial house, symmetrical facade, white columns, pitched tiled roof, shuttered windows, cornices, cream plaster, formal garden",
        "negative": "flat roof, modern minimalist, glass box"},
    "st_mediterranean": {"label": "Style · Mediterranean", "base": _GEN,
        "prompt": "mediterranean villa, warm white stucco walls, terracotta barrel-tile roof, arched openings, wrought iron balconies, bougainvillea, olive trees",
        "negative": "flat concrete, brutalist, snow"},
    "st_brutalist": {"label": "Style · Brutalist concrete", "base": _GEN,
        "prompt": "brutalist building, raw board-formed concrete, massive blocky volumes, deep recessed windows, strong shadows, minimal planting",
        "negative": "ornate, pastel colours, plaster, pitched roof"},
    "st_tropical": {"label": "Style · Tropical modern", "base": _GEN,
        "prompt": "tropical modern house, timber slat screens, deep overhanging roof, natural stone, lush palms and ferns, open verandah, warm wood tones",
        "negative": "snow, bare concrete, cold colours"},
    "st_scandi": {"label": "Style · Scandinavian", "base": _GEN,
        "prompt": "scandinavian house, light timber cladding, steep gable roof, white trim, large windows, birch trees, soft overcast light",
        "negative": "ornate, bright saturated colours, palm trees"},
    "st_industrial": {"label": "Style · Industrial loft", "base": _GEN,
        "prompt": "industrial style building, exposed red brick, black steel frame windows, corrugated metal, exposed concrete, warm lights inside",
        "negative": "pastel, ornate, pitched tile roof"},
    "st_deco": {"label": "Style · Art deco", "base": _GEN,
        "prompt": "art deco building, stepped vertical fins, geometric patterns, gold trim lines, symmetrical facade, cream and brown stone, tall narrow windows",
        "negative": "rustic, wood cladding, flat plain wall"},
    "st_luxury": {"label": "Style · Luxury neoclassical", "base": _GEN,
        "prompt": "luxury neoclassical mansion, ornate cornices, fluted columns, marble cladding, balustrade balconies, grand entrance, symmetrical, formal lighting",
        "negative": "minimalist, plain box, industrial"},
    "st_contemporary": {"label": "Style · Contemporary mixed materials", "base": _GEN,
        "prompt": "contemporary house, mixed materials, stone cladding, timber panels, white render, cantilevered balcony, glass railing, black window frames, feature lighting",
        "negative": "ornate, traditional pitched tile roof"},
}
_BUILTIN_PRESETS.update(STYLES)


TEXTURES = {
    "smooth plaster": "smooth painted plaster",
    "rough plaster": "rough sand-textured plaster",
    "travertine": "travertine stone cladding",
    "natural stone": "natural stone cladding",
    "brick": "exposed brick",
    "concrete": "exposed board-formed concrete",
    "wood": "vertical wooden cladding",
    "marble": "polished marble",
    "corten steel": "rusty corten weathering steel cladding",
    "terrazzo": "terrazzo with stone chips",
    "fluted panel": "fluted vertical timber panels",
    "laterite": "laterite stone blocks",
    "slate": "dark slate cladding",
    "zinc": "standing-seam zinc cladding",
    "metal louvres": "black metal louvres",
    "fibre cement": "fibre-cement panels with visible joints",
    "zellige": "glazed zellige tile",
}

EXTRAS = {
    "car": "a modern SUV parked on the street",
    "people": "a few people walking",
    "plants": "extra lush climbing plants on the facade",
    "swing": "a round hanging swing chair on the terrace",
    "lights": "extra warm wall lights and uplights",
    "flowers": "colourful flowering plants in the planters",
    "birds": "birds in the sky",
}


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def color_name(hex_code: str) -> str:
    """Nearest named colour so the prompt stays readable for the model."""
    try:
        r, g, b = _hex_to_rgb(hex_code)
    except Exception:
        return hex_code
    best = min(COLOR_NAMES, key=lambda k: sum((a - c) ** 2 for a, c in zip(_hex_to_rgb(k), (r, g, b))))
    return COLOR_NAMES[best]


def build_custom(c: dict) -> str:
    """c example: {"walls": {"color": "#d2a679", "texture": "rough plaster"},
                   "ceiling": {"material": "wood"}, "frames": {"color": "#111111"},
                   "railing": "glass", "gate": {"color": "#4a4a4a", "texture": "wood"},
                   "ground": "wet asphalt", "extras": ["car", "plants"]}"""
    parts = []

    def surf(label, d):
        if not d:
            return
        if isinstance(d, str):
            parts.append(f"{label} {d}")
            return
        bits = []
        if d.get("color"):
            bits.append(color_name(d["color"]))
        if d.get("texture"):
            bits.append(TEXTURES.get(d["texture"], d["texture"]))
        if d.get("material"):
            bits.append(d["material"])
        if bits:
            parts.append(f"{label} {' '.join(bits)}")

    surf("main facade walls in", c.get("walls"))
    surf("underside of the balcony slab and soffit in", c.get("ceiling"))
    surf("window and door frames in", c.get("frames"))
    surf("balcony railing made of", c.get("railing"))
    surf("main gate in", c.get("gate"))
    surf("ground and road surface:", c.get("ground"))
    surf("side compound wall in", c.get("compound"))
    for e in c.get("extras", []):
        if e in EXTRAS:
            parts.append(EXTRAS[e])
    return ", ".join(parts)


# ---------- Colour combinations: one pick changes several parts together ----------
# Same shape as the Customize panel's JSON, so manual picks can override any part.
COMBOS = {
    "beige_black": {"label": "Warm beige + black + wood", "swatch": ["#d2a679", "#111111", "#8b5a2b", "#4a4a4a"],
                    "walls": {"color": "#d2a679", "texture": "rough plaster"}, "ceiling": {"material": "warm wooden slats"},
                    "frames": {"color": "#111111"}, "gate": {"color": "#4a4a4a"}, "compound": {"color": "#e8e4dc"}},
    "white_charcoal": {"label": "Modern white + charcoal", "swatch": ["#ffffff", "#4a4a4a", "#8b5a2b", "#111111"],
                       "walls": {"color": "#ffffff", "texture": "smooth plaster"}, "ceiling": {"material": "warm wooden slats"},
                       "frames": {"color": "#4a4a4a"}, "gate": {"color": "#111111"}, "compound": {"color": "#9e9e9e"}},
    "terracotta_cream": {"label": "Terracotta + cream", "swatch": ["#c25b3a", "#f2e6d0", "#2b3a55", "#8b5a2b"],
                         "walls": {"color": "#c25b3a", "texture": "rough plaster"}, "ceiling": {"color": "#f2e6d0"},
                         "frames": {"color": "#2b3a55"}, "gate": {"color": "#8b5a2b"}, "compound": {"color": "#f2e6d0"}},
    "sage_cream": {"label": "Sage green + cream", "swatch": ["#9caf88", "#f2e6d0", "#111111", "#c9a66b"],
                   "walls": {"color": "#9caf88", "texture": "smooth plaster"}, "ceiling": {"material": "light wooden slats"},
                   "frames": {"color": "#111111"}, "gate": {"color": "#c9a66b"}, "compound": {"color": "#f2e6d0"}},
    "concrete_wood": {"label": "Grey concrete + wood", "swatch": ["#9e9e9e", "#8b5a2b", "#111111", "#4a4a4a"],
                      "walls": {"color": "#9e9e9e", "texture": "concrete"}, "ceiling": {"material": "dark wooden slats"},
                      "frames": {"color": "#111111"}, "gate": {"texture": "wood"}, "compound": {"color": "#4a4a4a"}},
    "gold_navy": {"label": "Champagne + navy", "swatch": ["#c9a66b", "#2b3a55", "#f2e6d0", "#d4a017"],
                  "walls": {"color": "#c9a66b", "texture": "travertine"}, "ceiling": {"color": "#f2e6d0"},
                  "frames": {"color": "#2b3a55"}, "gate": {"color": "#2b3a55"}, "compound": {"color": "#c9a66b"}},
}


def merge_custom(combo: dict, user: dict) -> dict:
    """Combo gives the defaults; anything the user set in the Customize panel wins (part by part)."""
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in combo.items() if k not in ("label", "swatch")}
    for k, v in user.items():
        if k == "extras":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**{kk: vv for kk, vv in out[k].items() if kk not in v}, **v}
        else:
            out[k] = v
    out["extras"] = user.get("extras", [])
    return out


# ---------- Objects (added with inpainting into a painted area) ----------
OBJECTS = {
    "swing": {"label": "Hanging swing", "styles": {
        "Round cane egg swing": "a round woven cane hanging egg swing chair with a soft cushion, hanging from a chain",
        "Wooden jhula bench": "a traditional wooden jhula bench swing hanging on chains with cushions",
        "Modern metal ring swing": "a modern black metal ring hanging swing chair with a white cushion"}},
    "seating": {"label": "Balcony seating", "styles": {
        "Two lounge chairs + side table": "two modern outdoor lounge chairs with a small round side table",
        "Compact sofa set": "a compact outdoor sofa with cushions and a coffee table",
        "Wicker chairs": "two wicker armchairs with cushions"}},
    "planters": {"label": "Plants & planters", "styles": {
        "Tall potted plants": "tall green potted plants in modern planters",
        "Hanging creeper planter": "a planter box with lush hanging green creepers",
        "Flowering plants": "colourful flowering plants in pots"}},
    "table": {"label": "Table & chairs", "styles": {
        "Bistro set": "a small round bistro table with two chairs",
        "Dining set": "an outdoor dining table with four chairs"}},
    "lighting": {"label": "Lights", "styles": {
        "Hanging lanterns": "warm glowing hanging lanterns",
        "String lights": "warm string lights",
        "Floor lamp": "a modern outdoor floor lamp with warm light"}},
    "decor": {"label": "Decor", "styles": {
        "Large decorative vase": "a large decorative ceramic vase",
        "Abstract sculpture": "a modern abstract sculpture",
        "Wall art panel": "a decorative wall art panel"}},
    "car": {"label": "Car (street / porch)", "styles": {
        "White SUV": "a modern white SUV car", "Black sedan": "a black sedan car", "Silver hatchback": "a silver hatchback car"}},
    "custom": {"label": "Custom (describe it)", "styles": {"As described below": ""}},
}

OBJECT_NEGATIVE = ("empty space, nothing, blank, distorted, deformed, blurry, floating, cartoon, sketch, extra limbs, text, watermark, "
                   "mismatched lighting, low quality, duplicate objects")


def object_prompt(obj: str, style: str, color: str = "", extra: str = "") -> str:
    o = OBJECTS.get(obj, OBJECTS["custom"])
    phrase = o["styles"].get(style) or next(iter(o["styles"].values()), "")
    if color:
        phrase = f"{color_name(color)} coloured {phrase}" if phrase else color_name(color)
    parts = [phrase, extra.strip()]
    base = ", ".join(p for p in parts if p)
    return f"a photo of {base}, clearly visible, realistic, matching the scene lighting, high detail"


# Lighting / environment hints per style, for setting up the final render in V-Ray, Lumion, D5, Enscape...
LIGHTING = {
    "reference": "Blue-hour sky (sun ~3-6 degrees below the horizon), warm 2700-3000K accent lights: LED outline on the arches, soffit downlights, wall sconces; wet reflective road; trees both sides.",
    "dusk": "Blue-hour HDRI / physical sky at dusk, warm 2700-3000K facade and soffit lights, wet reflective road.",
    "day": "Clear daylight sky, sun ~40-55 degrees, soft cloud HDRI, neutral 5500-6500K, crisp shadows.",
    "night": "Night sky, no sun; warm 2700K architectural lighting, spotlights on facade, glowing windows, wet street reflections.",
    "golden": "Golden-hour sun ~5-10 degrees above the horizon, 3500-4500K, long soft shadows, orange-pink sky.",
    "overcast": "Overcast sky dome, soft even light 6000-7000K, low contrast, damp ground.",
}


# ---------- user-made styles (saved per user on the server; shared by that user's projects) ----------
import json as _json, re as _re
from collections.abc import MutableMapping as _MM
from pathlib import Path as _Path
import contextvars as _cv

from .userdir import CURRENT_USER as _USER          # same variable the path helper uses (set per request by main)
_CUSTOM_PATH = None                                    # fn(uid) -> Path of that user's custom_styles.json
_custom = {}                                           # uid -> {key: preset}


def _read_custom(uid):
    d = {}
    f = _CUSTOM_PATH(uid) if _CUSTOM_PATH else None
    if f and f.is_file():
        try:
            for k, v in _json.loads(f.read_text()).items():
                if k.startswith("my_") and isinstance(v, dict) and v.get("prompt"):
                    d[k] = {"label": "My · " + str(v.get("label", k))[:40], "prompt": str(v["prompt"])[:600],
                            "negative": str(v.get("negative", ""))[:300], "client": str(v.get("client", ""))[:40],
                            **({"base": str(v["base"])[:400]} if v.get("base") else {})}
        except Exception:
            pass
    return d


def _mine():
    uid = _USER.get()
    if uid not in _custom:
        _custom[uid] = _read_custom(uid)
    return _custom[uid]


class _Presets(_MM):
    """Built-in looks plus the CURRENT user's own styles (keys 'my_...'). Behaves like a dict."""
    def __init__(self, builtin): self._b = builtin
    def __getitem__(self, k):
        m = _mine()
        if k in m: return m[k]
        return self._b[k]
    def __setitem__(self, k, v):
        if not k.startswith("my_"): raise KeyError("built-in looks cannot be changed")
        _mine()[k] = v
    def __delitem__(self, k): del _mine()[k]
    def __iter__(self):
        yield from self._b
        yield from list(_mine())
    def __len__(self): return len(self._b) + len(_mine())
    def __contains__(self, k): return k in self._b or k in _mine()


PRESETS = _Presets(_BUILTIN_PRESETS)
BUILTIN = set(_BUILTIN_PRESETS)


def configure(path_fn):
    """path_fn(uid) -> Path of the custom styles file for that user ('' = the shared, no-login folder)."""
    global _CUSTOM_PATH
    _CUSTOM_PATH = path_fn; _custom.clear()


def load_custom(path):
    """Single-folder setup (tests/legacy): one shared styles file."""
    configure(lambda uid, _p=_Path(path): _p)


def save_custom():
    f = _CUSTOM_PATH(_USER.get())
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(_json.dumps({k: {**v, "label": v["label"][5:]} for k, v in _mine().items()}))


def add_custom(label, prompt, negative="", replace_base=True, client=""):
    label = (label or "").strip()[:40]; prompt = (prompt or "").strip()
    if not label or len(prompt) < 8: raise ValueError("Give the style a name and describe it (at least a few words).")
    key = "my_" + (_re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "style")
    PRESETS[key] = {"label": "My · " + label, "prompt": prompt[:600], "negative": (negative or "").strip()[:300],
                    "client": (client or "").strip()[:40], **({"base": _GEN} if replace_base else {})}
    save_custom(); return key


def delete_custom(key):
    if not key.startswith("my_") or key not in PRESETS: return False
    PRESETS.pop(key); save_custom(); return True


def describe_image(im):
    """Turn a picture of a building into a style description from measurable things only: colours, light, greenery, symmetry."""
    import numpy as np, cv2
    from . import segment
    im.thumbnail((640, 640)); a = np.array(im); H, W = a.shape[:2]
    try:
        sky = np.array(segment.auto_sky(im, 5)[0]) > 127
    except Exception:
        sky = np.zeros((H, W), bool)
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV).astype(np.float32)
    green = ((hsv[..., 0] > 30) & (hsv[..., 0] < 85) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40)) & ~sky
    bluesky = (hsv[..., 0] > 92) & (hsv[..., 0] < 132) & (hsv[..., 1] > 50)            # leftover sky pixels are not wall colour
    bld = ~sky & ~green & ~bluesky
    px = a[bld].reshape(-1, 3) if bld.sum() > 500 else a.reshape(-1, 3)
    if len(px) > 8000: px = px[np.random.default_rng(0).choice(len(px), 8000, replace=False)]
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    k = min(4, len(lab)); _, lbl, cen = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, .5), 3, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(-np.bincount(lbl.ravel(), minlength=k)); hexes = []
    for i in order:
        rgb = cv2.cvtColor(np.uint8([[cen[i]]]), cv2.COLOR_LAB2RGB)[0, 0]; hexes.append("#%02x%02x%02x" % tuple(int(v) for v in rgb))
    names = []
    for h in hexes:
        n = color_name(h)
        if n not in names: names.append(n)
    sky_frac = float(sky.mean()); gf = float(green.mean()); br = float(a.mean() / 255)
    d = {"walls": names[:3]}
    parts = ["building facade with " + ", ".join(names[:3]) + " walls"]
    if sky_frac > 0.04:
        sk = a[sky].reshape(-1, 3).mean(0); d["sky"] = "warm sunset sky" if sk[0] > sk[2] + 8 else "deep blue sky" if sk[2] > 150 and br < 0.62 else "bright blue daytime sky"; parts.append(d["sky"])
    d["green"] = "lush trees and greenery around" if gf > 0.12 else "some greenery" if gf > 0.04 else "minimal planting"; parts.append(d["green"])
    d["light"] = "night lighting with glowing windows" if br < 0.28 else "soft low-key lighting" if br < 0.4 else "bright natural daylight"; parts.append(d["light"])
    g = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (0, 0), 1.2); e = (cv2.Canny(g, 60, 150) > 0).astype(np.float32)
    sym = float((e * e[:, ::-1]).sum() / max(1.0, e.sum()))
    d["sym"] = "strongly symmetrical facade" if sym > 0.16 else "asymmetrical composition"; parts.append(d["sym"])
    ev = (np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) > 50).astype(np.float32).mean(); eh = (np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)) > 50).astype(np.float32).mean()
    if ev > 1.5 * eh: d["dir"] = "strong vertical fins and tall narrow elements"; parts.append(d["dir"])
    elif eh > 1.5 * ev: d["dir"] = "strong horizontal bands and slabs"; parts.append(d["dir"])
    parts.append("photorealistic architectural exterior render")
    return {"label": "From picture", "prompt": ", ".join(parts), "palette": hexes, "parts": d, "notes": "Measured from the picture: colours, sky, greenery, brightness, symmetry and line direction. Add materials and shapes you can see, then save."}


def describe_board(images):
    """Merge several pictures of the same kind of architecture (e.g. pins you saved) into one style description.
    Keeps what most of the pictures agree on, and picks the most typical picture to use as the reference."""
    import numpy as np
    from collections import Counter
    ds = [describe_image(im.copy()) for im in images]
    names = Counter(n for d in ds for n in d["parts"]["walls"]); walls = [n for n, _ in names.most_common(4)]
    def vote(key):
        c = Counter(d["parts"][key] for d in ds if key in d["parts"])
        return c.most_common(1)[0][0] if c and c.most_common(1)[0][1] * 2 >= len(ds) else None
    parts = ["building facade with " + ", ".join(walls[:3]) + " walls"] + [v for v in (vote("sky"), vote("green"), vote("light"), vote("sym"), vote("dir")) if v] + ["photorealistic architectural exterior render"]
    def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)
    pals = [np.array([rgb(h) for h in d["palette"][:3]]).mean(0) for d in ds]; mean = np.mean(pals, 0)
    best = int(np.argmin([np.linalg.norm(p - mean) for p in pals]))
    return {"label": "From board", "prompt": ", ".join(parts), "palette": ds[best]["palette"], "best_index": best, "count": len(ds),
            "agreement": {k: sum(1 for d in ds if d["parts"].get(k) == vote(k)) for k in ("sky", "green", "light", "sym") if vote(k)},
            "notes": f"Merged {len(ds)} pictures: only what most of them agree on is kept. Picture {best + 1} is the most typical one."}


def export_pack(client=""):
    """Saved styles (optionally one client's) as a shareable dict."""
    items = {k: {"label": v["label"][5:], "prompt": v["prompt"], "negative": v.get("negative", ""), "client": v.get("client", ""),
                 "replace_base": bool(v.get("base"))}
             for k, v in PRESETS.items() if k.startswith("my_") and (not client or v.get("client", "") == client)}
    return {"format": "facade-style-pack", "version": 1, "client": client, "styles": list(items.values())}


def import_pack(data, client=None):
    """Add styles from a pack. Returns the number added. `client` overrides the client written in the pack."""
    if not isinstance(data, dict) or data.get("format") != "facade-style-pack" or not isinstance(data.get("styles"), list):
        raise ValueError("This is not a style pack file.")
    n = 0
    for st in data["styles"][:60]:
        try:
            add_custom(st.get("label", ""), st.get("prompt", ""), st.get("negative", ""), bool(st.get("replace_base", True)),
                       client if client is not None else st.get("client", "")); n += 1
        except ValueError:
            continue
    return n
