"""Style presets: each one becomes a different 'option' the AI can propose."""

BASE = ("photorealistic architectural exterior render, front elevation, "
        "modern Indian residential facade, textured plaster walls, glass railing, "
        "black framed arched windows, hanging planters, landscaped garden, "
        "8k, ultra detailed, vray, sharp focus")

NEGATIVE = ("lowres, blurry, cartoon, sketch, 3d software screenshot, wireframe, "
            "distorted geometry, extra floors, warped windows, text artifacts, "
            "watermark, oversaturated, deformed")

PRESETS = {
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
    "#f5deb3": "light beige", "#d2a679": "sandy beige", "#c8956d": "warm terracotta beige",
    "#a0522d": "terracotta brown", "#8b5a2b": "chocolate brown", "#ffffff": "pure white",
    "#e8e4dc": "off-white cream", "#9e9e9e": "mid grey", "#4a4a4a": "charcoal grey",
    "#111111": "matte black", "#6b8e23": "olive green", "#2e5d4b": "deep green",
    "#1f3a5f": "navy blue", "#7aa5c8": "sky blue", "#b22222": "brick red",
    "#d4a017": "mustard yellow", "#c9a66b": "champagne gold", "#d98880": "dusty pink",
}

TEXTURES = {
    "smooth plaster": "smooth painted plaster",
    "rough plaster": "rough sand-textured plaster",
    "travertine": "travertine stone cladding",
    "natural stone": "natural stone cladding",
    "brick": "exposed brick",
    "concrete": "exposed board-formed concrete",
    "wood": "vertical wooden cladding",
    "marble": "polished marble",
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
