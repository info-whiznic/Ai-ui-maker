"""Style presets: each one becomes a different 'option' the AI can propose."""

BASE = ("photorealistic architectural exterior render, front elevation, "
        "modern Indian residential facade, textured plaster walls, glass railing, "
        "black framed arched windows, hanging planters, landscaped garden, "
        "8k, ultra detailed, vray, sharp focus")

NEGATIVE = ("lowres, blurry, cartoon, sketch, 3d software screenshot, wireframe, "
            "distorted geometry, extra floors, warped windows, text artifacts, "
            "watermark, oversaturated, deformed")

PRESETS = {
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
