"""Sun and shadows after a sky swap: cast the building's shadow on the ground and add directional light. 2D approximation."""
import cv2
import numpy as np
from PIL import Image

# sky style -> (azimuth deg, elevation deg, softness 0..1, strength 0..1, warm tint)
SUN_BY_SKY = {
    "day": (35, 55, 0.25, 0.55, (255, 248, 235)),
    "golden": (60, 12, 0.45, 0.6, (255, 200, 140)),
    "dusk": (75, 4, 0.9, 0.25, (255, 190, 160)),
    "overcast": (0, 60, 1.0, 0.0, (235, 238, 245)),
    "night": (0, 60, 1.0, 0.0, (160, 180, 255)),
}


def apply_sun(img, sky_mask, azimuth=35, elevation=55, softness=0.3, strength=0.5, ground_y=0.88, light=0.5, tint=(255, 248, 235)):
    """azimuth: -90..90 (0 = light straight on, + = from the right, shadow falls left). elevation: 3..85 deg."""
    img = img.convert("RGB"); W, H = img.size
    a = np.array(img).astype(np.float32)
    sky = np.array(sky_mask.convert("L").resize((W, H))) > 127 if sky_mask is not None else np.zeros((H, W), bool)
    bld = (~sky).astype(np.uint8) * 255
    g = int(np.clip(ground_y, 0.3, 0.98) * H)
    bld[g:] = 0                                                   # only the part above the ground line casts
    el = np.clip(np.radians(elevation), np.radians(3), np.radians(85))
    shear = -np.tan(np.radians(np.clip(azimuth, -90, 90))) / max(np.tan(el), 0.15) * 0.35   # sideways run of the shadow
    flat = float(np.clip(0.12 + 0.35 / max(np.tan(el), 0.2), 0.08, 0.6))                    # lower sun -> longer shadow
    M = np.array([[1, -shear, shear * g], [0, -flat, g * (1 + flat)]], np.float32)
    sh = cv2.warpAffine(bld, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255
    sh[:g] = 0                                                    # shadow only on the ground
    sh *= (1 - bld.astype(np.float32) / 255)
    rad = max(1.0, softness * W / 25)
    sh = cv2.GaussianBlur(sh, (0, 0), rad) * float(strength)
    out = a * (1 - sh[..., None] * 0.75)
    if light > 0 and strength > 0:                                # facade lit on the sun side, warm tint
        x = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
        side = np.sign(azimuth) * x * 0.12 * min(abs(azimuth) / 45, 1) * light
        warm = np.array(tint, np.float32) / 255
        k = 1 + side[..., None]
        k = np.repeat(k, H, 0)
        fac = k * (1 - light * 0.3 * strength + warm[None, None, :] * light * 0.3 * strength)
        out = np.where((~sky)[..., None], out * fac, out)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
