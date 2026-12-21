"""Upload check: tell the user, before a long render, if the picture is likely to give a poor result."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from . import segment


def check_image(im):
    """Returns {"ok": bool, "warnings": [plain sentences], "facts": {...}}. Cheap (< 1 s)."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    W, H = im.size
    warn, facts = [], {"width": W, "height": H}
    if min(W, H) < 512:
        warn.append(f"Small image ({W}x{H}). Under 512 px on the short side gives soft, low-detail renders: use a larger screenshot or export.")
    if max(W, H) > 6000:
        warn.append(f"Very large image ({W}x{H}). It will be shrunk for rendering; export at about 2000 px to save time.")
    s = 640 / max(W, H)
    a = np.array(im.resize((max(8, int(W * s)), max(8, int(H * s))), Image.BOX) if s < 1 else im)
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var()); facts["sharpness"] = round(blur, 1)
    if blur < 40:
        warn.append("The picture looks blurry or very flat. Sharp edges are what keep the building's shape: re-export with anti-aliasing off or a higher resolution.")
    e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.2), 50, 130) > 0
    facts["edge_share"] = round(float(e.mean() * 100), 2)
    if e.mean() < 0.012:
        warn.append("Almost no lines found. A plain shaded model without outlines gives the AI little to follow: turn on edges/outlines in SketchUp's style.")
    if e.mean() > 0.18:
        warn.append("Very busy picture (a lot of texture or noise). The result may drift from the real shape: try a cleaner, simpler view.")
    b = max(3, int(0.03 * min(g.shape)))
    border = np.r_[e[:b].ravel(), e[-b:].ravel(), e[:, :b].ravel(), e[:, -b:].ravel()]
    # building cut off by the frame: strong edges running into all of the left/right borders of the building band
    mid = e[g.shape[0] // 4: 3 * g.shape[0] // 4]
    if mid[:, :b].mean() > 0.08 or mid[:, -b:].mean() > 0.08:
        warn.append("The building seems to touch or cross the side of the picture. Leave some space around it so nothing is cut off.")
    try:
        _, frac = segment.auto_sky(im, 5)
    except Exception:
        frac = 0.0
    facts["sky_share"] = round(float(frac * 100), 1)
    if frac < 0.01:
        warn.append("No sky found at the top. Preserve-exactly mode and Sky swap need a visible sky (you can still click the sky yourself in the Objects panel).")
    # phone photos: slanted verticals, a screen photographed in a dark room, too dark / burnt-out light
    tilt = estimate_tilt_image(im)
    facts["tilt_deg"] = tilt
    if tilt is not None and abs(tilt) >= 1.5:
        warn.append(f"The picture is tilted by about {abs(tilt):.1f} degrees (walls should be upright). Use Straighten, or hold the phone level and square to the screen.")
    lum = float(g.mean()); facts["brightness"] = round(lum, 1)
    if lum < 55:
        warn.append("The picture is very dark. Raise the screen brightness or turn on a light, then take it again.")
    elif float((g > 250).mean()) > 0.25 and lum > 200:
        warn.append("Large parts are burnt-out white (glare or overexposure). Move so the screen does not reflect a light, or lower the exposure.")
    hh, ww = g.shape; m = max(2, int(0.06 * min(hh, ww)))
    ring = np.r_[g[:m].ravel(), g[-m:].ravel(), g[:, :m].ravel(), g[:, -m:].ravel()]
    centre = g[hh // 4: 3 * hh // 4, ww // 4: 3 * ww // 4]
    if ring.mean() < 45 and centre.mean() > 2.2 * max(ring.mean(), 1):
        warn.append("This looks like a photo of a screen (dark frame around a bright picture). Crop to just the model, or better, export the image from SketchUp.")
    ratio = W / H
    if ratio > 2.2 or ratio < 0.45:
        warn.append("Very wide or very tall picture. Crop around the building (auto-crop does this by default for the styled mode).")
    facts["aspect"] = round(ratio, 2)
    return {"ok": not warn, "warnings": warn, "facts": facts}


def estimate_tilt(g):
    """Median slant (degrees, + = leaning clockwise) of the long near-vertical lines; None if there are too few to say."""
    h, w = g.shape
    e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.2), 50, 130)
    lines = cv2.HoughLinesP(e, 1, np.pi / 360, threshold=60, minLineLength=int(0.12 * h), maxLineGap=int(0.01 * h))
    if lines is None:
        return None
    ang, wt = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        a = np.degrees(np.arctan2(dx, dy if dy != 0 else 1e-6))
        if a > 90: a -= 180
        if a < -90: a += 180
        if abs(a) <= 12:
            ang.append(a); wt.append(np.hypot(dx, dy))
    if len(ang) < 4:
        return None
    o = np.argsort(ang); ang = np.array(ang)[o]; wt = np.array(wt)[o]
    cw = np.cumsum(wt); return round(float(ang[np.searchsorted(cw, cw[-1] / 2)]), 1)


def straighten(im, deg):
    """Rotate so the walls stand upright, then crop the empty corners away."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    W, H = im.size
    r = im.rotate(-deg, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0))
    t = np.radians(abs(deg)); c = int(np.ceil((W * np.sin(t) + H * np.sin(t)) / 2)) + 1
    return r.crop((c, c, W - c, H - c)) if c * 2 < min(W, H) // 2 else r


def estimate_tilt_image(im):
    """Tilt of a PIL picture, always measured on the same 900 px version so the check and Straighten agree."""
    g = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2GRAY)
    mh, mw = int(g.shape[0] * 0.06), int(g.shape[1] * 0.06)
    g = g[mh:-mh, mw:-mw]                 # skip the frame: rotated corners and screen bezels make fake slanted lines
    sc = 900 / max(g.shape)
    if sc < 1:
        g = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    return estimate_tilt(g)
