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
    ratio = W / H
    if ratio > 2.2 or ratio < 0.45:
        warn.append("Very wide or very tall picture. Crop around the building (auto-crop does this by default for the styled mode).")
    facts["aspect"] = round(ratio, 2)
    return {"ok": not warn, "warnings": warn, "facts": facts}
