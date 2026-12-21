"""Branding: company name, tagline, accent colour, contact line, footer and logo. Stored per user (or once, without accounts)
and shown on the client review page, the PDF sheets and the app header."""
import io
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

DEFAULTS = {"company": "", "tagline": "", "accent": "#e0a458", "contact": "", "footer": ""}
LIMITS = {"company": 60, "tagline": 120, "contact": 200, "footer": 200}
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
LOGO_MAX = (600, 300)          # logos are shrunk to this box; larger files are pointless on a page header


def clean(fields):
    """Keep only known fields, trim, cap lengths, validate the colour. Unknown or bad values fall back to the defaults."""
    out = dict(DEFAULTS)
    for k, n in LIMITS.items():
        v = str(fields.get(k, "") or "").replace("\r", "").replace("\n", " ").strip()
        out[k] = v[:n]
    a = str(fields.get("accent", "") or "").strip()
    out["accent"] = a.lower() if _HEX.match(a) else DEFAULTS["accent"]
    return out


def load(folder):
    f = Path(folder) / "brand.json"
    try:
        d = clean(json.loads(f.read_text()))
    except Exception:
        d = dict(DEFAULTS)
    d["has_logo"] = (Path(folder) / "logo.png").is_file()
    return d


def save(folder, fields, logo_bytes=None, remove_logo=False):
    folder = Path(folder)
    d = clean(fields)
    (folder / "brand.json").write_text(json.dumps(d))
    if remove_logo:
        (folder / "logo.png").unlink(missing_ok=True)
    if logo_bytes:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(logo_bytes)))
        im = im.convert("RGBA"); im.thumbnail(LOGO_MAX, Image.LANCZOS)
        im.save(folder / "logo.png")
    return load(folder)


def rgb(hex_):
    h = hex_.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def logo_image(folder):
    f = Path(folder) / "logo.png"
    return Image.open(f).convert("RGBA") if f.is_file() else None


def on_dark(color):
    """The accent for text on a dark page: a dark accent would vanish, so lift it towards white."""
    r, g, b = color
    if 0.299 * r + 0.587 * g + 0.114 * b >= 110:
        return color
    return tuple(min(255, int(c + (255 - c) * 0.6)) for c in color)
