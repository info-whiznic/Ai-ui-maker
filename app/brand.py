"""Branding: company name, tagline, accent colour, contact line, footer and logo. Stored per user (or once, without accounts)
and shown on the client review page, the PDF sheets and the app header."""
import io
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

DEFAULTS = {"company": "", "tagline": "", "accent": "#e0a458", "contact": "", "footer": "", "link_base": ""}
LIMITS = {"company": 60, "tagline": 120, "contact": 200, "footer": 200}
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
LOGO_MAX = (600, 300)          # logos are shrunk to this box; larger files are pointless on a page header


def clean(fields):
    """Keep only known fields, trim, cap lengths, validate the colour. Unknown or bad values fall back to the defaults."""
    out = dict(DEFAULTS)
    for k, n in LIMITS.items():
        v = str(fields.get(k, "") or "").replace("\r", "").replace("\n", " ").strip()
        out[k] = v[:n]
    lb = str(fields.get("link_base", "") or "").strip().rstrip("/")
    out["link_base"] = lb[:100] if re.match(r"^https://[a-z0-9.-]+(:\d+)?(/[A-Za-z0-9._~/-]*)?$", lb, re.I) else ""     # your own https domain for client links
    a = str(fields.get("accent", "") or "").strip()
    out["accent"] = a.lower() if _HEX.match(a) else DEFAULTS["accent"]
    return out


def slug(profile):
    return re.sub(r"[^a-z0-9]+", "-", str(profile or "").lower()).strip("-")[:30]


def _paths(folder, profile=""):
    """Default branding lives in brand.json / logo.png; each extra profile (a client or a project) in profiles/<slug>.json / .png."""
    folder = Path(folder); sl = slug(profile)
    if not sl or sl == "default":
        return folder / "brand.json", folder / "logo.png"
    (folder / "profiles").mkdir(exist_ok=True)
    return folder / "profiles" / f"{sl}.json", folder / "profiles" / f"{sl}.png"


def list_profiles(folder):
    d = Path(folder) / "profiles"
    out = []
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            out.append({"id": f.stem, "name": json.loads(f.read_text()).get("name") or f.stem})
        except Exception:
            out.append({"id": f.stem, "name": f.stem})
    return out


def load(folder, profile=""):
    jf, lf = _paths(folder, profile)
    try:
        raw = json.loads(jf.read_text()); d = clean(raw); d["name"] = str(raw.get("name", ""))[:40]
    except Exception:
        d = dict(DEFAULTS); d["name"] = ""
    d["has_logo"] = lf.is_file()
    return d


def save(folder, fields, logo_bytes=None, remove_logo=False, profile=""):
    jf, lf = _paths(folder, profile)
    d = clean(fields); d["name"] = str(fields.get("name", "") or profile or "")[:40] if slug(profile) not in ("", "default") else ""
    jf.write_text(json.dumps(d))
    if remove_logo:
        lf.unlink(missing_ok=True)
    if logo_bytes:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(logo_bytes)))
        im = im.convert("RGBA"); im.thumbnail(LOGO_MAX, Image.LANCZOS)
        im.save(lf)
    return load(folder, profile)


def delete_profile(folder, profile):
    if slug(profile) in ("", "default"):
        return False
    jf, lf = _paths(folder, profile)
    jf.unlink(missing_ok=True); lf.unlink(missing_ok=True)
    return True


def rgb(hex_):
    h = hex_.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def logo_image(folder, profile=""):
    f = _paths(folder, profile)[1]
    return Image.open(f).convert("RGBA") if f.is_file() else None


def logo_path(folder, profile=""):
    return _paths(folder, profile)[1]


def on_dark(color):
    """The accent for text on a dark page: a dark accent would vanish, so lift it towards white."""
    r, g, b = color
    if 0.299 * r + 0.587 * g + 0.114 * b >= 110:
        return color
    return tuple(min(255, int(c + (255 - c) * 0.6)) for c in color)
