"""Time-of-day walkthrough: day -> golden hour -> dusk -> night as a short looping clip (GIF always, MP4 when ffmpeg exists)."""
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from . import preserve as preservemod, sky as skymod

ORDER = ["day", "golden", "dusk", "night"]


def key_frames(src, looks, relight, max_w):
    src = src.copy()
    if src.width > max_w:
        src = src.resize((max_w, round(src.height * max_w / src.width)), Image.LANCZOS)
    out = []
    for k in looks:
        im, _ = preservemod.preserve(src, k, relight, True, 0.3, 0.25, lights=0.8)
        out.append(im.convert("RGB"))
    return out


def build_frames(keys, per=10, zoom=0.05):
    """Cross-fade between key frames while slowly pushing in (camera dolly). Returns PIL frames; loops back to the start."""
    seq = keys + [keys[0]] if len(keys) > 1 else keys
    frames = []
    for a, b in zip(seq, seq[1:]) if len(seq) > 1 else [(seq[0], seq[0])]:
        for i in range(per):
            frames.append(Image.blend(a, b, i / per))
    n = len(frames); W, H = frames[0].size
    out = []
    for i, f in enumerate(frames):
        k = zoom * (1 - abs(2 * i / n - 1))   # in, then back out: seamless loop
        w, h = W * (1 - k), H * (1 - k)
        x, y = (W - w) / 2, (H - h) / 2
        out.append(f.crop((round(x), round(y), round(x + w), round(y + h))).resize((W, H), Image.BICUBIC))
    return out


def brand_frames(frames, br, logo=None):
    """Stamps the company's logo (or name) and a thin accent bar on every frame: video and GIF carry the studio's branding."""
    from PIL import ImageDraw, ImageFont
    from . import brand as brandmod
    acc = brandmod.rgb(br["accent"])
    out = []
    for f in frames:
        f = f.convert("RGB").copy(); W, H = f.size
        d = ImageDraw.Draw(f, "RGBA")
        bh = max(4, H // 120)
        d.rectangle((0, H - bh, W, H), fill=acc + (255,))
        m = max(10, W // 60)
        if logo is not None:
            lh = max(24, H // 10); lw = round(logo.width * lh / logo.height)
            if lw > W // 4:
                lw = W // 4; lh = round(logo.height * lw / logo.width)
            lg = logo.convert("RGBA").resize((lw, lh), Image.LANCZOS)
            d.rounded_rectangle((W - lw - 2 * m, H - lh - 2 * m - bh, W - m + 2, H - m - bh + 2), radius=8, fill=(255, 255, 255, 150))
            f.paste(lg, (W - lw - m - 4, H - lh - m - bh - 4), lg)
        elif br.get("company"):
            try:
                fnt = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, H // 28))
            except Exception:
                fnt = ImageFont.load_default()
            w = d.textlength(br["company"], font=fnt)
            d.text((W - w - m, H - bh - m - max(14, H // 28) - 4), br["company"], fill=(255, 255, 255, 235), font=fnt, stroke_width=2, stroke_fill=(0, 0, 0, 140))
        out.append(f)
    return out


def save(frames, base: Path, fps=12):
    """Writes base.gif and (if ffmpeg exists) base.mp4. Returns the list of suffixes written."""
    made = []
    gw = 640   # GIFs balloon: keep this one small, the MP4 is the full-size version
    small = [f.resize((gw, round(f.height * gw / f.width)), Image.LANCZOS) if f.width > gw else f for f in frames]
    pal = [f.quantize(colors=96, method=Image.FASTOCTREE, dither=Image.NONE) for f in small]
    pal[0].save(base.with_suffix(".gif"), save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=False)
    made.append(".gif")
    ff = shutil.which("ffmpeg")
    if ff:
        with tempfile.TemporaryDirectory() as td:
            for i, f in enumerate(frames):
                f.save(Path(td) / f"f{i:04d}.jpg", quality=92)
            W, H = frames[0].size
            r = subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(Path(td) / "f%04d.jpg"),
                                "-vf", f"scale={W - W % 2}:{H - H % 2}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                str(base.with_suffix(".mp4"))], capture_output=True, timeout=180)
            if r.returncode == 0 and base.with_suffix(".mp4").exists():
                made.append(".mp4")
    return made
