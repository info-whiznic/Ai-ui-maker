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
