"""Match a render to a reference image: colour grade, sky, side foliage, wet road, lights. All non-AI, all optional."""
import cv2
import numpy as np
from PIL import Image, ImageFilter

from . import segment, sky as skymod


# ---------- helpers ----------
def _lab(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)


def _rgb(l):
    return cv2.cvtColor(np.clip(l, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def building_box(img, sky_mask=None):
    """(x0, x1, y_top, y_bottom) of the non-sky columns in the upper 60%: where the building stands."""
    a = np.array(img.convert("RGB")); h, w = a.shape[:2]
    if sky_mask is None:
        sky_mask = segment.auto_sky(img, 5)[0]
    non = (np.array(sky_mask.resize((w, h))) < 128)
    up = non[: int(h * 0.6)]
    cols = np.where(up.mean(0) > 0.5)[0]
    rows = np.where(non[:, w // 2 - w // 10: w // 2 + w // 10].mean(1) > 0.5)[0]
    x0, x1 = (int(cols.min()), int(cols.max())) if len(cols) else (int(w * .2), int(w * .8))
    return x0, x1, int(rows.min()) if len(rows) else int(h * .1), int(rows.max()) if len(rows) else int(h * .9)


def best_sky_patch(ref, sky_mask=None, frac=None):
    if frac is None:                       # shrink the window until a clean (no leaves) one exists
        best_out = None
        for f in [(0.45, 0.2), (0.3, 0.14), (0.2, 0.1), (0.12, 0.06)]:
            out = best_sky_patch(ref, sky_mask, f)
            if best_out is None or out[1] > best_out[1]: best_out = out
            if out[1] >= 0.97: break
        return best_out
    """Largest sky-only window of the reference (so it can be stretched to cover a new sky)."""
    sm = sky_mask or segment.auto_sky(ref, 5)[0]
    m = np.array(sm.resize((120, 150))) > 128; best, pos = -1, (0, 0)
    hsv = cv2.cvtColor(np.array(ref.convert("RGB").resize((120, 150))), cv2.COLOR_RGB2HSV)
    m = m & ~((hsv[..., 0] > 20) & (hsv[..., 0] < 90) & (hsv[..., 1] > 40))      # leaves and branches are not sky
    m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ww, hh = int(120 * frac[0]), int(150 * frac[1])
    for y in range(0, 150 - hh, 3):
        for x in range(0, 120 - ww, 3):
            s = m[y:y + hh, x:x + ww].mean()
            if s > best:
                best, pos = s, (x, y)
    x, y = pos; W, H = ref.size
    return ref.crop((int(x / 120 * W), int(y / 150 * H), int((x + ww) / 120 * W), int((y + hh) / 150 * H))), float(best)


# ---------- colour grade ----------
def grade_to_reference(img, ref, strength=0.7, sky_img=None, sky_ref=None):
    """Move the render's colour statistics (Lab mean/spread) toward the reference's, building and sky separately."""
    img = img.convert("RGB"); ref = ref.convert("RGB")
    s1 = sky_img or segment.auto_sky(img, 5)[0]; s2 = sky_ref or segment.auto_sky(ref, 5)[0]
    a, b = np.array(img), np.array(ref)
    la, lb = _lab(a), _lab(b)
    ma = np.array(s1.resize(img.size)) > 128; mb = np.array(s2.resize(ref.size)) > 128
    # the building in the reference: central columns, below the sky, above the road
    h, w = b.shape[:2]; mb_b = (~mb); mb_b[: int(h * 0.12)] = False; mb_b[int(h * 0.9):] = False; mb_b[:, : int(w * 0.2)] = False; mb_b[:, int(w * 0.84):] = False
    ha, wa = a.shape[:2]; ma_b = (~ma); ma_b[int(ha * 0.9):] = False
    out = la.copy()
    for src_m, ref_m, sel in ((ma_b, mb_b, ~ma), (ma, mb, ma)):
        if src_m.sum() < 50 or ref_m.sum() < 50:
            continue
        mu_a, sd_a = la[src_m].mean(0), la[src_m].std(0) + 1e-3
        mu_b, sd_b = lb[ref_m].mean(0), lb[ref_m].std(0) + 1e-3
        gain = np.clip(sd_b / sd_a, 0.6, 1.6)
        tgt = (la - mu_a) * gain + mu_b
        w_ = (sel.astype(np.float32) * float(strength))[..., None]
        out = out * (1 - w_) + tgt * w_ if True else out
    return Image.fromarray(_rgb(out))


def sky_from_reference(img, ref, relight=0.2, patch=None):
    """patch: optional sky piece the user picked from the reference (PIL image); else the cleanest sky window is found."""
    sk = segment.auto_sky(img, 5)[0]
    k = np.array(sk) > 127                                   # grow 2 px so the old pale edge pixels are replaced too
    sk = Image.fromarray(cv2.dilate(k.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255)
    quality = 1.0
    if patch is None: patch, quality = best_sky_patch(ref)
    return skymod.swap_sky(img, sk, custom=patch, relight=relight), quality


# ---------- foliage from the reference, aligned by building size ----------
def _foliage_alpha(a):
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h > 22) & (h < 85) & (s > 55) & (v > 25)                 # greens and yellow-greens, not the blue sky (hue ~105)
    dark = (v < 70) & (h > 15) & (h < 90) & (s > 30)
    m = (green | dark).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 1.0)


def add_foliage_from_reference(img, ref, side_frac=0.24, strength=1.0, ref_sky=None, img_sky=None, ref_box=None, img_box=None):
    """Copy the reference's side trees (left and right strips) over the render, scaled so the buildings line up."""
    img = img.convert("RGB"); ref = ref.convert("RGB")
    rb = ref_box or building_box(ref, ref_sky); ib = img_box or building_box(img, img_sky)   # give boxes when trees/neighbours confuse detection
    rw, ih = rb[1] - rb[0], ib[1] - ib[0]
    if ib[0] < img.size[0] * 0.08 and img.size[0] - ib[1] < img.size[0] * 0.08:
        return img, 0.0                                   # no room beside the building (wide or cropped view): trees would land on it
    s = (ih / max(rw, 1))
    W, H = img.size; RW, RH = ref.size
    ra = np.array(ref)
    alpha = _foliage_alpha(ra)
    sm = np.array((ref_sky or segment.auto_sky(ref, 5)[0]).resize(ref.size)) > 128
    alpha = np.where(sm, 0, alpha).astype(np.uint8)                       # never copy sky
    # building columns of the reference are kept out: only strips left and right of the facade
    keep = np.zeros_like(alpha); keep[:, : max(rb[0] - int(RW * 0.01), 0)] = 255; keep[:, min(rb[1] + int(RW * 0.01), RW):] = 255
    alpha = cv2.bitwise_and(alpha, keep)
    layer = Image.fromarray(np.dstack([ra, alpha]), "RGBA")
    # scale about the facade, then shift so the facade centres coincide
    nw, nh = int(RW * s), int(RH * s)
    layer = layer.resize((nw, nh), Image.LANCZOS)
    cx_ref, cx_img = (rb[0] + rb[1]) / 2 * s, (ib[0] + ib[1]) / 2
    ox = int(cx_img - cx_ref)
    oy = int(ib[2] - rb[2] * s)                                           # roofs line up
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0)); canvas.paste(layer, (ox, oy), layer)
    ca = np.array(canvas).astype(np.float32); a = np.array(img).astype(np.float32)
    al = ca[..., 3:4] / 255.0 * float(strength)
    out = a * (1 - al) + ca[..., :3] * al
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), s


# ---------- wet road ----------
def wet_road(img, base_y, strength=0.45, tint=(120, 130, 160)):
    """Mirror the building base into the road below base_y (fraction 0..1), blurred and fading, like wet asphalt."""
    img = img.convert("RGB"); W, H = img.size; y0 = int(np.clip(base_y, 0.5, 0.97) * H)
    a = np.array(img).astype(np.float32)
    n = H - y0
    if n < 8:
        return img
    src = a[max(0, y0 - n):y0][::-1]
    if src.shape[0] < n:
        src = np.pad(src, ((0, n - src.shape[0]), (0, 0), (0, 0)), mode="edge")
    refl = cv2.GaussianBlur(src, (0, 0), max(2, W / 120))
    fade = np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None, None] ** 1.4
    road = a[y0:]
    mix = road * (1 - fade * strength) + (refl * 0.75 + np.array(tint, np.float32) * 0.25) * fade * strength
    out = a.copy(); out[y0:] = mix
    # a few long horizontal streaks of light on the wet surface
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# ---------- lights ----------
def _glow(shape, pts, radius, color, strength):
    H, W = shape; g = np.zeros((H, W, 3), np.float32); col = np.array(color, np.float32) / 255
    for x, y in pts:
        layer = np.zeros((H, W), np.float32); cv2.circle(layer, (int(x), int(y)), max(1, int(radius * 0.25)), 1.0, -1)
        g += cv2.GaussianBlur(layer, (0, 0), radius)[..., None] * col * strength * radius * 2.5
    return g


def add_downlights(img, area_mask, count=6, color=(255, 214, 150), radius=None, strength=1.0):
    """Recessed downlights spaced evenly along the middle of a selected soffit/ceiling area."""
    img = img.convert("RGB"); W, H = img.size
    m = np.array(area_mask.resize((W, H))) > 127
    ys, xs = np.where(m)
    if len(xs) < 20:
        return img
    x0, x1 = xs.min(), xs.max(); radius = radius or max(5, W / 90)
    pts = []
    for i in range(count):
        x = int(x0 + (x1 - x0) * (i + 0.5) / count)
        col = np.where(m[:, x])[0]
        if len(col):
            pts.append((x, int(np.median(col))))
    a = np.array(img).astype(np.float32)
    a += _glow((H, W), pts, radius, color, strength)
    for x, y in pts:                                                        # the bright lamp disc itself
        cv2.circle(a, (x, y), max(1, int(radius * 0.28)), (255, 250, 235), -1)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def add_trim_glow(img, glass_mask, color=(255, 226, 170), width=None, strength=0.9):
    """Soft warm LED outline hugging the edge of the selected openings (arched windows)."""
    img = img.convert("RGB"); W, H = img.size
    m = (np.array(glass_mask.resize((W, H))) > 127).astype(np.uint8)
    w = int(width or max(2, W / 260))
    edge = cv2.dilate(m, np.ones((2 * w + 1, 2 * w + 1), np.uint8)) - cv2.erode(m, np.ones((3, 3), np.uint8))
    glow = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), w * 3) * 1.6 + cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 1.0)
    a = np.array(img).astype(np.float32)
    a += np.clip(glow, 0, 1)[..., None] * np.array(color, np.float32) * strength
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def add_wall_lamps(img, points, color=(255, 210, 140), size=None, strength=1.0):
    """Small black wall lamps at (x, y) fractions with an up/down light cone on the wall."""
    img = img.convert("RGB"); W, H = img.size; size = size or max(6, W / 55)
    a = np.array(img).astype(np.float32)
    for fx, fy in points:
        x, y = int(fx * W), int(fy * H)
        cone = np.zeros((H, W), np.float32)
        for sgn in (-1, 1):
            tri = np.array([[x, y], [x - size * 1.6, y + sgn * size * 3.4], [x + size * 1.6, y + sgn * size * 3.4]], np.int32); cv2.fillPoly(cone, [tri], 1.0)
        cone = cv2.GaussianBlur(cone, (0, 0), size * 0.9)
        a += cone[..., None] * np.array(color, np.float32) / 255 * 120 * strength
        cv2.rectangle(a, (int(x - size / 2), int(y - size * 0.9)), (int(x + size / 2), int(y + size * 0.9)), (25, 25, 28), -1)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def arch_hulls(mask, min_area=400, close=15):
    """Split a selection into separate filled arch shapes (one convex hull per blob)."""
    m = (np.array(mask) > 127).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) > min_area:
            h = np.zeros_like(m); cv2.fillPoly(h, [cv2.convexHull(c)], 1); out.append(h)
    return out


def dark_glass(img, hull, tint=(34, 40, 48), amount=0.72, frame=None, mullions=3, sky=None, edges=None):
    """Make an opening read as dark reflective glass with a black steel frame and thin mullion grid."""
    img = img.convert("RGB"); a = np.array(img).astype(np.float32); H, W = a.shape[:2]
    m = hull.astype(np.uint8); ys, xs = np.nonzero(m)
    if len(ys) == 0: return img
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    f = frame or max(2, int((x1 - x0) / 22))
    inner = cv2.erode(m, np.ones((2 * f + 1, 2 * f + 1), np.uint8))
    soft = cv2.GaussianBlur(inner.astype(np.float32), (0, 0), 1.2)[..., None]
    # vertical gradient: lighter reflection near the top, dark towards the bottom
    g = np.linspace(1.0, 0.0, H, dtype=np.float32)[:, None, None]
    base = np.array(tint, np.float32)[None, None] * (0.6 + 0.8 * (1 - g)) + (np.array(sky or (120, 150, 190), np.float32)[None, None] * 0.35 * g)
    lum = a.mean(2, keepdims=True) / 255
    glass = base + lum * 55                                  # keep some of the interior detail
    a = a * (1 - soft * amount) + glass * soft * amount
    frame_zone = (m - inner).astype(np.float32)[..., None]
    a = a * (1 - frame_zone * 0.92) + np.array((18, 18, 20), np.float32) * frame_zone * 0.92
    lines = np.zeros((H, W), np.uint8)
    if edges is not None:   # follow the model's own pane lines instead of a made-up grid
        lines = cv2.dilate((edges > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        mullions = 0
    for i in range(1, mullions + 1): cv2.line(lines, (x0 + (x1 - x0) * i // (mullions + 1), y0), (x0 + (x1 - x0) * i // (mullions + 1), y1), 1, max(1, f // 2))
    for yy in (np.linspace(y0 + (y1 - y0) * .3, y1, 4)[:-1] if edges is None else []): cv2.line(lines, (x0, int(yy)), (x1, int(yy)), 1, max(1, f // 2))
    lines = (lines * m).astype(np.float32)[..., None]
    a = a * (1 - lines * .9) + np.array((18, 18, 20), np.float32) * lines * .9
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def glow_outline(img, hull, color=(255, 226, 170), width=None, strength=0.9):
    """Warm LED line just outside one opening only (no merging between neighbours)."""
    img = img.convert("RGB"); H, W = hull.shape; w = int(width or max(2, W / 300))
    edge = (cv2.dilate(hull, np.ones((2 * w + 1, 2 * w + 1), np.uint8)) - cv2.erode(hull, np.ones((3, 3), np.uint8))).astype(np.float32)
    glow = cv2.GaussianBlur(edge, (0, 0), w * 2.5) * 1.1 + cv2.GaussianBlur(edge, (0, 0), 0.8)
    a = np.array(img).astype(np.float32) + np.clip(glow, 0, 1)[..., None] * np.array(color, np.float32) * strength
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def remove_region(img, box, pad=6):
    """Paint out an unwanted object (e.g. a hallucinated car) by filling from surrounding pixels."""
    img = img.convert("RGB"); a = np.array(img); H, W = a.shape[:2]
    x0, y0, x1, y1 = box; m = np.zeros((H, W), np.uint8); m[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = 255
    return Image.fromarray(cv2.inpaint(a, m, 9, cv2.INPAINT_TELEA))


def pointed_arch(shape, x0, x1, apex_y, spring_y, base_y, n=40):
    """Filled gothic/pointed arch mask (H, W) uint8 from a bounding box, spring line and apex."""
    H, W = shape; xm = (x0 + x1) / 2
    t = np.linspace(0, 1, n)
    left = [(x0 + (xm - x0) * (u ** 2.2), spring_y + (apex_y - spring_y) * u) for u in t]   # curve bows outward then meets at the point
    right = [(x1 - (x1 - xm) * (u ** 2.2), spring_y + (apex_y - spring_y) * u) for u in t]
    pts = [(x0, base_y)] + left + right[::-1] + [(x1, base_y)]
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 1); return m


def lock_structure(img, src, strength=0.35, skip=None):
    """Re-draw the model's own edges softly where the render lost them (keeps proportions faithful).
    skip: optional 0/1 mask (render size) of regions to leave alone, e.g. sky and trees."""
    img = img.convert("RGB"); W, H = img.size
    from .scoring import _edges, _dil
    e_in = _edges(src, (W, H)); e_out = _dil(_edges(img, (W, H)), 2)
    miss = (e_in & ~e_out).astype(np.uint8)
    if skip is not None: miss &= (1 - (skip > 0)).astype(np.uint8)
    line = miss.astype(np.float32)[..., None]
    a = np.array(img).astype(np.float32) * (1 - line * strength) + 20 * line * strength
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# ---------- automatic arch detection ----------
def _arch_template(w, h, ratio=0.4, kind="pointed"):
    T = np.zeros((int(h) + 5, int(w) + 5), np.float32)
    if kind == "round":
        r = w / 2; th = np.linspace(np.pi, 2 * np.pi, 50)
        arc = [(r + r * np.cos(t), r + r * np.sin(t)) for t in th]
        lines = [[(0, h), (0, r)] + arc[:1], arc, arc[-1:] + [(w, r), (w, h)]]
    else:
        t = np.linspace(0, 1, 40); spring = h * ratio; xm = w / 2
        left = [(xm * (u ** 2.2), spring * (1 - u)) for u in t]
        right = [(w - xm * (u ** 2.2), spring * (1 - u)) for u in t]
        lines = [[(0, h)] + left, [(w, h)] + right]
    for pts in lines:
        cv2.polylines(T, [np.round(np.array(pts, np.float32) + 2).astype(np.int32)], False, 1.0, 1)
    return T


def _opening_contrast(lab, box, kind):
    """How different the inside of a candidate opening is from the wall just around it (Lab distance).
    Real openings (glass, recesses) differ clearly; brick strips and pilasters that merely fit the outline do not."""
    H, W = lab.shape[:2]; x, y, w, h = box
    m = (round_arch((H, W), x + .1 * w, x + .9 * w, y + .06 * h, y + h) if kind == "round"
         else pointed_arch((H, W), x + .1 * w, x + .9 * w, y + .06 * h, y + .42 * h, y + h))
    ring = cv2.dilate(m, np.ones((15, 15), np.uint8)) - cv2.dilate(m, np.ones((5, 5), np.uint8)); inn = cv2.erode(m, np.ones((5, 5), np.uint8))
    if inn.sum() < 30 or ring.sum() < 30: return 0.0
    return float(np.linalg.norm(lab[inn > 0].mean(0) - lab[ring > 0].mean(0)))


def _detect_kind(M, w0, h0, kind, lab=None, strict=0.5):
    thr = 0.08 * (1.5 - strict); cf = 0.5 + strict            # strict 0.5 = the tuned defaults; higher = fewer, surer arches

    cands = []; loose = []
    aspects = (1.8, 2.3, 2.9, 3.6) if kind == "pointed" else (1.2, 1.5, 1.9, 2.4)
    for w in range(max(8, int(w0 * 0.045)), int(w0 * 0.14) + 1, 3):
        for asp in aspects:
            h = int(w * asp)
            if h >= h0 * 0.33: continue                      # an opening is a fraction of the facade, never most of it
            T = _arch_template(w, h, kind=kind); sc = 1 - cv2.matchTemplate(M, T, cv2.TM_CCORR) / T.sum()
            ys, xs = np.where(sc < thr)
            cands += [(x, y, w, h, float(sc[y, x])) for y, x in zip(ys, xs)]
            ys, xs = np.where((sc >= thr) & (sc < thr * 1.9))        # outlines partly hidden (end arches, door arch): only used to complete a row
            loose += [(x, y, w, h, float(sc[y, x])) for y, x in zip(ys, xs)]
    if lab is not None:                       # only openings that really differ from the wall around them may compete
        good, tried = [], 0
        for c in sorted(cands, key=lambda c: -(c[2] * c[3]))[:6000]:
            con = _opening_contrast(lab, c[:4], kind)
            if con >= 9 * cf: good.append((c, con))
            if len(good) >= 600: break
        good.sort(key=lambda t: -(min(t[1], 45.0) * (t[0][2] * t[0][3]) ** 0.5))   # clear contrast first, bigger breaks ties
        cands = [t[0] for t in good]
    else:
        cands.sort(key=lambda c: -(c[2] * c[3]))
    keep = []; scores = {}
    for x, y, w, h, c in cands:
        ok = True
        for k in keep:
            ix = min(x + w, k[0] + k[2]) - max(x, k[0]); iy = min(y + h, k[1] + k[3]) - max(y, k[1])
            if ix > 0 and iy > 0 and ix * iy > 0.3 * min(w * h, k[2] * k[3]): ok = False; break
        if ok: keep.append((x, y, w, h)); scores[(x, y, w, h)] = c
        if len(keep) >= 40: break
    best = []; area = lambda g: sum(k[2] * k[3] for k in g)
    for ref in keep:           # real arches: same sill line, similar height AND width, side by side
        grp = [k for k in keep if abs((k[1] + k[3]) - (ref[1] + ref[3])) <= 0.045 * h0
               and 0.6 <= k[3] / ref[3] <= 1.6 and 0.65 <= k[2] / ref[2] <= 1.5]
        if lab is not None:                  # drop look-alikes that are not a different surface from their surroundings
            con = {k: _opening_contrast(lab, k, kind) for k in grp}
            grp = [k for k in grp if con[k] >= 6 * cf]
            if not grp or np.mean([con[k] for k in grp]) < 14 * cf: continue
        grp = sorted(grp, key=lambda k: k[0])
        if any(min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]) > 0.3 * min(a[2], b[2]) for a, b in zip(grp, grp[1:])):
            continue         # arches in a row stand side by side; boxes sitting on top of each other are stair/roof lines, not openings
        if area(grp) > area(best): best = grp
    if len(best) >= 2:         # complete the row: narrower end arches (seen at an angle) next to the group still belong to it
        mw = float(np.median([k[2] for k in best])); mh = float(np.median([k[3] for k in best])); sill = float(np.median([k[1] + k[3] for k in best]))
        for k in keep:
            if k in best: continue
            gap = min(max(k[0] - (b[0] + b[2]), b[0] - (k[0] + k[2])) for b in best)
            if (abs((k[1] + k[3]) - sill) <= 0.06 * h0 and 0.45 <= k[2] / mw <= 1.5 and 0.5 <= k[3] / mh <= 1.6
                    and -0.1 * mw <= gap <= 1.3 * mw and (lab is None or _opening_contrast(lab, k, kind) >= 9 * cf)):
                best = best + [k]; scores.setdefault(k, 0.1)
        if lab is not None and loose:      # second chance for end arches whose outline is only partly visible: must differ clearly from the wall
            mw = float(np.median([k[2] for k in best])); mh = float(np.median([k[3] for k in best])); sill = float(np.median([k[1] + k[3] for k in best]))
            near = [c for c in loose if abs((c[1] + c[3]) - sill) <= 0.06 * h0 and 0.45 <= c[2] / mw <= 1.5 and 0.45 <= c[3] / mh <= 1.6]
            for c in sorted(near, key=lambda c: c[4])[:400]:
                k = c[:4]
                gap = min(max(k[0] - (b[0] + b[2]), b[0] - (k[0] + k[2])) for b in best)
                if not (-0.1 * mw <= gap <= 1.3 * mw):
                    continue
                if any(min(k[0] + k[2], b[0] + b[2]) - max(k[0], b[0]) > 0.15 * min(k[2], b[2]) for b in best):
                    continue
                if _opening_contrast(lab, k, kind) >= 14 * cf:
                    best = best + [k]; scores.setdefault(k, 0.12)
    return sorted(best, key=lambda k: k[0]), (float(np.mean([scores[k] for k in best])) if best else 1.0)


def detect_arches(img, min_count=2, max_found=10, kind="auto", return_kind=False, strict=0.5):
    """Find arch openings (kind "pointed", "round" or "auto"). Returns [(x, y, w, h)] in image pixels, left to
    right (and the kind when return_kind). Edge-map outline matching; keeps the biggest row of similar arches that
    share a sill line, so a single stray match is dropped. May return [] when there are none."""
    im = np.array(img.convert("RGB")); H, W = im.shape[:2]
    s = min(1.0, 560.0 / max(H, W))
    small = cv2.resize(im, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else im
    h0, w0 = small.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (0, 0), 1.0)
    M = (cv2.distanceTransform((cv2.Canny(g, 30, 90) == 0).astype(np.uint8), cv2.DIST_L2, 3) <= 1.5).astype(np.float32)
    kinds = ["pointed", "round"] if kind == "auto" else [kind]
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    res = {k: _detect_kind(M, w0, h0, k, lab, float(np.clip(strict, 0.0, 1.0))) for k in kinds}
    qual = {k: v[1] for k, v in res.items()}; res = {k: v[0] for k, v in res.items() if len(v[0]) >= min_count}
    if not res: return ([], None) if return_kind else []
    k = "pointed" if "pointed" in res else next(iter(res))                     # gothic first: round outlines also fit plain pilasters
    boxes = [(int(x / s), int(y / s), int(w / s), int(h / s)) for x, y, w, h in res[k][:max_found]]
    return (boxes, k) if return_kind else boxes


def round_arch(shape, x0, x1, top_y, base_y, n=40):
    """Filled round (semicircular) arch mask: vertical sides, semicircle on top."""
    H, W = shape; r = (x1 - x0) / 2; cx = (x0 + x1) / 2; cy = top_y + r
    th = np.linspace(np.pi, 2 * np.pi, n)
    pts = [(x0, base_y)] + [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in th] + [(x1, base_y)]
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 1); return m


def arch_masks(img, boxes=None, kind=None):
    """Arch masks (uint8 0/1, image size) for detected or supplied (x, y, w, h) boxes, shrunk from the trim to the glass."""
    W, H = img.size
    if boxes is None: boxes, kind = detect_arches(img, return_kind=True)
    out = []
    for x, y, w, h in boxes:
        if kind == "round": out.append(round_arch((H, W), x + 0.1 * w, x + 0.9 * w, y + 0.06 * h, y + h))
        else: out.append(pointed_arch((H, W), x + 0.1 * w, x + 0.9 * w, y + 0.06 * h, y + 0.42 * h, y + h))
    return out


def arches_from_boxes(mask, kind="round", min_area=200):
    """Each painted blob (a rough rectangle is enough) becomes one clean arch filling its bounding box."""
    m = (np.array(mask) > 127).astype(np.uint8); H, W = m.shape
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area or h < w * 0.8: continue
        out.append(round_arch((H, W), x, x + w, y, y + h) if kind == "round" else pointed_arch((H, W), x, x + w, y, y + 0.4 * h, y + h))
    return out


def arches_exact(size, boxes, kind="round"):
    """Arch masks for user-placed (x, y, w, h) boxes, used exactly as given (no shrinking)."""
    W, H = size; out = []
    for x, y, w, h in boxes:
        if w < 4 or h < 4: continue
        out.append(round_arch((H, W), x, x + w, y, y + h) if kind == "round" else pointed_arch((H, W), x, x + w, y, y + 0.4 * h, y + h))
    return out


# ---------- reflective ground strip ----------
def add_reflection_ground(img, frac=0.12, wet=0.55):
    """Extend the picture downward with a darkened, blurred mirror of its lower part (wet road / polished floor)."""
    img = img.convert("RGB"); a = np.array(img); H, W = a.shape[:2]; n = max(8, int(H * frac))
    src = a[max(0, H - n):][::-1].astype(np.float32)
    if src.shape[0] < n: src = np.vstack([src, np.repeat(src[-1:], n - src.shape[0], 0)])
    src = cv2.GaussianBlur(src, (0, 0), max(1.0, W / 400))
    fade = np.linspace(1.0, 0.35, n, dtype=np.float32)[:, None, None]
    road = np.array(a[-max(3, H // 60):].reshape(-1, 3).mean(0), np.float32)
    strip = (src * wet + road * (1 - wet)) * fade * 0.85 + road * (1 - fade) * 0.15
    return Image.fromarray(np.vstack([a, np.clip(strip, 0, 255).astype(np.uint8)]))


def reflect_glass(img, hull, sky=(150, 185, 225), strength=0.35, frame=True):
    """Reflection only: keeps whatever is behind the glass (real windows, rooms) and lays a soft sky gradient
    with a diagonal sheen over it. For openings that already show real detail."""
    img = img.convert("RGB"); a = np.array(img).astype(np.float32); H, W = a.shape[:2]
    m = cv2.GaussianBlur(hull.astype(np.float32), (0, 0), 1.2)[..., None]
    ys, xs = np.nonzero(hull)
    if len(ys) == 0: return img
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    g = np.clip((np.arange(H)[:, None] - y0) / max(1, y1 - y0), 0, 1)
    sheen = np.clip(1 - np.abs(((np.arange(W)[None, :] - x0) / max(1, x1 - x0) + g * 0.6) % 1.0 - 0.5) * 7, 0, 1)
    refl = np.array(sky, np.float32)[None, None] * (1.0 - 0.45 * g)[..., None] + 255 * (sheen * 0.35)[..., None]
    a = a * (1 - m * strength) + refl * m * strength
    if frame:
        ring = (cv2.dilate(hull, np.ones((5, 5), np.uint8)) - cv2.erode(hull, np.ones((5, 5), np.uint8))).astype(np.float32)[..., None]
        a = a * (1 - ring * 0.35) + np.array((20, 20, 22), np.float32) * ring * 0.35
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def colour_lock(out, src, strength=0.85, sky_mask=None, sky_strength=0.0):
    """Put the INPUT model's own colours back onto a render: keep the render's lightness/detail (L) but pull the
    chroma (a,b) toward the input's locally-averaged chroma. Sky is left to the render. Returns an RGB image."""
    out = out.convert("RGB")
    W, H = out.size
    s = src.convert("RGB").resize((W, H), Image.LANCZOS)
    sig = max(2.0, W / 90)
    lo = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2LAB).astype(np.float32)
    ls = cv2.cvtColor(np.array(s), cv2.COLOR_RGB2LAB).astype(np.float32)
    ab_s = cv2.GaussianBlur(ls[..., 1:], (0, 0), sig)
    w = np.full((H, W), float(strength), np.float32)
    try:
        sk = sky_mask if sky_mask is not None else segment.auto_sky(src)[0]
        sk = np.array(sk.resize((W, H), Image.BILINEAR), np.float32) / 255.0
        sk = cv2.GaussianBlur(sk, (0, 0), 3)
        w = w * (1.0 - sk) + sky_strength * sk          # sky: the render's own unless asked to follow the model's sky
    except Exception:
        pass
    # near-grey input pixels (white/glass) carry little colour information: do not push the render toward grey there
    chroma = np.hypot(ab_s[..., 0] - 128, ab_s[..., 1] - 128)
    w *= np.clip(chroma / 10.0, 0.25, 1.0)
    lo[..., 1:] = lo[..., 1:] * (1 - w[..., None]) + ab_s * w[..., None]
    return Image.fromarray(cv2.cvtColor(np.clip(lo, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB))


def restore_from_original(out, src, mask, feather=3):
    """Paste pixels of the original model (same framing) into the render inside a painted mask (name plate, gate, ...)."""
    out = out.convert("RGB")
    s = src.convert("RGB").resize(out.size, Image.LANCZOS)
    m = mask.convert("L").resize(out.size, Image.BILINEAR)
    if feather:
        m = m.filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(s, out, m)


def _glass_like(src, boxes, kind):
    """Extra openings in the INPUT that look like the detected glass (same colour, tall, in the same band), so arches the
    template matcher missed (partly hidden, smaller) are still treated as glass. Returns masks in src size."""
    a = np.array(src.convert("RGB")); H, W = a.shape[:2]
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    ms = arch_masks(src, boxes, kind)
    inside = np.zeros((H, W), bool)
    for m in ms: inside |= m > 0
    if inside.sum() < 50: return []
    med = np.median(lab[inside], 0); sd = lab[inside].std(0) + 6
    y0 = min(b[1] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
    bw = float(np.median([b[2] for b in boxes]))
    x0 = max(0, int(min(b[0] for b in boxes) - 2.2 * bw)); x1 = min(W, int(max(b[0] + b[2] for b in boxes) + 2.2 * bw))
    d = np.abs(lab - med) / sd
    cand = (d[..., 1:].max(2) < 2.2) & (np.abs(lab[..., 0] - med[0]) < 55)
    band = np.zeros((H, W), bool); band[y0:y1, x0:x1] = True
    cand = (cand & band & ~inside).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8); out = []
    ref_area = np.median([b[2] * b[3] for b in boxes])
    for k in range(1, n):
        x, y, w, h, ar = st[k]
        if h < 1.5 * w or ar < 0.25 * ref_area or ar > 1.2 * ref_area or w > 1.3 * bw: continue
        out.append(((lbl == k)).astype(np.uint8))
    return out


def _wood_in_openings(out, boxes):
    """Pixels inside the arch band that look like brown wood (dark, warm), grouped into one hull per opening.
    Follows what was actually drawn, so it stays aligned even when the render shifts the arches a little."""
    a = np.array(out.convert("RGB")); H, W = a.shape[:2]
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    y0 = int(max(0, min(b[1] for b in boxes) - 0.05 * H)); y1 = int(min(H, max(b[1] + 1.12 * b[3] for b in boxes)))
    bw = float(np.median([b[2] for b in boxes]))
    x0 = int(max(0, min(b[0] for b in boxes) - 0.8 * bw)); x1 = int(min(W, max(b[0] + b[2] for b in boxes) + 0.8 * bw))
    wood = (lab[..., 0] < 125) & (lab[..., 1] - 128 > 6)
    band = np.zeros((H, W), bool); band[y0:y1, x0:x1] = True
    m = (wood & band).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); hulls = []
    ref = np.median([b[2] * b[3] for b in boxes])
    for k in range(1, n):
        x, y, w, h, ar = st[k]
        if ar < 0.2 * ref or ar > 2.0 * ref or h < 1.2 * w or w > 1.6 * bw: continue
        comp = (lbl == k)
        rw = comp.sum(1); rows = np.nonzero(rw >= 0.5 * rw.max())[0]          # rows where the opening is really wide (drops spill-over)
        cols = np.nonzero(comp[rows.min():rows.max() + 1].sum(0) >= 0.25 * (rows.max() - rows.min() + 1))[0]
        if len(cols) < 4: continue
        cx0, cx1, ty, by = cols.min(), cols.max() + 1, y, rows.max() + 1
        near = min(boxes, key=lambda b: abs((b[0] + b[2] / 2) - (cx0 + cx1) / 2))
        by = int(min(by, near[1] + 1.08 * near[3]))      # never below the sill of the nearest detected arch
        hulls.append(pointed_arch((H, W), cx0, cx1, ty, ty + 0.4 * (by - ty), by))
    return hulls


def glass_lock(out, src, amount=0.9):
    """The model's glass arches must stay glass. Arches are located in the render and the INPUT; wood-coloured pixels
    inside them (what the AI draws instead of glass) become dark reflective glass with a thin frame.
    Returns (image, number of openings changed)."""
    out = out.convert("RGB")
    ro, rk = detect_arches(out, return_kind=True)
    si, sk = detect_arches(src, return_kind=True)
    kind = rk or sk
    if not kind:
        return out, 0
    sx, sy = out.size[0] / src.size[0], out.size[1] / src.size[1]
    boxes = list(ro) if rk == kind else []
    for x, y, w, h in (si if sk == kind else []):
        boxes.append((x * sx, y * sy, w * sx, h * sy))
    hulls = _wood_in_openings(out, boxes)
    sky = tuple(int(v) for v in np.array(out.crop((0, 0, out.size[0], max(2, out.size[1] // 12)))).reshape(-1, 3).mean(0))
    for hl in hulls:
        out = dark_glass(out, hl, amount=amount, sky=sky)
    return out, len(hulls)
