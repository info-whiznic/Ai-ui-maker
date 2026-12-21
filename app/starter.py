"""Starter cut-outs drawn by the app itself (no third-party images, no licence questions).
They are simple stylised shapes: good for massing and early concepts, not photoreal. Import real photos for final images."""
import cv2
import numpy as np
from PIL import Image


def _finish(rgb, alpha):
    a = cv2.GaussianBlur(alpha, (0, 0), 0.8)
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255), np.clip(a, 0, 255)]).astype(np.uint8), "RGBA")


def _blob_tree(seed, crown=(72, 130, 70), trunk=(90, 64, 44), w=240, h=360, round_crown=True):
    rng = np.random.default_rng(seed)
    rgb = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
    cv2.rectangle(rgb, (w // 2 - 9, int(h * 0.55)), (w // 2 + 9, h - 4), trunk, -1); cv2.rectangle(al, (w // 2 - 9, int(h * 0.55)), (w // 2 + 9, h - 4), 255, -1)
    cx, cy = w // 2, int(h * 0.36)
    for i in range(90):
        r = rng.uniform(28, 52); ang = rng.uniform(0, 6.28); d = rng.uniform(0, 70 if round_crown else 50)
        x, y = int(cx + np.cos(ang) * d), int(cy + np.sin(ang) * d * (0.9 if round_crown else 1.4))
        shade = 0.7 + 0.5 * (1 - (y - (cy - 90)) / 180) + rng.uniform(-0.08, 0.08)           # lighter on top
        col = tuple(float(c * shade) for c in crown)
        cv2.circle(rgb, (x, y), int(r), col, -1); cv2.circle(al, (x, y), int(r), 255, -1)
    return _finish(rgb, al)


def _shrub(seed):
    rng = np.random.default_rng(seed); w, h = 220, 150
    rgb = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
    for i in range(60):
        x, y, r = rng.uniform(30, w - 30), rng.uniform(55, h - 25), rng.uniform(16, 32)
        sh = 0.7 + 0.5 * (1 - y / h); cv2.circle(rgb, (int(x), int(y)), int(r), (60 * sh, 120 * sh, 62 * sh), -1); cv2.circle(al, (int(x), int(y)), int(r), 255, -1)
    return _finish(rgb, al)


def _planter():
    w, h = 160, 230; rgb = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
    cv2.rectangle(rgb, (40, 150), (120, h - 3), (88, 84, 80), -1); cv2.rectangle(al, (40, 150), (120, h - 3), 255, -1)
    rng = np.random.default_rng(3)
    for i in range(34):
        x, y, r = rng.uniform(40, 120), rng.uniform(50, 150), rng.uniform(14, 26)
        cv2.circle(rgb, (int(x), int(y)), int(r), (64 * (0.8 + y / 400), 124 * (0.8 + y / 400), 68), -1); cv2.circle(al, (int(x), int(y)), int(r), 255, -1)
    return _finish(rgb, al)


def _person(seed, top, bottom, skin=(196, 150, 120)):
    rng = np.random.default_rng(seed); w, h = 90, 300
    rgb = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
    def poly(pts, col):
        p = np.array(pts, np.int32); cv2.fillPoly(rgb, [p], col); cv2.fillPoly(al, [p], 255)
    cv2.circle(rgb, (45, 28), 20, skin, -1); cv2.circle(al, (45, 28), 20, 255, -1)
    poly([(26, 54), (64, 54), (70, 160), (20, 160)], top)                             # torso
    poly([(20, 56), (10, 150), (20, 152), (28, 70)], top); poly([(70, 56), (80, 150), (70, 152), (62, 70)], top)   # arms
    poly([(22, 158), (68, 158), (60, 292), (47, 292), (45, 190), (43, 292), (30, 292)], bottom)                      # legs
    return _finish(rgb, al)


def _car(seed, body=(150, 30, 34)):
    w, h = 460, 170; rgb = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
    def poly(pts, col):
        p = np.array(pts, np.int32); cv2.fillPoly(rgb, [p], col); cv2.fillPoly(al, [p], 255)
    poly([(10, 120), (30, 80), (120, 70), (160, 28), (320, 28), (380, 72), (440, 84), (452, 120), (452, 138), (10, 138)], body)
    poly([(135, 72), (170, 38), (230, 38), (230, 72)], (60, 80, 100)); poly([(240, 72), (240, 38), (315, 38), (352, 72)], (60, 80, 100))   # windows
    for cx in (105, 360):
        cv2.circle(rgb, (cx, 138), 30, (25, 25, 28), -1); cv2.circle(al, (cx, 138), 30, 255, -1); cv2.circle(rgb, (cx, 138), 14, (150, 150, 155), -1)
    return _finish(rgb, al)


def _swing():
    """Hanging round swing chair: two ropes, a cane ring and a cushion (balcony / terrace accent)."""
    w, h = 170, 300; rgb = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
    cv2.line(rgb, (85, 0), (85, 130), (60, 56, 52), 3); cv2.line(al, (85, 0), (85, 130), 255, 3)
    cv2.ellipse(rgb, (85, 200), (62, 72), 0, 0, 360, (150, 112, 70), 9); cv2.ellipse(al, (85, 200), (62, 72), 0, 0, 360, 255, 9)
    cv2.ellipse(rgb, (85, 215), (50, 52), 0, 0, 360, (222, 214, 198), -1); cv2.ellipse(al, (85, 215), (50, 52), 0, 0, 360, 255, -1)
    cv2.ellipse(rgb, (85, 235), (54, 24), 0, 0, 180, (190, 90, 70), -1); cv2.ellipse(al, (85, 235), (54, 24), 0, 0, 180, 255, -1)
    return _finish(rgb, al)


def _pot_plant(seed=5):
    """Terracotta pot with a leafy plant (balcony / rooftop)."""
    rng = np.random.default_rng(seed); w, h = 140, 210; rgb = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
    pts = np.array([(38, 140), (102, 140), (94, h - 3), (46, h - 3)], np.int32); cv2.fillPoly(rgb, [pts], (168, 92, 62)); cv2.fillPoly(al, [pts], 255)
    for i in range(46):
        x, y, r = rng.uniform(28, 112), rng.uniform(20, 140), rng.uniform(10, 22)
        sh = 0.75 + 0.45 * (1 - y / 150); cv2.circle(rgb, (int(x), int(y)), int(r), (58 * sh, 128 * sh, 66 * sh), -1); cv2.circle(al, (int(x), int(y)), int(r), 255, -1)
    return _finish(rgb, al)


def starter_set():
    """[(name, category, RGBA image)]"""
    return [
        ("Tree round", "Plants", _blob_tree(1)), ("Tree tall", "Plants", _blob_tree(2, (60, 112, 66), w=200, h=380, round_crown=False)),
        ("Tree autumn", "Plants", _blob_tree(3, (176, 110, 50))), ("Shrub", "Plants", _shrub(4)), ("Planter", "Plants", _planter()),
        ("Person dark", "People", _person(1, (50, 56, 70), (36, 38, 44))), ("Person light", "People", _person(2, (214, 205, 190), (90, 80, 70))),
        ("Person red top", "People", _person(3, (170, 60, 56), (46, 52, 70))),
        ("Swing chair", "Balcony", _swing()), ("Pot plant", "Balcony", _pot_plant()), ("Pot plant 2", "Balcony", _pot_plant(9)),
        ("Car red", "Cars", _car(1)), ("Car white", "Cars", _car(2, (225, 226, 228))), ("Car grey", "Cars", _car(3, (96, 100, 106))),
    ]
