import io, os, time
os.environ["MOCK"] = "1"
import numpy as np
import pytest
from PIL import Image, ImageDraw

from app import pipeline, scoring
from app.presets import COMBOS, build_custom, merge_custom, object_prompt, color_name


def _model_img(w=300, h=380):
    im = Image.new("RGB", (w, h), (60, 160, 220))
    d = ImageDraw.Draw(im)
    d.rectangle((60, 80, 240, 340), fill=(200, 160, 120), outline=(0, 0, 0), width=3)
    for x in (80, 130, 180):
        d.rectangle((x, 120, x + 35, 200), fill=(50, 50, 60), outline=(0, 0, 0), width=2)
    return im


def _png(im):
    b = io.BytesIO(); im.save(b, "PNG"); b.seek(0); return b


# ---------- presets ----------
def test_color_name_nearest():
    assert color_name("#111111") == "matte black"
    assert color_name("#fefefe") == "pure white"


def test_combo_merge_user_wins_per_part():
    m = merge_custom(COMBOS["terracotta_cream"], {"walls": {"texture": "brick"}, "frames": {"color": "#ffffff"}, "extras": ["car"]})
    t = build_custom(m)
    assert "burnt terracotta exposed brick" in t          # colour from combo, texture from user
    assert "window and door frames in pure white" in t     # user colour overrides combo
    assert "SUV" in t


def test_object_prompt_leads_with_object():
    p = object_prompt("swing", "Round cane egg swing", "#d2a679", "with a mustard cushion")
    assert p.startswith("a photo of") and "swing" in p and "mustard" in p


# ---------- scoring ----------
def test_structure_score_identity_and_noise():
    im = _model_img()
    assert scoring.structure_score(im, im) > 95
    noise = Image.effect_noise(im.size, 60).convert("RGB")
    assert scoring.structure_score(im, noise) < 20


def test_color_score_prefers_matching_palette():
    out = Image.new("RGB", (100, 100), (200, 160, 120))
    near = Image.new("RGB", (60, 60), (205, 165, 125))
    far = Image.new("RGB", (60, 60), (20, 40, 200))
    assert scoring.color_score(out, near)[0] > scoring.color_score(out, far)[0] + 40
    assert scoring.color_score(out)[0] is None


# ---------- pipeline helpers ----------
def test_auto_crop_is_portrait_and_in_bounds():
    big = Image.new("RGB", (1000, 400), (60, 160, 220))
    ImageDraw.Draw(big).rectangle((450, 40, 600, 400), fill=(200, 160, 120))
    l, t, r, b = pipeline.auto_crop_box(big)
    assert 0 <= l < r <= 1000 and 0 <= t < b <= 400 and l < 450 and r > 600
    assert abs((r - l) / (b - t) - 0.8) < 0.02


def test_depth_not_all_black_regression():
    """uint8 overflow on NumPy 2 once produced an all-black depth map."""
    d = pipeline.depth_map(_model_img())
    assert np.array(d).std() > 5


def test_cutout_removes_plain_background():
    o = Image.new("RGB", (200, 260), "white"); ImageDraw.Draw(o).ellipse((50, 70, 150, 200), fill=(150, 90, 40))
    a = np.array(pipeline.cutout(o))[..., 3]
    assert a[130, 100] > 200 and a[5, 5] < 60


def test_composite_object_stays_inside_box_and_changes_only_there():
    img = _model_img(); mask = Image.new("L", img.size, 0); ImageDraw.Draw(mask).rectangle((100, 220, 200, 330), fill=255)
    obj = Image.new("RGBA", (80, 120), (0, 0, 0, 0)); ImageDraw.Draw(obj).ellipse((5, 5, 75, 115), fill=(220, 30, 30, 255))
    out, alpha = pipeline.composite_object(img, obj, mask, "bottom", shadow=False, match=0)
    diff = np.abs(np.array(out).astype(int) - np.array(img).astype(int)).sum(-1) > 0
    ys, xs = np.where(diff)
    assert xs.min() >= 100 and xs.max() <= 200 and ys.min() >= 220 and ys.max() <= 330
    assert alpha.getbbox() is not None
    with pytest.raises(ValueError):
        pipeline.composite_object(img, obj, Image.new("L", img.size, 0))


def test_inpaint_requires_painted_area():
    with pytest.raises(ValueError):
        pipeline.inpaint(_model_img(), Image.new("L", (300, 380), 0), "x", "y")


# ---------- API (mock mode) ----------
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def _wait(client, jid, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.2)
    raise AssertionError("job timeout")


@pytest.fixture(scope="module")
def render(client):
    r = client.post("/api/generate", files={"image": ("m.png", _png(_model_img()), "image/png")},
                    data={"presets": "dusk", "combos": "beige_black,white_charcoal", "modes": "canny,depth", "upscale": "1"})
    assert r.status_code == 200
    j = _wait(client, r.json()["job_id"])
    assert j["status"] == "done"
    return j


def test_generate_options_per_combo_with_scores_and_maps(render):
    assert len(render["options"]) == 2
    assert {o["combo"] for o in render["options"]} == {"beige_black", "white_charcoal"}
    assert all(o["structure"] is not None and o["swatch"] for o in render["options"])
    assert set(render["control_maps"]) == {"canny", "depth"}


def test_upscale_doubles_size(render):
    src = Image.open(os.path.join("outputs", render["options"][0]["url"].split("/")[-1]))
    mp = Image.open(os.path.join("outputs", render["control_maps"]["canny"].split("/")[-1]))
    assert src.size == (mp.size[0] * 2, mp.size[1] * 2)


def test_inpaint_endpoint_and_errors(client, render):
    src = render["options"][0]["url"]
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((50, 50, 120, 140), fill=255)
    r = client.post("/api/inpaint", data={"source": src, "obj": "swing", "variations": "2"}, files={"mask": ("m.png", _png(m), "image/png")})
    j = _wait(client, r.json()["job_id"]); assert j["status"] == "done" and len(j["options"]) == 2
    bad = client.post("/api/inpaint", data={"source": src}, files={"mask": ("m.png", _png(Image.new("L", (50, 50), 0)), "image/png")})
    assert bad.status_code == 400
    assert client.post("/api/inpaint", data={"source": "../../etc/passwd"}, files={"mask": ("m.png", _png(m), "image/png")}).status_code == 400


def test_place_object_photo(client, render):
    src = render["options"][0]["url"]
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((50, 50, 140, 160), fill=255)
    photo = Image.new("RGB", (200, 260), "white"); ImageDraw.Draw(photo).ellipse((40, 60, 160, 220), fill=(150, 90, 40))
    r = client.post("/api/place_object", data={"source": src, "anchor": "top"},
                    files={"mask": ("m.png", _png(m), "image/png"), "photo": ("o.png", _png(photo), "image/png")})
    j = _wait(client, r.json()["job_id"]); assert j["status"] == "done" and j["options"][0]["label"] == "Your object photo"


def test_export_spec_and_history_lookup(client, render):
    r = client.get(f"/api/export/{render['id']}/1")
    assert r.status_code == 200 and "Render spec" in r.text and "Palette" in r.text and "Modern white" in r.text
    assert client.get("/api/export/nope/0").status_code == 404
    from app import main
    main.JOBS.clear()                                            # simulate a server restart
    j = client.get(f"/api/jobs/{render['id']}").json()
    assert j["status"] == "done" and len(j["options"]) == 2 and j.get("from_history")


# ---------- texture paste, text, library ----------
def test_apply_texture_changes_only_masked_box_and_keeps_shading():
    img = _model_img(); m = Image.new("L", img.size, 0); ImageDraw.Draw(m).rectangle((90, 220, 210, 330), fill=255)
    tex = Image.new("RGB", (64, 64), (250, 0, 0))
    out = pipeline.apply_texture(img, m, tex, "fit", blend=1.0, keep_shading=0)
    diff = np.abs(np.array(out).astype(int) - np.array(img).astype(int)).sum(-1) > 0
    ys, xs = np.where(diff)
    assert xs.min() >= 90 and xs.max() <= 210 and ys.min() >= 220 and ys.max() <= 330
    assert np.array(out)[270, 150, 0] > 200 and np.array(out)[270, 150, 1] < 40           # texture colour in the middle
    tiled = pipeline.apply_texture(img, m, Image.effect_noise((40, 40), 80).convert("RGB"), "tile", 1.0)
    assert tiled.size == img.size


def test_add_text_draws_inside_box_only():
    img = Image.new("RGB", (300, 200), (230, 230, 230)); m = Image.new("L", img.size, 0); ImageDraw.Draw(m).rectangle((60, 60, 240, 130), fill=255)
    out = pipeline.add_text(img, m, "Moliya\nFamily", "Serif", (20, 20, 20), "raised")
    diff = np.abs(np.array(out).astype(int) - np.array(img).astype(int)).sum(-1) > 0
    ys, xs = np.where(diff)
    assert len(xs) > 200 and xs.min() >= 55 and xs.max() <= 245 and ys.min() >= 55 and ys.max() <= 135
    with pytest.raises(ValueError):
        pipeline.add_text(img, Image.new("L", img.size, 0), "x")


def test_texture_text_library_endpoints(client, render):
    src = render["options"][0]["url"]
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((40, 60, 150, 150), fill=255)
    f = {"mask": ("m.png", _png(m), "image/png")}
    r = client.post("/api/apply_texture", data={"source": src, "mode": "tile"}, files={**f, "texture": ("t.png", _png(Image.new("RGB", (30, 30), "red")), "image/png")})
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    r = client.post("/api/add_text", data={"source": src, "text": "Moliya Family", "style": "engraved"}, files=f)
    j = _wait(client, r.json()["job_id"]); assert j["status"] == "done" and j["options"][0]["prompt"] == "Moliya Family"
    assert client.post("/api/add_text", data={"source": src, "text": "  "}, files=f).status_code == 400
    assert client.post("/api/add_text", data={"source": src, "text": "x", "color": "zzz"}, files=f).status_code == 400
    # library: save via place_object, list, reuse by id, delete
    photo = Image.new("RGB", (120, 160), "white"); ImageDraw.Draw(photo).ellipse((20, 30, 100, 140), fill=(150, 90, 40))
    r = client.post("/api/place_object", data={"source": src, "save_as": "Cane Swing #1"}, files={**f, "photo": ("o.png", _png(photo), "image/png")})
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    lib = client.get("/api/library").json(); assert any(x["id"] == "cane-swing-1" for x in lib)
    r = client.post("/api/place_object", data={"source": src, "library_id": "cane-swing-1"}, files=f)
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    assert client.post("/api/place_object", data={"source": src, "library_id": "nope"}, files=f).status_code == 400
    client.delete("/api/library/cane-swing-1"); assert not any(x["id"] == "cane-swing-1" for x in client.get("/api/library").json())


# ---------- reliability and sharing ----------
def test_jobs_persist_and_running_jobs_are_marked_interrupted(client, render):
    import json
    from app import main
    (main.JOBDIR / "zz_run.json").write_text(json.dumps({"id": "zz_run", "status": "running", "options": [], "settings": {}, "total": 10, "done": 3, "source_id": "", "created": time.time()}))
    main.JOBS.clear(); main._restore_jobs()
    assert main.JOBS[render["id"]]["status"] == "done" and len(main.JOBS[render["id"]]["options"]) == 2
    j = client.get("/api/jobs/zz_run").json()
    assert j["status"] == "error" and "restart" in j["error"]
    (main.JOBDIR / "zz_run.json").unlink()


def test_password_protects_everything_when_set(client, monkeypatch):
    import base64
    from app import main
    monkeypatch.setattr(main, "APP_PASSWORD", "s3cret")
    assert client.get("/api/config").status_code == 401
    assert client.get("/api/config", headers={"Authorization": "Basic " + base64.b64encode(b"me:wrong").decode()}).status_code == 401
    assert client.get("/api/config", headers={"Authorization": "Basic " + base64.b64encode(b"anyone:s3cret").decode()}).status_code == 200


def test_upload_size_limit(client, monkeypatch):
    from app import main
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0.001)
    r = client.post("/api/generate", files={"image": ("m.png", _png(_model_img()), "image/png")})
    assert r.status_code == 413
