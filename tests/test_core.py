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


# ---------- click-to-select, sky, materials, auto-tune ----------
def _surf_img():
    im = Image.new("RGB", (300, 300), (60, 160, 220))                         # "sky"
    d = ImageDraw.Draw(im)
    d.rectangle((40, 100, 260, 290), fill=(200, 160, 120))                    # wall
    d.rectangle((140, 100, 142, 290), fill=(40, 40, 40))                      # thin outline through the wall
    d.rectangle((90, 150, 120, 200), fill=(70, 70, 80))                       # window
    return im


def test_select_surface_picks_only_clicked_region_and_merges_over_thin_lines():
    from app import segment
    im = _surf_img()
    m, frac = segment.select_surface(im, 0.25, 0.8, tol=14, bridge=5, key="t1")
    a = np.array(m) > 0
    assert a[250, 70] and a[250, 200]               # both sides of the 3px line are selected (merged)
    assert not a[170, 100] and not a[20, 20]        # window and sky are not
    m0, _ = segment.select_surface(im, 0.25, 0.8, tol=14, bridge=0, key="t2")
    assert not (np.array(m0) > 0)[250, 200]         # bridge=0 stops at the outline


def test_select_surface_contiguous_vs_everywhere():
    from app import segment
    im = Image.new("RGB", (200, 100), (200, 160, 120)); d = ImageDraw.Draw(im)
    d.rectangle((90, 0, 110, 100), fill=(30, 30, 160))
    one, _ = segment.select_surface(im, 0.1, 0.5, bridge=0, contiguous=True, key="t3")
    allm, _ = segment.select_surface(im, 0.1, 0.5, bridge=0, contiguous=False, key="t4")
    assert not (np.array(one) > 0)[50, 160] and (np.array(allm) > 0)[50, 160]


def test_segment_endpoint(client, render):
    r = client.post("/api/segment", data={"x": 0.25, "y": 0.8, "source": render["options"][0]["url"]})
    assert r.status_code == 200 and float(r.headers["X-Selected-Pct"]) > 0
    out = Image.open(io.BytesIO(r.content)); assert out.mode == "RGBA"
    r = client.post("/api/segment", data={"x": 0.5, "y": 0.5}, files={"image": ("m.png", _png(_surf_img()), "image/png")}); assert r.status_code == 200
    assert client.post("/api/segment", data={"x": 2, "y": 0.5}, files={"image": ("m.png", _png(_surf_img()), "image/png")}).status_code == 400
    assert client.post("/api/segment", data={"x": 0.5, "y": 0.5}).status_code == 400


def test_auto_sky_finds_gradient_sky_and_ignores_roof():
    from app import segment
    im = Image.new("RGB", (300, 300)); px = im.load()
    for y in range(300):
        for x in range(300):
            px[x, y] = (40 + y // 6, 120 + y // 8, 220 - y // 10)
    d = ImageDraw.Draw(im); d.rectangle((90, 90, 210, 300), fill=(150, 110, 80)); d.rectangle((80, 70, 220, 92), fill=(120, 80, 60))
    m, frac = segment.auto_sky(im)
    a = np.array(m) > 0
    assert a[10, 10] and a[150, 20] and not a[200, 150] and not a[80, 150]
    assert 0.3 < frac < 0.8


def test_swap_sky_changes_only_sky_and_relights_building():
    from app import sky
    im = _surf_img(); mask = Image.new("L", im.size, 0); ImageDraw.Draw(mask).rectangle((0, 0, 299, 90), fill=255)
    out = sky.swap_sky(im, mask, "night", relight=1.0)
    a, b = np.array(im).astype(int), np.array(out).astype(int)
    assert abs(a[20, 20] - b[20, 20]).sum() > 60                    # sky replaced
    assert b[250, 70].sum() < a[250, 70].sum()                     # building darker for night
    same = sky.swap_sky(im, mask, "day", relight=0.0)
    assert (np.array(same)[250, 70] == a[250, 70]).all()           # relight 0 leaves the building alone
    assert set(sky.SKIES) >= {"day", "dusk", "golden", "overcast", "night"}


def test_sky_endpoints(client, render):
    src = render["options"][0]["url"]
    r = client.post("/api/sky_mask", data={"source": src}); assert r.status_code == 200
    r = client.post("/api/sky_swap", data={"source": src, "style": "dusk"})
    if r.status_code == 200:
        assert _wait(client, r.json()["job_id"])["status"] == "done"
    else:
        assert r.status_code == 400                                  # mock render has no sky: clear message, not a crash
    assert client.post("/api/sky_swap", data={"source": src, "style": "bogus"}).status_code == 400
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((0, 0, 199, 50), fill=255)
    r = client.post("/api/sky_swap", data={"source": src, "style": "night"}, files={"mask": ("m.png", _png(m), "image/png")})
    assert _wait(client, r.json()["job_id"])["status"] == "done"


def test_material_library_endpoints(client, render):
    from app import materials
    cat = client.get("/api/materials").json(); assert len(cat) >= 15
    for mid in ("brick_red", "marble_white", "jaali"):
        t = materials.make_material(mid, 128); assert t.size == (128, 128) and np.array(t).std() > 5
    assert client.get("/api/materials/wood_oak.png").status_code == 200
    src = render["options"][0]["url"]
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((40, 60, 150, 150), fill=255)
    r = client.post("/api/apply_texture", data={"source": src, "material_id": "brick_red"}, files={"mask": ("m.png", _png(m), "image/png")})
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    assert client.post("/api/apply_texture", data={"source": src}, files={"mask": ("m.png", _png(m), "image/png")}).status_code == 400
    assert client.post("/api/apply_texture", data={"source": src, "material_id": "nope"}, files={"mask": ("m.png", _png(m), "image/png")}).status_code == 400
    r = client.post("/api/materials", data={"name": "My Tile"}, files={"photo": ("t.png", _png(Image.new("RGB", (64, 64), "teal")), "image/png")})
    assert r.json()["id"] == "my-my-tile" and any(x["id"] == "my-my-tile" for x in client.get("/api/materials").json())
    client.delete("/api/materials/my-my-tile"); assert not any(x["id"] == "my-my-tile" for x in client.get("/api/materials").json())


def test_auto_tune_tries_more_and_keeps_best(client):
    from app.main import tune_params, overall
    assert tune_params(0, 3, 1.0, 0.6) == (1.0, 0.6) and tune_params(1, 3, 1.0, 0.6) != (1.0, 0.6)
    assert overall(60, 80) == 70 and overall(60, None) == 60
    r = client.post("/api/generate", files={"image": ("m.png", _png(_model_img()), "image/png")},
                    data={"presets": "dusk", "per_preset": "1", "tune": "3", "upscale": "0"})
    j = _wait(client, r.json()["job_id"])
    assert j["status"] == "done" and len(j["options"]) == 1
    assert j["options"][0]["tuned"]["tried"] == 3 and j["done"] == j["total"]


def test_sketchup_script_download(client):
    r = client.get("/api/sketchup_script"); assert r.status_code == 200 and "AI Facade Export" in r.text


# ---------- perspective, glass, ID pass, surfaces, PDF, spec targets ----------
def test_perspective_texture_fills_quad_not_outside():
    from app import warp, materials
    im = Image.new("RGB", (300, 300), (120, 120, 120))
    quad = [(60, 80), (240, 40), (240, 260), (60, 220)]                    # trapezoid, like a wall seen at an angle
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).polygon(quad, fill=255)
    out = warp.apply_texture_persp(im, m, materials.make_material("brick_red", 256), warp.auto_quad(m), 4, 0.0)
    a = np.array(out).astype(int)
    assert a[150, 150, 0] > a[150, 150, 2] + 25                              # brick red inside
    assert tuple(a[10, 10]) == (120, 120, 120) and tuple(a[290, 290]) == (120, 120, 120)
    q = warp.auto_quad(m); assert q.shape == (4, 2) and abs(q[:, 0].min() - 60) < 6
    out2 = warp.apply_texture_persp(im, m, materials.make_material("wood_oak", 256), [(0.2, 0.27), (0.8, 0.13), (0.8, 0.87), (0.2, 0.73)] and [(60, 80), (240, 40), (240, 260), (60, 220)], 3, 0.0)
    assert out2.size == im.size


def test_glass_effect_reflects_and_glows_only_in_mask():
    from app import glass
    im = Image.new("RGB", (200, 200), (90, 90, 95)); m = Image.new("L", im.size, 0); ImageDraw.Draw(m).rectangle((40, 40, 120, 150), fill=255)
    r = np.array(glass.glass_effect(im, m, "day", 0.8, 0.0)).astype(int)
    assert r[90, 80, 2] > r[90, 80, 0] + 20 and tuple(r[180, 180]) == (90, 90, 95)      # bluish sky in the pane only
    g = np.array(glass.glass_effect(im, m, "night", 0.0, 1.0)).astype(int)
    assert g[90, 80, 0] > g[90, 80, 2] + 40                                             # warm light inside


def test_select_by_id_ignores_shading_and_background():
    from app import segment
    idi = Image.new("RGB", (200, 100), (0, 0, 0)); d = ImageDraw.Draw(idi)
    d.rectangle((10, 10, 80, 90), fill=(255, 0, 0)); d.rectangle((100, 10, 190, 90), fill=(0, 255, 0))
    d.rectangle((50, 10, 80, 90), fill=(200, 0, 0))                                     # same material, darker facet (shading)
    m, f = segment.select_by_id(idi, 0.1, 0.5)
    a = np.array(m) > 0
    assert a[50, 20] and a[50, 70] and not a[50, 150] and not a[5, 5]
    assert segment.select_by_id(idi, 0.01, 0.01)[1] == 0.0                              # background click selects nothing


def test_segment_endpoint_idpass_legend_and_sam_fallback(client):
    idi = Image.new("RGB", (200, 100), (0, 0, 0)); ImageDraw.Draw(idi).rectangle((10, 10, 90, 90), fill=(255, 0, 0))
    import json
    lg = json.dumps({"#ff0000": "Plaster"}).encode()
    r = client.post("/api/segment", data={"x": 0.25, "y": 0.5},
                    files={"idpass": ("i.png", _png(idi), "image/png"), "legend": ("l.json", io.BytesIO(lg), "application/json")})
    assert r.status_code == 200 and r.headers.get("X-Material") == "Plaster" and float(r.headers["X-Selected-Pct"]) > 30
    r = client.post("/api/segment", data={"x": 0.5, "y": 0.5, "engine": "sam"}, files={"image": ("m.png", _png(_surf_img()), "image/png")})
    assert r.status_code == 200                                                          # mock mode uses the colour engine


def test_glass_perspective_surfaces_sheet_and_spec_target(client, render):
    src = render["options"][0]["url"]
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((40, 60, 150, 150), fill=255)
    f = {"mask": ("m.png", _png(m), "image/png")}
    assert _wait(client, client.post("/api/glass", data={"source": src, "style": "night", "glow": "0.8"}, files=f).json()["job_id"])["status"] == "done"
    assert client.post("/api/glass", data={"source": src, "style": "zzz"}, files=f).status_code == 400
    r = client.post("/api/apply_texture", data={"source": src, "material_id": "brick_red", "perspective": "1"}, files=f)
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    q = '[[0.2,0.3],[0.75,0.3],[0.75,0.75],[0.2,0.75]]'
    r = client.post("/api/apply_texture", data={"source": src, "material_id": "wood_oak", "quad": q}, files=f)
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    assert client.post("/api/apply_texture", data={"source": src, "material_id": "wood_oak", "quad": "[1,2]"}, files=f).status_code == 400
    # saved surfaces
    assert client.post("/api/surfaces", data={"name": "Front Walls"}, files=f).json()["id"] == "front-walls"
    assert any(s["id"] == "front-walls" for s in client.get("/api/surfaces").json())
    assert client.get("/api/surfaces/front-walls.png").status_code == 200
    client.delete("/api/surfaces/front-walls"); assert not client.get("/api/surfaces").json() or all(s["id"] != "front-walls" for s in client.get("/api/surfaces").json())
    # PDF sheet and spec target
    pdf = client.get(f"/api/sheet/{render['id']}/0"); assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    sp = client.get(f"/api/export/{render['id']}/0?target=vray"); assert sp.status_code == 200 and "Render spec" in sp.text
    assert client.get("/api/sheet/nope/0").status_code == 404


def test_sketchup_idpass_script_download(client):
    r = client.get("/api/sketchup_script?which=idpass"); assert r.status_code == 200 and "ID Pass" in r.text


# ---------- material match, sun, scatter, projects, review links ----------
def test_match_material_finds_the_same_material_from_a_photo_of_it():
    from app import matchmat, materials
    for mid in ("jaali", "tile_white", "brick_red"):
        ref = materials.make_material(mid, 300, seed=21)
        top = [m for m, _, _ in matchmat.suggest(matchmat.describe(ref), 3)]
        assert mid in top, (mid, top)
    t = matchmat.recolor(materials.make_material("plaster_white", 64), (200, 40, 40), 1.0)
    assert np.array(t).reshape(-1, 3).mean(0)[0] > np.array(t).reshape(-1, 3).mean(0)[2] + 60


def test_match_endpoint_and_tint(client, render):
    src = render["options"][0]["url"]
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((30, 30, 170, 170), fill=255)
    r = client.post("/api/match_material", data={"source": src}, files={"mask": ("m.png", _png(m), "image/png")})
    d = r.json(); assert r.status_code == 200 and len(d["suggestions"]) == 3 and d["target"].startswith("#")
    ref = materials_img = Image.new("RGB", (64, 64), (150, 60, 40))
    r = client.post("/api/match_material", data={"source": src}, files={"reference": ("r.png", _png(ref), "image/png")}); assert r.status_code == 200
    assert client.post("/api/match_material", data={"source": src}).status_code == 400
    r = client.post("/api/apply_texture", data={"source": src, "material_id": "plaster_white", "tint": "#cc2222"}, files={"mask": ("m.png", _png(m), "image/png")})
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    assert client.post("/api/apply_texture", data={"source": src, "material_id": "plaster_white", "tint": "zz"}, files={"mask": ("m.png", _png(m), "image/png")}).status_code == 400


def test_glass_scene_reflection_differs_from_sky_only():
    from app import glass
    im = Image.new("RGB", (240, 240), (90, 90, 95)); ImageDraw.Draw(im).rectangle((0, 215, 240, 240), fill=(40, 60, 40))
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).rectangle((40, 100, 200, 200), fill=255)
    a = np.array(glass.glass_effect(im, m, "day", 0.8, env="sky")).astype(int); b = np.array(glass.glass_effect(im, m, "day", 0.8, env="scene", horizon=0.55)).astype(int)
    assert abs(a - b).sum() > 2000 and tuple(b[10, 10]) == (90, 90, 95)


def test_sun_casts_shadow_only_on_ground_and_is_off_for_overcast():
    from app import shadows
    im = Image.new("RGB", (300, 300), (170, 170, 170)); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 299, 80), fill=(80, 150, 220)); d.rectangle((100, 80, 200, 262), fill=(200, 160, 120))
    sky = Image.new("L", im.size, 0); ImageDraw.Draw(sky).rectangle((0, 0, 299, 80), fill=255)
    out = np.array(shadows.apply_sun(im, sky, 40, 20, 0.2, 0.9, 0.88)).astype(int)
    before = np.array(im).astype(int)
    assert out[285, 60:130].sum() < before[285, 60:130].sum() - 500           # shadow on the ground strip (falls left of the building)
    assert tuple(out[10, 10]) == (80, 150, 220)                                # sky untouched
    flat = np.array(shadows.apply_sun(im, sky, 0, 60, 1.0, 0.0, 0.88)).astype(int)
    assert abs(flat - before).max() == 0                                        # strength 0 (overcast) changes nothing


def test_sun_and_scatter_and_pack_endpoints(client, render):
    src = render["options"][0]["url"]
    r = client.post("/api/sun", data={"source": src, "style": "golden"}, files={"mask": ("m.png", _png(Image.new("L", (200, 200), 255) if False else _mask_top()), "image/png")})
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    assert client.post("/api/sun", data={"source": src, "style": "nope"}).status_code == 400
    assert "golden" in client.get("/api/sun_presets").json()
    import zipfile
    zb = io.BytesIO()
    with zipfile.ZipFile(zb, "w") as z:
        for i in range(2):
            ph = Image.new("RGB", (100, 160), "white"); ImageDraw.Draw(ph).ellipse((25, 20, 75, 150), fill=(40 + 60 * i, 100, 60))
            b = io.BytesIO(); ph.save(b, "PNG"); z.writestr(f"tree_{i}.png", b.getvalue())
        z.writestr("readme.txt", "ignored")
    r = client.post("/api/library/pack", data={"category": "Plants"}, files={"pack": ("p.zip", io.BytesIO(zb.getvalue()), "application/zip")})
    assert r.status_code == 200 and len(r.json()["added"]) == 2
    lib = client.get("/api/library").json(); assert {x["category"] for x in lib if x["id"].startswith("tree-")} == {"Plants"}
    assert client.post("/api/library/pack", files={"pack": ("p.zip", io.BytesIO(b"nope"), "application/zip")}).status_code == 400
    band = Image.new("L", (200, 200), 0); ImageDraw.Draw(band).rectangle((10, 120, 190, 190), fill=255)
    r = client.post("/api/scatter", data={"source": src, "library_id": "tree-0", "count": "5", "seed": "3"}, files={"mask": ("m.png", _png(band), "image/png")})
    j = _wait(client, r.json()["job_id"]); assert j["status"] == "done" and "placed" in j["options"][0]["label"]
    assert client.post("/api/scatter", data={"source": src, "library_id": "zzz"}, files={"mask": ("m.png", _png(band), "image/png")}).status_code == 400
    for x in ("tree-0", "tree-1"):
        client.delete(f"/api/library/{x}")


def _mask_top():
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((0, 0, 199, 40), fill=255); return m


def test_projects_are_stored_on_the_server(client):
    r = client.post("/api/projects", data={"name": "Moliya Family"}); assert r.json()["id"] == "moliya-family"
    client.post("/api/projects/moliya-family/jobs", data={"job_id": "abc123"})
    client.post("/api/projects/moliya-family/jobs", data={"job_id": "abc123"})              # no duplicates
    p = [x for x in client.get("/api/projects").json() if x["id"] == "moliya-family"][0]; assert p["jobs"] == ["abc123"]
    assert client.post("/api/projects", data={"name": "  "}).status_code == 400
    assert client.post("/api/projects/nope/jobs", data={"job_id": "x"}).status_code == 404
    client.delete("/api/projects/moliya-family"); assert not any(x["id"] == "moliya-family" for x in client.get("/api/projects").json())


def test_client_review_link_works_without_password_and_validates(client, render, monkeypatch):
    import app.main as M
    src = render["options"][0]["url"]; opts = f'[{{"url":"{src}","label":"Warm dusk"}}]'
    assert client.post("/api/review/", data={"options": "[]"}).status_code == 400
    assert client.post("/api/review/", data={"options": '[{"url":"/outputs/../etc/passwd"}]'}).status_code == 400
    r = client.post("/api/review/", data={"options": opts, "title": "Moliya", "input_url": render["input_url"]}); tok = r.json()["token"]
    monkeypatch.setattr(M, "APP_PASSWORD", "secret")
    assert client.get("/").status_code == 401 and client.post("/api/review/", data={"options": opts}).status_code == 401   # owner area locked
    assert client.get(f"/review/{tok}").status_code == 200                                                                     # client page open
    d = client.get(f"/api/review/{tok}").json(); assert d["title"] == "Moliya" and d["has_input"] and len(d["options"]) == 1
    assert client.get(d["options"][0]["url"]).status_code == 200 and client.get(f"/api/review/{tok}/image/-1").status_code == 200
    assert client.get("/outputs/" + src.split("/")[-1]).status_code == 401                                                     # raw outputs stay private
    assert client.post(f"/api/review/{tok}/comment", data={"name": "Client", "text": "Love option 1", "option": 0}).status_code == 200
    assert client.post(f"/api/review/{tok}/comment", data={"text": "x" * 600}).status_code == 400
    assert client.post(f"/api/review/{tok}/vote", data={"option": 0, "voter": "Asha"}).json()["votes"] == {"Asha": 0}
    assert client.post(f"/api/review/{tok}/vote", data={"option": 9}).status_code == 400
    assert client.get("/api/review/doesnotexist0000000").status_code == 404
    full = client.get(f"/api/review/{tok}").json(); assert full["comments"][0]["text"] == "Love option 1"


def test_chained_edits_do_not_upscale_without_limit(client, render):
    import app.main as M
    big = Image.new("RGB", (M.MAX_EDIT_SIDE + 200, 400), "grey"); big.save(os.path.join("outputs", "bigtest.png"))
    m = Image.new("L", big.size, 0); ImageDraw.Draw(m).rectangle((10, 10, 300, 300), fill=255)
    r = client.post("/api/apply_texture", data={"source": "bigtest.png", "material_id": "brick_red", "upscale": "1"}, files={"mask": ("m.png", _png(m), "image/png")})
    j = _wait(client, r.json()["job_id"]); assert j["status"] == "done"
    assert Image.open(os.path.join("outputs", j["options"][0]["url"].split("/")[-1])).size == big.size      # not doubled
    huge = Image.new("L", (9000, 10), 0); huge.save(os.path.join("outputs", "hugetest.png"))
    assert client.post("/api/sky_mask", data={"source": "hugetest.png"}).status_code == 400
    os.remove(os.path.join("outputs", "bigtest.png")); os.remove(os.path.join("outputs", "hugetest.png"))


# ---------- depth lighting, room glow, edge blend, starter set, auto sets, review versions, deck ----------
def test_relight_brightens_faces_turned_to_the_sun():
    from app import relight
    W = 240; im = Image.new("RGB", (W, 200), (150, 150, 150))
    ramp = np.tile(np.linspace(40, 200, W, dtype=np.float32), (200, 1))          # depth rises to the right: surface faces left
    depth = Image.fromarray(ramp.astype(np.uint8))
    from_left = np.array(relight.relight(im, depth, -60, 30, 1.0, ao=0)).astype(int)
    from_right = np.array(relight.relight(im, depth, 60, 30, 1.0, ao=0)).astype(int)
    assert from_left[100, 120].sum() > from_right[100, 120].sum() + 30            # a surface tilted toward the left is lit from the left
    flat = np.array(relight.relight(im, Image.new("L", im.size, 100), 40, 45, 1.0, ao=0)).astype(int)
    assert abs(flat[100, 120] - flat[10, 10]).max() < 3                           # flat depth -> uniform lighting
    sky = Image.new("L", im.size, 255)
    assert (np.array(relight.relight(im, depth, 60, 30, 1.0, sky_mask=sky)) == np.array(im)).all()   # sky untouched


def test_room_glow_makes_each_pane_vary_and_stay_warm():
    from app import glass
    im = Image.new("RGB", (240, 240), (80, 80, 85)); m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rectangle((30, 40, 100, 200), fill=255); ImageDraw.Draw(m).rectangle((140, 40, 210, 200), fill=255)
    flat = np.array(glass.glass_effect(im, m, "night", 0.0, 1.0, 0.0)).astype(int)
    room = np.array(glass.glass_effect(im, m, "night", 0.0, 1.0, 0.0, room=True)).astype(int)
    pane = room[40:200, 30:100]; assert pane[..., 0].mean() > pane[..., 2].mean() + 30
    assert pane[..., 0].std() > flat[40:200, 30:100][..., 0].std() + 5            # interior has structure (ceiling/floor/lamp)
    assert tuple(room[10, 10]) == (80, 80, 85)


def test_edge_blend_feathers_and_adds_contact_shadow():
    from app import edges
    before = Image.new("RGB", (120, 120), (200, 200, 200)); after = before.copy(); ImageDraw.Draw(after).rectangle((30, 30, 90, 90), fill=(180, 100, 60))
    m = Image.new("L", before.size, 0); ImageDraw.Draw(m).rectangle((30, 30, 90, 90), fill=255)
    hard = np.array(edges.edge_blend(before, after, m, 0, 0)).astype(int); soft = np.array(edges.edge_blend(before, after, m, 6, 0)).astype(int)
    assert abs(hard[60, 31] - np.array([180, 100, 60])).sum() < 6 and abs(soft[60, 31] - np.array([180, 100, 60])).sum() > 40      # soft edge: border pixel fades toward the original
    occ = np.array(edges.edge_blend(before, after, m, 2, 1.0)).astype(int)
    assert occ[60, 33].sum() < soft[60, 33].sum() - 10 and abs(occ[60, 60] - np.array([180, 100, 60])).sum() < 6                       # darker at the border only


def test_starter_set_and_endpoints(client, render):
    from app import starter
    S = starter.starter_set(); assert len(S) >= 10 and {c for _, c, _ in S} == {"Plants", "People", "Cars", "Balcony"}
    assert all(im.mode == "RGBA" and np.array(im)[..., 3].max() == 255 for _, _, im in S)
    ids = client.post("/api/library/starter").json()["added"]; assert "tree-round" in ids
    src = render["options"][0]["url"]; band = Image.new("L", (200, 200), 0); ImageDraw.Draw(band).rectangle((10, 120, 190, 190), fill=255)
    r = client.post("/api/scatter", data={"source": src, "library_id": "person-dark", "count": "4", "seed": "2"}, files={"mask": ("m.png", _png(band), "image/png")})
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    for i in ids:
        client.delete(f"/api/library/{i}")
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((30, 60, 150, 150), fill=255)
    r = client.post("/api/apply_texture", data={"source": src, "material_id": "brick_red", "feather": "8", "edge_shadow": "0.8"}, files={"mask": ("m.png", _png(m), "image/png")})
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    r = client.post("/api/relight", data={"source": src, "azimuth": "40"}); assert _wait(client, r.json()["job_id"], 60)["status"] == "done"
    r = client.post("/api/glass", data={"source": src, "style": "night", "glow": "0.9", "room": "1"}, files={"mask": ("m.png", _png(m), "image/png")})
    assert _wait(client, r.json()["job_id"])["status"] == "done"


def test_auto_option_set_with_pairs_creates_ranked_review_link(client):
    r = client.post("/api/generate", files={"image": ("m.png", _png(_model_img()), "image/png")},
                    data={"pairs": "dusk:beige_black,day:white_charcoal,golden:sage_cream", "auto_review": "1", "review_title": "Five looks", "upscale": "0"})
    j = _wait(client, r.json()["job_id"])
    assert j["status"] == "done" and len(j["options"]) == 3
    assert {o["combo"] for o in j["options"]} == {"beige_black", "white_charcoal", "sage_cream"}      # explicit pairs, not 3x3
    tok = j["review"].split("/")[-1]; d = client.get(f"/api/review/{tok}").json()
    assert d["title"] == "Five looks" and len(d["options"]) == 3 and "scores" not in str(d)           # clients never see scores


def test_review_versions_change_requests_and_owner_controls(client, render, monkeypatch):
    import app.main as M
    src = render["options"][0]["url"]; src2 = render["options"][1]["url"]
    tok = client.post("/api/review/", data={"options": f'[{{"url":"{src}","label":"A"}}]', "title": "R"}).json()["token"]
    monkeypatch.setattr(M, "APP_PASSWORD", "secret")
    assert client.post(f"/api/review/{tok}/comment", data={"text": "Make the walls warmer", "kind": "change", "option": 0}).status_code == 200
    assert client.get("/api/reviews").status_code == 401                                                     # owner list is locked
    assert client.post(f"/api/reviews/{tok}/version", data={"options": "[]"}).status_code == 401
    monkeypatch.setattr(M, "APP_PASSWORD", "")
    mine = [x for x in client.get("/api/reviews").json() if x["token"] == tok][0]
    assert len(mine["requests"]) == 1 and mine["requests"][0]["text"] == "Make the walls warmer" and mine["versions"] == 1
    assert client.post(f"/api/reviews/{tok}/version", data={"options": f'[{{"url":"{src2}","label":"B"}}]', "note": "Warmer walls"}).json()["versions"] == 2
    now = client.get(f"/api/review/{tok}").json(); old = client.get(f"/api/review/{tok}?v=0").json()
    assert now["version"] == 1 and now["note"] == "Warmer walls" and now["options"][0]["label"] == "B" and old["options"][0]["label"] == "A"
    assert client.get(now["options"][0]["url"]).status_code == 200 and client.get(old["options"][0]["url"]).status_code == 200
    assert [x for x in client.get("/api/reviews").json() if x["token"] == tok][0]["requests"] == []             # new version answered it
    client.delete(f"/api/reviews/{tok}"); assert client.get(f"/api/review/{tok}").status_code == 404


def test_multi_page_deck_pdf(client, render):
    urls = json.dumps([o["url"] for o in render["options"]]) if (json := __import__("json")) else ""
    r = client.post("/api/deck", data={"urls": urls, "title": "Moliya"})
    assert r.status_code == 200 and r.content[:4] == b"%PDF" and r.content.count(b"/Type /Page") >= len(render["options"]) + 2
    assert client.post("/api/deck", data={"urls": "[]"}).status_code == 400
    assert client.post("/api/deck", data={"urls": '["/outputs/nothing.png"]'}).status_code == 404


def test_fit_prompt_keeps_whole_phrases_within_budget():
    class Tok:                                           # one token per word, like a toy tokenizer
        def __call__(self, text, add_special_tokens=False):
            class R: pass
            r = R(); r.input_ids = text.split(); return r
    p, dropped = pipeline.fit_prompt("warm beige walls, black steel frames, " + ", ".join(f"extra phrase number {i}" for i in range(30)), Tok(), limit=20)
    assert p.startswith("warm beige walls, black steel frames") and len(p.split()) <= 24 and dropped and dropped[-1].startswith("extra phrase number 29")
    p2, d2 = pipeline.fit_prompt("a, b, c", Tok(), limit=75); assert p2 == "a, b, c" and d2 == []


def test_finish_grade_and_foliage_run():
    from app import finish
    a = Image.new("RGB", (120, 160), (200, 190, 180)); r = Image.new("RGB", (150, 200), (90, 120, 160))
    out = finish.grade_to_reference(a, r, 1.0)
    assert out.size == a.size and out.getpixel((60, 80)) != (200, 190, 180)
    assert finish.wet_road(a, 0.8, 0.5).size == a.size


def test_finish_arch_glass_glow_and_remove():
    from app import finish
    img = Image.new("RGB", (200, 300), (210, 190, 170))
    h = finish.pointed_arch((300, 200), 60, 140, 40, 110, 250)
    assert h.sum() > 5000
    out = finish.dark_glass(img, h); assert out.getpixel((100, 200))[0] < 150
    assert finish.glow_outline(out, h).size == img.size
    assert finish.remove_region(out, (10, 10, 30, 30)).size == img.size


def test_lock_structure_redraws_missing_edges():
    from app import finish
    src = Image.new("RGB", (200, 200), (230, 230, 230))
    for x in range(100, 104):
        for y in range(200): src.putpixel((x, y), (20, 20, 20))
    flat = Image.new("RGB", (200, 200), (230, 230, 230))
    out = finish.lock_structure(flat, src, 0.9)
    assert min(out.getpixel((x, 100))[0] for x in range(96, 108)) < 120
    assert out.getpixel((10, 10)) == (230, 230, 230)


def _arch_picture():
    from app import finish
    im = np.full((420, 400, 3), 225, np.uint8)
    for x in (50, 150, 250):
        T = finish._arch_template(48, 140)
        ys, xs = np.nonzero(T > 0); im[ys + 200, xs + x] = 20
    return Image.fromarray(im)


def test_detect_arches_finds_a_row():
    from app import finish
    boxes = finish.detect_arches(_arch_picture())
    assert len(boxes) >= 2 and all(h > w for _, _, w, h in boxes)
    xs = [b[0] for b in boxes]; assert xs == sorted(xs)
    assert finish.detect_arches(Image.new("RGB", (300, 300), (200, 200, 200))) == []      # nothing to find
    assert len(finish.arch_masks(_arch_picture())) == len(boxes)


def test_detect_and_match_endpoints(client):
    r = client.post("/api/upload", files={"image": ("a.png", _png(_arch_picture()), "image/png")}) if False else None
    from app import main
    name = "arches_test.png"; _arch_picture().save(main.OUT / name)
    src = f"/outputs/{name}"
    d = client.post("/api/detect_arches", data={"source": src}).json()
    assert d["count"] == len(d["boxes"]) and d["count"] >= 2
    ref = Image.new("RGB", (200, 260), (60, 120, 200))
    r = client.post("/api/match_reference", data={"source": src, "arches": 1, "grade": 0.5, "swap_sky": 0, "foliage": 0},
                    files={"reference": ("r.png", _png(ref), "image/png")})
    assert r.status_code == 200 and _wait(client, r.json()["job_id"])["status"] == "done"
    r = client.post("/api/match_reference", data={"source": src, "remove_boxes": "oops"}, files={"reference": ("r.png", _png(ref), "image/png")})
    assert r.status_code == 400


def test_arches_from_rough_boxes():
    from app import finish
    m = Image.new("L", (300, 300), 0); d = ImageDraw.Draw(m)
    d.rectangle((40, 60, 100, 200), fill=255); d.rectangle((160, 60, 220, 200), fill=255)
    for kind in ("round", "pointed"):
        hs = finish.arches_from_boxes(m, kind)
        assert len(hs) == 2 and all(0.55 < h.sum() / (61 * 141) < 1.0 for h in hs)


def test_dragged_arches_and_before_image(client):
    from app import finish, main
    img = Image.new("RGB", (300, 300), (200, 190, 180)); name = "drag_test.png"; img.save(main.OUT / name)
    src = f"/outputs/{name}"; ref = Image.new("RGB", (100, 100), (60, 120, 200))
    boxes = "[[40,60,60,120],[180,60,60,120]]"
    r = client.post("/api/match_reference", data={"source": src, "arches": 3, "arch_kind": "round", "arch_boxes": boxes, "swap_sky": 0, "foliage": 0, "grade": 0},
                    files={"reference": ("r.png", _png(ref), "image/png")})
    assert r.status_code == 200
    j = _wait(client, r.json()["job_id"]); assert j["status"] == "done"
    opt = j["options"][0]; assert opt["before"] == src and "2 arches" in opt["prompt"]
    out = Image.open(main.OUT / opt["url"].split("/")[-1]).convert("RGB"); assert out.getpixel((70, 150)) != (200, 190, 180)   # glass applied inside
    assert out.getpixel((150, 250)) == (200, 190, 180)                                                                   # untouched elsewhere
    assert client.post("/api/match_reference", data={"source": src, "arch_boxes": "nope"}, files={"reference": ("r.png", _png(ref), "image/png")}).status_code == 400
    assert len(finish.arches_exact((300, 300), [(40, 60, 60, 120), (1, 1, 2, 2)], "pointed")) == 1


def test_styles_builtin_and_custom(client):
    cfg = client.get("/api/config").json()
    assert len(cfg["style_groups"]["architecture"]) >= 8 and "st_colonial" in cfg["presets"]
    r = client.post("/api/styles", data={"label": "Test haveli", "prompt": "rajasthani haveli, carved sandstone balconies", "negative": "glass box"})
    assert r.status_code == 200; key = r.json()["key"]
    assert key in client.get("/api/config").json()["style_groups"]["mine"]
    assert client.post("/api/styles", data={"label": "x", "prompt": "no"}).status_code == 400
    assert client.delete("/api/styles/dusk").status_code == 404             # built-ins cannot be deleted
    assert client.delete(f"/api/styles/{key}").status_code == 200
    assert key not in client.get("/api/config").json()["presets"]


def test_match_preview_notes_and_extras(client):
    from app import main
    img = Image.new("RGB", (300, 300), (200, 190, 180)); name = "prev_test.png"; img.save(main.OUT / name)
    src = f"/outputs/{name}"; ref = Image.new("RGB", (120, 160), (60, 120, 200))
    files = {"reference": ("r.png", _png(ref), "image/png")}
    d = client.post("/api/match_preview", data={"source": src, "arches": 1, "reflect_pad": 0.2, "sky_box": "[0.1,0.1,0.5,0.4]"}, files=files).json()
    assert d["url"].startswith("/outputs/prev_") and any("Arches" in n for n in d["notes"]) and "reflective ground added below" in d["steps"]
    pv = Image.open(main.OUT / d["url"].split("/")[-1]); assert pv.height > 300                                        # extended downward
    assert client.post("/api/match_preview", data={"source": src, "sky_box": "oops"}, files=files).status_code == 400
    r = client.post("/api/match_reference", data={"source": src, "arches": 3, "arch_boxes": "[]"}, files=files)
    j = _wait(client, r.json()["job_id"]); assert j["status"] == "done" and any("none are placed" in n for n in j["options"][0]["notes"])


def test_starter_has_balcony_items():
    from app import starter
    names = {n for n, c, _ in starter.starter_set() if c == "Balcony"}
    assert {"Swing chair", "Pot plant"} <= names


def test_new_materials_render_and_listed(client):
    from app import materials
    new = ["corten", "zinc_grey", "louvre_black", "terrazzo", "slate", "laterite", "fluted_oak", "herringbone", "panel_white", "panel_charcoal", "zellige", "hex_tile"]
    for k in new:
        im = materials.make_material(k, size=128); assert im.size == (128, 128) and np.array(im).std() > 2
    cats = {m["category"] for m in client.get("/api/materials").json()} if client.get("/api/materials").status_code == 200 else set()
    assert not cats or {"Metal", "Panel"} <= cats


def test_texture_colour_adjust(client):
    from app import matchmat, main
    tex = Image.new("RGB", (64, 64), (180, 90, 60))
    turned = matchmat.adjust(tex, hue=120); assert turned.getpixel((5, 5))[1] > turned.getpixel((5, 5))[0]          # red-ish -> green-ish
    grey = matchmat.adjust(tex, sat=0.0); r, g, b = grey.getpixel((5, 5)); assert abs(r - g) < 6 and abs(g - b) < 6
    assert matchmat.adjust(tex, bright=1.4).getpixel((5, 5))[0] > 180
    img = Image.new("RGB", (200, 200), (200, 200, 200)); name = "adj_test.png"; img.save(main.OUT / name)
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((40, 40, 160, 160), fill=255)
    r = client.post("/api/apply_texture", data={"source": f"/outputs/{name}", "material_id": "brick_red", "hue": 90, "sat": 1.3, "bright": 1.1, "tint": "#2f6f73", "tint_strength": 0.5},
                    files={"mask": ("m.png", _png(m), "image/png")})
    assert r.status_code == 200 and _wait(client, r.json()["job_id"])["status"] == "done"


def test_reflect_glass_keeps_detail():
    from app import finish
    a = np.full((200, 200, 3), 200, np.uint8); a[:, 90:110] = (30, 30, 30)                 # a dark "mullion" behind the glass
    hull = finish.pointed_arch((200, 200), 60, 140, 20, 80, 180)
    ref_out = np.array(finish.reflect_glass(Image.fromarray(a), hull)); dark_out = np.array(finish.dark_glass(Image.fromarray(a), hull))
    assert ref_out[100, 100].sum() < ref_out[100, 70].sum() - 60            # bar still visible behind reflection
    assert ref_out[100, 70].sum() > dark_out[100, 70].sum() + 80            # much lighter than dark glass
    assert (ref_out[190, 10] == 200).all()


def test_gate_plate_and_glass_style(client):
    from app import main
    img = Image.new("RGB", (300, 400), (200, 190, 180)); name = "gp_test.png"; img.save(main.OUT / name)
    src = f"/outputs/{name}"; ref = Image.new("RGB", (100, 100), (60, 60, 200)); files = {"reference": ("r.png", _png(ref), "image/png")}
    d = client.post("/api/match_preview", data={"source": src, "swap_sky": 0, "foliage": 0, "grade": 0, "gate_box": "[80,250,140,120]", "gate_ref_box": "[0.1,0.1,0.9,0.9]",
                                                "plate_box": "[10,250,50,60]", "plate_text": "Hi", "glass_style": "reflect"}, files=files).json()
    assert "gate pasted from the reference" in d["steps"] and "name plate text" in d["steps"]
    pv = Image.open(main.OUT / d["url"].split("/")[-1]).convert("RGB"); k = pv.width / 300
    assert pv.getpixel((int(150 * k), int(310 * k)))[2] > 120                 # gate area now blueish
    assert client.post("/api/match_preview", data={"source": src, "glass_style": "bogus"}, files=files).status_code == 400
    d2 = client.post("/api/match_preview", data={"source": src, "swap_sky": 0, "foliage": 0, "grade": 0, "gate_box": "[80,250,140,120]"}, files=files).json()
    assert any("Gate" in n for n in d2["notes"])


def test_place_spots_and_style_from_image(client):
    from app import main, presets
    img = Image.new("RGB", (400, 400), (210, 200, 190)); name = "spots_test.png"; img.save(main.OUT / name)
    lib = client.post("/api/library/starter"); assert lib.status_code == 200
    items = client.get("/api/library").json(); swing = next(i for i in items if i["name"] == "Swing chair")
    r = client.post("/api/place_spots", data={"source": f"/outputs/{name}", "library_id": swing["id"], "spots": "[[0.3,0.8,0.3],[0.7,0.8,0.3]]"})
    assert r.status_code == 200
    j = _wait(client, r.json()["job_id"]); assert j["status"] == "done"
    out = Image.open(main.OUT / j["options"][0]["url"].split("/")[-1]).convert("RGB")
    d = np.abs(np.array(out).astype(int) - np.array([210, 200, 190])).sum(2)
    assert (d[200:330, 80:160] > 30).sum() > 300 and (d[200:330, 240:320] > 30).sum() > 300 and (d[:100] > 30).sum() == 0     # both spots, nothing elsewhere
    assert client.post("/api/place_spots", data={"source": f"/outputs/{name}", "library_id": swing["id"], "spots": "[]"}).status_code == 400
    sty = Image.new("RGB", (300, 300), (60, 120, 200)); ImageDraw.Draw(sty).rectangle((60, 100, 240, 300), fill=(196, 120, 80))
    d = client.post("/api/style_from_image", files={"image": ("s.png", _png(sty), "image/png")}).json()
    assert "sky" in d["prompt"] and len(d["palette"]) >= 2 and "terracotta" in d["prompt"].lower() or "brown" in d["prompt"].lower() or "orange" in d["prompt"].lower()


def test_style_from_board(client):
    def pic(wall):
        im = Image.new("RGB", (300, 300), (70, 130, 210)); ImageDraw.Draw(im).rectangle((60, 90, 240, 300), fill=wall); return _png(im)
    files = [("images", ("a.png", pic((200, 150, 110)), "image/png")), ("images", ("b.png", pic((205, 155, 115)), "image/png")), ("images", ("c.png", pic((60, 160, 90)), "image/png"))]
    d = client.post("/api/style_from_board", files=files).json()
    assert d["count"] == 3 and 0 <= d["best_index"] < 3 and d["best_index"] in (0, 1) and "sky" in d["prompt"]      # the odd green one is not "typical"
    assert client.post("/api/style_from_board", files=files[:1]).status_code == 400


def test_colour_lock_restores_input_colours():
    import numpy as np
    from PIL import Image
    from app import finish
    src = Image.new("RGB", (200, 200), (150, 60, 40))           # brick red input
    out = Image.new("RGB", (200, 200), (235, 235, 235))         # style turned it white
    r = np.array(finish.colour_lock(out, src, 1.0, sky_mask=Image.new("L", (200, 200), 0))).astype(int)
    assert r[100, 100, 0] - r[100, 100, 2] > 25                  # red cast is back


def test_restore_and_layout_and_generate_options(client=None):
    import io, numpy as np
    from PIL import Image
    from app import finish, scoring
    src = Image.new("RGB", (120, 120), (200, 200, 200)); src.paste((20, 20, 20), (40, 40, 80, 80))
    out = Image.new("RGB", (120, 120), (90, 90, 200))
    m = Image.new("L", (120, 120), 0); m.paste(255, (30, 30, 90, 90))
    r = finish.restore_from_original(out, src, m, 0)
    assert tuple(r.getpixel((60, 60))) == (20, 20, 20) and tuple(r.getpixel((5, 5))) == (90, 90, 200)
    assert scoring.layout_score(src, src) > 85


def test_generate_accepts_keep_colors_and_reports_layout():
    import os, io, time
    from fastapi.testclient import TestClient
    from PIL import Image
    from app.main import app
    c = TestClient(app)
    b = io.BytesIO(); Image.new("RGB", (256, 256), (180, 90, 60)).save(b, "PNG")
    r = c.post("/api/generate", files={"image": ("a.png", b.getvalue(), "image/png")},
               data={"presets": "dusk", "keep_colors": "0.8", "clean": "1", "autocrop": "0", "upscale": "0"})
    assert r.status_code == 200
    jid = r.json()["job_id"]
    for _ in range(100):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert j["status"] == "done" and j["options"][0]["layout"] is not None
    assert "sec_per_step" in c.get("/api/config").json()


def test_glass_lock_wood_arches_become_glass():
    import numpy as np
    from PIL import Image
    from app import finish
    im = Image.new("RGB", (400, 400), (235, 190, 130)); a = np.array(im)
    for x in (80, 170, 260):                       # three brown wooden arches
        a[finish.pointed_arch((400, 400), x, x + 60, 120, 190, 330) > 0] = (95, 55, 35)
    wood = Image.fromarray(a)
    hulls = finish._wood_in_openings(wood, [(80, 120, 60, 210), (170, 120, 60, 210), (260, 120, 60, 210)])
    assert len(hulls) == 3
    out = wood
    for h in hulls:
        out = finish.dark_glass(out, h)
    c = np.array(out)[260, 110]
    assert c.astype(int).sum() < 330 and abs(int(c[0]) - int(c[2])) < 40      # dark, blue-grey, not brown
    assert finish.glass_lock(Image.new("RGB", (200, 200), (200, 200, 200)), Image.new("RGB", (200, 200), (200, 200, 200)))[1] == 0


def _building_img():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (400, 400), (120, 180, 230)); d = ImageDraw.Draw(im)
    d.rectangle((80, 120, 320, 380), fill=(190, 150, 110)); d.rectangle((120, 180, 160, 260), fill=(60, 60, 70)); d.rectangle((0, 380, 400, 400), fill=(90, 90, 90))
    d.text((200, 300), "PLATE", fill=(20, 20, 20))
    return im


def test_preserve_keeps_building_pixels():
    import numpy as np
    from app import preserve
    src = _building_img()
    out, info = preserve.preserve(src, "day", relight=0.0, shadow=False, glass=0.0, polish=0.0)
    assert info["fidelity"] > 98                       # nothing but the sky changed
    assert np.abs(np.array(out)[300, 250].astype(int) - np.array(src)[300, 250].astype(int)).max() < 3
    assert np.abs(np.array(out)[20, 20].astype(int) - np.array(src)[20, 20].astype(int)).max() > 20    # sky did change
    out2, info2 = preserve.preserve(src, "dusk")        # with relight/shadow it still reports honestly
    assert 0 < info2["fidelity"] <= 100 and info2["notes"]


def test_preserve_endpoint_and_licences():
    import io, time
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    b = io.BytesIO(); _building_img().save(b, "PNG")
    r = c.post("/api/preserve", files={"image": ("a.png", b.getvalue(), "image/png")}, data={"looks": "day,dusk"})
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    for _ in range(100):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"): break
        time.sleep(0.2)
    assert j["status"] == "done" and len(j["options"]) == 2 and "unchanged" in j["options"][0]["label"]
    lic = c.get("/api/licenses").json()
    assert lic["models"] and all(m["verified"] for m in lic["models"]) and lic["all_commercial_ok"]
    assert c.post("/api/preserve", data={"looks": "day"}).status_code == 400


def test_licence_flags_unverified_custom_model(monkeypatch):
    from app import licenses, pipeline
    monkeypatch.setitem(pipeline.ENGINES["sd15"], "base", "someone/custom-model")
    r = licenses.report()
    row = [m for m in r["models"] if m["id"] == "someone/custom-model"][0]
    assert row["verified"] is False and not r["all_commercial_ok"]


def _client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def _wait(c, jid, n=150):
    import time
    for _ in range(n):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.2)
    return j


def _png(im):
    import io
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


def test_upload_check_warns_and_passes():
    from PIL import Image, ImageFilter
    from app import checks
    bad = _building_img().resize((200, 220)).filter(ImageFilter.GaussianBlur(3))
    w = " ".join(checks.check_image(bad)["warnings"])
    assert "Small image" in w and "blurry" in w
    good = checks.check_image(_building_img().resize((900, 900)))
    assert good["facts"]["sky_share"] > 5
    r = _client().post("/api/check_image", files={"image": ("a.png", _png(_building_img()), "image/png")})
    assert r.status_code == 200 and "warnings" in r.json()
    assert _client().post("/api/check_image", files={"image": ("a.png", b"nope", "image/png")}).status_code == 400


def test_style_pack_round_trip_with_client(tmp_path):
    import json
    from app import presets
    c = _client()
    r = c.post("/api/styles", data={"label": "Haveli Test", "prompt": "rajasthani haveli, pink sandstone jharokha balconies", "client": "Sharma Villa"})
    assert r.status_code == 200
    key = r.json()["key"]
    assert c.get("/api/config").json()["style_clients"][key] == "Sharma Villa"
    pack = c.get("/api/styles/pack", params={"client": "Sharma Villa"})
    data = pack.json(); assert data["format"] == "facade-style-pack" and len(data["styles"]) == 1
    c.delete(f"/api/styles/{key}")
    assert key not in c.get("/api/config").json()["presets"]
    r = c.post("/api/styles/pack", files={"pack": ("p.json", json.dumps(data).encode(), "application/json")}, data={"client": "Verma"})
    assert r.json()["added"] == 1 and c.get("/api/config").json()["style_clients"][key] == "Verma"
    assert c.post("/api/styles/pack", files={"pack": ("p.json", b'{"x":1}', "application/json")}).status_code == 400
    c.delete(f"/api/styles/{key}")


def test_protect_exact_and_colour():
    import numpy as np
    from PIL import Image, ImageDraw
    from app import protect
    src = Image.new("RGB", (200, 200), (200, 200, 200)); d = ImageDraw.Draw(src)
    for x in range(60, 140, 8): d.line((x, 60, x, 140), fill=(20, 20, 20), width=2)      # a grille on the original
    out = Image.new("RGB", (200, 200), (120, 70, 40))                                    # render: plain brown there
    m = Image.new("L", (200, 200), 0); ImageDraw.Draw(m).rectangle((55, 55, 145, 145), fill=255)
    r, n = protect.apply(out, src, {"exact": m})
    a = np.array(r)[70:130, 60:140, 0].astype(int)
    assert n == 1 and a.std() > 8                       # grille structure is back
    assert abs(a.mean() - 120) < 60 and np.array(r)[10, 10].tolist() == [120, 70, 40]   # brown tone kept, outside untouched
    r2, _ = protect.apply(out, Image.new("RGB", (200, 200), (60, 90, 200)), {"colour": m})
    assert np.array(r2)[100, 100, 2] > np.array(out)[100, 100, 2] + 25 and np.array(r2)[10, 10].tolist() == [120, 70, 40]


def test_protect_endpoint_used_by_generate():
    from PIL import Image
    c = _client()
    r = c.post("/api/generate", files={"image": ("a.png", _png(_building_img()), "image/png")},
               data={"presets": "dusk", "autocrop": "0", "upscale": "0", "glass_lock": "0"})
    sid = r.json()["source_id"]; assert _wait(c, r.json()["job_id"])["status"] == "done"
    m = Image.new("L", (400, 400), 0); m.paste(255, (100, 200, 300, 350))
    assert c.post("/api/protect", data={"source_id": sid, "kind": "exact"}, files={"mask": ("m.png", _png(m), "image/png")}).json()["protected"] == ["exact"]
    assert c.post("/api/protect", data={"source_id": sid, "kind": "bad"}, files={"mask": ("m.png", _png(m), "image/png")}).status_code == 400
    r2 = c.post("/api/generate", data={"source_id": sid, "presets": "dusk", "autocrop": "0", "upscale": "0"})
    assert _wait(c, r2.json()["job_id"])["status"] == "done"
    assert c.get(f"/api/protect/{sid}").json()["protected"] == ["exact"]
    c.delete(f"/api/protect/{sid}"); assert c.get(f"/api/protect/{sid}").json()["protected"] == []


def test_apply_materials_several_surfaces():
    from PIL import Image
    c = _client()
    r = c.post("/api/generate", files={"image": ("a.png", _png(_building_img()), "image/png")}, data={"presets": "dusk", "autocrop": "0", "upscale": "0"})
    j = _wait(c, r.json()["job_id"]); src = j["options"][0]["url"].split("/")[-1]
    ids = []
    for nm, box in (("Wall test", (80, 120, 320, 250)), ("Floor test", (0, 380, 400, 400))):
        m = Image.new("L", (400, 400), 0); m.paste(255, box)
        ids.append(c.post("/api/surfaces", data={"name": nm}, files={"mask": ("m.png", _png(m), "image/png")}).json()["id"])
    mats = c.get("/api/materials").json(); mid = mats[0]["id"]; mid2 = mats[1]["id"]
    import json
    r = c.post("/api/apply_materials", data={"source": src, "plan": json.dumps([{"surface": ids[0], "material": mid}, {"surface": ids[1], "material": mid2}])})
    assert r.status_code == 200, r.text
    jj = _wait(c, r.json()["job_id"]); assert jj["status"] == "done" and "2 surfaces" in jj["options"][0]["label"]
    assert c.post("/api/apply_materials", data={"source": src, "plan": json.dumps([{"surface": "nope", "material": mid}])}).status_code == 400
    for i in ids: c.delete(f"/api/surfaces/{i}")


def test_preserve_extras_and_ai_environment_mock():
    import os
    from app import preserve, pipeline
    assert pipeline.MOCK
    out, info = preserve.ai_environment(_building_img(), "golden", True, True)
    assert info["fidelity"] > 90 and any("Sky redrawn" in n for n in info["notes"])
    c = _client()
    r = c.post("/api/preserve", files={"image": ("a.png", _png(_building_img()), "image/png")},
               data={"looks": "golden", "ai_sky": "1", "ai_trees": "1", "wet": "0.5", "people": "2"})
    j = _wait(c, r.json()["job_id"]); assert j["status"] == "done", j.get("error")
    notes = " ".join(j["options"][0]["notes"]); assert "Sky redrawn" in notes and "Wet reflective" in notes


def test_sheet_text_plain_language():
    from app import sheet_text
    o = {"label": "Dusk", "layout": 96.0, "structure": 42.0, "color": None, "notes": ["Glass fixed"], "materials": {"walls": "x"}}
    t = dict(sheet_text.plain_scores(o)); assert any(k.startswith("Layout 96") for k in t) and any("fine lines" in v.lower() for v in t.values())
    assert sheet_text.what_changed(o)[0].startswith("AI render") and "Glass fixed" in sheet_text.what_changed(o)
    assert sheet_text.plain_scores({"label": "Preserved · Day · 91.2% unchanged"})[0][0] == "Faithfulness"


def test_sheet_page_renders_with_new_sections():
    from app.main import _sheet_page, OUT
    name = "zz_sheet_test.png"; _building_img().save(OUT / name)
    try:
        pg = _sheet_page({"input_url": ""}, {"label": "Preserved · Day · 90% unchanged", "seed": 0, "url": f"/outputs/{name}", "before": f"/outputs/{name}",
                                              "notes": ["Sun and ground shadow added."], "materials": {}})
        assert pg.size == (1754, 1240)
        import numpy as np
        assert (np.array(pg)[640:940, 900:1700] < 200).any()          # text was drawn low on the right column (new sections)
    finally:
        (OUT / name).unlink(missing_ok=True)


def test_login_token_and_guard(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    monkeypatch.setattr(main, "APP_PASSWORD", "s3cret")
    c = TestClient(main.app)
    assert c.get("/api/health").json()["ok"] is True                           # open for host health checks
    a = c.get("/api/auth_required").json(); assert a["required"] is True and a["authed"] is False and a["accounts"] is False
    assert c.get("/api/config").status_code == 401
    r = c.get("/api/config", headers={"Origin": "https://x.vercel.app"})
    assert r.status_code == 401 and "www-authenticate" not in {k.lower() for k in r.headers}   # no browser popup cross-site
    assert c.post("/api/login", data={"password": "nope"}).status_code == 401
    tok = c.post("/api/login", data={"password": "s3cret"}).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}
    assert c.get("/api/config", headers=h).status_code == 200
    assert c.get("/api/auth_required", headers=h).json()["authed"] is True
    assert c.get("/api/config", headers={"Authorization": "Bearer 1.bad"}).status_code == 401
    assert main.check_token(main.make_token(days=-1)) is False                 # expired
    import base64
    assert c.get("/api/config", headers={"Authorization": "Basic " + base64.b64encode(b"u:s3cret").decode()}).status_code == 200


def test_login_rate_limit(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    monkeypatch.setattr(main, "APP_PASSWORD", "pw"); main._login_hits.clear()
    c = TestClient(main.app)
    codes = [c.post("/api/login", data={"password": "x"}).status_code for _ in range(12)]
    assert codes[:10] == [401] * 10 and codes[10] == 429
    main._login_hits.clear()


def test_static_files_for_split_hosting():
    c = _client()
    assert "apiBase" in c.get("/config.js").text
    r = c.get("/sw.js"); assert r.status_code == 200 and "Authorization" in r.text
    import json, pathlib
    v = json.loads((pathlib.Path(__file__).resolve().parent.parent / "vercel.json").read_text())
    assert v["outputDirectory"] == "static" and "API_BASE" in v["buildCommand"]


def _accounts_client(monkeypatch, tmp_path, plan_units=None):
    from fastapi.testclient import TestClient
    from app import main, accounts
    monkeypatch.setattr(main, "ACC", accounts.Accounts(tmp_path / "acc.db"))
    monkeypatch.setattr(accounts, "PLANS_FILE", tmp_path / "plans.json")
    monkeypatch.setattr(main, "ALLOW_SIGNUP", True)
    main._login_hits.clear()
    return TestClient(main.app), main


def _signup(c, email, pw="longpassword1"):
    r = c.post("/api/signup", data={"email": email, "password": pw, "accept_terms": 1})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_accounts_signup_login_terms(monkeypatch, tmp_path):
    c, main = _accounts_client(monkeypatch, tmp_path)
    assert c.get("/api/config").status_code == 401
    assert c.get("/").status_code == 200 and "Terms of use" in c.get("/terms").text and "OpenRAIL" in c.get("/terms").text
    assert c.post("/api/signup", data={"email": "a@b.co", "password": "longpassword1", "accept_terms": 0}).status_code == 400   # must accept
    assert c.post("/api/signup", data={"email": "bad", "password": "longpassword1", "accept_terms": 1}).status_code == 400
    assert c.post("/api/signup", data={"email": "a@b.co", "password": "short", "accept_terms": 1}).status_code == 400
    h = _signup(c, "a@b.co")
    assert c.post("/api/signup", data={"email": "A@b.co", "password": "longpassword1", "accept_terms": 1}).status_code == 400   # duplicate
    assert c.get("/api/config", headers=h).status_code == 200
    me = c.get("/api/me", headers=h).json(); assert me["email"] == "a@b.co" and me["plan"] == "free" and me["limit"] == 15
    assert c.post("/api/login", data={"email": "a@b.co", "password": "nope"}).status_code == 401
    r = c.post("/api/login", data={"email": "a@b.co", "password": "longpassword1"}); assert r.status_code == 200 and "facade_session" in r.headers.get("set-cookie", "")
    assert c.get("/api/me").status_code == 200                      # the cookie alone is enough (page, images, downloads)
    c.cookies.clear(); assert c.get("/api/me").status_code == 401
    import base64
    assert c.get("/api/me", headers={"Authorization": "Basic " + base64.b64encode(b"a@b.co:longpassword1").decode()}).status_code == 200


def test_accounts_data_is_separate(monkeypatch, tmp_path):
    c, main = _accounts_client(monkeypatch, tmp_path)
    ha, hb = _signup(c, "a@b.co"), _signup(c, "b@b.co")
    r = c.post("/api/generate", headers=ha, files={"image": ("a.png", _png(_building_img()), "image/png")}, data={"presets": "dusk", "autocrop": "0", "upscale": "0"})
    jid, sid = r.json()["job_id"], r.json()["source_id"]
    j = _wait_h(c, jid, ha); assert j["status"] == "done"
    url = j["options"][0]["url"]
    assert c.get(url, headers=ha).status_code == 200
    assert c.get(url, headers=hb).status_code == 404                 # B cannot open A's render
    assert c.get(f"/api/jobs/{jid}", headers=hb).status_code == 404  # nor see or cancel A's job
    assert c.post(f"/api/jobs/{jid}/cancel", headers=hb).status_code == 404
    assert c.get("/api/history", headers=hb).json() == [] and len(c.get("/api/history", headers=ha).json()) == 1
    assert c.post("/api/generate", headers=hb, data={"source_id": sid, "presets": "dusk"}).status_code == 400   # A's uploaded model is not B's
    # styles are per user
    key = c.post("/api/styles", headers=ha, data={"label": "Only A", "prompt": "rajasthani haveli, pink sandstone"}).json()["key"]
    assert key in c.get("/api/config", headers=ha).json()["presets"] and key not in c.get("/api/config", headers=hb).json()["presets"]
    # a review link made by A opens WITHOUT login and still finds A's images
    tok = c.post("/api/review/", headers=ha, data={"title": "t", "options": __import__("json").dumps([{"url": url, "label": "x"}])}).json()["token"]
    assert c.get(f"/api/review/{tok}").status_code == 200 and c.get(f"/api/review/{tok}/image/0").status_code == 200
    assert c.get("/api/review/", headers=hb).json() == [] if c.get("/api/review/", headers=hb).status_code == 200 else True


def _wait_h(c, jid, h, n=150):
    import time
    for _ in range(n):
        j = c.get(f"/api/jobs/{jid}", headers=h).json()
        if j.get("status") in ("done", "error", "cancelled"):
            return j
        time.sleep(0.2)
    return j


def test_accounts_quota_charges_and_refunds(monkeypatch, tmp_path):
    c, main = _accounts_client(monkeypatch, tmp_path)
    h = _signup(c, "q@b.co")
    uid = main.ACC.by_email("q@b.co")["id"]
    monkeypatch.setenv("PLANS_JSON", '{"free": {"label": "Free", "units": 2}}')
    d = {"presets": "dusk,day,golden", "autocrop": "0", "upscale": "0"}
    files = {"image": ("a.png", _png(_building_img()), "image/png")}
    r = c.post("/api/generate", headers=h, files=files, data=d)               # 3 images > allowance of 2
    assert r.status_code == 402 and "Preserve" in r.json()["detail"]
    r = c.post("/api/generate", headers=h, files={"image": ("a.png", _png(_building_img()), "image/png")}, data={**d, "presets": "dusk,day"})
    assert r.status_code == 200 and _wait_h(c, r.json()["job_id"], h)["status"] == "done" and main.ACC.used(uid) == 2
    assert c.get("/api/me", headers=h).json()["remaining"] == 0
    r = c.post("/api/preserve", headers=h, files={"image": ("a.png", _png(_building_img()), "image/png")}, data={"looks": "day"})   # no-AI: always free
    assert r.status_code == 200 and main.ACC.used(uid) == 2
    r = c.post("/api/preserve", headers=h, files={"image": ("a.png", _png(_building_img()), "image/png")}, data={"looks": "day", "ai_sky": 1})
    assert r.status_code == 402
    main.ACC.set_plan(uid, "pro"); monkeypatch.delenv("PLANS_JSON")
    assert c.get("/api/me", headers=h).json()["limit"] == 300
    main.ACC.refund(uid, 1); assert main.ACC.used(uid) == 1


def test_accounts_admin_and_stripe_webhook(monkeypatch, tmp_path):
    import json, time, hmac, hashlib
    c, main = _accounts_client(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "ADMIN_EMAILS", {"boss@b.co"})
    hb, hu = _signup(c, "boss@b.co"), _signup(c, "user@b.co")
    assert c.get("/api/admin/users", headers=hu).status_code == 403
    assert len(c.get("/api/admin/users", headers=hb).json()) == 2
    assert c.get("/api/me", headers=hb).json()["limit"] is None                 # admin: unlimited
    assert c.post("/api/admin/plan", headers=hb, data={"email": "user@b.co", "plan": "studio"}).status_code == 200
    assert c.get("/api/me", headers=hu).json()["plan"] == "studio"
    uid = main.ACC.by_email("user@b.co")["id"]; main.ACC.set_plan(uid, "free")
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", "whsec_test")
    ev = json.dumps({"type": "checkout.session.completed", "data": {"object": {"client_reference_id": uid, "customer": "cus_1", "metadata": {"plan": "pro"}}}}).encode()
    ts = str(int(time.time())); sig = hmac.new(b"whsec_test", ts.encode() + b"." + ev, hashlib.sha256).hexdigest()
    assert c.post("/api/billing/webhook", content=ev, headers={"Stripe-Signature": f"t={ts},v1=00"}).status_code == 400
    assert c.post("/api/billing/webhook", content=ev, headers={"Stripe-Signature": f"t={ts},v1={sig}"}).status_code == 200
    assert main.ACC.get(uid)["plan"] == "pro" and main.ACC.get(uid)["stripe_customer"] == "cus_1"
    end = json.dumps({"type": "customer.subscription.deleted", "data": {"object": {"customer": "cus_1"}}}).encode()
    sig2 = hmac.new(b"whsec_test", ts.encode() + b"." + end, hashlib.sha256).hexdigest()
    assert c.post("/api/billing/webhook", content=end, headers={"Stripe-Signature": f"t={ts},v1={sig2}"}).status_code == 200
    assert main.ACC.get(uid)["plan"] == "free"
    assert c.post("/api/billing/checkout", headers=hu, data={"plan": "pro"}).status_code == 400      # no Stripe key set


def test_gpu_slots_run_jobs_in_parallel(monkeypatch):
    import threading, time
    from app import pipeline
    monkeypatch.setenv("MOCK_SLOTS", "2")
    pipeline.reset_slots()
    seen, lock, peak, cur = [], threading.Lock(), [0], [0]

    def work():
        with pipeline.device_slot() as d:
            with lock:
                cur[0] += 1; peak[0] = max(peak[0], cur[0]); seen.append(d)
            time.sleep(0.2)
            with lock:
                cur[0] -= 1

    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert peak[0] == 2 and set(seen) == {0, 1}
    monkeypatch.delenv("MOCK_SLOTS"); pipeline.reset_slots()
    assert pipeline.current_dev() is None


def _building_img(rot=0.0):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (900, 1100), (150, 190, 230)); d = ImageDraw.Draw(im)
    for i in range(5):
        d.rectangle([150 + i * 130, 200, 250 + i * 130, 950], fill=(200, 170, 140), outline=(30, 30, 30), width=3)
    d.rectangle([120, 150, 800, 980], outline=(20, 20, 20), width=4)
    return im.rotate(rot, resample=Image.BICUBIC, fillcolor=(150, 190, 230)) if rot else im


def test_tilt_detected_and_straightened(client):
    import io, numpy as np
    from app import checks
    straight = checks.check_image(_building_img())["facts"]["tilt_deg"]
    tilted = checks.check_image(_building_img(4.0))
    assert abs(straight or 0) < 1.0
    assert abs(abs(tilted["facts"]["tilt_deg"]) - 4.0) < 1.2
    assert any("tilted" in w for w in tilted["warnings"])
    b = io.BytesIO(); _building_img(4.0).save(b, "PNG")
    r = client.post("/api/straighten", files={"image": ("a.png", b.getvalue(), "image/png")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    from PIL import Image
    after = checks.check_image(Image.open(io.BytesIO(r.content)))["facts"]["tilt_deg"]
    assert abs(after or 0) < 1.2


def test_dark_and_screen_photo_warnings():
    from PIL import Image
    from app import checks
    dark = Image.new("RGB", (800, 800), (20, 20, 20))
    assert any("dark" in w for w in checks.check_image(dark)["warnings"])
    scr = Image.new("RGB", (800, 800), (10, 10, 10)); scr.paste(Image.new("RGB", (500, 500), (230, 230, 230)), (150, 150))
    assert any("photo of a screen" in w for w in checks.check_image(scr)["warnings"])


def test_walkthrough_makes_looping_gif(client):
    import io
    from PIL import Image
    b = io.BytesIO(); _building_img().save(b, "PNG")
    r = client.post("/api/walkthrough", files={"image": ("a.png", b.getvalue(), "image/png")},
                    data={"looks": "day,golden,dusk,night", "seconds": "2", "width": "480"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["looks"] == ["day", "golden", "dusk", "night"] and d["frames"] >= 16
    g = client.get(d["gif"]); assert g.status_code == 200
    im = Image.open(io.BytesIO(g.content)); assert im.n_frames == d["frames"] and im.size[0] == 480
    if d["mp4"]:
        m = client.get(d["mp4"]); assert m.status_code == 200 and len(m.content) > 1000
    assert client.post("/api/walkthrough", data={}).status_code == 400


def test_grade_sky_recolours_blue_ai_sky_to_golden():
    import numpy as np
    from PIL import Image
    from app import preserve
    blue = Image.new("RGB", (200, 200), (60, 140, 220)); m = np.zeros((200, 200), bool); m[:120] = True
    g = np.array(preserve.grade_sky(blue, m, "golden"))
    assert g[110, 100, 0] > g[110, 100, 2]                 # near the horizon: warm (red above blue)
    assert (g[150] == np.array(blue)[150]).all()           # outside the mask untouched
    d = np.array(preserve.grade_sky(blue, m, "day")); assert d[10, 100, 2] > d[10, 100, 0]   # day stays blue


def test_suggest_parts_endpoint_uses_detector(client, monkeypatch):
    import io
    from app import parts
    monkeypatch.setattr(parts, "suggest", lambda im, strict=0.5: [{"kind": "gate", "box": [100, 600, 200, 300], "score": 0.9},
                                                      {"kind": "plate", "box": [20, 700, 60, 40], "score": 0.8}])
    b = io.BytesIO(); _building_img().save(b, "PNG")
    sid = client.post("/api/walkthrough", files={"image": ("a.png", b.getvalue(), "image/png")}, data={"seconds": "2", "width": "480"}).json()["source_id"]
    d = client.post("/api/suggest_parts", data={"source_id": sid}).json()
    assert [p["kind"] for p in d["parts"]] == ["gate", "plate"] and abs(d["parts"][0]["rel"][0] - 100 / 900) < 1e-6
    assert client.post("/api/suggest_parts", data={"source_id": "nope"}).status_code == 400


def test_branding_saved_validated_and_used_on_review_and_pdf(client, render):
    import io, json
    from PIL import Image
    assert client.get("/api/brand").json()["company"] == "" and client.get("/api/brand/logo").status_code == 404
    logo = io.BytesIO(); Image.new("RGBA", (900, 400), (200, 30, 30, 255)).save(logo, "PNG")
    r = client.post("/api/brand", data={"company": "  Moliya Designs  ", "tagline": "Elevations that sell", "accent": "#12AB34", "contact": "+91 99999 00000\nmoliya.example",
                                        "footer": "Concept only."}, files={"logo": ("l.png", logo.getvalue(), "image/png")})
    b = r.json(); assert r.status_code == 200 and b["company"] == "Moliya Designs" and b["accent"] == "#12ab34" and b["has_logo"] and "\n" not in b["contact"]
    lg = Image.open(io.BytesIO(client.get("/api/brand/logo").content)); assert lg.size[0] <= 600 and lg.size[1] <= 300          # shrunk
    bad = client.post("/api/brand", data={"company": "x" * 500, "accent": "red; background:url(x)"}).json()
    assert len(bad["company"]) == 60 and bad["accent"] == "#e0a458" and bad["has_logo"]                                         # bad colour -> default, logo kept
    assert client.post("/api/brand", data={}, files={"logo": ("l.png", b"not a picture", "image/png")}).status_code == 400
    client.post("/api/brand", data={"company": "Moliya Designs", "accent": "#12ab34", "footer": "Concept only.", "contact": "moliya.example"})
    src = render["options"][0]["url"]
    tok = client.post("/api/review/", data={"options": json.dumps([{"url": src, "label": "A"}]), "title": "R"}).json()["token"]
    pb = client.get(f"/api/review/{tok}").json()["brand"]
    assert pb["company"] == "Moliya Designs" and pb["accent"] == "#12ab34" and pb["logo_url"] == f"/api/review/{tok}/logo"
    assert client.get(pb["logo_url"]).status_code == 200
    urls = json.dumps([o["url"] for o in render["options"]])
    pdf = client.post("/api/deck", data={"urls": urls, "title": "Moliya"}); assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    assert client.post("/api/brand", data={"remove_logo": 1}).json()["has_logo"] is False


def test_branding_is_per_user_and_public_review_uses_owner_brand(monkeypatch, tmp_path):
    c, main = _accounts_client(monkeypatch, tmp_path)
    ha, hb = _signup(c, "a@b.co"), _signup(c, "b@b.co")
    c.post("/api/brand", headers=ha, data={"company": "Alpha Studio", "accent": "#ff0000"})
    assert c.get("/api/brand", headers=ha).json()["company"] == "Alpha Studio" and c.get("/api/brand", headers=hb).json()["company"] == ""
    r = c.post("/api/generate", headers=ha, files={"image": ("a.png", _png(_building_img()), "image/png")}, data={"presets": "dusk", "autocrop": "0", "upscale": "0"})
    j = _wait_h(c, r.json()["job_id"], ha); url = j["options"][0]["url"]
    tok = c.post("/api/review/", headers=ha, data={"title": "t", "options": __import__("json").dumps([{"url": url, "label": "x"}])}).json()["token"]
    assert c.get(f"/api/review/{tok}").json()["brand"]["company"] == "Alpha Studio"            # no login needed, owner's brand
    c.cookies.clear()
    assert c.get("/api/brand").status_code == 401                                              # editing needs sign-in


def test_on_dark_lifts_dark_accents_only():
    from app import brand
    assert brand.on_dark((224, 164, 88)) == (224, 164, 88)
    assert sum(brand.on_dark((18, 110, 86))) > sum((18, 110, 86)) + 200


def test_night_lights_light_windows_only_at_night():
    import numpy as np
    from PIL import Image, ImageDraw
    from app import lights
    im = Image.new("RGB", (600, 600), (200, 190, 175)); d = ImageDraw.Draw(im)
    d.rectangle((100, 200, 220, 420), fill=(70, 80, 95)); d.rectangle((380, 200, 500, 420), fill=(70, 80, 95))
    wm = lights.window_mask(im); assert wm[300, 160] and wm[300, 440] and not wm[100, 100]
    out, notes = lights.apply(im, "night", 0.8, src=im)
    a = np.array(out).astype(int)
    assert a[300, 160, 0] > a[300, 160, 2] + 15 and any("lit from inside" in n for n in notes)       # warm: red above blue
    same, n2 = lights.apply(im, "day", 0.8, src=im); assert n2 == [] and np.array(same).tolist() == np.array(im).tolist()
    assert lights.apply(im, "night", 0.0, src=im)[1] == []


def test_strictness_changes_detection_and_is_passed_through(client, monkeypatch):
    import io
    from app import finish, parts
    from app import main as M
    seen = {}
    monkeypatch.setattr(finish, "detect_arches", lambda im, **kw: (seen.update(kw) or ([], None)))
    b = io.BytesIO(); _building_img().save(b, "PNG")
    sid = client.post("/api/walkthrough", files={"image": ("a.png", b.getvalue(), "image/png")}, data={"seconds": "2", "width": "480"}).json()["source_id"]
    client.post("/api/detect_arches", data={"source": f"{sid}_input.png", "strict": "0.9"})
    assert abs(seen.get("strict", 0) - 0.9) < 1e-6
    got = {}
    monkeypatch.setattr(parts, "suggest", lambda im, strict=0.5: (got.update(s=strict) or []))
    client.post("/api/suggest_parts", data={"source_id": sid, "strict": "2"}); assert got["s"] == 1.0                 # clamped
    assert parts.MIN_SCORE + 0.3 * (0.9 - 0.5) > parts.MIN_SCORE


def test_style_from_image_palette_and_endpoint(client, monkeypatch):
    import io
    from PIL import Image
    from app import stylefrom
    im = Image.new("RGB", (400, 500), (150, 190, 230)); im.paste(Image.new("RGB", (240, 380), (200, 150, 100)), (80, 60))
    pal = stylefrom.palette(im)
    assert pal and pal[0]["name"] in ("tan", "sand", "beige", "orange") and pal[0]["hex"].startswith("#")
    monkeypatch.setattr(stylefrom, "describe", lambda i: {"label": "Modern Minimalist", "prompt": "modern minimalist facade, timber", "palette": [], "tags": {}})
    b = io.BytesIO(); im.save(b, "PNG")
    d = client.post("/api/style_from_image_ai", files={"image": ("a.png", b.getvalue(), "image/png")}).json()
    assert d["label"] == "Modern Minimalist"
    assert client.post("/api/style_from_image_ai", files={"image": ("a.png", b"junk", "image/png")}).status_code == 400
    key = client.post("/api/styles", data={"label": d["label"], "prompt": d["prompt"]}).json()["key"]
    assert key in client.get("/api/config").json()["presets"]


def test_apply_look_reuses_style_and_front_render_as_reference(client, render):
    import io
    b = io.BytesIO(); _building_img(0).rotate(0).save(b, "PNG")
    front = render["options"][0]
    r = client.post("/api/apply_look", data={"from_url": front["url"], "autocrop": "0"}, files={"image": ("side.png", b.getvalue(), "image/png")})
    assert r.status_code == 200, r.text
    j = _wait(client, r.json()["job_id"]) if "_wait" in globals() else client.get(f"/api/jobs/{r.json()['job_id']}").json()
    for _ in range(60):
        j = client.get(f"/api/jobs/{r.json()['job_id']}").json()
        if j["status"] in ("done", "error"): break
        __import__("time").sleep(0.3)
    assert j["status"] == "done" and len(j["options"]) == 1
    assert j["settings"]["used_reference"] is True and j["settings"]["presets"] == front["preset"] and j["options"][0]["seed"] == front["seed"]
    assert client.post("/api/apply_look", data={"from_url": "/outputs/none.png"}, files={"image": ("s.png", b.getvalue(), "image/png")}).status_code == 404


def test_compare_png_and_pdf_branded(client, render):
    client.post("/api/brand", data={"company": "Moliya", "accent": "#126e56", "footer": "Concept only."})
    u = render["options"][0]["url"]
    r = client.get("/api/compare", params={"url": u})
    from PIL import Image; import io
    im = Image.open(io.BytesIO(r.content)); assert r.status_code == 200 and im.width > im.height * 0.8 and r.headers["content-type"] == "image/png"
    p = client.get("/api/compare", params={"url": u, "fmt": "pdf"}); assert p.status_code == 200 and p.content[:4] == b"%PDF"
    assert client.get("/api/compare", params={"url": "/outputs/none.png"}).status_code == 404
    client.post("/api/brand", data={"company": "", "footer": "", "accent": ""})                 # leave the shared test folder as we found it


def test_branding_profiles_link_base_and_video_logo(client, render):
    import io, json
    from PIL import Image
    client.post("/api/brand", data={"company": "Base Studio", "accent": "#112233"})
    logo = io.BytesIO(); Image.new("RGBA", (400, 200), (10, 200, 10, 255)).save(logo, "PNG")
    r = client.post("/api/brand", data={"profile": "Acme Homes", "profile_name": "Acme Homes", "company": "Acme", "accent": "#aa2200",
                                        "link_base": "https://reviews.acme.example/"}, files={"logo": ("l.png", logo.getvalue(), "image/png")})
    b = r.json(); assert r.status_code == 200 and b["company"] == "Acme" and b["has_logo"] and b["link_base"] == "https://reviews.acme.example"
    assert client.get("/api/brand").json()["company"] == "Base Studio" and not client.get("/api/brand").json()["has_logo"]          # default untouched
    assert [p["id"] for p in client.get("/api/brand/profiles").json()["profiles"]] == ["", "acme-homes"]
    assert client.get("/api/brand/logo", params={"profile": "acme-homes"}).status_code == 200 and client.get("/api/brand/logo").status_code == 404
    # unsafe link addresses are dropped
    bad = client.post("/api/brand", data={"profile": "acme-homes", "company": "Acme", "link_base": "javascript:alert(1)"}).json()
    assert bad["link_base"] == ""
    client.post("/api/brand", data={"profile": "acme-homes", "company": "Acme", "accent": "#aa2200", "link_base": "https://reviews.acme.example"})
    src = render["options"][0]["url"]
    tok = client.post("/api/review/", data={"options": json.dumps([{"url": src, "label": "A"}]), "profile": "acme-homes"}).json()["token"]
    pb = client.get(f"/api/review/{tok}").json()["brand"]
    assert pb["company"] == "Acme" and pb["accent"] == "#aa2200" and pb["link_base"] == "https://reviews.acme.example"
    assert client.get(pb["logo_url"]).status_code == 200
    tok2 = client.post("/api/review/", data={"options": json.dumps([{"url": src, "label": "A"}])}).json()["token"]
    assert client.get(f"/api/review/{tok2}").json()["brand"]["company"] == "Base Studio"
    # video frames carry the logo
    from app import walkthrough, brand as brandmod
    fr = [Image.new("RGB", (640, 360), (40, 40, 40))] * 2
    out = walkthrough.brand_frames(fr, {"accent": "#aa2200", "company": "Acme"}, Image.new("RGBA", (400, 200), (10, 200, 10, 255)))
    assert out[0].getpixel((630, 359)) == (170, 34, 0) and out[0] != fr[0] and any(out[0].getpixel((x, 300))[1] > 120 for x in range(480, 640, 4))
    # unknown profile name falls back; delete works, default cannot be deleted
    assert client.delete("/api/brand/profile/acme-homes").status_code == 200 and client.delete("/api/brand/profile/default").status_code == 400
    assert client.get(f"/api/review/{tok}").json()["brand"]["company"] == "Base Studio"
    client.post("/api/brand", data={"company": "", "accent": ""})


def test_language_files_are_served_and_valid(client):
    import json
    assert client.get("/i18n.js").status_code == 200
    d = client.get("/lang/hi.json").json(); assert d["Generate options"] and d["_name"]
    assert client.get("/lang/xx.json").status_code == 404 and client.get("/lang/..%2fmain.py").status_code in (404, 422)
    en_keys = [k for k in d if not k.startswith("_")]
    assert all(isinstance(d[k], str) and d[k].strip() for k in en_keys)
    html = open("static/index.html").read() + open("static/review.html").read()
    missing = [k for k in ("Generate options", "Send comment", "I prefer this one", "Save branding") if k not in html]
    assert not missing                                                         # the keys we translate still exist in the pages


def test_admin_plan_editor_validates_and_applies(monkeypatch, tmp_path):
    import json
    from app import accounts
    c, main = _accounts_client(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "ADMIN_EMAILS", {"boss@b.co"})
    ha, hb = _signup(c, "boss@b.co"), _signup(c, "user@b.co")
    assert c.get("/api/admin/plans", headers=hb).status_code == 403 and c.post("/api/admin/plans", headers=hb, data={"plans": "{}"}).status_code == 403
    cur = c.get("/api/admin/plans", headers=ha).json()["plans"]; assert cur["free"]["units"] == 15
    new = {"free": {"label": "Free", "units": 5, "price": "0"}, "gold": {"label": "Gold", "units": 50, "price": "Rs 999/mo", "stripe_price": "price_abc"}}
    assert c.post("/api/admin/plans", headers=ha, data={"plans": json.dumps(new)}).status_code == 200
    me = c.get("/api/me", headers=hb).json()
    assert me["limit"] == 5 and set(me["plans"]) == {"free", "gold"} and "stripe_price" not in me["plans"]["gold"] and me["plans"]["gold"]["price"] == "Rs 999/mo"
    assert c.post("/api/admin/plan", headers=ha, data={"email": "user@b.co", "plan": "gold"}).status_code == 200
    assert c.get("/api/me", headers=hb).json()["limit"] == 50
    for bad in ({"gold": {"units": 1}}, {"free": {"units": -3}}, {"free": {"units": "abc"}}, {"Free": {"units": 1}, "free": {"units": 1}}, [1]):
        assert c.post("/api/admin/plans", headers=ha, data={"plans": json.dumps(bad)}).status_code == 400
    assert c.post("/api/admin/plans", headers=ha, data={"plans": "not json"}).status_code == 400
    assert accounts.plans()["gold"]["units"] == 50                                            # bad saves did not change anything
