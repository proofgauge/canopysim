"""Test suite for canopysim."""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from canopysim import RenderSpec, __version__, build_tree, get_species, render_still
from canopysim.cli import main
from canopysim.noise import PeriodicWind, fbm_2d, rng_for, value_noise_2d
from canopysim.presets import LIGHTING_MODES, PRESET_NAMES
from canopysim.render import Scene, iter_frames, render_frame, render_to_file, to_uint8
from canopysim.wind import deform

SMALL = dict(width=160, height=200, fps=6, duration=1.0)
HAS_FFMPEG = shutil.which("ffmpeg") is not None


def test_version():
    assert __version__ == "1.0.0"


def test_six_presets():
    assert len(PRESET_NAMES) == 6
    assert set(PRESET_NAMES) == {
        "sakura-breeze", "summer-oak", "autumn-maple", "winter-pine", "weeping-willow", "bonsai-windswept",
    }


@pytest.mark.parametrize("key", PRESET_NAMES)
def test_build_tree_structure(key):
    sp = get_species(key)
    tree = build_tree(sp, sp.default_seed, 240, 320)
    assert len(tree.branches) >= 5
    assert tree.branches[0].parent == -1
    for b in tree.branches:
        assert b.parent < b.index
        assert len(b.pts) == len(b.radii) >= 2
        assert np.all(b.radii > 0)
        assert np.all(np.isfinite(b.pts))
    assert len(tree.anchors) > 10
    for a in tree.anchors:
        assert 0 <= a.branch < len(tree.branches)
        assert -1.0 <= a.depth <= 1.0


def test_tree_deterministic_and_seed_sensitive():
    sp = get_species("summer-oak")
    a = build_tree(sp, 5, 200, 260)
    b = build_tree(sp, 5, 200, 260)
    c = build_tree(sp, 6, 200, 260)
    assert np.allclose(a.branches[0].pts, b.branches[0].pts)
    diff = len(a.branches) != len(c.branches) or not np.allclose(
        a.branches[-1].pts, c.branches[-1].pts[: len(a.branches[-1].pts)]
    )
    assert diff


def test_tree_fits_frame():
    for key in PRESET_NAMES:
        sp = get_species(key)
        tree = build_tree(sp, sp.default_seed, 300, 400)
        pts = np.vstack([b.pts for b in tree.branches])
        assert pts[:, 0].min() > -60 and pts[:, 0].max() < 360
        assert pts[:, 1].min() > -60


def test_invalid_depth():
    with pytest.raises(ValueError):
        build_tree(get_species("summer-oak"), 1, 200, 200, depth=1)


def test_unknown_species():
    with pytest.raises((KeyError, ValueError)):
        get_species("baobab")


@pytest.mark.parametrize("kw", [
    dict(wind=5.0), dict(gustiness=-0.1), dict(width=10), dict(fps=0), dict(duration=0.01),
    dict(lighting="neon"), dict(foliage_density=5.0), dict(depth=9),
])
def test_spec_validation(kw):
    with pytest.raises(ValueError):
        RenderSpec(**kw).validate()


def test_noise_determinism():
    a = value_noise_2d(16, 16, 3, 3, rng_for(3))
    b = value_noise_2d(16, 16, 3, 3, rng_for(3))
    assert a.shape == (16, 16)
    assert np.allclose(a, b)
    f = fbm_2d(16, 16, rng_for(3))
    assert np.all(np.isfinite(f))
    assert rng_for(1, 2).random() == rng_for(1, 2).random()


def test_wind_periodic_loop():
    w = PeriodicWind(4, gustiness=0.6)
    assert np.isclose(float(w.signal(0.0)), float(w.signal(1.0)), atol=1e-6)
    vals = w.signal(np.linspace(0, 1, 50))
    assert np.all(np.isfinite(vals))


@pytest.mark.parametrize("key", PRESET_NAMES)
def test_wind_motion_bounded_and_loops(key):
    spec = RenderSpec(preset=key, **SMALL)
    scene = Scene(spec)
    motion = scene.solver.simulate(6, 6)
    assert len(motion) == 6
    for m in motion:
        assert np.all(np.isfinite(m.theta))
        assert np.max(np.abs(m.theta)) <= 0.5
    polys0, _ = deform(scene.tree, motion[0])
    rest, _ = deform(scene.tree, None)
    # wind bends the tree but keeps it recognisably in place
    shift = max(np.max(np.abs(p - q)) for p, q in zip(polys0, rest, strict=True))
    assert shift < 0.25 * spec.height


def test_wind_zero_is_still():
    spec = RenderSpec(preset="summer-oak", wind=0.0, **SMALL)
    scene = Scene(spec)
    motion = scene.solver.simulate(6, 6)
    rest, _ = deform(scene.tree, None)
    for m in motion:
        polys, _ = deform(scene.tree, m)
        for p, q in zip(polys, rest, strict=True):
            assert np.max(np.abs(p - q)) < 0.02 * spec.height


def test_hierarchy_twigs_move_more_than_trunk():
    spec = RenderSpec(preset="autumn-maple", wind=2.0, **SMALL)
    scene = Scene(spec)
    motion = scene.solver.simulate(6, 6)
    rest, _ = deform(scene.tree, None)
    trunk_disp, twig_disp = [], []
    for m in motion:
        polys, _ = deform(scene.tree, m)
        for b, p, q in zip(scene.tree.branches, polys, rest, strict=True):
            d = np.linalg.norm(p[-1] - q[-1])
            (trunk_disp if b.level == 0 else twig_disp).append(d)
    assert np.mean(twig_disp) > np.mean(trunk_disp) * 0.5


@pytest.mark.parametrize("key", PRESET_NAMES)
def test_render_still_shape(key):
    img = render_still(RenderSpec(preset=key, **SMALL))
    assert img.shape == (200, 160, 3)
    assert img.dtype == np.float32
    assert img.min() >= 0 and img.max() <= 1
    assert img.std() > 0.02


def test_render_deterministic():
    a = render_still(RenderSpec(preset="weeping-willow", seed=9, **SMALL))
    b = render_still(RenderSpec(preset="weeping-willow", seed=9, **SMALL))
    assert np.array_equal(a, b)


def test_particles_change_image():
    a = render_still(RenderSpec(preset="sakura-breeze", particles=True, **SMALL))
    b = render_still(RenderSpec(preset="sakura-breeze", particles=False, **SMALL))
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("mode", LIGHTING_MODES)
def test_lighting_modes(mode):
    img = render_still(RenderSpec(preset="summer-oak", lighting=mode, **SMALL))
    assert img.shape == (200, 160, 3)


def test_animation_frames_move():
    frames = list(iter_frames(RenderSpec(preset="sakura-breeze", **SMALL)))
    assert len(frames) == 6
    assert not np.array_equal(frames[0], frames[3])


def test_scene_render_frame_rest():
    scene = Scene(RenderSpec(preset="bonsai-windswept", **SMALL))
    img = render_frame(scene, None, 0.0)
    assert to_uint8(img).dtype == np.uint8


def test_png_output(tmp_path: Path):
    out = render_to_file(RenderSpec(preset="summer-oak", **SMALL), tmp_path / "oak.png")
    assert out.exists()
    with Image.open(out) as image:
        assert image.size == (160, 200)


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg required")
@pytest.mark.parametrize("ext", ["gif", "mp4"])
def test_animation_output(tmp_path: Path, ext):
    out = render_to_file(RenderSpec(preset="autumn-maple", **SMALL), tmp_path / f"maple.{ext}")
    assert out.exists() and out.stat().st_size > 1000


def test_bad_output_extension(tmp_path: Path):
    with pytest.raises(ValueError):
        render_to_file(RenderSpec(preset="summer-oak", **SMALL), tmp_path / "x.bmp")


def test_cli_render_png(tmp_path: Path):
    out = tmp_path / "cli.png"
    assert main(["render", "-p", "winter-pine", "-r", "160x200", "--fps", "6", "--duration", "1", "-o", str(out)]) == 0
    with Image.open(out) as image:
        assert image.size == (160, 200)


def test_cli_invalid_returns_error(tmp_path: Path):
    rc = main(["render", "--wind", "9", "-r", "160x200", "-o", str(tmp_path / "x.png")])
    assert rc == 2


def test_cli_presets(capsys):
    assert main(["presets"]) == 0
    text = capsys.readouterr().out
    for key in PRESET_NAMES:
        assert key in text


def test_cli_sheet(tmp_path: Path):
    out = tmp_path / "sheet.png"
    assert main(["sheet", "--tile", "90x120", "-o", str(out)]) == 0
    with Image.open(out) as im:
        assert im.size[0] > 270 and im.size[1] > 240


@pytest.fixture
def studio_server():
    from canopysim.studio import make_server

    server = make_server("127.0.0.1", 0)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_studio_pages(studio_server):
    html = urllib.request.urlopen(studio_server + "/").read().decode()
    assert "canopysim studio" in html
    meta = json.loads(urllib.request.urlopen(studio_server + "/api/meta").read())
    assert len(meta["presets"]) == 6
    assert "golden" in meta["lighting"]


def test_studio_frame(studio_server):
    data = urllib.request.urlopen(studio_server + "/api/frame.png?preset=sakura-breeze&pw=120&w=160&h=200&u=0.3").read()
    import io

    im = Image.open(io.BytesIO(data))
    assert im.format == "PNG" and im.size[0] == 120


def test_studio_export_png(studio_server):
    res = urllib.request.urlopen(studio_server + "/api/export.png?preset=weeping-willow&w=160&h=200&fps=6&duration=1")
    assert "attachment" in res.headers.get("Content-Disposition", "")
    assert res.headers["Content-Type"] == "image/png"
    res.close()


def test_studio_404(studio_server):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(studio_server + "/nope")
    assert e.value.code == 404
    e.value.close()
