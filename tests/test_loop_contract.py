"""One phase clock across physics, particle drift, stills and file exports."""

import io
import subprocess

import numpy as np
import pytest
from PIL import Image

from canopysim import RenderSpec, iter_frames, render_still, render_to_file
from canopysim.render import Scene, phase_index, save_animation, to_uint8
from canopysim.studio import preview_png, spec_from_query, studio_html
from canopysim.wind import deform

SMALL = dict(width=112, height=96, duration=0.54, fps=6, depth=2, foliage_density=0.2)


def test_motion_samples_start_at_zero_and_do_not_depend_on_fps():
    scene = Scene(RenderSpec(**SMALL))
    solver = scene.solver
    coarse = solver.simulate(3, 6)
    fine = solver.simulate(6, 12)
    for i, a in enumerate(coarse):
        assert a.wind == pytest.approx(solver.wind_at(0.54 * i / 3))
        np.testing.assert_allclose(a.theta, fine[2 * i].theta, atol=1e-14)
        np.testing.assert_array_equal(a.flutter, fine[2 * i].flutter)


def test_still_and_preview_select_the_same_animation_frame():
    spec = RenderSpec(**SMALL)
    frames = list(iter_frames(spec))
    np.testing.assert_array_equal(render_still(spec, 0), frames[0])
    np.testing.assert_array_equal(render_still(spec, 1), frames[0])
    np.testing.assert_array_equal(render_still(spec, 2 / 3), frames[2])
    png = preview_png("w=112&h=96&pw=112&duration=0.54&fps=6&depth=2&density=0.2&u=0.667")
    with Image.open(io.BytesIO(png)) as preview:
        np.testing.assert_array_equal(preview, to_uint8(frames[2]))


def test_zero_wind_stops_flutter_and_all_foliage():
    spec = RenderSpec(**SMALL, wind=0, particles=False)
    frames = list(iter_frames(spec))
    for frame in frames[1:]:
        np.testing.assert_array_equal(frames[0], frame)
    for motion in Scene(spec).solver.simulate(3, 6):
        assert not motion.flutter.any()
        assert not motion.theta.any()


def test_exposed_roots_stay_fixed_while_trunk_moves():
    scene = Scene(RenderSpec(preset="bonsai-windswept", wind=2, **SMALL))
    motion = scene.solver.simulate(3, 6)
    rest, _ = deform(scene.tree, None)
    roots = [b.index for b in scene.tree.branches if b.kind == "root"]
    assert roots
    assert any(m.theta[0] != 0 for m in motion)
    for m in motion:
        bent, _ = deform(scene.tree, m)
        for idx in roots:
            np.testing.assert_allclose(bent[idx], rest[idx], atol=1e-12, rtol=0)


@pytest.mark.parametrize("phase", [-0.1, 1.01, float("inf"), float("nan")])
def test_bad_phase(phase):
    with pytest.raises(ValueError):
        phase_index(phase, 12)


@pytest.mark.parametrize("query", ["duration=bad", "fps=nan", "w=inf", "seed=1.2", "preset=invalid"])
def test_studio_rejects_invalid_settings(query):
    with pytest.raises(ValueError):
        spec_from_query(query)


def test_stream_consumed_lazily_and_encoding_failure_leaves_original(tmp_path, monkeypatch):
    from pathlib import Path

    from canopysim import render

    out = tmp_path / "tree.mp4"
    out.write_bytes(b"existing")
    events = []

    def frames(spec):
        for i in range(3):
            events.append(f"yield-{i}")
            yield np.zeros((64, 64, 3), dtype=np.float32)

    def save(self, path, **kwargs):
        events.append(Path(path).name)

    def fail(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, cmd, stderr=b"test failure")

    monkeypatch.setattr(render, "iter_frames", frames)
    monkeypatch.setattr(render, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(Image.Image, "save", save)
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        render_to_file(RenderSpec(**SMALL), out)
    assert events[:3] == ["yield-0", "frame_00000.png", "yield-1"]
    assert out.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [out]


def test_studio_resource_and_empty_output(tmp_path):
    assert "shownPhase" in studio_html()
    with pytest.raises(ValueError, match="empty"):
        save_animation(iter(()), tmp_path / "still.png", 12)
