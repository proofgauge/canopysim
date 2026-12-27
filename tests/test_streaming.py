import io

import numpy as np
import pytest
from PIL import Image

from canopysim import RenderSpec, iter_frames, render, render_still, studio
from canopysim.render import Scene, save_animation, to_uint8
from canopysim.wind import WindSolver


def small(**kw):
    return RenderSpec(preset="winter-pine", width=96, height=80, duration=0.6, fps=10, depth=2, **kw)


@pytest.mark.parametrize("wind", [0, 1.2])
def test_seek_and_stream_reproduce_samples(wind):
    solver = Scene(small(wind=wind)).solver
    all_frames = solver.simulate(7, 10)
    for i in [0, 3, 6]:
        sample = solver.motion_at(7, 10, i)
        assert np.array_equal(sample.theta, all_frames[i].theta)
        assert np.array_equal(sample.flutter, all_frames[i].flutter)
        assert sample.wind == all_frames[i].wind
    assert not np.shares_memory(all_frames[0].theta, all_frames[1].theta)


@pytest.mark.parametrize("index", [-1, 6, 1.25, False])
def test_invalid_seek(index):
    with pytest.raises(ValueError, match="index"):
        Scene(small()).solver.motion_at(6, 10, index)


def test_random_access_and_stream_do_not_request_full_timeline(monkeypatch):
    monkeypatch.setattr(WindSolver, "simulate", lambda *_: pytest.fail("full motion list"))
    monkeypatch.setattr(studio, "_MAX_MOTION_BYTES", 0)
    frames = list(iter_frames(small()))
    still = render_still(small(), 0.5)
    assert np.array_equal(still, frames[3])
    png = studio.preview_png("preset=winter-pine&w=96&h=80&pw=96&duration=0.6&fps=10&depth=2&u=0.5")
    with Image.open(io.BytesIO(png)) as img:
        assert np.array_equal(img, to_uint8(still))


def test_byte_samples_round_trip(tmp_path):
    src = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    out = save_animation([src], tmp_path / "ramp.png", 10)
    with Image.open(out) as img:
        assert np.array_equal(img, src)


@pytest.mark.parametrize("invalid", [np.zeros((5, 4)), np.zeros((5, 6, 3)), np.full((4, 5, 3), np.nan)])
def test_corrupt_stream_never_replaces_output(tmp_path, monkeypatch, invalid):
    path = tmp_path / "tree.mp4"
    path.write_bytes(b"old")
    monkeypatch.setattr(render, "ffmpeg_available", lambda: True)
    with pytest.raises(ValueError, match="frame 1"):
        save_animation([np.zeros((4, 5, 3)), invalid], path, 10)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
