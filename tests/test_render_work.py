"""Numerical and operation-count controls for the bark and foliage renderer."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from canopysim import foliage, render
from canopysim.presets import get_species


@pytest.mark.parametrize(("preset", "kind", "factory", "variant"), [
    ("sakura-breeze", "blossom", "blossom_sprite", 5),
    ("summer-oak", "leaf-cluster", "leaf_sprite", 5),
    ("winter-pine", "needle", "needle_sprite", 0),
    ("bonsai-windswept", "pad", "pad_sprite", 0),
])
def test_cache_miss_paints_a_single_variant(monkeypatch, preset, kind, factory, variant):
    calls = []

    def paint(*args, **kwargs):
        calls.append(args[-1])
        return Image.new("RGBA", (6, 6))

    monkeypatch.setattr(foliage, factory, paint)
    bank = foliage.SpriteBank(get_species(preset), 96)
    rotations = bank.get(kind, 6, 5)
    assert len(rotations) == bank.ANGLES
    assert bank.get(kind, 6, 5) is rotations
    assert calls == [variant]


def test_batch_lighting_matches_scalar_dots_and_clipping():
    sun = np.array([46.3, 8.5])
    center = np.array([28.4, 50.2])
    radius = 10.6
    points = np.vstack([sun, center, np.random.default_rng(730).uniform(0, 100, (48, 2))])
    reference = []
    for p in points:
        to_sun = sun - p
        to_sun = to_sun / (np.linalg.norm(to_sun) + 1e-6)
        outward = p - center
        outward = outward / (np.linalg.norm(outward) + 1e-6)
        reference.append((
            np.clip((center - p)[1] / radius * 0.5 + 0.5, 0, 1),
            float(np.clip(np.dot(outward, to_sun), -1, 1)) * 0.5 + 0.5,
        ))
    result = np.column_stack(render._leaf_lighting(points, center, radius, sun))
    assert result.tobytes() == np.asarray(reference).tobytes()


def test_bark_strips_reuse_the_same_order_and_coordinates(monkeypatch):
    shapes = []
    monkeypatch.setattr(ImageDraw.ImageDraw, "polygon",
                        lambda _, xy, **kw: shapes.append(np.asarray(xy).reshape(-1, 2)))
    pts = np.array([[5.4, 25.3], [12.1, 18.2], [14.2, 10.7], [12.0, 3.4]])
    radii = np.array([2.75, 1.7, 1.3, 0.64])
    branch = SimpleNamespace(kind="wood", radii=radii, parent=1, level=2)
    light = np.array([0.71, -0.6])
    render.draw_branches(Image.new("RGBA", (32, 32)), SimpleNamespace(branches=[branch]),
                         [pts], get_species("summer-oak"), light, 1)
    left, right, normals = render._outline(pts, radii)
    lit, dark = (left, right) if np.mean(normals @ light) > 0 else (right, left)
    assert len(shapes) == 8
    for i in range(7):
        f0, f1 = -1 + 2 * i / 7, -1 + 2 * (i + 1) / 7
        a = pts + ((dark if f0 < 0 else lit) - pts) * abs(f0)
        b = pts + ((dark if f1 < 0 else lit) - pts) * abs(f1)
        assert shapes[i + 1].tobytes() == np.vstack([a, b[::-1]])[:-1].tobytes()


def test_only_used_orientations_are_rotated_and_full_set_stays_in_order(monkeypatch):
    bank = foliage.SpriteBank(get_species("sakura-breeze"), 96)
    key = ("blossom", 10, 2)
    original = Image.Image.rotate
    calls = []

    def counted(image, angle, **kwargs):
        calls.append(angle)
        return original(image, angle, **kwargs)

    monkeypatch.setattr(Image.Image, "rotate", counted)
    last = bank.rotated(*key, -1)
    assert bank.rotated(*key, bank.ANGLES - 1) is last
    first = bank.rotated(*key, bank.ANGLES)
    assert bank.rotated(*key, 0) is first
    assert calls == [345.0, 0.0]
    full = bank.get(*key)
    assert full[-1] is last and full[0] is first
    assert bank.get(*key) is full
    assert len(calls) == bank.ANGLES
    reference = bank._base_sprite(*key)
    for i, sprite in enumerate(full):
        expected = original(reference, 360.0 * i / bank.ANGLES, resample=Image.BICUBIC, expand=True)
        assert bank.rotated(*key, i) is sprite
        np.testing.assert_array_equal(sprite, np.asarray(expected, dtype=np.float32) / 255.0)
    assert len(calls) == bank.ANGLES
    assert not bank._partial


def test_single_frame_does_not_request_every_angle(monkeypatch):
    def forbidden(*args):
        pytest.fail("render_frame requested all 24 rotations")

    monkeypatch.setattr(foliage.SpriteBank, "get", forbidden)
    spec = render.RenderSpec(preset="summer-oak", width=112, height=96, depth=2,
                             duration=.6, fps=6, foliage_density=.2)
    scene = render.Scene(spec)
    motion = scene.solver.motion_at(spec.frame_count(), spec.fps, 1)
    pixels = render.render_frame(scene, motion, .15)
    assert pixels.shape[:2] == (96, 112)
    assert scene.bank._partial
