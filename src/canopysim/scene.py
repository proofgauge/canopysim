"""Painterly procedural backgrounds: sky gradients, sun glow, clouds, hills, ground and water."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageFilter

from canopysim.noise import fbm_2d, rng_for, value_noise_2d
from canopysim.presets import SceneStyle, Species, hex_rgb


def _rgb(c: str) -> np.ndarray:
    return np.array(hex_rgb(c), dtype=np.float32) / 255.0


def _gradient(stops, t: np.ndarray) -> np.ndarray:
    pos = np.array([s[0] for s in stops], dtype=np.float32)
    cols = np.stack([_rgb(s[1]) for s in stops])
    out = np.empty(t.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, pos, cols[:, c])
    return out


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def render_background(species: Species, seed: int, w: int, h: int) -> np.ndarray:
    """Return a float32 RGB background in [0, 1]."""
    st: SceneStyle = species.scene
    rng_for(seed, 21)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.broadcast_to(yy, (h, w))
    x = np.broadcast_to(xx, (h, w))
    img = _gradient(st.sky, y)

    if st.stars:
        srng = rng_for(seed, 22)
        n = int(w * h / 2600)
        sx = srng.integers(0, w, n)
        sy = srng.integers(0, int(h * 0.45), n)
        bright = srng.uniform(0.3, 1.0, n) * (1 - sy / (h * 0.5))
        star = np.zeros((h, w), dtype=np.float32)
        star[sy, sx] = bright
        star = np.asarray(Image.fromarray((star * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)),
                          dtype=np.float32) / 255.0
        img = img + star[..., None] * np.array([0.9, 0.92, 1.0], np.float32)

    # sun glow
    sx, sy = st.sun
    aspect = w / h
    d = np.sqrt(((x - sx) * aspect) ** 2 + (y - sy) ** 2)
    glow = np.exp(-(d / 0.28) ** 2) * 0.55 + np.exp(-(d / 0.07) ** 1.6) * 0.6
    sun_col = _rgb(st.sun_color)
    img = img + glow[..., None] * sun_col * st.sun_glow * 0.55
    disc = np.clip(1 - d / 0.035, 0, 1) ** 0.5
    img = img * (1 - disc[..., None] * 0.85) + sun_col * disc[..., None] * 0.95

    # painterly clouds
    if st.clouds > 0:
        n1 = fbm_2d(h, w, rng_for(seed, 23), octaves=5, base_cells=2.5, aspect=0.45)
        n2 = fbm_2d(h, w, rng_for(seed, 24), octaves=4, base_cells=6.0, aspect=0.5)
        cloud = _smoothstep(0.50, 0.78, n1 * 0.75 + n2 * 0.25)
        band = _smoothstep(0.0, 0.12, y) * (1 - _smoothstep(st.horizon - 0.25, st.horizon + 0.02, y))
        cloud = cloud * band * st.clouds
        # light the clouds from the sun side
        lit = np.clip(1.0 - d * 0.9, 0.35, 1.0)
        cc = _rgb(st.cloud_color)[None, None, :] * (0.82 + 0.18 * lit[..., None])
        img = img * (1 - cloud[..., None] * 0.8) + cc * cloud[..., None] * 0.8

    horizon = st.horizon
    haze = _rgb(st.haze)
    # distant hills / treelines
    for i, hc in enumerate(st.hills):
        prof = value_noise_2d(1, w, 1, 2.5 + i * 2.0, rng_for(seed, 30 + i))[0]
        base = horizon - 0.05 + i * 0.025
        line = base - (prof - 0.5) * (0.10 - 0.03 * i)
        if species.habit == "conifer":
            # jagged alpine peaks
            peaks = np.abs(value_noise_2d(1, w, 1, 5.0 + i * 3, rng_for(seed, 40 + i))[0] - 0.5) * 2
            line = base - 0.02 - (1 - peaks) * (0.16 - 0.05 * i)
        m = _smoothstep(line - 0.003, line + 0.003, y)
        col = _rgb(hc)
        fade = 0.45 - 0.2 * i
        col = col * (1 - fade) + haze * fade
        if species.habit == "conifer":
            snow = _smoothstep(line + 0.05, line + 0.005, y) * m
            col = col[None, None, :] * (1 - snow[..., None] * 0.0)
        img = img * (1 - m[..., None]) + col * m[..., None]
        if species.habit == "conifer":
            snowline = line + 0.035 + 0.02 * (prof - 0.5)
            sm = m * (1 - _smoothstep(snowline - 0.004, snowline + 0.004, y))
            img = img * (1 - sm[..., None] * 0.8) + np.array([0.95, 0.97, 1.0], np.float32) * sm[..., None] * 0.8

    # atmospheric haze near horizon
    hz = np.exp(-((y - horizon) / 0.08) ** 2) * 0.35
    img = img * (1 - hz[..., None]) + haze * hz[..., None]

    # ground
    g0, g1 = _rgb(st.ground[0]), _rgb(st.ground[1])
    gm = _smoothstep(horizon - 0.002, horizon + 0.004, y)
    gt = np.clip((y - horizon) / max(1e-3, 1 - horizon), 0, 1)
    ground = g0 * (1 - gt[..., None]) + g1 * gt[..., None]
    tex = fbm_2d(h, w, rng_for(seed, 50), octaves=5, base_cells=5, aspect=0.35)
    ground = ground * (0.86 + 0.28 * tex[..., None])
    # sunlit patch on the ground
    ground = ground + (np.exp(-(((x - sx) * aspect) ** 2) / 0.25) * (1 - gt) * 0.12)[..., None] * sun_col
    img = img * (1 - gm[..., None]) + ground * gm[..., None]

    if st.water:
        shore = horizon + 0.085
        wm = _smoothstep(shore - 0.002, shore + 0.004, y)
        depth = np.clip((y - shore) / max(1e-3, 1 - shore), 0, 1)
        water_top = np.array([0.50, 0.64, 0.66], np.float32)
        water_deep = np.array([0.22, 0.36, 0.40], np.float32)
        water = water_top * (1 - depth[..., None]) + water_deep * depth[..., None]
        # sky reflection tint
        refl = _gradient(st.sky, np.clip(1 - (y - shore) * 1.5, 0, 1))
        water = water * 0.55 + refl * 0.45
        rip = value_noise_2d(h, w, 60, 5, rng_for(seed, 60))
        rip2 = value_noise_2d(h, w, 25, 3, rng_for(seed, 61))
        streak = np.clip((rip - 0.55) * 2.5, 0, 1) * 0.25 + np.clip((rip2 - 0.6) * 2.0, 0, 1) * 0.15
        water = water + streak[..., None] * sun_col * 0.6
        img = img * (1 - wm[..., None]) + water * wm[..., None]

    if species.habit == "bonsai":
        img = _cliff(img, species, seed, w, h)

    img *= st.exposure
    return np.clip(img, 0, 1).astype(np.float32)


def _cliff(img: np.ndarray, species: Species, seed: int, w: int, h: int) -> np.ndarray:
    """Rocky cliff ledge under the bonsai, lit by the low sun from behind."""
    rng = rng_for(seed, 70)
    st = species.scene
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.broadcast_to(yy, (h, w))
    x = np.broadcast_to(xx, (h, w))
    top = st.horizon + 0.035
    prof = value_noise_2d(1, w, 1, 6, rng)[0]
    edge = top + (prof - 0.5) * 0.02 - 0.03 * np.exp(-((xx[0] - 0.40) / 0.25) ** 2)
    # cliff falls away to the right
    drop = _smoothstep(0.62, 0.95, x) * 0.5
    m = _smoothstep(edge[None, :] + drop - 0.003, edge[None, :] + drop + 0.003, y)
    rock_n = fbm_2d(h, w, rng_for(seed, 71), octaves=5, base_cells=6, aspect=0.8)
    rock = np.array([0.16, 0.13, 0.16], np.float32) * (0.7 + 0.6 * rock_n[..., None])
    strata = 0.5 + 0.5 * np.sin(y * h * 0.09 + rock_n * 9)
    rock = rock * (0.88 + 0.2 * strata[..., None])
    # rim light along the top edge from the sunset
    rim = np.exp(-np.clip(y - (edge[None, :] + drop), 0, None) / 0.012) * m
    rock = rock + rim[..., None] * np.array([0.95, 0.55, 0.30], np.float32) * 0.55
    return img * (1 - m[..., None]) + rock * m[..., None]


def contact_shadow(img: np.ndarray, cx: float, cy: float, rx: float, ry: float, strength: float = 0.35,
                   tint: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    h, w = img.shape[:2]
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    m = np.clip(1 - d, 0, 1) ** 1.5 * strength
    img *= 1 - m[..., None]
    _ = math.pi
