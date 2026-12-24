"""Deterministic periodic noise utilities for wind gusts and painterly textures."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image


def rng_for(seed: int, salt: int = 0) -> np.random.Generator:
    """Independent, reproducible generator for ``seed`` and a stream ``salt``."""
    ss = np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(salt) & 0xFFFFFFFF, 0x9E3779B9])
    return np.random.default_rng(ss)


def value_noise_2d(h: int, w: int, cells_y: float, cells_x: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth value noise in [0, 1] sampled on an ``h`` by ``w`` grid."""
    gh = max(2, int(math.ceil(cells_y)) + 2)
    gw = max(2, int(math.ceil(cells_x)) + 2)
    grid = rng.random((gh, gw)).astype(np.float32)
    img = Image.fromarray((grid * 255).astype(np.uint8), mode="L")
    img = img.resize((w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def fbm_2d(
    h: int,
    w: int,
    rng: np.random.Generator,
    octaves: int = 5,
    base_cells: float = 3.0,
    persistence: float = 0.55,
    aspect: float = 1.0,
) -> np.ndarray:
    """Fractal value noise normalised to [0, 1]; ``aspect`` stretches features horizontally."""
    total = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    cells = base_cells
    for _ in range(octaves):
        total += amp * value_noise_2d(h, w, cells, cells * aspect, rng)
        norm += amp
        amp *= persistence
        cells *= 2.0
    out = total / max(norm, 1e-6)
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / max(hi - lo, 1e-6)


class PeriodicWind:
    """Looping turbulent wind signal.

    The signal is a sum of integer harmonics of the loop period, so ``signal(0)`` equals
    ``signal(period)`` exactly and animations loop seamlessly. It returns a signed value
    roughly in ``[-1, 1]`` scaled by ``strength``.
    """

    def __init__(self, seed: int, gustiness: float = 0.5, harmonics: int = 7) -> None:
        rng = rng_for(seed, 101)
        self.gustiness = float(np.clip(gustiness, 0.0, 1.0))
        self.ks = np.arange(1, harmonics + 1)
        amps = 1.0 / self.ks.astype(np.float64) ** 1.15
        amps *= rng.uniform(0.7, 1.3, size=harmonics)
        self.amps = amps / np.abs(amps).sum()
        self.phases = rng.uniform(0, 2 * math.pi, size=harmonics)
        self.prevailing = rng.uniform(0.35, 0.5)

    def turbulence(self, u: float | np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        ang = 2 * math.pi * np.multiply.outer(u, self.ks) + self.phases
        return (np.sin(ang) * self.amps).sum(axis=-1)

    def signal(self, u: float | np.ndarray) -> np.ndarray:
        """Wind at loop phase ``u`` in [0, 1)."""
        turb = self.turbulence(u)
        g = self.gustiness
        base = self.prevailing * (1.0 - 0.45 * g)
        swing = (0.35 + 0.95 * g) * turb
        val = base + swing
        val = val + 0.35 * g * np.sign(val) * val * val
        return val

    def flutter(self, u: float | np.ndarray, k: int, phase: float) -> np.ndarray:
        """Fast periodic oscillation used for twig and leaf flutter."""
        return np.sin(2 * math.pi * k * np.asarray(u, dtype=np.float64) + phase)
