"""Hierarchical coupled spring-damper wind physics.

Every branch is a torsional spring-damper hinged at its attachment point. Its target angle is
set by the local wind pressure (quadratic drag) and its parent\'s motion, so the trunk bends
slightly, secondary limbs follow with a phase lag, and twigs flutter. Because the driving wind
is periodic, integrating over a few warm-up loops converges to a periodic steady state and the
recorded loop is seamless.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from canopysim.noise import PeriodicWind, rng_for
from canopysim.tree import Tree

# natural frequency (Hz) and damping ratio by branch level
_FREQ = {0: 0.55, 1: 0.85, 2: 1.25, 3: 1.8}
_ZETA = {0: 0.55, 1: 0.42, 2: 0.34, 3: 0.28}


def _level_params(level: int, kind: str) -> tuple[float, float]:
    if kind == "strand":
        return 1.1, 0.22
    if level >= 4:
        return 2.4, 0.26
    return _FREQ[level], _ZETA[level]


@dataclass
class MotionFrame:
    """Per-branch local rotation (radians) and flutter for one instant."""

    theta: np.ndarray
    flutter: np.ndarray
    wind: float


class WindSolver:
    def __init__(
        self,
        tree: Tree,
        seed: int,
        wind: float = 1.0,
        gustiness: float = 0.5,
        loop_seconds: float = 4.0,
    ) -> None:
        self.tree = tree
        if not math.isfinite(wind) or wind < 0:
            raise ValueError("wind must be finite and non-negative")
        if not 0 <= gustiness <= 1:
            raise ValueError("gustiness must be between 0 and 1")
        if not math.isfinite(loop_seconds) or loop_seconds <= 0:
            raise ValueError("loop_seconds must be finite and positive")
        self.wind = float(wind)
        self.gustiness = float(gustiness)
        self.loop_seconds = float(loop_seconds)
        self.field = PeriodicWind(seed, self.gustiness)
        rng = rng_for(seed, 303)
        n = len(tree.branches)
        self.omega = np.zeros(n)
        self.zeta = np.zeros(n)
        self.gain = np.zeros(n)
        self.phase = np.zeros(n)
        self.fk = np.zeros(n, dtype=int)
        flex = tree.species.wind_flex
        for b in tree.branches:
            f, z = _level_params(b.level, b.kind)
            self.omega[b.index] = 2 * math.pi * f
            self.zeta[b.index] = z
            length = float(np.linalg.norm(np.diff(b.pts, axis=0), axis=1).sum())
            slender = length / max(float(b.radii[0]), 0.5)
            g = 0.006 + 0.00045 * min(slender, 60.0)
            if b.level == 0:
                g = 0.016
            if b.kind == "strand":
                g = 0.07
            if b.kind == "root":
                g = 0.0
            self.gain[b.index] = g * flex * (0.85 + 0.3 * rng.random())
            self.phase[b.index] = b.phase
            self.fk[b.index] = b.flutter_k
        # exposure: higher branches catch more wind
        base_y = tree.base[1]
        top = min(float(b.pts[:, 1].min()) for b in tree.branches)
        self.exposure = np.array(
            [0.55 + 0.45 * np.clip((base_y - b.pts[:, 1].mean()) / max(base_y - top, 1.0), 0, 1)
             for b in tree.branches]
        )

    def wind_at(self, t: float) -> float:
        u = (t / self.loop_seconds) % 1.0
        return float(self.field.signal(u)) * self.wind

    def simulate(self, frames: int, fps: float, warmup_loops: int = 3) -> list[MotionFrame]:
        """Return independent motion snapshots for callers that require random access."""
        return list(self.iter_motion(frames, fps, warmup_loops))

    def motion_at(self, frames: int, fps: float, index: int, warmup_loops: int = 3) -> MotionFrame:
        """Integrate to a single sample without allocating other snapshots."""
        return next(self.iter_motion(frames, fps, warmup_loops, start=index))

    def iter_motion(self, frames: int, fps: float, warmup_loops: int = 3, *,
                    start: int = 0) -> Iterator[MotionFrame]:
        """Sample phases i / frames of one loop, starting at the requested index.

        The physical integration step depends on loop duration alone. The
        playback clock can round to a whole frame without changing the wind
        period. Warm-up uses whole periods and allows short loops to settle.
        """
        if not isinstance(frames, int) or frames < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("frames must be a positive integer and fps finite and positive")
        if type(start) is not int or not 0 <= start < frames:
            raise ValueError("motion index must be within the loop")
        if not isinstance(warmup_loops, int) or warmup_loops < 0:
            raise ValueError("warmup_loops must be a non-negative integer")
        branches = self.tree.branches
        n = len(branches)
        if self.wind == 0:
            for _ in range(start, frames):
                yield MotionFrame(np.zeros(n), np.zeros(n), 0.0)
            return

        # A final, fixed zero entry represents the trunk's missing parent (-1).
        parents = np.array([b.parent for b in branches])
        roots = np.array([b.index for b in branches if b.kind == "root"], dtype=int)
        theta, vel = np.zeros(n + 1), np.zeros(n + 1)
        stiffness = self.omega**2
        damping = 2 * self.zeta * self.omega
        drag = self.gain * self.exposure * 3.0
        steps = max(1, math.ceil(self.loop_seconds / 0.004))
        dt = self.loop_seconds / steps
        wind = self.field.signal(np.arange(1, steps + 1) / steps) * self.wind
        pressure = wind * np.abs(wind)
        if warmup_loops:
            warmup_loops = max(warmup_loops, math.ceil(6.0 / self.loop_seconds))

        def advance(load: float) -> None:
            target = drag * load - 0.30 * theta[parents]
            acc = stiffness * (target - theta[:-1]) - damping * vel[:-1]
            acc -= 0.25 * vel[parents] * self.omega
            acc[roots] = 0.0
            vel[:-1] += acc * dt
            theta[:-1] += vel[:-1] * dt
            np.clip(theta, -0.35, 0.35, out=theta)

        for _ in range(warmup_loops):
            for load in pressure:
                advance(load)

        cycles = np.maximum(1, np.round(self.fk * 0.45 * self.loop_seconds))
        level = np.array([min(1.0, 0.25 + 0.25 * b.level) * (1.6 if b.kind == "strand" else 1.0)
                          for b in branches])
        level[roots] = 0
        step = 0
        previous = theta[:-1].copy()
        for i in range(start, frames):
            # Interpolate the two integration samples bracketing this exact phase.
            target, remainder = divmod(i * steps, frames)
            while step < target + bool(remainder):
                previous[:] = theta[:-1]
                advance(pressure[step])
                step += 1
            angle = theta[:-1].copy()
            if remainder:
                angle = previous + (angle - previous) * (remainder / frames)
            u = i / frames
            w = self.wind_at(u * self.loop_seconds)
            flutter = np.sin(2 * math.pi * cycles * u + self.phase)
            amp = 0.035 * self.tree.species.flutter * (0.35 * min(1, self.wind) + 0.65 * min(1.5, abs(w)))
            yield MotionFrame(angle, flutter * amp * level, w)


def _rot_about(px: float, py: float, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(3)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    m[0, 2] = px - (c * px - s * py)
    m[1, 2] = py - (s * px + c * py)
    return m


def deform(tree: Tree, motion: MotionFrame | None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Apply hierarchical rotations.

    Returns the deformed polyline of every branch and the 2x3 affine that maps rest-pose
    coordinates attached to that branch into the deformed pose.
    """
    n = len(tree.branches)
    polys: list[np.ndarray] = [None] * n  # type: ignore[list-item]
    affines: list[np.ndarray] = [None] * n  # type: ignore[list-item]
    for b in tree.branches:
        local = float(motion.theta[b.index]) if motion is not None else 0.0
        if b.parent < 0:
            base_parent = b.pts[0]
            parent_aff = np.eye(3)
        else:
            # Exposed roots attach at the trunk pivot but stay fixed to the rock.
            parent_aff = np.eye(3) if b.kind == "root" else affines[b.parent]
            base_parent = polys[b.parent][b.attach]
        # map rest points through the parent chain first
        pts_h = np.c_[b.pts, np.ones(len(b.pts))]
        moved = (parent_aff @ pts_h.T).T[:, :2]
        # the branch base must stay attached to the parent's deformed attachment point
        shift = base_parent - moved[0]
        moved = moved + shift
        if local != 0.0:
            r = _rot_about(moved[0, 0], moved[0, 1], local)
            moved = (r @ np.c_[moved, np.ones(len(moved))].T).T[:, :2]
        else:
            r = np.eye(3)
        # full affine: parent, shift, local rotation
        tshift = np.eye(3)
        tshift[0, 2], tshift[1, 2] = shift
        affines[b.index] = r @ tshift @ parent_aff
        polys[b.index] = moved
    return polys, affines


def transform_points(affine: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(pts)
    return (affine @ np.c_[pts, np.ones(len(pts))].T).T[:, :2]


def affine_angle(affine: np.ndarray) -> float:
    return math.atan2(affine[1, 0], affine[0, 0])
