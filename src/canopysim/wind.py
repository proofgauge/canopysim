"""Hierarchical coupled spring-damper wind physics.

Every branch is a torsional spring-damper hinged at its attachment point. Its target angle is
set by the local wind pressure (quadratic drag) and its parent\'s motion, so the trunk bends
slightly, secondary limbs follow with a phase lag, and twigs flutter. Because the driving wind
is periodic, integrating over a few warm-up loops converges to a periodic steady state and the
recorded loop is seamless.
"""

from __future__ import annotations

import math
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
        self.wind = float(max(0.0, wind))
        self.gustiness = float(np.clip(gustiness, 0.0, 1.0))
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
        """Integrate the coupled system and return ``frames`` states covering one loop."""
        n = len(self.tree.branches)
        parents = np.array([b.parent for b in self.tree.branches])
        theta = np.zeros(n)
        vel = np.zeros(n)
        steps_per_frame = max(2, int(math.ceil((1.0 / fps) / 0.004)))
        dt = 1.0 / (fps * steps_per_frame)
        out: list[MotionFrame] = []
        total_frames = frames * (warmup_loops + 1)
        flutter_amt = self.tree.species.flutter
        for f in range(total_frames):
            for s in range(steps_per_frame):
                t = (f + (s + 1) / steps_per_frame) / fps
                w = self.wind_at(t)
                # quadratic drag with sign
                press = w * abs(w) ** 0.5 if abs(w) > 0 else 0.0
                parent_theta = np.where(parents >= 0, theta[np.clip(parents, 0, None)], 0.0)
                parent_vel = np.where(parents >= 0, vel[np.clip(parents, 0, None)], 0.0)
                target = self.gain * press * self.exposure * 3.0 - 0.30 * parent_theta
                acc = self.omega**2 * (target - theta) - 2 * self.zeta * self.omega * vel
                # inertial coupling: parent acceleration drags children behind (phase lag)
                acc -= 0.25 * parent_vel * self.omega
                vel += acc * dt
                theta += vel * dt
                np.clip(theta, -0.35, 0.35, out=theta)
            if f >= frames * warmup_loops:
                t = (f + 1) / fps
                u = (t / self.loop_seconds) % 1.0
                w = self.wind_at(t)
                # integer number of flutter cycles per loop keeps the loop seamless
                cyc = np.maximum(1, np.round(self.fk * 0.45 * self.loop_seconds))
                flut = np.sin(2 * math.pi * cyc * u + self.phase)
                amp = 0.035 * flutter_amt * (0.35 + 0.65 * min(1.5, abs(w)))
                level_scale = np.array([min(1.0, 0.25 + 0.25 * b.level) * (1.6 if b.kind == "strand" else 1.0)
                                        for b in self.tree.branches])
                out.append(MotionFrame(theta=theta.copy(), flutter=flut * amp * level_scale, wind=w))
        return out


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
            parent_rot = 0.0
        else:
            parent_aff = affines[b.parent]
            base_parent = polys[b.parent][b.attach]
            parent_rot = 0.0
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
        _ = parent_rot
    return polys, affines


def transform_points(affine: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(pts)
    return (affine @ np.c_[pts, np.ones(len(pts))].T).T[:, :2]


def affine_angle(affine: np.ndarray) -> float:
    return math.atan2(affine[1, 0], affine[0, 0])
