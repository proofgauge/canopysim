"""Procedural botanical skeleton generation.

A tree is a list of :class:`Branch` objects in parent-before-child order. Every branch is a
polyline with a radius per point, stored in the rest pose. Children record where they attach
on the parent so that hierarchical wind rotations can be applied later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from canopysim.noise import rng_for
from canopysim.presets import Species

UP = -math.pi / 2  # screen angle pointing up (y grows downward)


def dirv(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)])


@dataclass
class Branch:
    index: int
    parent: int
    attach: int  # point index on parent where this branch starts
    level: int
    pts: np.ndarray  # (n, 2) rest-pose polyline
    radii: np.ndarray  # (n,)
    kind: str = "wood"  # wood | strand | root
    stiffness: float = 1.0
    phase: float = 0.0
    flutter_k: int = 9
    children: list[int] = field(default_factory=list)

    @property
    def base(self) -> np.ndarray:
        return self.pts[0]

    @property
    def tip(self) -> np.ndarray:
        return self.pts[-1]

    def tangent(self, i: int) -> float:
        j0 = max(0, i - 1)
        j1 = min(len(self.pts) - 1, i + 1)
        d = self.pts[j1] - self.pts[j0]
        return math.atan2(d[1], d[0])


@dataclass
class Anchor:
    """A place where foliage grows."""

    branch: int
    point: int
    kind: str  # leaf-cluster | blossom | needle | frond-leaf | pad
    size: float
    angle: float
    depth: float  # -1 back .. +1 front
    tone: float
    phase: float


@dataclass
class Tree:
    branches: list[Branch]
    anchors: list[Anchor]
    base: tuple[float, float]
    height: float
    species: Species
    seed: int
    scale: float  # pixels per unit (canvas height)

    def tips(self) -> list[tuple[int, int]]:
        return [(b.index, len(b.pts) - 1) for b in self.branches if not b.children]


class _Builder:
    def __init__(self, sp: Species, seed: int, w: int, h: int, depth: int | None) -> None:
        self.sp = sp
        self.seed = seed
        self.w = w
        self.h = h
        self.rng = rng_for(seed, 1)
        self.branches: list[Branch] = []
        self.anchors: list[Anchor] = []
        self.max_depth = depth if depth is not None else sp.depth
        self.scale = float(h)

    # ------------------------------------------------------------------ helpers
    def add(
        self,
        parent: int,
        attach: int,
        level: int,
        pts: list[np.ndarray],
        radii: list[float],
        kind: str = "wood",
        stiffness: float = 1.0,
    ) -> Branch:
        b = Branch(
            index=len(self.branches),
            parent=parent,
            attach=attach,
            level=level,
            pts=np.asarray(pts, dtype=np.float64),
            radii=np.asarray(radii, dtype=np.float64),
            kind=kind,
            stiffness=stiffness,
            phase=float(self.rng.uniform(0, 2 * math.pi)),
            flutter_k=int(self.rng.integers(7, 14)),
        )
        self.branches.append(b)
        if parent >= 0:
            self.branches[parent].children.append(b.index)
        return b

    def trace(
        self,
        start: np.ndarray,
        angle: float,
        length: float,
        r0: float,
        r1: float,
        steps: int,
        curve: float = 0.0,
        gravity: float = 0.0,
        rise: float = 0.0,
        wobble: float = 0.12,
        taper: float = 1.0,
        knots: float = 0.0,
        target: float | None = None,
        seek: float = 0.0,
    ) -> tuple[list[np.ndarray], list[float], float]:
        """Integrate a curved, tapering branch polyline."""
        rng = self.rng
        pts = [np.array(start, dtype=np.float64)]
        radii = [r0]
        pos = np.array(start, dtype=np.float64)
        a = angle
        ds = length / steps
        ph = rng.uniform(0, 2 * math.pi)
        freq = rng.uniform(1.2, 2.6)
        knot_at = rng.uniform(0.25, 0.8) if knots > 0 else -1
        for i in range(steps):
            u = (i + 0.5) / steps
            a += curve / steps
            a += wobble * math.sin(u * freq * math.pi + ph) / steps * 2.0
            if gravity:
                # pull the direction toward straight down (+pi/2)
                diff = math.atan2(math.sin(math.pi / 2 - a), math.cos(math.pi / 2 - a))
                a += gravity * diff / steps * (0.4 + u)
            if rise:
                diff = math.atan2(math.sin(UP - a), math.cos(UP - a))
                a += rise * diff / steps
            if target is not None and seek:
                diff = math.atan2(math.sin(target - a), math.cos(target - a))
                a += seek * diff / steps
            if knots > 0 and abs(u - knot_at) < 0.5 / steps:
                a += rng.choice([-1, 1]) * knots * rng.uniform(0.5, 1.0)
            pos = pos + dirv(a) * ds
            pts.append(pos.copy())
            rr = r0 + (r1 - r0) * ((i + 1) / steps) ** taper
            if knots > 0 and abs(u - knot_at) < 1.2 / steps:
                rr *= 1.18
            radii.append(rr)
        return pts, radii, a

    def anchor(self, b: Branch, point: int, kind: str, size: float, angle: float | None = None,
               depth: float | None = None) -> None:
        rng = self.rng
        self.anchors.append(
            Anchor(
                branch=b.index,
                point=point,
                kind=kind,
                size=size,
                angle=b.tangent(point) if angle is None else angle,
                depth=float(rng.uniform(-1, 1)) if depth is None else depth,
                tone=float(rng.random()),
                phase=float(rng.uniform(0, 2 * math.pi)),
            )
        )


# ---------------------------------------------------------------------- habits


def _broadleaf(bd: _Builder, weeping: bool) -> None:
    sp, rng, H = bd.sp, bd.rng, bd.h
    maple = sp.foliage == "maple"
    ground = sp.scene.horizon * H + 0.035 * H
    base = np.array([bd.w * (0.5 + rng.uniform(-0.02, 0.02)), ground])
    trunk_len = sp.trunk_height * H * rng.uniform(0.95, 1.05)
    r0 = sp.trunk_radius * H
    lean = rng.uniform(-0.06, 0.06)
    pts, radii, end_a = bd.trace(
        base, UP + lean, trunk_len, r0 * 1.35, r0 * (0.9 if weeping else 0.72), 14,
        curve=rng.uniform(-0.22, 0.22), wobble=0.10, knots=0.10, taper=0.8,
    )
    for k in range(4):
        radii[k] *= 1.0 + 0.28 * (4 - k) / 4
    trunk = bd.add(-1, 0, 0, pts, radii, stiffness=0.12)
    max_level = bd.max_depth
    leaf_kind = "blossom" if sp.foliage == "blossom" else "leaf-cluster"

    def grow(parent: Branch, attach: int, angle: float, length: float, radius: float, level: int,
             side: float, tier: float = 0.0) -> None:
        steps = max(5, int(length / (0.012 * H)))
        target = None
        seek = 0.0
        if weeping:
            grav = 0.05
            curve = side * rng.uniform(0.1, 0.3)
            rise = 0.55 if level <= 2 else 0.0
            if level >= 3:
                # outer limbs arc over and weep: tips turn downward, slowly
                target = math.pi / 2
                seek = 0.45 if level == 3 else 0.9
        elif maple:
            grav = 0.05
            curve = side * rng.uniform(0.05, 0.2)
            rise = 0.0
            # tiered, near-horizontal layering on the limb's own side
            horiz = 0.0 if side >= 0 else math.pi
            target = horiz + (tier if side >= 0 else -tier) + (0.10 if side >= 0 else -0.10) * 0
            seek = 0.55 if level >= 2 else 0.35
        else:
            grav = 0.08 + 0.04 * level
            curve = side * rng.uniform(0.05, 0.3)
            rise = 0.35 if level <= 2 else 0.18
        pts, radii, end_a = bd.trace(
            parent.pts[attach], angle, length, radius, radius * (0.25 if level >= max_level else 0.55),
            steps, curve=curve, gravity=grav, rise=rise, wobble=0.18 + 0.05 * level,
            knots=0.16 if level <= 2 else 0.05, target=target, seek=seek,
        )
        stiff = 0.25 + 0.22 * level
        b = bd.add(parent.index, attach, level, pts, radii, stiffness=min(stiff, 1.6))
        n = len(b.pts)
        if level >= max_level or length < 0.03 * H or (weeping and level >= 5):
            count = 3
            for j in range(count):
                p = int((n - 1) * (0.35 + 0.65 * j / max(1, count - 1)))
                bd.anchor(b, p, leaf_kind, sp.leaf_size * H * rng.uniform(0.85, 1.2))
            if weeping and rng.random() < 0.6:
                p = n - 1
                _strand(bd, b, p, rng.uniform(0.04, 0.10) * H, "blossom")
            return
        n_lat = int(rng.integers(2, 4)) if level <= 2 else int(rng.integers(1, 3))
        if maple and level >= 3:
            n_lat = int(rng.integers(1, 3))
        positions = np.linspace(0.38, 0.92, n_lat) + rng.uniform(-0.04, 0.04, n_lat)
        sgn = side if side != 0 else rng.choice([-1.0, 1.0])
        for j, u in enumerate(positions):
            p = int(np.clip(u, 0.2, 0.97) * (n - 1))
            sgn = -sgn
            spread = sp.spread * rng.uniform(0.75, 1.2)
            ca = b.tangent(p) + sgn * spread
            cl = length * sp.length_ratio * rng.uniform(0.8, 1.08) * (1.0 - 0.12 * j / max(1, n_lat))
            if maple:
                cl *= 0.92
            grow(b, p, ca, cl, b.radii[p] * sp.radius_ratio * 0.9, level + 1, sgn, tier)
        lead = length * (0.62 if level <= 2 else 0.7) * rng.uniform(0.9, 1.05)
        grow(b, n - 1, end_a + rng.uniform(-0.12, 0.12), lead, b.radii[-1] * 0.82, level + 1, -sgn, tier)
        if level >= max_level - 2 and not weeping:
            for _j in range(2):
                p = int(rng.integers(int(n * 0.5), n))
                bd.anchor(b, p, leaf_kind, sp.leaf_size * H * rng.uniform(0.7, 1.0))

    top = len(trunk.pts) - 1
    sgn = rng.choice([-1.0, 1.0])
    if maple:
        # Japanese maple: low branching, tiered limbs spreading wide and slightly ascending
        limbs = [(-1.0, 0.55, 0.10), (1.0, 0.62, 0.06), (-1.0, 0.78, -0.18), (1.0, 0.84, -0.14),
                 (-1.0, 0.92, -0.55), (1.0, 0.95, -0.50)]
        for side, u, tier in limbs:
            p = int(u * top)
            ang = UP + side * rng.uniform(0.85, 1.15) + tier * 0.6
            ll = trunk_len * rng.uniform(0.95, 1.15) * (1.2 - 0.3 * u)
            grow(trunk, p, ang, ll, trunk.radii[p] * 0.62, 1, side, tier)
        grow(trunk, top, trunk.tangent(top) + rng.uniform(-0.1, 0.1), trunk_len * 0.8, trunk.radii[-1] * 0.8, 1, 1.0, -0.7)
        return
    n_main = 4 if not weeping else 5
    for i in range(n_main):
        u = 0.62 + 0.36 * i / max(1, n_main - 1)
        p = int(u * top) if i < n_main - 1 else top
        sgn = -sgn
        if i == n_main - 1:
            ang = trunk.tangent(top) + rng.uniform(-0.15, 0.15)
        else:
            spread = rng.uniform(0.55, 0.95) if not weeping else rng.uniform(0.35, 0.7)
            ang = trunk.tangent(p) + sgn * spread
        ll = trunk_len * rng.uniform(0.78, 1.0) * (1.0 if i < n_main - 1 else 0.85)
        if weeping:
            ll = trunk_len * rng.uniform(1.2, 1.45)
        grow(trunk, p, ang, ll, trunk.radii[p] * 0.7, 1, sgn)


def _strand(bd: _Builder, parent: Branch, attach: int, length: float, foliage: str) -> None:
    rng, H = bd.rng, bd.h
    start_a = math.pi / 2 + rng.uniform(-0.35, 0.35)
    steps = max(6, int(length / (0.010 * H)))
    r = max(0.6, 0.0016 * H)
    pts, radii, _ = bd.trace(
        parent.pts[attach], start_a, length, r, r * 0.5, steps,
        gravity=1.6, wobble=0.25, curve=rng.uniform(-0.2, 0.2),
    )
    s = bd.add(parent.index, attach, parent.level + 1, pts, radii, kind="strand", stiffness=2.2)
    n = len(s.pts)
    count = max(3, int(length / (0.018 * H)))
    for j in range(count):
        p = int((n - 1) * (j + 0.6) / count)
        side = -1 if j % 2 == 0 else 1
        bd.anchor(s, p, foliage, bd.sp.leaf_size * H * rng.uniform(0.8, 1.15),
                  angle=math.pi / 2 + side * rng.uniform(0.3, 0.8))


def _conifer(bd: _Builder, bonsai: bool = False) -> None:
    sp, rng, H = bd.sp, bd.rng, bd.h
    if bonsai:
        _bonsai(bd)
        return
    ground = sp.scene.horizon * H + 0.05 * H
    base = np.array([bd.w * 0.5, ground])
    trunk_len = sp.trunk_height * H
    r0 = sp.trunk_radius * H
    pts, radii, _ = bd.trace(base, UP + rng.uniform(-0.03, 0.03), trunk_len, r0 * 1.3, r0 * 0.12, 24,
                             wobble=0.04, taper=1.0)
    for k in range(4):
        radii[k] *= 1.0 + 0.25 * (4 - k) / 4
    trunk = bd.add(-1, 0, 0, pts, radii, stiffness=0.10)
    n = len(trunk.pts)
    tiers = 11
    for t in range(tiers):
        u = 0.16 + 0.80 * t / (tiers - 1)  # along trunk from base to top
        p = int(u * (n - 1))
        reach = (1.0 - u) ** 0.85
        blen = H * (0.05 + 0.25 * reach) * rng.uniform(0.9, 1.08)
        for side in (-1.0, 1.0):
            droop = 0.42 - 0.55 * u  # lower limbs droop, upper limbs rise
            ang = (0 if side > 0 else math.pi) + side * 0.0
            ang = ang + (droop if side > 0 else -droop) + rng.uniform(-0.06, 0.06)
            steps = max(6, int(blen / (0.012 * H)))
            bpts, br, end_a = bd.trace(
                trunk.pts[p], ang, blen, trunk.radii[p] * 0.42, trunk.radii[p] * 0.08, steps,
                gravity=0.25 * (1 - u), rise=0.45 * u, wobble=0.08,
                curve=side * 0.0,
            )
            # cedar branch tips turn upward
            b = bd.add(trunk.index, p, 1, bpts, br, stiffness=0.45 + 0.2 * u)
            m = len(b.pts)
            # needle sprays along the branch, drooping slightly (deodar)
            cnt = max(4, int(blen / (0.020 * H)))
            for j in range(cnt):
                q = int((m - 1) * (j + 0.5) / cnt)
                bd.anchor(b, q, "needle", sp.leaf_size * H * rng.uniform(0.8, 1.2) * (0.8 + 0.4 * reach))
                if rng.random() < 0.55 and j < cnt - 1:
                    # short side twig with its own spray
                    sgn2 = rng.choice([-1.0, 1.0])
                    tl = blen * rng.uniform(0.18, 0.34)
                    ta = b.tangent(q) + sgn2 * rng.uniform(0.45, 0.8)
                    tpts, tr, _ = bd.trace(b.pts[q], ta, tl, b.radii[q] * 0.6, b.radii[q] * 0.2, 4,
                                          gravity=0.3, wobble=0.1)
                    tw = bd.add(b.index, q, 2, tpts, tr, stiffness=0.9)
                    for kk in range(3):
                        qq = int((len(tw.pts) - 1) * (kk + 0.5) / 3)
                        bd.anchor(tw, qq, "needle", sp.leaf_size * H * rng.uniform(0.7, 1.0))
            bd.anchor(b, m - 1, "needle", sp.leaf_size * H * 1.1)
        if t % 2 == 0 and t < tiers - 1:
            # front / back branches foreshortened, hanging toward the viewer
            p2 = int(min(n - 1, p + (n - 1) / (tiers * 2)))
            side = rng.choice([-1.0, 1.0])
            fl = blen * rng.uniform(0.35, 0.5)
            ang = math.pi / 2 + side * rng.uniform(0.55, 0.95)
            ang = math.pi - ang if side < 0 else ang
            fpts, fr, _ = bd.trace(trunk.pts[p2], ang, fl, trunk.radii[p2] * 0.35, trunk.radii[p2] * 0.1, 5,
                                  gravity=0.2, wobble=0.08)
            fb = bd.add(trunk.index, p2, 1, fpts, fr, stiffness=0.6)
            for kk in range(4):
                qq = int((len(fb.pts) - 1) * (kk + 0.4) / 4)
                bd.anchor(fb, qq, "needle", sp.leaf_size * H * rng.uniform(0.9, 1.25), depth=0.8)
    # leader tip
    bd.anchor(trunk, n - 1, "needle", sp.leaf_size * H * 1.2)
    bd.anchor(trunk, n - 2, "needle", sp.leaf_size * H * 1.0)


def _willow(bd: _Builder) -> None:
    sp, rng, H = bd.sp, bd.rng, bd.h
    ground = sp.scene.horizon * H + 0.03 * H
    base = np.array([bd.w * 0.47, ground])
    trunk_len = sp.trunk_height * H
    r0 = sp.trunk_radius * H
    pts, radii, end_a = bd.trace(base, UP + 0.10, trunk_len, r0 * 1.35, r0 * 0.62, 14,
                                 curve=0.22, wobble=0.08, knots=0.12, taper=0.8)
    for k in range(4):
        radii[k] *= 1.0 + 0.3 * (4 - k) / 4
    trunk = bd.add(-1, 0, 0, pts, radii, stiffness=0.1)
    top = len(trunk.pts) - 1
    # arching limbs that fountain outward and then fall
    limbs = [(-1.25, 0.30), (-0.8, 0.34), (-0.4, 0.36), (0.05, 0.37), (0.45, 0.36), (0.85, 0.34), (1.3, 0.30)]
    for _i, (off, ll) in enumerate(limbs):
        p = top if abs(off) < 0.5 else int(top * rng.uniform(0.82, 0.95))
        ang = UP + off * 0.8
        length = ll * H * rng.uniform(0.92, 1.06)
        side = math.copysign(1.0, off) if off != 0 else 1.0
        lpts, lr, _ = bd.trace(
            trunk.pts[p], ang, length, trunk.radii[p] * 0.62, trunk.radii[p] * 0.12, 18,
            gravity=1.25, wobble=0.08, curve=side * 0.2,
        )
        limb = bd.add(trunk.index, p, 1, lpts, lr, stiffness=0.35)
        m = len(limb.pts)
        # secondary arching shoots
        n_sec = 3
        for j in range(n_sec):
            q = int((m - 1) * (0.4 + 0.55 * j / (n_sec - 1)))
            sa = limb.tangent(q) + rng.uniform(-0.5, 0.5)
            sl = length * rng.uniform(0.35, 0.55)
            spts, sr, _ = bd.trace(limb.pts[q], sa, sl, limb.radii[q] * 0.6, limb.radii[q] * 0.15, 10,
                                  gravity=1.4, wobble=0.1)
            sec = bd.add(limb.index, q, 2, spts, sr, stiffness=0.6)
            mm = len(sec.pts)
            ns = int(rng.integers(3, 6))
            for _k in range(ns):
                qq = int((mm - 1) * rng.uniform(0.25, 1.0))
                depth_to_water = (ground + 0.10 * H) - sec.pts[qq][1]
                fl = max(0.12 * H, depth_to_water * rng.uniform(0.75, 1.02))
                _strand(bd, sec, qq, fl, "willow")
        ns = int(rng.integers(4, 7))
        for _k in range(ns):
            qq = int((m - 1) * rng.uniform(0.3, 1.0))
            depth_to_water = (ground + 0.10 * H) - limb.pts[qq][1]
            fl = max(0.12 * H, depth_to_water * rng.uniform(0.7, 1.0))
            _strand(bd, limb, qq, fl, "willow")


def _bonsai(bd: _Builder) -> None:
    """Windswept (fukinagashi) pine: leaning trunk, exposed roots, foliage pads swept downwind."""
    sp, rng, H = bd.sp, bd.rng, bd.h
    ground = sp.scene.horizon * H + 0.035 * H
    base = np.array([bd.w * 0.36, ground])
    r0 = sp.trunk_radius * H
    # trunk rises, then bends hard downwind with a few kinks
    pts = [base.copy()]
    radii = [r0 * 1.5]
    pos = base.copy()
    a = UP + 0.25
    steps = 26
    L = 0.40 * H
    for i in range(steps):
        u = (i + 0.5) / steps
        a += (0.9 * u ** 1.3) / steps * 2.2
        a += 0.10 * math.sin(u * 7.0 + 1.0) / steps * 3
        if i in (9, 17):
            a += rng.uniform(-0.12, 0.12)
        pos = pos + dirv(a) * (L / steps)
        pts.append(pos.copy())
        radii.append(r0 * (1.5 - 1.05 * u ** 0.8))
    trunk = bd.add(-1, 0, 0, pts, radii, stiffness=0.08)
    n = len(trunk.pts)
    # exposed roots gripping the rock, running downwind and upwind
    for ra, rl in ((0.05, 0.10), (0.35, 0.07), (math.pi - 0.25, 0.08), (math.pi + 0.15, 0.06)):
        rpts, rr, _ = bd.trace(base + np.array([0, -0.004 * H]), ra, rl * H, r0 * 0.55, r0 * 0.08, 7,
                              curve=rng.uniform(-0.5, 0.5), wobble=0.25)
        bd.add(trunk.index, 0, 1, rpts, rr, kind="root", stiffness=0.0)

    def spray(parent: Branch, q: int, ang: float, length: float, size: float, depth: float) -> None:
        spts, sr, _ = bd.trace(parent.pts[q], ang, length, parent.radii[q] * 0.55, parent.radii[q] * 0.15, 5,
                              wobble=0.2, target=0.05, seek=0.4)
        sb = bd.add(parent.index, q, parent.level + 1, spts, sr, stiffness=0.8)
        for c in range(3):
            qq = int((len(sb.pts) - 1) * (0.4 + 0.3 * c))
            bd.anchor(sb, qq, "pad", sp.leaf_size * H * size * rng.uniform(0.9, 1.15), depth=depth + rng.uniform(-0.2, 0.2))

    # (attachment along trunk, branch angle, length, pad size, depth, pad centre offset)
    pads = [
        (0.42, -1.35, 0.13, 0.85, -0.7),
        (0.58, 0.95, 0.17, 1.15, 0.6),
        (0.70, -0.95, 0.20, 1.05, -0.4),
        (0.80, 0.55, 0.26, 1.35, 0.3),
        (0.90, -0.35, 0.24, 1.25, -0.2),
        (0.99, 0.10, 0.22, 1.45, 0.5),
    ]
    for u, ang_off, bl, size, dep in pads:
        p = int(u * (n - 1))
        ang = UP + ang_off + rng.uniform(-0.06, 0.06)
        length = bl * H
        bpts, br, ea = bd.trace(trunk.pts[p], ang, length, trunk.radii[p] * 0.5, trunk.radii[p] * 0.14, 10,
                               wobble=0.25, knots=0.25, target=ang_off * 0.4 - 0.1, seek=0.5)
        b = bd.add(trunk.index, p, 1, bpts, br, stiffness=0.3)
        m = len(b.pts)
        # pad: a flat cloud of needle sprays around the branch tip, stretched horizontally and downwind
        tip = m - 1
        for j in range(4):
            q = int((m - 1) * (0.6 + 0.13 * j))
            side = -1.0 if j % 2 == 0 else 1.0
            spray(b, q, b.tangent(q) + side * rng.uniform(0.6, 1.1), length * rng.uniform(0.25, 0.42) * size,
                  size, dep)
        for _c in range(int(5 * size) + 2):
            bd.anchor(b, tip, "pad", sp.leaf_size * H * size * rng.uniform(0.85, 1.1), depth=dep)


_FIT_BOX = {
    "broadleaf": (0.06, 0.05, 0.94, None),
    "weeping": (0.05, 0.06, 0.95, None),
    "conifer": (0.10, 0.05, 0.90, None),
    "willow": (0.06, 0.05, 0.94, None),
    "bonsai": (0.10, 0.12, 0.92, None),
}


def _fit_to_frame(bd: _Builder, sp: Species, width: int, height: int) -> None:
    """Uniformly scale and recentre the skeleton (and foliage sizes) to fit the composition box."""
    if not bd.branches:
        return
    trunk = bd.branches[0]
    base = trunk.pts[0].copy()
    ground = base[1]
    pts = [b.pts for b in bd.branches]
    for a in bd.anchors:
        p = bd.branches[a.branch].pts[a.point]
        pad = a.size * (2.2 if a.kind in ("needle", "pad") else 1.8)
        pts.append(np.array([[p[0] - pad, p[1] - pad], [p[0] + pad, p[1] + pad]]))
    allp = np.vstack(pts)
    x0, y0 = allp.min(axis=0)
    x1, y1 = allp.max(axis=0)
    bx0, by0, bx1, _ = _FIT_BOX[sp.habit]
    tx0, ty0, tx1 = bx0 * width, by0 * height, bx1 * width
    sx = (tx1 - tx0) / max(x1 - x0, 1e-6)
    sy = (ground - ty0) / max(ground - y0, 1e-6)
    if sp.habit == "willow":
        sy = (height * 0.985 - ty0) / max(y1 - y0, 1e-6)
    f_cap = 1.25
    f = float(min(f_cap, sx, sy))
    cx_src = (x0 + x1) / 2
    cx_dst = (tx0 + tx1) / 2
    if sp.habit == "bonsai":
        cx_dst = width * 0.5
    for b in bd.branches:
        b.pts = (b.pts - [cx_src, ground]) * f + [cx_dst, ground]
        b.radii = b.radii * max(f, 0.75) if b.kind == "wood" else b.radii * f
    for a in bd.anchors:
        a.size *= f
    _ = base


def build_tree(
    species: Species,
    seed: int,
    width: int,
    height: int,
    depth: int | None = None,
) -> Tree:
    """Generate the rest-pose skeleton and foliage anchors for ``species``."""
    if depth is not None and not 2 <= depth <= 8:
        raise ValueError("depth must be between 2 and 8")
    bd = _Builder(species, seed, width, height, depth)
    habit = species.habit
    if habit == "broadleaf":
        _broadleaf(bd, weeping=False)
    elif habit == "weeping":
        _broadleaf(bd, weeping=True)
    elif habit == "conifer":
        _conifer(bd)
    elif habit == "willow":
        _willow(bd)
    elif habit == "bonsai":
        _bonsai(bd)
    else:
        raise ValueError(f"unknown habit {habit!r}")
    _fit_to_frame(bd, species, width, height)
    trunk = bd.branches[0]
    allpts = np.vstack([b.pts for b in bd.branches])
    tree_h = float(trunk.base[1] - allpts[:, 1].min())
    return Tree(
        branches=bd.branches,
        anchors=bd.anchors,
        base=(float(trunk.base[0]), float(trunk.base[1])),
        height=tree_h,
        species=species,
        seed=seed,
        scale=float(height),
    )
