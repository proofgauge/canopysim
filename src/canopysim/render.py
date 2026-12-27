"""Frame renderer: bark, layered foliage, lighting, drifting particles and export helpers."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from canopysim.foliage import SpriteBank, blit
from canopysim.noise import fbm_2d, rng_for
from canopysim.presets import (
    LIGHTING_MODES,
    PRESET_NAMES,
    Species,
    get_species,
    hex_rgb,
    with_lighting,
)
from canopysim.scene import contact_shadow, render_background
from canopysim.tree import Tree, build_tree
from canopysim.wind import MotionFrame, WindSolver, affine_angle, deform

SS = 2  # supersampling factor for the bark layer


def _c(hexs: str) -> np.ndarray:
    return np.array(hex_rgb(hexs), dtype=np.float32) / 255.0


def _mix(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + (b - a) * t


@dataclass
class RenderSpec:
    preset: str = "sakura-breeze"
    seed: int | None = None
    wind: float = 1.0
    gustiness: float = 0.5
    lighting: str = "preset"
    depth: int | None = None
    duration: float = 4.0
    fps: float = 24.0
    width: int = 960
    height: int = 720
    particles: bool = True
    foliage_density: float = 1.0

    def resolved_seed(self) -> int:
        return get_species(self.preset).default_seed if self.seed is None else int(self.seed)

    def frame_count(self) -> int:
        """Round the decimal playback request to whole frames, with ties to even."""
        self.validate()
        # Binary multiplication can turn 0.7 * 45 into 31.499999999999996.
        samples = Fraction(str(self.duration)) * Fraction(str(self.fps))
        return max(1, round(samples))

    def validate(self) -> None:
        get_species(self.preset)
        if self.lighting not in LIGHTING_MODES:
            raise ValueError(f"unknown lighting {self.lighting!r}; choose from {', '.join(LIGHTING_MODES)}")
        if not 0.0 <= self.wind <= 3.0:
            raise ValueError("wind must be between 0 and 3")
        if not 0.0 <= self.gustiness <= 1.0:
            raise ValueError("gustiness must be between 0 and 1")
        for field in ("seed", "depth", "width", "height"):
            value = getattr(self, field)
            if value is None and field in ("depth", "seed"):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{field} must be an integer")
        if self.depth is not None and not 2 <= self.depth <= 8:
            raise ValueError("depth must be between 2 and 8")
        if self.width < 64 or self.height < 64 or self.width > 4096 or self.height > 4096:
            raise ValueError("resolution must be between 64 and 4096 pixels per side")
        if not 0.2 <= self.duration <= 60:
            raise ValueError("duration must be between 0.2 and 60 seconds")
        if not 1 <= self.fps <= 60:
            raise ValueError("fps must be between 1 and 60")
        if not 0.2 <= self.foliage_density <= 2.0:
            raise ValueError("foliage density must be between 0.2 and 2")


def parse_resolution(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except ValueError as exc:
        raise ValueError(f"resolution must look like 1280x720, got {text!r}") from exc


# --------------------------------------------------------------------------- bark


def _outline(pts: np.ndarray, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    len(pts)
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    ln = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = tang / np.maximum(ln, 1e-9)
    nrm = np.c_[-tang[:, 1], tang[:, 0]]
    left = pts + nrm * radii[:, None]
    right = pts - nrm * radii[:, None]
    return left, right, nrm


def draw_branches(layer: Image.Image, tree: Tree, polys: list[np.ndarray], sp: Species,
                 light_dir: np.ndarray, scale: float, kinds: tuple[str, ...] = ("wood", "strand", "root"),
                 alpha: int = 255, seed: int = 0) -> None:
    """Draw tapered, cylindrically shaded branches with bark texture onto an RGBA layer."""
    d = ImageDraw.Draw(layer, "RGBA")
    shadow, mid, lit = (_c(c) for c in sp.bark)
    rng = rng_for(seed, 77)

    def fill(color, opacity=alpha):
        return (*[int(v * 255) for v in color], opacity)

    # All branches share the same seven cylindrical bark shades. Compute
    # their edges once per strip boundary and reuse each edge on both sides.
    base_color = fill(mid)
    strand_color = fill(_mix(mid, lit, 0.25))
    rim = fill(_mix(lit, np.ones(3), 0.18), int(70 * alpha / 255))
    nb = 7
    offsets = np.array([-1.0 + 2.0 * k / nb for k in range(nb + 1)])[:, None, None]
    dark_side = offsets < 0
    fractions = np.abs(offsets)
    shades = []
    for k in range(nb):
        tmid = (k + 0.5) / nb
        lam = float(np.clip(math.cos((tmid - 0.72) * math.pi * 0.95), 0.0, 1.0))
        col = _mix(shadow, mid, min(1.0, lam * 1.6)) if lam < 0.62 else _mix(mid, lit, (lam - 0.62) / 0.38)
        shades.append(fill(col))

    order = sorted(range(len(tree.branches)), key=lambda i: -tree.branches[i].radii[0])
    for i in order:
        b = tree.branches[i]
        if b.kind not in kinds:
            continue
        pts = polys[i] * scale
        radii = np.maximum(b.radii * scale, 0.6)
        if len(pts) < 2:
            continue
        left, right, nrm = _outline(pts, radii)
        # determine which side faces the light
        side = float(np.mean(nrm @ light_dir))
        lit_edge, dark_edge = (left, right) if side > 0 else (right, left)
        poly = np.concatenate([left, right[::-1]])[:-1].ravel().tolist()
        d.polygon(poly, fill=strand_color if b.kind == "strand" else base_color)
        if b.kind == "strand":
            continue
        if b.kind in ("wood", "root"):
            delta = np.where(dark_side, dark_edge - pts, lit_edge - pts)
            edges = pts + delta * fractions
            strips = np.concatenate([edges[:-1], edges[1:, ::-1]], axis=1)[:, :-1]
            for coords, color in zip(strips.reshape(nb, -1).tolist(), shades, strict=True):
                d.polygon(coords, fill=color)
        d.line(lit_edge.ravel().tolist(), fill=rim, width=max(1, int(np.mean(radii) * 0.08)))
        # bark fissures on thicker limbs
        if b.kind == "wood" and b.level <= 1 and np.mean(radii) > 3.0 * scale / 2:
            n_fis = int(min(5, max(1, np.mean(radii) / (3.0 * scale / 2))))
            for _k in range(n_fis):
                off = rng.uniform(-0.55, 0.55)
                seg0 = int(rng.integers(0, max(1, len(pts) // 2)))
                seg1 = min(len(pts) - 1, seg0 + int(rng.integers(max(2, len(pts) // 3), len(pts) + 1)))
                line = pts[seg0:seg1 + 1] + (left[seg0:seg1 + 1] - pts[seg0:seg1 + 1]) * off
                if len(line) >= 2:
                    d.line([tuple(p) for p in line], fill=(*[int(v * 255) for v in shadow], int(80 * alpha / 255)),
                           width=max(1, int(scale * 0.45)))
        if b.parent < 0 and b.kind == "wood":
            r_b = radii[0]
            d.ellipse([pts[0, 0] - r_b, pts[0, 1] - r_b * 0.35, pts[0, 0] + r_b, pts[0, 1] + r_b * 0.35],
                      fill=(*[int(v * 255) for v in mid], alpha))
        # rounded caps
        r_tip = radii[-1]
        d.ellipse([pts[-1, 0] - r_tip, pts[-1, 1] - r_tip, pts[-1, 0] + r_tip, pts[-1, 1] + r_tip],
                  fill=base_color)


def _layer_to_float(layer: Image.Image, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    small = layer.resize((w, h), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    return arr[..., :3], arr[..., 3:4]


def composite(dst: np.ndarray, rgb: np.ndarray, a: np.ndarray) -> None:
    dst *= 1 - a
    dst += rgb * a


# --------------------------------------------------------------------------- foliage

_CLUSTER_LAYOUT = {
    "blossom": (2, 2.4, 9.0),
    "leaf-cluster": (7, 1.9, 2.4),
    "needle": (3, 0.9, 2.8),
    "pad": (3, 1.6, 2.6),
    "willow": (4, 0.9, 1.25),
}


class Scene:
    """Prepared static assets for one render configuration."""

    def __init__(self, spec: RenderSpec) -> None:
        spec.validate()
        self.spec = spec
        self.species = with_lighting(get_species(spec.preset), spec.lighting)
        self.seed = spec.resolved_seed()
        self.w, self.h = spec.width, spec.height
        self.tree = build_tree(self.species, self.seed, self.w, self.h, spec.depth)
        self.solver = WindSolver(self.tree, self.seed, spec.wind, spec.gustiness, spec.duration)
        self.background = render_background(self.species, self.seed, self.w, self.h)
        sun = self.species.scene.sun
        self.light = np.array([sun[0] * self.w - self.w / 2, sun[1] * self.h - self.h * 0.6])
        self.light = self.light / (np.linalg.norm(self.light) + 1e-9)
        self.bank = SpriteBank(self.species, float(self.h))
        self._prepare_foliage()
        self.particles = _make_particles(self) if spec.particles else None

    def _prepare_foliage(self) -> None:
        sp = self.species
        rng = rng_for(self.seed, 88)
        items = []
        for ai, a in enumerate(self.tree.anchors):
            kind = a.kind
            n, spread, size_mul = _CLUSTER_LAYOUT[kind]
            n = max(1, int(round(n * self.spec.foliage_density)))
            if kind == "leaf-cluster" and sp.foliage == "maple":
                n = max(1, int(round(5 * self.spec.foliage_density)))
            base_size = a.size * size_mul
            for j in range(n):
                if kind == "needle":
                    t = (j - (n - 1) / 2)
                    off = np.array([t * a.size * 1.1, a.size * 0.45 + abs(t) * a.size * 0.1])
                    ang = 0.0 + rng.uniform(-0.10, 0.10) + t * 0.05
                elif kind == "willow":
                    t = (j + 0.5) / n - 0.5
                    side = -1 if j % 2 == 0 else 1
                    off = np.array([side * a.size * rng.uniform(0.6, 1.3), t * a.size * 2.2])
                    ang = math.pi / 2 + side * rng.uniform(0.35, 0.75)
                elif kind == "blossom":
                    r = spread * a.size * math.sqrt(rng.uniform(0, 1))
                    th = rng.uniform(0, 2 * math.pi)
                    off = np.array([math.cos(th) * r * 1.15, math.sin(th) * r * 0.8 + a.size * 0.6])
                    ang = rng.uniform(0, 2 * math.pi)
                else:
                    r = spread * a.size * math.sqrt(rng.uniform(0, 1))
                    th = rng.uniform(0, 2 * math.pi)
                    off = np.array([math.cos(th) * r * 1.2, math.sin(th) * r * 0.85])
                    if kind == "pad":
                        off[1] *= 0.45
                    ang = rng.uniform(0, 2 * math.pi) if kind != "pad" else rng.uniform(-0.1, 0.1)
                items.append(
                    dict(
                        anchor=ai,
                        off=off,
                        angle=ang,
                        size=base_size * rng.uniform(0.82, 1.18),
                        variant=int(rng.integers(0, 6)),
                        depth=a.depth + rng.uniform(-0.25, 0.25),
                        tone=rng.uniform(0.0, 1.0),
                        phase=rng.uniform(0, 2 * math.pi),
                        kind=kind,
                    )
                )
        self.foliage = items


def _foliage_positions(scene: Scene, polys, affines, motion: MotionFrame | None):
    tree = scene.tree
    anchors = tree.anchors
    apos = []
    aang = []
    for a in anchors:
        p = polys[a.branch][a.point]
        apos.append(p)
        aang.append(affine_angle(affines[a.branch]))
    return np.asarray(apos), np.asarray(aang)


def _dot_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Match the original two-element dot products. Summing a*b can round
    # differently on NumPy builds with fused multiply-add.
    return np.fromiter((x.dot(y) for x, y in zip(a, b, strict=True)), dtype=np.float64, count=len(a))


def _leaf_lighting(points, center, radius, sun_px):
    """Batch light calculations, preserving the length and dot-product arithmetic."""
    topness = np.clip((center[1] - points[:, 1]) / max(radius, 1.0) * 0.5 + 0.5, 0, 1)
    to_sun = sun_px - points
    outward = points - center
    for vector in (to_sun, outward):
        vector /= (np.sqrt(_dot_rows(vector, vector)) + 1e-6)[:, None]
    sunface = np.clip(_dot_rows(outward, to_sun), -1, 1) * 0.5 + 0.5
    return topness, sunface


def _draw_foliage(scene: Scene, img: np.ndarray, polys, affines, motion: MotionFrame | None,
                 back: bool, canopy_center: np.ndarray, canopy_radius: float) -> None:
    sp = scene.species
    items = [it for it in scene.foliage if (it["depth"] < -0.15) == back]
    if not items:
        return
    items.sort(key=lambda it: it["depth"])
    apos, aang = _foliage_positions(scene, polys, affines, motion)
    sun = sp.scene.sun
    sun_px = np.array([sun[0] * scene.w, sun[1] * scene.h])
    light_is_moon = sp.scene.exposure < 0.8
    anchors = np.fromiter((it["anchor"] for it in items), np.intp, len(items))
    cosines = np.fromiter(map(math.cos, aang), np.float64, len(aang))[anchors]
    sines = np.fromiter(map(math.sin, aang), np.float64, len(aang))[anchors]
    ox, oy = np.asarray([it["off"] for it in items]).T
    points = apos[anchors]
    points[:, 0] = points[:, 0] + ox * cosines - oy * sines
    points[:, 1] = points[:, 1] + ox * sines + oy * cosines
    topness, facing = _leaf_lighting(points, canopy_center, canopy_radius, sun_px)
    depth = (np.fromiter((it["depth"] for it in items), np.float64, len(items)) + 1.25) / 2.5
    tones = np.fromiter((it["tone"] for it in items), np.float64, len(items))
    bright = 0.55 + 0.30 * depth + 0.18 * topness + 0.20 * facing * depth + 0.08 * tones
    if back:
        bright *= 0.86 if sp.foliage == "blossom" else 0.70
    tints = np.repeat(bright.astype(np.float32)[:, None], 3, axis=1)
    # Preserve the depth order and species-specific tint precision when compositing.
    for idx, it in enumerate(items):
        ai = it["anchor"]
        a = scene.tree.anchors[ai]
        rot = aang[ai]
        px, py = points[idx]
        flut = 0.0
        if motion is not None:
            flut = float(motion.flutter[a.branch]) * 2.2
            flut += 0.05 * math.sin(it["phase"]) * abs(motion.wind)
        ang = it["angle"] + rot + flut
        size = int(max(4, round(it["size"])))
        # bucket sizes for cache efficiency
        size = int(round(size / 2.0) * 2)
        k = int(round((ang % (2 * math.pi)) / (2 * math.pi) * scene.bank.ANGLES))
        sprite = scene.bank.rotated(it["kind"], size, it["variant"], k)
        depth01 = float(depth[idx])
        sunface = float(facing[idx])
        tint = tints[idx]
        if back and sp.foliage == "blossom":
            tint = tint * np.array([0.98, 0.86, 0.93])
        if sp.foliage in ("oak",) and sunface > 0.55 and depth01 > 0.5 and not back:
            g = (sunface - 0.55) * 0.9
            tint = tint * (1 - g * 0.0) + np.array([0.22, 0.20, 0.05]) * g
        if sp.key == "bonsai-windswept":
            rim = max(0.0, sunface - 0.4) * 0.5 * depth01
            tint = tint * 0.8 + np.array([0.55, 0.36, 0.18]) * rim
        if light_is_moon:
            tint = tint * np.array([0.75, 0.82, 1.05])
        blit(img, sprite, px, py, tint=tint)


def _canopy_stats(scene: Scene, polys) -> tuple[np.ndarray, float]:
    pts = np.vstack([polys[a.branch][a.point] for a in scene.tree.anchors]) if scene.tree.anchors else np.zeros((1, 2))
    c = pts.mean(axis=0)
    r = float(np.percentile(np.linalg.norm(pts - c, axis=1), 90)) if len(pts) > 1 else 1.0
    return c, max(r, 1.0)


def _canopy_underpaint(scene: Scene, img: np.ndarray, polys, back: bool) -> None:
    """Interior shadow mass that fills gaps *inside* the foliage without bleeding past its edge."""
    sp = scene.species
    if sp.foliage == "pine" and sp.habit != "bonsai":
        strength = 0.45
    elif sp.habit == "bonsai" or sp.foliage == "blossom":
        strength = 0.6
    elif sp.foliage == "willow":
        strength = 0.3
    else:
        strength = 0.8
    w, h = scene.w, scene.h
    hw, hh = w // 2, h // 2
    cover = Image.new("L", (hw, hh), 0)
    d = ImageDraw.Draw(cover)
    mult = {"blossom": 3.4, "leaf-cluster": 2.4, "needle": 2.6, "pad": 2.4, "willow": 1.25}
    for it in scene.foliage:
        is_back = it["depth"] < -0.15
        if is_back != back:
            continue
        a = scene.tree.anchors[it["anchor"]]
        x, y = polys[a.branch][a.point] / 2 + it["off"] / 2
        r = it["size"] * 0.42 / 2 * 2.0
        if it["kind"] == "blossom":
            r = it["size"] * 0.40
        elif it["kind"] in ("needle", "pad"):
            r = it["size"] * 0.36
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    _ = mult
    k = max(3, int(scene.h / 90) | 1)
    inner = cover.filter(ImageFilter.MinFilter(k))
    inner = inner.filter(ImageFilter.GaussianBlur(max(0.8, scene.h / 600)))
    m = np.asarray(inner.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
    col = _c(sp.leaf_palette[0]) * (1.0 if not back else 0.7)
    if sp.foliage == "blossom":
        col = _mix(_c("#b85f80"), _c(sp.bark[1]), 0.45)
    a_ = (m * strength * (0.85 if back else 1.0))[..., None]
    img *= 1 - a_
    img += col * a_


# --------------------------------------------------------------------------- particles


def _make_particles(scene: Scene) -> dict | None:
    sp = scene.species
    kind = sp.particles
    if kind == "none" or sp.particle_count <= 0:
        return None
    rng = rng_for(scene.seed, 99)
    n = sp.particle_count
    anchors = scene.tree.anchors
    if anchors:
        src = np.array([scene.tree.branches[a.branch].pts[a.point] for a in anchors])
    else:
        src = np.array([[scene.w / 2, scene.h * 0.3]])
    pick = rng.integers(0, len(src), n)
    if kind == "snow":
        x0 = rng.uniform(-0.1, 1.1, n) * scene.w
        y0 = rng.uniform(-0.1, 1.0, n) * scene.h
    else:
        x0 = src[pick, 0] + rng.uniform(-0.05, 0.05, n) * scene.w
        y0 = src[pick, 1] + rng.uniform(-0.03, 0.03, n) * scene.h
    return dict(
        kind=kind,
        x0=x0,
        y0=y0,
        phase=rng.random(n),
        cycles=rng.integers(1, 3, n),
        size=rng.uniform(0.6, 1.3, n),
        sway=rng.uniform(0.5, 1.5, n),
        spin=rng.uniform(0, 2 * math.pi, n),
        variant=rng.integers(0, 6, n),
        drift=rng.uniform(0.6, 1.4, n),
    )


def _draw_particles(scene: Scene, img: np.ndarray, t: float, wind: float, foreground: bool) -> None:
    p = scene.particles
    if p is None:
        return
    kind = p["kind"]
    sp = scene.species
    H, W = scene.h, scene.w
    u = (t / scene.spec.duration) % 1.0
    ground = sp.scene.horizon * H + 0.08 * H
    n = len(p["x0"])
    for i in range(n):
        is_fg = p["size"][i] > 1.05
        if is_fg != foreground:
            continue
        prog = (u * p["cycles"][i] + p["phase"][i]) % 1.0
        if kind == "snow":
            y = ((p["y0"][i] / H + prog * 1.2) % 1.2 - 0.1) * H
            x = p["x0"][i] + math.sin(2 * math.pi * (prog * 2 + p["spin"][i])) * 0.02 * W * p["sway"][i]\
                + wind * 0.10 * W * prog
            r = 0.0022 * H * p["size"][i] * 1.4
            fade = 1.0
            _stamp_dot(img, x, y, r, np.array([0.97, 0.98, 1.0]), 0.85 * fade)
            continue
        fall = prog
        y = p["y0"][i] + fall * (ground - p["y0"][i] + 0.05 * H)
        drift = (0.10 + 0.22 * max(0.0, wind)) * W * p["drift"][i] * fall
        flut = math.sin(2 * math.pi * (prog * 3 + p["spin"][i])) * 0.025 * W * p["sway"][i]
        x = p["x0"][i] + drift + flut
        fade = min(1.0, prog / 0.08) * min(1.0, (1 - prog) / 0.12)
        if fade <= 0:
            continue
        ang = p["spin"][i] + prog * 2 * math.pi * (1 if i % 2 else -1) * p["cycles"][i]
        if kind == "petals":
            size = int(max(4, round(0.011 * H * p["size"][i] * (1.25 if foreground else 1.0))))
            sprite = _petal_sprite(size, int(p["variant"][i]), ang)
            tint = np.array([1.0, 0.98, 1.0]) * (0.85 if foreground else 1.0)
        else:
            size = int(max(4, round(0.020 * H * p["size"][i] * (1.2 if foreground else 1.0))))
            k = {"maple": "maple", "willow": "willow", "leaves": "oak", "needles": "willow"}[kind]
            col = sp.leaf_palette[int(p["variant"][i]) % len(sp.leaf_palette)]
            sprite = _fall_leaf_sprite(k, size, col, ang)
            tint = np.ones(3)
        blit(img, sprite, x, y, tint=tint, alpha=float(fade))


def _stamp_dot(img: np.ndarray, x: float, y: float, r: float, col: np.ndarray, alpha: float) -> None:
    H, W = img.shape[:2]
    x0, x1 = int(max(0, x - r - 1)), int(min(W, x + r + 2))
    y0, y1 = int(max(0, y - r - 1)), int(min(H, y + r + 2))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    a = np.clip(r + 0.5 - d, 0, 1) * alpha
    reg = img[y0:y1, x0:x1]
    reg *= 1 - a[..., None]
    reg += col * a[..., None]


_PETAL_CACHE: dict = {}


def _petal_sprite(size: int, variant: int, ang: float) -> np.ndarray:
    from canopysim.foliage import _petal

    key = (size, variant)
    if key not in _PETAL_CACHE:
        S = size * 3
        im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        cols = [(250, 214, 226), (246, 196, 212), (252, 228, 235), (243, 180, 200)]
        col = cols[variant % len(cols)]
        pts = _petal(S * 0.22, S * 0.5, 0.0, S * 0.62, S * 0.42)
        d.polygon(pts, fill=(*col, 255))
        pts2 = _petal(S * 0.24, S * 0.5, 0.0, S * 0.50, S * 0.30)
        d.polygon(pts2, fill=(*[min(255, c + 8) for c in col], 255))
        _PETAL_CACHE[key] = im.resize((size, size), Image.LANCZOS)
    base = _PETAL_CACHE[key]
    r = base.rotate(math.degrees(ang), resample=Image.BICUBIC, expand=True)
    return np.asarray(r, dtype=np.float32) / 255.0


def _fall_leaf_sprite(kind: str, size: int, col: str, ang: float) -> np.ndarray:
    from canopysim.foliage import leaf_sprite

    key = (kind, size, col)
    if key not in _PETAL_CACHE:
        _PETAL_CACHE[key] = leaf_sprite(kind, size, hex_rgb(col), 0)
    base = _PETAL_CACHE[key]
    r = base.rotate(math.degrees(ang), resample=Image.BICUBIC, expand=True)
    return np.asarray(r, dtype=np.float32) / 255.0


# --------------------------------------------------------------------------- frame


def render_frame(scene: Scene, motion: MotionFrame | None, t: float = 0.0) -> np.ndarray:
    sp = scene.species
    w, h = scene.w, scene.h
    img = scene.background.copy()
    polys, affines = deform(scene.tree, motion)
    wind = motion.wind if motion is not None else 0.0

    bx, by = scene.tree.base
    if sp.habit != "bonsai":
        contact_shadow(img, bx + 0.04 * w, by + 0.004 * h, 0.22 * w, 0.025 * h,
                       0.30 if not sp.scene.water else 0.2)
    center, radius = _canopy_stats(scene, polys)

    # back foliage
    if False:
        _canopy_underpaint(scene, img, polys, back=True)
    _draw_foliage(scene, img, polys, affines, motion, back=True, canopy_center=center, canopy_radius=radius)

    # wood
    layer = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    light_dir = np.array([scene.light[0], scene.light[1]])
    draw_branches(layer, scene.tree, polys, sp, light_dir, SS, seed=scene.seed)
    rgb, a = _layer_to_float(layer, w, h)
    composite(img, rgb, a)

    _draw_particles(scene, img, t, wind, foreground=False)

    # front foliage
    if False:
        _canopy_underpaint(scene, img, polys, back=False)
    _draw_foliage(scene, img, polys, affines, motion, back=False, canopy_center=center, canopy_radius=radius)

    # sakura: let the structural limbs read through the blossom mass
    if sp.foliage == "blossom":
        layer = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        keep = [i for i, b in enumerate(scene.tree.branches) if b.kind == "wood" and b.level <= 3]
        draw_branches(layer, _SubsetTree(scene.tree, keep), polys, sp, light_dir, SS, seed=scene.seed)
        rgb, a = _layer_to_float(layer, w, h)
        composite(img, rgb, a * 0.92)

    # willow / sakura: a few front strands drawn over foliage for depth
    if sp.snow > 0:
        _snow_caps(scene, img, polys)

    _draw_particles(scene, img, t, wind, foreground=True)

    # finishing: vignette and gentle filmic curve
    yy = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    vig = 1 - sp.scene.vignette * np.clip((xx**2 * 0.8 + yy**2) - 0.25, 0, 2) * 0.6
    img *= vig[..., None]
    img = np.clip(img, 0, 1)
    img = img * img * (3 - 2 * img) * 0.18 + img * 0.82
    _ = fbm_2d
    return np.clip(img, 0, 1).astype(np.float32)


class _SubsetTree:
    def __init__(self, tree: Tree, keep: list[int]) -> None:
        indices = set(keep)
        self.branches = [b if i in indices else _Hidden(b) for i, b in enumerate(tree.branches)]


class _Hidden:
    def __init__(self, b) -> None:
        self.kind = "hidden"
        self.radii = b.radii
        self.index = b.index


def _snow_caps(scene: Scene, img: np.ndarray, polys) -> None:
    """Soft snow pillows resting on the upper side of limbs (no scratchy streaks)."""
    w, h = scene.w, scene.h
    layer = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rng = rng_for(scene.seed, 123)
    for b, pts in zip(scene.tree.branches, polys, strict=False):
        if b.kind != "wood" or b.level == 0:
            continue
        p = pts * SS
        r = b.radii * SS
        for j in range(len(p) - 1):
            if rng.random() < 0.45:
                continue
            rw = max(2.0 * SS, r[j] * 2.2 + 1.6 * SS) * rng.uniform(0.8, 1.25)
            rh = rw * rng.uniform(0.28, 0.40)
            cx = p[j, 0] + rng.uniform(-0.3, 0.3) * rw
            cy = p[j, 1] - r[j] * 0.8 - rh * 0.35
            d.ellipse([cx - rw, cy - rh * 0.6, cx + rw, cy + rh * 1.2], fill=(206, 220, 234, 150))
            d.ellipse([cx - rw * 0.9, cy - rh * 0.9, cx + rw * 0.75, cy + rh * 0.55], fill=(244, 249, 252, 215))
    layer = layer.filter(ImageFilter.GaussianBlur(0.6 * SS))
    rgb, a = _layer_to_float(layer, w, h)
    composite(img, rgb, a * 0.9)


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def phase_index(t: float, frames: int) -> int:
    """Snap to the nearest loop sample, selecting the next sample at a midpoint."""
    if not 0 <= t <= 1:
        raise ValueError("still time must be between 0 and 1")
    if isinstance(frames, bool) or not isinstance(frames, (int, np.integer)) or frames < 1:
        raise ValueError("frames must be a positive integer")
    # Compare in phase units so e.g. 0.29 matches the 14.5/50 boundary.
    index = math.floor(t * frames)
    if t >= (index + 0.5) / frames:
        index += 1
    return index % int(frames)


def loop_frame(scene: Scene, motion: list[MotionFrame], index: int) -> np.ndarray:
    """Keep particle time and branch motion on the same clock."""
    return render_frame(scene, motion[index], scene.spec.duration * (index / len(motion)))


def render_still(spec: RenderSpec, t: float = 0.6) -> np.ndarray:
    frames = spec.frame_count()
    idx = phase_index(t, frames)
    scene = Scene(spec)
    return render_frame(scene, scene.solver.motion_at(frames, spec.fps, idx), spec.duration * (idx / frames))


def iter_frames(spec: RenderSpec):
    frames = spec.frame_count()
    scene = Scene(spec)
    for i, motion in enumerate(scene.solver.iter_motion(frames, spec.fps)):
        yield render_frame(scene, motion, spec.duration * (i / frames))


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _check_destination(out: Path) -> None:
    if out.is_symlink() or (out.exists() and not out.is_file()):
        raise ValueError("output must be a regular file")


@contextmanager
def _staged_output(out: Path) -> Iterator[Path]:
    """Keep the existing file and its aliases intact until the new file is complete."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # Resolve only the parent, before a caller's frame iterator can change directories.
    out = out.parent.resolve(strict=True) / out.name
    _check_destination(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".canopysim-") as td:
        staged = Path(td) / ("result" + out.suffix.lower())
        yield staged
        _check_destination(out)
        staged.replace(out)


def save_animation(frames: Iterable[np.ndarray], output: str | Path, fps: float) -> Path:
    """Write consistent H×W RGB frames as normalized floats or exact uint8 samples."""
    out = Path(output)
    suffix = out.suffix.lower()
    if suffix not in (".png", ".gif", ".mp4"):
        raise ValueError("output must end with .png, .gif or .mp4")
    if not 1 <= fps <= 60:
        raise ValueError("fps must be between 1 and 60")
    if suffix != ".png" and not ffmpeg_available():
        raise RuntimeError("ffmpeg was not found on PATH; install ffmpeg for GIF/MP4 output")
    # Consume a single-pass stream. Keep the previous file intact on error.
    with _staged_output(out) as staged:
        count = 0
        shape = None
        for i, f in enumerate(frames):
            if f.ndim != 3 or f.shape[2] != 3 or not f.size or (shape and f.shape != shape):
                raise ValueError(f"frame {i} must be RGB with consistent dimensions")
            shape = f.shape
            if f.dtype == np.uint8:
                pixels = f
            elif f.dtype.kind == "f" and np.isfinite(f).all():
                pixels = to_uint8(f)
            else:
                raise ValueError(f"frame {i} must contain finite floats or uint8 RGB")
            if suffix == ".png":
                Image.fromarray(pixels).save(staged)
                return out
            Image.fromarray(pixels).save(staged.parent / f"frame_{i:05d}.png", compress_level=1)
            count += 1
        if not count:
            raise ValueError("empty frame sequence")
        # Keep user directory names (including literal '%') out of the FFmpeg pattern.
        seq = "frame_%05d.png"
        if suffix == ".gif":
            vf = ("split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];"
                  "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle")
            delay = math.floor(100 * count / fps + 0.5) - math.floor(100 * (count - 1) / fps + 0.5)
            cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", seq, "-vf", vf,
                   "-loop", "0", "-final_delay", str(delay), str(staged)]
        else:
            cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", seq, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                   "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   str(staged)]
        try:
            subprocess.run(cmd, cwd=staged.parent, check=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("ffmpeg failed: " + (exc.stderr or b"").decode(errors="replace")) from exc
        if not staged.exists() or not staged.stat().st_size:
            raise RuntimeError("ffmpeg produced no output")
    return out


def render_to_file(spec: RenderSpec, output: str | Path, still_t: float = 0.6) -> Path:
    spec.validate()
    if Path(output).suffix.lower() == ".png":
        return save_animation([render_still(spec, still_t)], output, spec.fps)
    return save_animation(iter_frames(spec), output, spec.fps)


_ = (replace, PRESET_NAMES)
