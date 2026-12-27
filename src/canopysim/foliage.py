"""Painterly foliage sprites: blossoms, oak and maple leaves, pine needle sprays, willow leaves."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from canopysim.presets import RGB, Species, hex_rgb

SS = 3  # sprite supersampling


def _mix(a: RGB, b: RGB, t: float) -> tuple[int, int, int]:
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _shade(c: RGB, f: float) -> tuple[int, int, int]:
    if f >= 1.0:
        return _mix(c, (255, 255, 255), min(1.0, f - 1.0))
    return tuple(int(round(v * f)) for v in c)


def _rot(px: float, py: float, a: float) -> tuple[float, float]:
    c, s = math.cos(a), math.sin(a)
    return px * c - py * s, px * s + py * c


def _petal(cx: float, cy: float, ang: float, length: float, width: float, notch: float = 0.18):
    """Cherry petal outline: rounded oval with a small notch at the outer tip."""
    pts = []
    n = 22
    for i in range(n):
        t = 2 * math.pi * i / n
        x = math.cos(t) * length / 2
        y = math.sin(t) * width / 2
        # notch on the outer end (x positive)
        if math.cos(t) > 0.85:
            x -= notch * length * (math.cos(t) - 0.85) / 0.15 * (1 - abs(math.sin(t)))
        x += length / 2
        rx, ry = _rot(x, y, ang)
        pts.append((cx + rx, cy + ry))
    return pts


def blossom_sprite(size: int, color: RGB, accent: RGB, variant: int) -> Image.Image:
    """A cluster of 3-6 five-petal cherry blossoms with buds."""
    S = size * SS
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(variant * 7919 + 17)
    flowers = [(-0.20, -0.12, 0.40), (0.18, -0.18, 0.36), (0.02, 0.16, 0.42), (-0.24, 0.20, 0.30),
               (0.26, 0.14, 0.32)]
    rng.shuffle(flowers)
    n_fl = 4 + variant % 2
    # buds
    for _ in range(3):
        bx, by = rng.uniform(0.1, 0.9, 2)
        r = S * rng.uniform(0.035, 0.05)
        d.ellipse([bx * S - r, by * S - r * 1.3, bx * S + r, by * S + r * 1.3], fill=(*_shade(accent, 1.05), 255))
    for fx, fy, fs in flowers[:n_fl]:
        cx = S * (0.5 + fx * 0.9 + rng.uniform(-0.03, 0.03))
        cy = S * (0.5 + fy * 0.9 + rng.uniform(-0.03, 0.03))
        fl = S * fs * rng.uniform(0.92, 1.06)
        rot0 = rng.uniform(0, 2 * math.pi)
        base = _mix(color, (255, 255, 255), rng.uniform(0.0, 0.25))
        for k in range(5):
            a = rot0 + k * 2 * math.pi / 5
            pts = _petal(cx, cy, a, fl * 0.52, fl * 0.36)
            d.polygon(pts, fill=(*_shade(base, 0.93), 255))
        for k in range(5):
            a = rot0 + k * 2 * math.pi / 5
            pts = _petal(cx, cy, a, fl * 0.46, fl * 0.30)
            # lighter petal face
            d.polygon(pts, fill=(*base, 255))
        # deeper pink throat and stamens
        r = fl * 0.11
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*accent, 255))
        for k in range(7):
            a = rot0 + k * 2 * math.pi / 7 + 0.2
            ex, ey = cx + math.cos(a) * fl * 0.17, cy + math.sin(a) * fl * 0.17
            d.line([(cx, cy), (ex, ey)], fill=(*_shade(accent, 0.9), 255), width=max(1, int(S * 0.006)))
            rr = S * 0.011
            d.ellipse([ex - rr, ey - rr, ex + rr, ey + rr], fill=(214, 160, 70, 255))
    return im.resize((size, size), Image.LANCZOS)


def _leaf_outline(kind: str, L: float) -> list[tuple[float, float]]:
    """Leaf outline centred at origin, pointing +x, length L."""
    pts: list[tuple[float, float]] = []
    if kind == "oak":
        # elongated obovate blade with rounded pinnate lobes
        xs = np.linspace(-0.5, 0.5, 70)
        upper = []
        lower = []
        for x in xs:
            t = x + 0.5
            env = math.sin(math.pi * min(1.0, t * 1.02)) ** 0.55 * (0.55 + 0.45 * t)
            lobe = 0.62 + 0.38 * (0.5 + 0.5 * math.cos(2 * math.pi * 3.5 * t)) ** 0.7
            w = 0.30 * env * lobe
            upper.append((x * L, -w * L))
            lower.append((x * L, w * L))
        pts = upper + lower[::-1]
    elif kind == "maple":
        lobes = [(-1.30, 0.58), (-0.70, 0.90), (0.0, 1.0), (0.70, 0.90), (1.30, 0.58)]
        outline: list[tuple[float, float]] = []
        half = 0.27  # half angular width of a lobe

        def pol(a: float, r: float) -> tuple[float, float]:
            return (math.cos(a) * r * L * 0.5, math.sin(a) * r * L * 0.5)

        for li, (la, ll) in enumerate(lobes):
            # left edge of lobe with serration
            outline.append(pol(la - half, 0.42 * ll))
            outline.append(pol(la - half * 0.62, 0.70 * ll))
            outline.append(pol(la - half * 0.45, 0.62 * ll))
            outline.append(pol(la - half * 0.22, 0.90 * ll))
            outline.append(pol(la, 1.0 * ll))
            outline.append(pol(la + half * 0.22, 0.90 * ll))
            outline.append(pol(la + half * 0.45, 0.62 * ll))
            outline.append(pol(la + half * 0.62, 0.70 * ll))
            outline.append(pol(la + half, 0.42 * ll))
            if li < len(lobes) - 1:
                mid = (la + lobes[li + 1][0]) / 2
                outline.append(pol(mid, 0.30))
        outline.append(pol(math.pi - 0.25, 0.10))
        outline.append(pol(math.pi, 0.04))
        outline.append(pol(-math.pi + 0.25, 0.10))
        pts = outline
    elif kind == "willow":
        n = 30
        for i in range(n):
            t = 2 * math.pi * i / n
            x = math.cos(t)
            y = math.sin(t) * (0.20 + 0.05 * math.cos(t))
            pts.append((x * L * 0.5, y * L * 0.5))
    else:
        raise ValueError(kind)
    return pts


def leaf_sprite(kind: str, size: int, color: RGB, variant: int) -> Image.Image:
    """Single leaf pointing +x with a lit upper half, darker lower half and veins."""
    S = size * SS
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    L = S * 0.86
    outline = _leaf_outline(kind, L)
    cx = cy = S / 2
    pts = [(cx + x, cy + y) for x, y in outline]
    d.polygon(pts, fill=(*_shade(color, 0.82), 255))
    # lit upper portion
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    lit = Image.new("RGBA", (S, S), (*_shade(color, 1.14), 255))
    grad = Image.new("L", (S, S), 0)
    gd = ImageDraw.Draw(grad)
    gd.polygon([(0, 0), (S, 0), (S, S * 0.5), (0, S * 0.5)], fill=255)
    grad = grad.filter(ImageFilter.GaussianBlur(S * 0.06))
    lit.putalpha(Image.fromarray((np.asarray(grad, np.float32) * np.asarray(mask, np.float32) / 255).astype(np.uint8)))
    im.alpha_composite(lit)
    # veins
    vein = (*_shade(color, 0.66), 210)
    vd = ImageDraw.Draw(im)
    if kind == "oak":
        vd.line([(cx - L * 0.5, cy), (cx + L * 0.48, cy)], fill=vein, width=max(1, int(S * 0.025)))
        for k in range(4):
            x0 = cx - L * 0.35 + k * L * 0.2
            for s in (-1, 1):
                vd.line([(x0, cy), (x0 + L * 0.12, cy + s * L * 0.17)], fill=vein, width=max(1, int(S * 0.014)))
    elif kind == "maple":
        lobes = [(-1.30, 0.58), (-0.70, 0.90), (0.0, 1.0), (0.70, 0.90), (1.30, 0.58)]
        for la, ll in lobes:
            vd.line([(cx, cy), (cx + math.cos(la) * L * 0.46 * ll, cy + math.sin(la) * L * 0.46 * ll)],
                    fill=vein, width=max(1, int(S * 0.018)))
        vd.line([(cx, cy), (cx - L * 0.12, cy)], fill=(*_shade(color, 0.6), 255), width=max(1, int(S * 0.03)))
    else:
        vd.line([(cx - L * 0.5, cy), (cx + L * 0.48, cy)], fill=vein, width=max(1, int(S * 0.03)))
    return im.resize((size, size), Image.LANCZOS)


def needle_sprite(size: int, color: RGB, variant: int, snow: float = 0.0) -> Image.Image:
    """A drooping cedar needle spray: fan of fine needles hanging from a twig line."""
    S = size * SS
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(variant * 104729 + 3)
    # twig runs left->right across the upper part, needles hang down
    x0, y0 = S * 0.08, S * 0.30
    x1, y1 = S * 0.92, S * 0.22
    d.line([(x0, y0), (x1, y1)], fill=(*_shade(color, 0.55), 255), width=max(1, int(S * 0.03)))
    n = 46
    for i in range(n):
        t = (i + rng.uniform(0, 0.8)) / n
        bx = x0 + (x1 - x0) * t
        by = y0 + (y1 - y0) * t
        for side in (-1, 1):
            ang = math.pi / 2 + side * rng.uniform(0.25, 1.05) + rng.uniform(-0.1, 0.1)
            ln = S * rng.uniform(0.30, 0.52) * (0.75 + 0.25 * math.sin(math.pi * t))
            ex, ey = bx + math.cos(ang) * ln, by + math.sin(ang) * ln
            shade = rng.uniform(0.75, 1.25)
            col = _shade(color, shade)
            d.line([(bx, by), (ex, ey)], fill=(*col, 245), width=max(1, int(S * rng.uniform(0.012, 0.022))))
    # upper short needles
    for _i in range(16):
        t = rng.uniform(0, 1)
        bx = x0 + (x1 - x0) * t
        by = y0 + (y1 - y0) * t
        ang = -math.pi / 2 + rng.uniform(-0.8, 0.8)
        ln = S * rng.uniform(0.08, 0.16)
        d.line([(bx, by), (bx + math.cos(ang) * ln, by + math.sin(ang) * ln)],
               fill=(*_shade(color, rng.uniform(1.0, 1.3)), 240), width=max(1, int(S * 0.014)))
    if snow > 0:
        # soft snow pillows resting on the upper side of the spray, with a cool shaded underside
        ov = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        n_p = 5
        for i in range(n_p):
            t = (i + 0.5) / n_p + rng.uniform(-0.04, 0.04)
            bx = x0 + (x1 - x0) * t
            by = y0 + (y1 - y0) * t
            rw = S * rng.uniform(0.09, 0.13)
            rh = S * rng.uniform(0.035, 0.055) * (0.6 + 0.5 * snow)
            od.ellipse([bx - rw, by - rh * 1.9, bx + rw, by + rh * 0.5], fill=(214, 226, 238, 235))
            od.ellipse([bx - rw * 0.92, by - rh * 2.1, bx + rw * 0.8, by + rh * 0.1], fill=(246, 250, 253, 245))
        # small snow flecks caught in the needles
        for _i in range(int(6 * snow)):
            t = rng.uniform(0.05, 0.95)
            bx = x0 + (x1 - x0) * t + rng.uniform(-0.03, 0.03) * S
            by = y0 + S * rng.uniform(0.06, 0.22)
            rr = S * rng.uniform(0.012, 0.026)
            od.ellipse([bx - rr * 1.6, by - rr, bx + rr * 1.6, by + rr], fill=(240, 246, 251, 220))
        ov = ov.filter(ImageFilter.GaussianBlur(S * 0.006))
        im.alpha_composite(ov)
    return im.resize((size, size), Image.LANCZOS)


def pad_sprite(size: int, color: RGB, variant: int) -> Image.Image:
    """A flat, cloud-pruned bonsai foliage pad: dense cushion of short needle tufts, lit on top."""
    S = size * SS
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(variant * 15485863 + 11)
    cx, cy = S * 0.5, S * 0.52
    rx, ry = S * 0.46, S * 0.22
    # shadowed underside cushion
    d.ellipse([cx - rx, cy - ry * 0.7, cx + rx, cy + ry * 1.15], fill=(*_shade(color, 0.62), 255))
    # needle tufts arranged in a flattened ellipse, back-to-front
    tufts = []
    for _i in range(150):
        u = rng.uniform(-1, 1)
        v = rng.uniform(-1, 1)
        if u * u + v * v > 1.0:
            continue
        # scalloped top edge: small bumps
        tufts.append((u, v))
    tufts.sort(key=lambda t: t[1])
    for u, v in tufts:
        x = cx + u * rx * 0.97
        y = cy + v * ry * 0.95
        top = (1 - v) * 0.5  # 1 at top
        shade = 0.78 + 0.62 * top + rng.uniform(-0.08, 0.08)
        col = _shade(color, shade)
        ln = S * rng.uniform(0.07, 0.11)
        base_ang = -math.pi / 2 + u * 0.55 + rng.uniform(-0.25, 0.25)
        for k in range(5):
            a = base_ang + (k - 2) * 0.28
            d.line([(x, y + ln * 0.3), (x + math.cos(a) * ln, y + math.sin(a) * ln)],
                   fill=(*col, 255), width=max(1, int(S * 0.011)))
    # sunlit crown highlights
    for _i in range(26):
        u = rng.uniform(-0.85, 0.85)
        x = cx + u * rx
        y = cy - ry * (0.55 + 0.35 * math.sqrt(max(0.0, 1 - u * u))) + rng.uniform(-0.02, 0.04) * S
        ln = S * rng.uniform(0.04, 0.07)
        d.line([(x, y + ln * 0.4), (x + rng.uniform(-0.3, 0.3) * ln, y - ln)],
               fill=(*_shade(color, 1.45), 230), width=max(1, int(S * 0.010)))
    return im.resize((size, size), Image.LANCZOS)


class SpriteBank:
    """Paint a brush once and cache its rotations as they are used."""

    ANGLES = 24

    def __init__(self, sp: Species, unit: float, detail: float = 1.0) -> None:
        self.sp = sp
        self.unit = unit
        self.cache: dict[tuple, list[np.ndarray]] = {}
        self._partial: dict[tuple, tuple[Image.Image, dict[int, np.ndarray]]] = {}

    def _base_sprite(self, kind: str, size: int, variant: int) -> Image.Image:
        """Build only the requested variant. Each sprite owns its seeded generator."""
        sp = self.sp
        pal = sp.leaf_palette
        v = variant % (5 if kind in ("needle", "pad") else 6)
        if kind == "blossom":
            accent = hex_rgb(sp.leaf_accent[v % len(sp.leaf_accent)])
            return blossom_sprite(size, hex_rgb(pal[v % len(pal)]), accent, v)
        if kind == "needle":
            return needle_sprite(size, hex_rgb(pal[1 + v % (len(pal) - 1)]), v, snow=sp.snow)
        if kind == "pad":
            return pad_sprite(size, hex_rgb(pal[2 + v % (len(pal) - 2)]), v)
        leaf = {"leaf-cluster": sp.foliage, "willow": "willow"}[kind]
        return leaf_sprite(leaf, size, hex_rgb(pal[v % len(pal)]), v)

    def rotated(self, kind: str, size: int, variant: int, index: int) -> np.ndarray:
        """Return one of the evenly spaced orientations, wrapping full turns."""
        key = (kind, size, variant)
        index %= self.ANGLES
        if key in self.cache:
            return self.cache[key][index]
        if key not in self._partial:
            self._partial[key] = self._base_sprite(kind, size, variant), {}
        img, angles = self._partial[key]
        if index not in angles:
            a = 360.0 * index / self.ANGLES
            r = img.rotate(a, resample=Image.BICUBIC, expand=True)
            angles[index] = np.asarray(r, dtype=np.float32) / 255.0
            if len(angles) == self.ANGLES:
                self.cache[key] = [angles[i] for i in range(self.ANGLES)]
                del self._partial[key]
        return angles[index]

    def get(self, kind: str, size: int, variant: int) -> list[np.ndarray]:
        """Return all rotations in the original order for callers needing a full set."""
        key = (kind, size, variant)
        if key not in self.cache:
            for i in range(self.ANGLES):
                self.rotated(kind, size, variant, i)
        return self.cache[key]


def blit(dst: np.ndarray, sprite: np.ndarray, cx: float, cy: float, tint: np.ndarray | None = None,
         alpha: float = 1.0) -> None:
    """Alpha-composite an RGBA sprite centred at (cx, cy) onto float RGB ``dst``."""
    h, w = sprite.shape[:2]
    x0 = int(round(cx - w / 2))
    y0 = int(round(cy - h / 2))
    H, W = dst.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + w), min(H, y0 + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    s = sprite[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    a = s[..., 3:4] * alpha
    col = s[..., :3] if tint is None else s[..., :3] * tint
    region = dst[dy0:dy1, dx0:dx1]
    region *= 1.0 - a
    region += col * a
