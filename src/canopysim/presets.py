"""Species and seasonal preset definitions for canopysim."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

RGB = tuple[int, int, int]


def hex_rgb(value: str) -> RGB:
    value = value.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


@dataclass(frozen=True)
class SceneStyle:
    """Background, ground and lighting palette for a preset."""

    sky: tuple[tuple[float, str], ...]
    sun: tuple[float, float]
    sun_color: str
    sun_glow: float
    haze: str
    ground: tuple[str, str]
    horizon: float = 0.80
    clouds: float = 0.35
    cloud_color: str = "#ffffff"
    hills: tuple[str, ...] = ()
    water: bool = False
    stars: bool = False
    vignette: float = 0.28
    exposure: float = 1.0


@dataclass(frozen=True)
class Species:
    key: str
    title: str
    latin: str
    caption: str
    habit: str  # broadleaf | weeping | conifer | willow | bonsai
    foliage: str  # blossom | oak | maple | pine | willow
    particles: str
    particle_count: int
    bark: tuple[str, str, str]  # shadow, mid, lit
    leaf_palette: tuple[str, ...]
    leaf_accent: tuple[str, ...]
    scene: SceneStyle
    trunk_height: float = 0.30
    trunk_radius: float = 0.020
    lean: float = 0.0
    depth: int = 6
    spread: float = 0.55
    length_ratio: float = 0.74
    radius_ratio: float = 0.66
    curve: float = 0.25
    droop: float = 0.0
    leaf_size: float = 0.020
    cluster: int = 26
    canopy_fill: float = 0.6
    wind_flex: float = 1.0
    flutter: float = 1.0
    snow: float = 0.0
    default_seed: int = 7
    extras: dict = field(default_factory=dict)


_SAKURA = Species(
    key="sakura-breeze",
    title="Sakura Breeze",
    latin="Prunus pendula",
    caption="Weeping cherry in spring wind, petals adrift",
    habit="weeping",
    foliage="blossom",
    particles="petals",
    particle_count=110,
    bark=("#2a1d1c", "#4a3431", "#7a5a50"),
    leaf_palette=("#f9d6e0", "#f6c3d3", "#fbe6ec", "#f2aec4", "#fff3f6"),
    leaf_accent=("#e98aa8", "#d96f93"),
    scene=SceneStyle(
        sky=((0.0, "#8fb9de"), (0.45, "#c6dcef"), (0.8, "#f3e3e8"), (1.0, "#f8ece9")),
        sun=(0.80, 0.16),
        sun_color="#fff4e6",
        sun_glow=0.55,
        haze="#f6e6ea",
        ground=("#8aa36a", "#4f6a3e"),
        horizon=0.82,
        clouds=0.45,
        hills=("#b9c6d6", "#9fb0a4"),
    ),
    trunk_height=0.27,
    trunk_radius=0.021,
    depth=6,
    spread=0.62,
    leaf_size=0.017,
    cluster=22,
    wind_flex=1.05,
    flutter=1.1,
    default_seed=11,
)

_OAK = Species(
    key="summer-oak",
    title="Summer Oak",
    latin="Quercus robur",
    caption="Ancient broad oak canopy in dappled golden light",
    habit="broadleaf",
    foliage="oak",
    particles="leaves",
    particle_count=14,
    bark=("#241c15", "#4a3a2b", "#7d6850"),
    leaf_palette=("#1f3d1c", "#2f5524", "#3f6b2a", "#557f31", "#6f9638"),
    leaf_accent=("#a9bf52", "#d8cc6a"),
    scene=SceneStyle(
        sky=((0.0, "#5f9fd0"), (0.5, "#a9cbe0"), (0.82, "#f1dfa8"), (1.0, "#f6e7bb")),
        sun=(0.22, 0.13),
        sun_color="#fff1c2",
        sun_glow=0.85,
        haze="#efe3b8",
        ground=("#7f9448", "#3f5226"),
        horizon=0.80,
        clouds=0.35,
        hills=("#8ea58a", "#6f8a63"),
    ),
    trunk_height=0.30,
    trunk_radius=0.034,
    depth=6,
    spread=0.70,
    leaf_size=0.021,
    cluster=30,
    canopy_fill=0.85,
    wind_flex=0.8,
    default_seed=5,
)

_MAPLE = Species(
    key="autumn-maple",
    title="Autumn Maple",
    latin="Acer palmatum",
    caption="Crimson and amber Japanese maple shedding in gusts",
    habit="broadleaf",
    foliage="maple",
    particles="maple",
    particle_count=80,
    bark=("#2b2523", "#4f4440", "#7d706a"),
    leaf_palette=("#8e1420", "#b3201f", "#cc3a1c", "#dd5a1c", "#e8812a", "#f0a93b"),
    leaf_accent=("#f6c453", "#ffdf7a"),
    scene=SceneStyle(
        sky=((0.0, "#7f96b8"), (0.45, "#c3c3c8"), (0.8, "#efd3ad"), (1.0, "#f4dfbf")),
        sun=(0.74, 0.20),
        sun_color="#ffe2b0",
        sun_glow=0.7,
        haze="#ecd3b4",
        ground=("#8a6a3a", "#4a3620"),
        horizon=0.81,
        clouds=0.3,
        hills=("#a89aa0", "#8b7d78"),
    ),
    trunk_height=0.26,
    trunk_radius=0.020,
    depth=6,
    spread=0.66,
    leaf_size=0.024,
    cluster=24,
    canopy_fill=0.6,
    wind_flex=1.0,
    flutter=1.2,
    default_seed=23,
)

_PINE = Species(
    key="winter-pine",
    title="Winter Pine",
    latin="Cedrus deodara",
    caption="Snow-dusted alpine cedar in crisp mountain wind",
    habit="conifer",
    foliage="pine",
    particles="snow",
    particle_count=170,
    bark=("#1e1814", "#3b2e26", "#5f4c3e"),
    leaf_palette=("#122a24", "#1b3b30", "#26493a", "#315743", "#3e6650"),
    leaf_accent=("#e9f0f6", "#ffffff"),
    scene=SceneStyle(
        sky=((0.0, "#6f8fb5"), (0.5, "#a9c1d8"), (0.85, "#dfe8ef"), (1.0, "#eef2f5")),
        sun=(0.30, 0.14),
        sun_color="#fbfdff",
        sun_glow=0.6,
        haze="#e3ebf1",
        ground=("#e8eef3", "#c3d0dc"),
        horizon=0.80,
        clouds=0.4,
        hills=("#b9c9da", "#9db1c6"),
    ),
    trunk_height=0.70,
    trunk_radius=0.020,
    depth=4,
    leaf_size=0.020,
    cluster=20,
    wind_flex=0.7,
    flutter=0.6,
    snow=0.85,
    default_seed=3,
)

_WILLOW = Species(
    key="weeping-willow",
    title="Weeping Willow",
    latin="Salix babylonica",
    caption="Long pendulous fronds rippling softly over water",
    habit="willow",
    foliage="willow",
    particles="willow",
    particle_count=30,
    bark=("#26211a", "#4a4030", "#75664c"),
    leaf_palette=("#5f7d2c", "#76943a", "#8aa947", "#a3bd57", "#bdd06e"),
    leaf_accent=("#d9e08a", "#eef0b0"),
    scene=SceneStyle(
        sky=((0.0, "#86b3cf"), (0.5, "#bcd6e0"), (0.85, "#e8ead6"), (1.0, "#eeecd4")),
        sun=(0.68, 0.12),
        sun_color="#fff8dc",
        sun_glow=0.6,
        haze="#e6ead6",
        ground=("#6f8a48", "#3e5429"),
        horizon=0.70,
        clouds=0.35,
        hills=("#9fb6a8", "#87a08c"),
        water=True,
    ),
    trunk_height=0.34,
    trunk_radius=0.030,
    depth=5,
    leaf_size=0.016,
    cluster=18,
    wind_flex=1.15,
    flutter=1.0,
    default_seed=17,
)

_BONSAI = Species(
    key="bonsai-windswept",
    title="Bonsai Windswept",
    latin="Pinus thunbergii",
    caption="Sculptural windswept cliffside pine in silhouette",
    habit="bonsai",
    foliage="pine",
    particles="needles",
    particle_count=22,
    bark=("#1a120e", "#3a2a20", "#6b503c"),
    leaf_palette=("#0f241c", "#173427", "#1f4231", "#2a523c", "#376349"),
    leaf_accent=("#8fb08a", "#c8d8b0"),
    scene=SceneStyle(
        sky=((0.0, "#1d2440"), (0.4, "#4a3f5e"), (0.68, "#b4604a"), (0.86, "#f0a35a"), (1.0, "#f8c77a")),
        sun=(0.62, 0.70),
        sun_color="#ffd08a",
        sun_glow=1.0,
        haze="#e39a62",
        ground=("#2a2230", "#120f18"),
        horizon=0.80,
        clouds=0.35,
        cloud_color="#f3b98a",
        hills=("#3a3248", "#26202f"),
        stars=True,
        vignette=0.42,
    ),
    trunk_height=0.34,
    trunk_radius=0.036,
    lean=0.55,
    depth=5,
    leaf_size=0.016,
    cluster=24,
    wind_flex=1.1,
    flutter=0.7,
    default_seed=9,
)

PRESETS: dict[str, Species] = {s.key: s for s in (_SAKURA, _OAK, _MAPLE, _PINE, _WILLOW, _BONSAI)}
PRESET_NAMES: tuple[str, ...] = tuple(PRESETS)

LIGHTING_MODES: tuple[str, ...] = ("preset", "dawn", "day", "golden", "dusk", "moonlit")

_LIGHTING: dict[str, dict] = {
    "dawn": dict(
        sky=((0.0, "#6f86b8"), (0.5, "#c9a9c4"), (0.82, "#f6cbb6"), (1.0, "#fbdfc8")),
        sun_color="#ffe0cc",
        haze="#f2cfc6",
        sun_glow=0.6,
    ),
    "day": dict(
        sky=((0.0, "#4f93cf"), (0.55, "#9cc4e4"), (0.85, "#d6e7f0"), (1.0, "#e6f0f4")),
        sun_color="#ffffff",
        haze="#dbe8ef",
        sun_glow=0.5,
    ),
    "golden": dict(
        sky=((0.0, "#6d93b8"), (0.5, "#c9bfa0"), (0.82, "#f5cf86"), (1.0, "#f9dda0")),
        sun_color="#ffe6a8",
        haze="#f3d9a0",
        sun_glow=0.95,
    ),
    "dusk": dict(
        sky=((0.0, "#222a4a"), (0.42, "#5a4568"), (0.7, "#c06a55"), (0.88, "#f0a060"), (1.0, "#f7c27e")),
        sun_color="#ffd090",
        haze="#e29a68",
        sun_glow=1.0,
    ),
    "moonlit": dict(
        sky=((0.0, "#070c1c"), (0.5, "#14203c"), (0.85, "#26365a"), (1.0, "#31426a")),
        sun_color="#dfe8ff",
        haze="#2c3a5e",
        sun_glow=0.7,
        stars=True,
        exposure=0.72,
    ),
}


def get_species(name: str) -> Species:
    key = name.strip().lower().replace("_", "-")
    if key not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {', '.join(PRESET_NAMES)}")
    return PRESETS[key]


def with_lighting(species: Species, lighting: str) -> Species:
    """Return a copy of ``species`` with an alternate lighting palette."""
    mode = (lighting or "preset").strip().lower()
    if mode not in LIGHTING_MODES:
        raise ValueError(f"unknown lighting {lighting!r}; choose from {', '.join(LIGHTING_MODES)}")
    if mode == "preset":
        return species
    scene = replace(species.scene, **_LIGHTING[mode])
    return replace(species, scene=scene)
