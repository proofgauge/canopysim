"""canopysim - procedural botanical tree & foliage wind-sway engine."""

from canopysim.presets import LIGHTING_MODES, PRESET_NAMES, PRESETS, Species, get_species
from canopysim.render import RenderSpec, iter_frames, render_frame, render_still, render_to_file
from canopysim.tree import Tree, build_tree

__version__ = "1.0.0"

__all__ = [
    "LIGHTING_MODES",
    "PRESETS",
    "PRESET_NAMES",
    "RenderSpec",
    "Species",
    "Tree",
    "__version__",
    "build_tree",
    "get_species",
    "iter_frames",
    "render_frame",
    "render_still",
    "render_to_file",
]
