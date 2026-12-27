"""Command-line interface for canopysim."""

from __future__ import annotations

import argparse
import sys

from canopysim import __version__
from canopysim.presets import LIGHTING_MODES, PRESET_NAMES
from canopysim.render import RenderSpec, parse_resolution, render_to_file


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-p", "--preset", default="sakura-breeze", choices=PRESET_NAMES, help="species preset")
    p.add_argument("--seed", type=int, default=None, help="random seed (default: preset seed)")
    p.add_argument("--wind", type=float, default=1.0, help="wind strength, 0..3 (default 1.0)")
    p.add_argument("--gustiness", type=float, default=0.5, help="gust turbulence, 0..1 (default 0.5)")
    p.add_argument("--lighting", default="preset", choices=LIGHTING_MODES, help="season / lighting override")
    p.add_argument("--depth", type=int, default=None, help="branching depth, 2..8 (default: preset)")
    p.add_argument("--density", type=float, default=1.0, help="foliage density, 0.2..2 (default 1.0)")
    p.add_argument("--no-particles", action="store_true", help="disable drifting petals / leaves / snow")
    p.add_argument("--duration", type=float, default=4.0, help="animation length in seconds")
    p.add_argument("--fps", type=float, default=24.0, help="frames per second")
    p.add_argument("-r", "--resolution", default="960x720", help="WIDTHxHEIGHT (default 960x720)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="canopysim",
        description="Procedural botanical tree & foliage wind-sway engine.",
    )
    parser.add_argument("--version", action="version", version=f"canopysim {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("render", help="render a still (PNG) or animation (GIF/MP4)")
    _add_common(r)
    r.add_argument("-o", "--output", default="canopysim.png", help="output .png, .gif or .mp4")
    r.add_argument("--time", type=float, default=0.6, help="still position within the loop, 0..1")

    s = sub.add_parser("sheet", help="render the 6-preset botanical showcase proof sheet")
    s.add_argument("-o", "--output", default="proof-sheet.png", help="output PNG path")
    s.add_argument("--tile", default="480x640", help="tile size WIDTHxHEIGHT")
    s.add_argument("--seed", type=int, default=None, help="override seed for every preset")

    sub.add_parser("presets", help="list species presets")

    st = sub.add_parser("studio", help="launch the local dark-mode studio Web UI")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    return parser


def spec_from_args(a: argparse.Namespace) -> RenderSpec:
    w, h = parse_resolution(a.resolution)
    return RenderSpec(
        preset=a.preset,
        seed=a.seed,
        wind=a.wind,
        gustiness=a.gustiness,
        lighting=a.lighting,
        depth=a.depth,
        duration=a.duration,
        fps=a.fps,
        width=w,
        height=h,
        particles=not a.no_particles,
        foliage_density=a.density,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        if a.command == "render":
            spec = spec_from_args(a)
            spec.validate()
            out = render_to_file(spec, a.output, still_t=a.time)
            print(f"wrote {out}")
        elif a.command == "sheet":
            from canopysim.sheet import save_sheet

            tw, th = parse_resolution(a.tile)
            out = save_sheet(a.output, tile_width=tw, tile_height=th, seed=a.seed)
            print(f"wrote {out}")
        elif a.command == "presets":
            from canopysim.presets import get_species

            for key in PRESET_NAMES:
                sp = get_species(key)
                print(f"{key:<18} {sp.title:<20} {sp.latin:<20} {sp.caption}")
        elif a.command == "studio":
            from canopysim.studio import launch_studio

            launch_studio(a.host, a.port, open_browser=not a.no_browser)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"canopysim: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
