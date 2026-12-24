# canopysim

**Procedural botanical tree & foliage wind-sway engine**: organic recursive branching with tapered, cylindrically shaded bark, layered painterly foliage with depth sorting and directional sunlight, hierarchical spring-damper wind physics, drifting petals / leaves / snow, six seasonal species presets, PNG / GIF / MP4 export, and a local dark-mode Web UI (`canopysim studio`). Pure CPU Python (NumPy + Pillow + ffmpeg).

![canopysim demo: weeping cherry swaying in spring wind with drifting petals](docs/demo.gif)

---

## Six Botanical & Seasonal Presets

![canopysim proof sheet showing all six species presets](docs/proof-sheet.png)

| # | Preset | Species | Look |
| --- | --- | --- | --- |
| 01 | `sakura-breeze` | *Prunus pendula* | Weeping cherry: arching limbs, dark branches showing through layered blossoms, pink petals drifting on the breeze |
| 02 | `summer-oak` | *Quercus robur* | Broad ancient oak with a dense, lobed canopy and dappled golden sunlight |
| 03 | `autumn-maple` | *Acer palmatum* | Tiered Japanese maple in crimson and amber, shedding leaves in autumn gusts |
| 04 | `winter-pine` | *Cedrus deodara* | Snow-dusted alpine cedar with tiered needle sprays, soft snow pillows and falling snow |
| 05 | `weeping-willow` | *Salix babylonica* | Long pendulous fronds rippling over still water |
| 06 | `bonsai-windswept` | *Pinus thunbergii* | Sculptural fukinagashi pine on a cliff ledge, cloud-pruned pads swept downwind against a sunset |

---

## How it works

- **Skeleton**: recursive branching with species-specific habits (broadleaf, weeping, conifer, willow, bonsai), natural taper, root flare, knot curvature and wobble. Each skeleton is fitted to a composition box so every seed frames well.
- **Bark**: supersampled tapered polygons with a smooth cylindrical light gradient, thin rim light, lengthwise fissures on thick limbs and rounded caps.
- **Foliage**: pre-rendered sprites (five-petal blossom clusters, oak / maple / willow leaves, cedar needle sprays, cloud-pruned bonsai pads) placed in clusters on branch anchors, depth-sorted into back and front layers, shaded by depth, height in the canopy and facing toward the sun.
- **Wind**: every branch is a rotational spring-damper driven by a periodic turbulent gust signal. The trunk bends slightly, limbs lag in phase behind their parents, twigs and leaf clusters flutter, and willow / sakura strands swing freely. Because the driving signal is periodic and the solver is warmed up over whole loops, animations loop seamlessly.
- **Particles**: drifting cherry petals, falling maple / oak leaves, snowflakes or wind-blown needles, split into background and foreground layers.
- **Scenes**: procedural sky gradients, sun glow, clouds, hills, ground, water and cliff, plus contact shadows, vignette and a gentle filmic curve.

---

## Install

```bash
pip install git+https://github.com/proofgauge/canopysim
# GIF / MP4 export needs ffmpeg on PATH
```

## Quickstart

```bash
canopysim render -p sakura-breeze -o sakura.png
canopysim render -p autumn-maple --wind 1.6 --gustiness 0.7 --duration 4 -o maple.mp4
canopysim render -p winter-pine --lighting moonlit -o pine.gif
canopysim sheet -o proof-sheet.png
canopysim studio
```

## CLI reference

```
canopysim render [options]   render a still (PNG) or animation (GIF/MP4)
canopysim sheet  [options]   render the 6-preset botanical showcase proof sheet
canopysim presets            list species presets
canopysim studio [options]   launch the local studio Web UI
```

| Option | Default | Description |
| --- | --- | --- |
| `-p, --preset` | `sakura-breeze` | one of the six presets |
| `--seed` | preset seed | random seed |
| `--wind` | `1.0` | wind strength, 0..3 |
| `--gustiness` | `0.5` | gust turbulence, 0..1 |
| `--lighting` | `preset` | `preset`, `dawn`, `day`, `golden`, `dusk`, `moonlit` |
| `--depth` | preset | branching depth, 2..8 |
| `--density` | `1.0` | foliage density, 0.2..2 |
| `--no-particles` | off | disable drifting petals / leaves / snow |
| `--duration` | `4.0` | animation length in seconds |
| `--fps` | `24` | frames per second |
| `-r, --resolution` | `960x720` | `WIDTHxHEIGHT` |
| `-o, --output` | `canopysim.png` | `.png`, `.gif` or `.mp4` |
| `--time` | `0.6` | still position within the loop, 0..1 |

`sheet` options: `-o/--output`, `--tile WIDTHxHEIGHT`, `--seed`. `studio` options: `--host`, `--port`, `--no-browser`.

## Python API

```python
from canopysim import RenderSpec, render_still, render_to_file, iter_frames

spec = RenderSpec(preset="weeping-willow", seed=17, wind=1.2, gustiness=0.4,
                  lighting="golden", width=960, height=720, duration=4, fps=24)

still = render_still(spec, t=0.3)          # float32 RGB array, HxWx3
render_to_file(spec, "willow.mp4")         # PNG / GIF / MP4 by extension

for frame in iter_frames(spec):           # stream frames yourself
    ...
```

## canopysim studio

```bash
canopysim studio --port 8765
```

Opens a local dark-mode page (stdlib `http.server`, no extra dependencies) with a species picker, lighting / season selector, wind, gustiness, seed, branching-depth and foliage-density sliders, a particle toggle, a live looping preview, and PNG / GIF / MP4 export at several sizes including vertical 9:16.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT © 2026 proofgauge
