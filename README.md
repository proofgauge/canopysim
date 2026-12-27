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
- **Wind**: every branch is a rotational spring-damper driven by a periodic turbulent gust signal. The trunk bends slightly, limbs lag in phase behind their parents, twigs and leaf clusters flutter, and willow / sakura strands swing freely. The solver warms up over whole periods, then interpolates fixed integration steps at the requested phases.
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

## Matching a still to an animation

The loop has `N = max(1, round(duration * fps))` samples. `spec.frame_count()`
multiplies the decimal values and rounds a half-frame tie to the even count.
For example, 0.70 seconds at 45 fps gives 31.5 samples, so the saved MP4 has
32 frames and lasts about 0.711111 seconds.

Zero-based frame `i` uses phase `i/N` for the wind, branch angles, foliage
flutter and particle drift. A still snaps to the nearest sample on the
circular timeline and moves forward at an exact midpoint. With 50 frames,
`--time 0.29` selects index 15. Phases 0 and 1 select the same first frame.
Playback duration is `N/fps` before GIF centisecond quantisation. Simulation
time spans the full requested wind period even when playback time differs.

```python
import numpy as np
from canopysim import RenderSpec, iter_frames, render_still

spec = RenderSpec(preset="summer-oak", width=128, height=96, duration=0.54, fps=6)
frames = list(iter_frames(spec))  # three small frames for this check
np.testing.assert_array_equal(render_still(spec, 2 / 3), frames[2])
np.testing.assert_array_equal(render_still(spec, 1), frames[0])
```

The original implementation advanced wind before frame zero, sampled particles on a separate clock and selected stills using `N-1`. With the parameters above the third-frame comparison differed in 14,112 RGB components in a local reference run. Both comparisons now agree exactly.

The spring model uses signed quadratic drag, semi-implicit integration at intervals up to 4 ms and a default warm-up of at least three loops and six simulated seconds. This is a visual approximation. The solver does not certify exact periodic equilibrium. Exposed roots stay anchored and zero wind stops foliage flutter. Disable particles as well for a motionless scene.

Animation export consumes one RGB frame at a time. Temporary PNG files
require disk space beside the destination. Stills, animations and proof
sheets replace the requested file only after a successful write. The output
itself cannot be a symbolic link. Replacing a hard link keeps the data at
its other names intact. `save_animation` binds relative destinations before
reading the first frame, even if the frame generator later changes the
working directory. Folder names can contain a literal `%`.
For odd MP4 dimensions, H.264 adds a padding pixel at the right or bottom
as needed.

## canopysim studio

```bash
canopysim studio --port 8765
```

Opens a local dark-mode page (stdlib `http.server`, no extra dependencies) with a species picker, lighting / season selector, wind, gustiness, seed, branching-depth and foliage-density sliders, a particle toggle, a live looping preview, and PNG / GIF / MP4 export at several sizes including vertical 9:16.

Pause or drag **Preview frame** to select a still. The slider starts at 1.
Frame 13 in a four-second loop uses phase `12/48 = 0.25`. **Refresh still**
retries the selected frame. Export waits for a valid preview of the current
settings. A late playback frame cannot move the selection after pausing.
Changing the duration snaps the selection to the nearest phase of the new loop.

The preview and PNG share a 12 fps timeline. Live preview speed depends on
the CPU. GIF and MP4 sample a complete cycle at 15 and 24 fps respectively.
Studio shows the resulting counts and playback times. For a 1.5-second
request, the GIF contains 22 frames spanning 1.47 seconds and the MP4
contains 36 frames spanning 1.5 seconds. Different output sizes can change
rasterisation details, and GIF players may impose a minimum frame delay.

### Verify a short clip

With the development dependencies installed, run these commands from the
repository root. FFmpeg and ffprobe enable the encoded-file checks. Node.js
enables the simulated pause, retry and late-response checks.

```sh
python -m pytest -q tests/test_playback_and_saving.py
canopysim render -p summer-oak --depth 2 --density 0.2 -r 97x65 --duration 0.7 --fps 45 -o short.mp4
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames,duration short.mp4
```

Expect 98×66 pixels, 32 frames and about 0.711111 seconds.

## Working with long loops

Use `iter_frames(spec)` for sequential export and `render_still(spec, t)` for a
single frame. Both stream branch motion. When working directly with a scene,
`scene.solver.iter_motion(frames, fps, start=0)` yields one snapshot at a time.
`scene.solver.motion_at(frames, fps, index)` integrates to a single zero-based
index. The existing `simulate` API intentionally returns the full list.

Studio caches up to two scenes. When motion vectors alone exceed 8 MiB
per scene it calculates the requested phase on demand. Scrubbing such a
loop can take longer because wind integration still starts at the beginning.
Exports use temporary PNG files and need space for the sequence.
`save_animation` accepts same-size RGB arrays of normalized floats or uint8.
Run `python -m pytest -q tests/test_streaming.py` for the streaming and
file preservation checks.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT © 2026 proofgauge

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `canopysim studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
It also uses a depth-two tree in portrait mode to pause playback during a request, check recovery from a failed
preview and verify the selected time and the downloaded PNG dimensions.
Set `STUDIO_BROWSER` to `webkit` or `firefox` to use another installed browser.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

### Rendering many leaves on a CPU

Bark strips reuse their shared edges. Leaves share lighting calculations
within each layer. A cold sprite cache draws only the requested brush
variant. The renderer builds each of its 24 angles on first use, then
reuses that orientation across frames. The seed, depth ordering,
lighting model and available variants remain the same. A small viewport
can still contain thousands of leaves.

```sh
python -m pytest -q tests/test_render_work.py
```

These checks cover the number of brush builds, lighting values and
overlapping bark edges. Performance also depends on foliage density,
frame size and reuse of the sprite cache.
