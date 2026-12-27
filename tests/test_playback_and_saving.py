"""Playback rounding, the Studio selection and safe file replacement."""

import io
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from canopysim import RenderSpec, cli, render, sheet, studio


@pytest.mark.parametrize(("seconds", "fps", "expected"), [
    (0.2, 1, 1), (0.54, 7.5, 4), (0.7, 45, 32), (1.09, 50, 54), (1.5, 15, 22), (2.5, 15, 38),
])
def test_frame_count_uses_decimal_ties_to_even(seconds, fps, expected):
    assert RenderSpec(duration=seconds, fps=fps).frame_count() == expected


@pytest.mark.parametrize(("midpoint", "index"), [(0.01, 1), (0.29, 15), (0.57, 29), (0.99, 0)])
def test_phase_midpoint_ties_advance_and_wrap(midpoint, index):
    assert render.phase_index(math.nextafter(midpoint, 0), 50) == (index - 1) % 50
    assert render.phase_index(midpoint, 50) == index
    assert render.phase_index(math.nextafter(midpoint, 1), 50) == index


def test_cli_midpoint_png_matches_the_next_studio_frame(tmp_path):
    target = tmp_path / "still.png"
    assert cli.main(["render", "-p", "summer-oak", "-r", "96x64", "--wind", "3", "--depth", "2",
                     "--density", ".2", "--duration", "1", "--fps", "50", "--time", ".29",
                     "-o", str(target)]) == 0
    query = "preset=summer-oak&w=96&h=64&pw=96&wind=3&depth=2&density=.2&duration=1&fps=50"
    with Image.open(target) as saved, Image.open(io.BytesIO(studio.preview_png(query + "&u=.30"))) as preview:
        assert saved.size == preview.size == (96, 64)
        assert saved.tobytes() == preview.tobytes()


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs FFmpeg tools")
def test_saved_mp4_uses_decimal_count_in_percent_folder(tmp_path, monkeypatch):
    # Exercise the real clock, CLI and encoder with a cheap synthetic raster.
    times = []

    def sample(scene, motion, t):
        times.append(t)
        return np.full((scene.h, scene.w, 3), len(times), dtype=np.uint8)

    monkeypatch.setattr(render, "render_frame", sample)
    target = tmp_path / "100% complete" / "test.mp4"
    assert cli.main(["render", "-p", "summer-oak", "-r", "97x65", "--depth", "2", "--wind", "0",
                     "--duration", ".7", "--fps", "45", "-o", str(target)]) == 0
    stream = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,nb_frames,duration", "-of", "json", str(target),
    ]))["streams"][0]
    assert (stream["width"], stream["height"]) == (98, 66)
    assert len(times) == int(stream["nb_frames"]) == 32
    assert times[-1] == pytest.approx(0.7 * 31 / 32)
    assert float(stream["duration"]) == pytest.approx(32 / 45, abs=1e-6)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_single_frame_gif_in_percent_folder(tmp_path):
    target = tmp_path / "100% complete" / "short.gif"
    render.save_animation([np.zeros((65, 97, 3), dtype=np.uint8)], target, fps=6)
    with Image.open(target) as saved:
        assert saved.size == (97, 65)
        assert saved.n_frames == 1
        assert saved.info["duration"] == 170


def test_sheet_checks_dimensions_before_allocating(monkeypatch):
    monkeypatch.setattr(Image, "new", lambda *a, **kw: pytest.fail("allocated a canvas"))
    with pytest.raises(ValueError, match="resolution"):
        sheet.render_sheet(tile_width=4097)


def test_sheet_preserves_hard_link_and_rejects_symlink(tmp_path, monkeypatch):
    original = tmp_path / "original.png"
    original.write_bytes(b"existing")
    link = tmp_path / "link.png"
    alias = tmp_path / "alias.png"
    link.symlink_to(original)
    alias.hardlink_to(original)
    monkeypatch.setattr(sheet, "render_sheet", lambda: Image.new("RGB", (64, 64)))
    with pytest.raises(ValueError, match="regular file"):
        sheet.save_sheet(link)
    assert link.is_symlink()
    assert sheet.save_sheet(alias) == alias
    with Image.open(alias) as saved:
        assert saved.size == (64, 64)
    assert original.read_bytes() == b"existing"


def test_sheet_preserves_existing_file_when_save_fails(tmp_path, monkeypatch):
    target = tmp_path / "sheet.png"
    target.write_bytes(b"prior sheet")

    class FailingSheet:
        def save(self, path):
            Path(path).write_bytes(b"partial")
            raise OSError("out of space")

    monkeypatch.setattr(sheet, "render_sheet", FailingSheet)
    with pytest.raises(OSError, match="out of space"):
        sheet.save_sheet(target)
    assert target.read_bytes() == b"prior sheet"
    assert list(tmp_path.iterdir()) == [target]


def test_symlink_created_during_render_is_preserved(tmp_path):
    original = tmp_path / "original.png"
    original.write_bytes(b"existing")
    target = tmp_path / "target.png"

    def stream():
        target.symlink_to(original)
        yield np.zeros((4, 4, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="regular file"):
        render.save_animation(stream(), target, 12)
    assert target.is_symlink()
    assert original.read_bytes() == b"existing"


def test_relative_target_is_bound_before_stream_changes_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "input"
    other.mkdir()
    original = other / "thumbnail.png"
    original.write_bytes(b"old input")

    def stream():
        monkeypatch.chdir(other)
        yield np.zeros((4, 4, 3), dtype=np.uint8)

    render.save_animation(stream(), "thumbnail.png", 12)
    assert original.read_bytes() == b"old input"
    with Image.open(tmp_path / "thumbnail.png") as saved:
        assert saved.size == (4, 4)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js for the Studio handlers")
def test_studio_selection_waits_for_current_frame_and_recovers():
    # No network or browser. Queue local responses so pause and input edits can interrupt them.
    script = studio.studio_html().split("<script>")[1].split("</script>")[0]
    controls = r"""
const assert = require("node:assert/strict");
const timers = new Map(), nodes = {}, requests = [], exportsSent = [];
let serial = 0;
function node(id) {
  return {id, dataset:{}, classList:{toggle(){}, add(){}}, src:"",
    value:({wind:"1", gustiness:"0.5", density:"1", lighting:"preset",
            seed:"1", duration:"4", size:"96x64"})[id] || "",
    checked: id==="particles" || id==="depthPreset",
    checkValidity() { return Number.isInteger(+this.value); },
    addEventListener(k,f) { this["on"+k] = f; },
    click(){}, appendChild(){}, removeAttribute(k) { delete this[k]; }};
}
const get = id => nodes[id] ??= node(id);
const buttons = ["png","mp4","gif"].map(ext => ({dataset:{export:ext}}));
const context = {
  document:{getElementById:get, createElement:node, querySelectorAll:q =>
    q==="input, select" ? ["seed","duration","position"].map(get) : q==="[data-export]" ? buttons : []},
  URLSearchParams, URL:{createObjectURL:()=>"blob:" + ++serial, revokeObjectURL(){}},
  Image:class {async decode(){}},
  setTimeout(fn, ms) { timers.set(fn, ms); return fn; },
  clearTimeout(fn) { timers.delete(fn); },
  async fetch(url) {
    if (url === "/api/meta") return {ok:true,json:async()=>({presets:[],lighting:[],ffmpeg:true})};
    const params = Object.fromEntries(new URLSearchParams(url.split("?")[1]));
    if (url.includes("export.")) {
      exportsSent.push(params);
      return {ok:true,blob:async()=>({})};
    }
    return new Promise(resolve => requests.push(ok => resolve({
      ok,blob:async()=>({}),text:async()=>"offline"
    })));
  }
};
const settle = () => new Promise(setImmediate);
async function finish(ok=true) { requests.shift()(ok); await settle(); }
function edit(id,value) { get(id).value=value; get(id).oninput(); }
(async()=>{
  require("node:vm").runInNewContext(require("node:fs").readFileSync(0,"utf8"), context);
  await settle();
  await finish();
  const original=get("preview").src;
  const next=[...timers.keys()].find(f=>timers.get(f)<1000);
  timers.delete(next);
  next();
  get("play").onclick();
  await finish();
  assert.equal(get("preview").src, original);
  await buttons[0].onclick();
  assert.equal(exportsSent[0].u, "0");

  edit("position","13");
  await finish();
  get("still").onclick();
  await finish();
  await buttons[0].onclick();
  assert.equal(exportsSent[1].u, "0.25");
  assert.equal(exportsSent[1].pw, undefined);

  edit("seed","2");
  edit("seed","7");
  await finish();
  assert.ok(buttons.every(b=>b.disabled));
  await finish(false);
  assert.ok(!get("preview").src);
  await buttons[0].onclick();
  assert.equal(exportsSent.length,2);
  get("still").onclick();
  await finish();
  await buttons[0].onclick();
  assert.equal(exportsSent[2].seed,"7");
  assert.equal(exportsSent[2].u,"0.25");

  edit("duration","1.5");
  await finish();
  assert.equal(get("position").max,18);
  assert.equal(get("position").value,6);
  assert.match(get("timing").textContent,/22 frames at 15 fps \(1.47 s\)/);
  for (const button of buttons) await button.onclick();
  assert.deepEqual(exportsSent.slice(-3).map(e=>e.fps),["12","24","15"]);
  assert.equal(+exportsSent[3].u,5/18);
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
    subprocess.run(["node", "-e", controls], input=script, text=True, check=True, timeout=30)
