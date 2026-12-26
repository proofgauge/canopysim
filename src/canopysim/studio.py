"""Local dark-mode Web UI for canopysim (canopysim studio)."""

from __future__ import annotations

import io
import json
import math
import tempfile
import threading
import webbrowser
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from canopysim.presets import LIGHTING_MODES, PRESET_NAMES, get_species
from canopysim.render import (
    RenderSpec,
    Scene,
    ffmpeg_available,
    loop_frame,
    phase_index,
    render_frame,
    render_to_file,
    to_uint8,
)

_SCENE_CACHE: OrderedDict[tuple, tuple[Scene, list | None]] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_SIZE = 2
_MAX_MOTION_BYTES = 8 * 1024**2
_RENDER_LOCK = threading.Lock()


def studio_html() -> str:
    return resources.files("canopysim").joinpath("studio.html").read_text(encoding="utf-8")


def _f(q: dict[str, list[str]], key: str, default: float) -> float:
    value = float(q[key][0]) if key in q and q[key][0] != "" else default
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def spec_from_query(query: str, width: int | None = None) -> RenderSpec:
    q = parse_qs(query, keep_blank_values=True)
    preset = q.get("preset", ["sakura-breeze"])[0]
    if preset not in PRESET_NAMES:
        raise ValueError(f"unknown preset {preset!r}")
    lighting = q.get("lighting", ["preset"])[0]
    if lighting not in LIGHTING_MODES:
        raise ValueError(f"unknown lighting {lighting!r}")
    w = int(_f(q, "w", 960))
    h = int(_f(q, "h", 720))
    if width is not None:
        h = int(round(width * h / max(w, 1)))
        w = width
    seed = q.get("seed", [""])[0]
    depth = q.get("depth", [""])[0]
    spec = RenderSpec(
        preset=preset,
        seed=int(seed) if seed.strip() else None,
        wind=float(np.clip(_f(q, "wind", 1.0), 0, 3)),
        gustiness=float(np.clip(_f(q, "gustiness", 0.5), 0, 1)),
        lighting=lighting,
        depth=int(depth) if depth.strip() else None,
        duration=_f(q, "duration", 4.0),
        fps=_f(q, "fps", 24.0),
        width=int(np.clip(w, 64, 3840)),
        height=int(np.clip(h, 64, 3840)),
        particles=q.get("particles", ["1"])[0] != "0",
        foliage_density=float(np.clip(_f(q, "density", 1.0), 0.2, 2.0)),
    )
    spec.validate()
    return spec


def _scene_for(spec: RenderSpec) -> tuple[Scene, list | None]:
    key = (spec.preset, spec.resolved_seed(), spec.wind, spec.gustiness, spec.lighting, spec.depth,
           spec.duration, spec.fps, spec.width, spec.height, spec.particles, spec.foliage_density)
    with _CACHE_LOCK:
        if key in _SCENE_CACHE:
            _SCENE_CACHE.move_to_end(key)
            return _SCENE_CACHE[key]
    scene = Scene(spec)
    frames = max(1, int(round(spec.duration * spec.fps)))
    # Two float64 vectors per frame. Large previews seek on demand.
    size = frames * len(scene.tree.branches) * 16
    motion = scene.solver.simulate(frames, spec.fps) if size <= _MAX_MOTION_BYTES else None
    with _CACHE_LOCK:
        _SCENE_CACHE[key] = (scene, motion)
        while len(_SCENE_CACHE) > _CACHE_SIZE:
            _SCENE_CACHE.popitem(last=False)
    return scene, motion


def preview_png(query: str) -> bytes:
    q = parse_qs(query)
    pw = int(np.clip(_f(q, "pw", 420), 96, 1280))
    spec = spec_from_query(query, width=pw)
    frames = max(1, round(spec.duration * spec.fps))
    idx = phase_index(_f(q, "u", 0.6), frames)
    with _RENDER_LOCK:
        scene, motion = _scene_for(spec)
        if motion is None:
            sample = scene.solver.motion_at(frames, spec.fps, idx)
            img = render_frame(scene, sample, spec.duration * (idx / frames))
        else:
            img = loop_frame(scene, motion, idx)
    buf = io.BytesIO()
    Image.fromarray(to_uint8(img)).save(buf, format="PNG")
    return buf.getvalue()


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "canopysim-studio/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, body: bytes, ctype: str, status: int = 200, download: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", "attachment; filename=\"" + download + "\"")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path in {"/", "/index.html"}:
                self._send(studio_html().encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/meta":
                presets = [
                    {"key": k, "title": get_species(k).title, "latin": get_species(k).latin,
                     "caption": get_species(k).caption, "seed": get_species(k).default_seed}
                    for k in PRESET_NAMES
                ]
                body = json.dumps({"presets": presets, "lighting": list(LIGHTING_MODES),
                                   "ffmpeg": ffmpeg_available()}).encode()
                self._send(body, "application/json")
            elif url.path == "/api/frame.png":
                self._send(preview_png(url.query), "image/png")
            elif url.path.startswith("/api/export."):
                ext = url.path.rsplit(".", 1)[-1].lower()
                if ext not in ("png", "gif", "mp4"):
                    self._send(b"unsupported format", "text/plain", HTTPStatus.BAD_REQUEST)
                    return
                spec = spec_from_query(url.query)
                with tempfile.TemporaryDirectory() as td:
                    u = _f(parse_qs(url.query), "u", 0.6)
                    with _RENDER_LOCK:
                        out = render_to_file(spec, Path(td) / ("out." + ext), still_t=u)
                    data = out.read_bytes()
                ctype = {"png": "image/png", "gif": "image/gif", "mp4": "video/mp4"}[ext]
                self._send(data, ctype, download="canopysim-" + spec.preset + "." + ext)
            else:
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
        except (ValueError, RuntimeError) as exc:
            self._send(str(exc).encode(), "text/plain", HTTPStatus.BAD_REQUEST)


def make_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def launch_studio(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    server = make_server(host, port)
    url = "http://" + host + ":" + str(server.server_address[1]) + "/"
    print("canopysim studio: " + url + "  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
