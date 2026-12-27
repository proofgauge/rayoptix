"""Dark-mode local web studio for interactive rayoptix optical benches."""

from __future__ import annotations

import base64
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from rayoptix.physics import GLASS_CHOICES, MATERIAL_NAMES
from rayoptix.presets import PRESET_INFO, get_preset, list_presets
from rayoptix.renderer import build_bench, render_scene, simulate, trace_report

STUDIO_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>rayoptix studio</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark}
body{margin:0;background:#05060c;color:#e6ebfa;font-family:ui-sans-serif,system-ui,Segoe UI,Roboto,sans-serif;display:flex;min-height:100vh}
#panel{width:300px;padding:20px;background:#0a0d18;border-right:1px solid #1d2640;box-sizing:border-box}
#view{flex:1;display:flex;align-items:center;justify-content:center;padding:16px}
img{max-width:100%;border:1px solid #1d2640;border-radius:8px;box-shadow:0 0 40px #000}
h1{font-size:22px;margin:0 0 4px}p.sub{color:#8ea0c8;margin:0 0 18px;font-size:13px}
label{display:block;margin:14px 0 4px;font-size:13px;color:#b9c6e6}
label span{float:right;color:#fff;font-family:ui-monospace,Menlo,monospace}
input[type=range]{width:100%;accent-color:#7aa2ff}
select{width:100%;background:#11162a;color:#fff;border:1px solid #2a3658;border-radius:6px;padding:6px}
#hud{margin-top:18px;font-family:ui-monospace,Menlo,monospace;font-size:12px;color:#cfd8f5}
#hud div{display:flex;justify-content:space-between;border-bottom:1px dotted #22304f;padding:3px 0}

input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}

nav { display: none; }
#panel, #view { min-width: 0; }
#panel { overflow-wrap: anywhere; }
#panel select { min-width: 0; max-width: 100%; text-overflow: ellipsis; }
#view img { box-sizing: border-box; min-width: 0; height: auto; object-fit: contain; }
@media (max-width: 800px) {
  body { flex-direction: column; }
  nav {
    position: sticky; top: 0; z-index: 2; display: flex;
    background: #0c111c; border-bottom: 1px solid #30394c;
  }
  nav a {
    flex: 1; text-align: center; padding: 14px 6px; color: #cce7ff;
    font-size: 14px; line-height: 20px; text-underline-offset: 4px;
  }
  nav a:focus-visible { outline-offset: -4px; }
  #panel, #view {
    width: 100%; box-sizing: border-box; scroll-margin-top: 56px;
  }
  #panel { padding: 16px; border-right: 0; }
  #panel input[type=range] { margin-inline: 0; min-height: 28px; }
  #panel select, #panel button { min-height: 38px; }
  #view { padding: 12px; flex: none; }
  #view img { width: 100%; max-height: none; }
}
button, #downloads a {
  background: #17223b; color: white; border: 1px solid #7aa2ff;
  border-radius: 6px; margin-top: 12px; padding: 10px 6px;
  font: inherit; font-size: 14px; cursor: pointer; text-align: center;
}
#downloads { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
#downloads a[aria-disabled=true] { opacity: .55; cursor: wait; }
#reset { background: #11162a; border-color: #43547b; width: 100%; }
#hud span + span { margin-left: 8px; text-align: right; }
</style></head><body>
<nav aria-label="Studio sections">
  <a href="#panel">Settings</a>
  <a href="#view">Preview</a>
</nav>
<div id="panel" tabindex="-1"><h1>rayoptix</h1><p class="sub">spectral geometric optics studio</p>
<label for="preset">Preset</label><select id="preset">__PRESETS__</select>
<label for="angle">Beam Angle offset (°) <span id="v_angle">0</span></label><input type="range" id="angle" min="-20" max="20" step="0.5" value="0">
<label for="rays">Ray Count per source <span id="v_rays"></span></label><input type="range" id="rays" min="0" max="80" step="1" value="0">
<label for="material">Glass Material</label><select id="material"><option value="">preset default</option>__MATS__</select>
<label for="disp">Dispersion Strength <span id="v_disp">1.00</span></label><input type="range" id="disp" min="0" max="3" step="0.05" value="1">
<label for="width">Beam Width scale <span id="v_width">1.00</span></label><input type="range" id="width" min="0.2" max="1.6" step="0.05" value="1">
<button type="button" id="reset">Reset to preset</button>
<div id="downloads">
  <a id="dlPng" aria-disabled="true">Save PNG</a>
  <a id="dlJson" aria-disabled="true">Trace JSON</a>
</div>
<div id="hud" role="status"></div><button id="retry" hidden>Retry preview</button></div>
<div id="view" tabindex="-1"><img id="img" alt="optical bench"></div>
<script>
const $ = id => document.getElementById(id);
const defaults = () => $('preset').selectedOptions[0].dataset;
let timer, revision = 0, traceUrl;

function updateReadouts() {
  $('v_angle').textContent = Number($('angle').value).toFixed(1);
  const rays = Number($('rays').value) || defaults().rays + ' (default)';
  $('v_rays').textContent = rays;
  $('rays').setAttribute('aria-valuetext', rays + ' per source');
  $('v_disp').textContent = Number($('disp').value).toFixed(2);
  $('v_width').textContent = Number($('width').value).toFixed(2);
}

function publish(data, image) {
  const report = new Blob([JSON.stringify(data.trace, null, 2)], {type:'application/json'});
  traceUrl = URL.createObjectURL(report);
  $('img').src = image.src;
  $('img').alt = $('preset').selectedOptions[0].textContent + ' optical diagram';
  $('img').hidden = false;
  $('dlPng').href = image.src;
  $('dlPng').download = data.preset + '.png';
  $('dlJson').href = traceUrl;
  $('dlJson').download = data.preset + '-trace.json';
  for (const link of [$('dlPng'), $('dlJson')]) link.removeAttribute('aria-disabled');
  $('hud').replaceChildren();
  for (const pair of data.telemetry) {
    const row = document.createElement('div');
    for (const text of pair) {
      const cell = document.createElement('span');
      cell.textContent = text;
      row.append(cell);
    }
    $('hud').append(row);
  }
}

async function render(id) {
  const q = new URLSearchParams({
    preset: $('preset').value, angle: $('angle').value,
    dispersion: $('disp').value, width: $('width').value
  });
  if (Number($('rays').value)) q.set('rays', $('rays').value);
  if ($('material').value) q.set('material', $('material').value);
  let message = 'Preview unavailable.';
  try {
    const response = await fetch('/api/render?' + q);
    const data = await response.json();
    if (id !== revision) return;
    if (!response.ok || !data.image || !data.trace) {
      message = data.error || message;
      throw new Error(message);
    }
    const image = new Image();
    image.src = 'data:image/png;base64,' + data.image;
    await image.decode();
    if (id === revision) publish(data, image);
  } catch {
    if (id !== revision) return;
    $('hud').textContent = message;
    $('retry').hidden = false;
  } finally {
    if (id === revision) $('hud').removeAttribute('aria-busy');
  }
}

function schedule(immediate = false) {
  const id = ++revision;
  clearTimeout(timer);
  updateReadouts();
  // Invalidate all three views of the old trace before the debounce starts.
  $('img').hidden = true;
  $('img').removeAttribute('src');
  $('retry').hidden = true;
  $('hud').setAttribute('aria-busy', 'true');
  $('hud').textContent = 'Updating preview…';
  for (const link of [$('dlPng'), $('dlJson')]) {
    link.removeAttribute('href');
    link.setAttribute('aria-disabled', 'true');
  }
  if (traceUrl) URL.revokeObjectURL(traceUrl);
  traceUrl = null;
  if (immediate) render(id);
  else timer = setTimeout(() => render(id), 120);
}

function selectBench() {
  $('rays').value = defaults().rays;
  $('material').options[0].textContent = defaults().material + ' (default)';
  const mirrors = $('preset').value === 'cassegrain-telescope';
  $('material').disabled = $('disp').disabled = mirrors;
  if (mirrors) {
    $('material').value = '';
    $('disp').value = 1;
  }
  schedule(true);
}
$('retry').onclick = () => schedule(true);
$('reset').onclick = () => {
  for (const key of ['angle', 'width', 'disp']) $(key).value = $(key).defaultValue;
  $('material').value = '';
  selectBench();
};
$('preset').onchange = selectBench;
for (const key of ['angle', 'rays', 'material', 'disp', 'width']) $(key).oninput = () => schedule();
selectBench();
</script></body></html>
"""


def studio_html() -> str:
    presets = "".join(
        f'<option value="{p.key}" data-rays="{p.ray_count}" '
        f'data-material="{MATERIAL_NAMES[p.material]}">{PRESET_INFO[p.key][0]}</option>'
        for p in map(get_preset, list_presets())
    )
    mats = "".join(f'<option value="{m}">{MATERIAL_NAMES[m]}</option>' for m in GLASS_CHOICES)
    return STUDIO_HTML.replace("__PRESETS__", presets).replace("__MATS__", mats)


def render_studio_payload(
    preset: str,
    angle: float = 0.0,
    rays: int | None = None,
    material: str | None = None,
    dispersion: float = 1.0,
    width: float = 1.0,
    size: tuple[int, int] = (960, 540),
) -> dict:
    bench = build_bench(
        preset,
        beam_angle=angle,
        ray_count=rays,
        material=material,
        dispersion=dispersion,
        beam_width=width * get_preset(preset).beam_width,
    )
    results = simulate(bench)
    img = render_scene(bench, *size, results=results)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    trace = trace_report(bench, results, angle_offset=angle, width_scale=width)
    power = trace["power"]
    rows = list(trace["telemetry"].items())
    rows.append(("escaped power", f"{power['escaped']:.6g} / {power['launched']:.6g}"))
    rows.append(("unresolved", f"{power['unresolved_fraction']:.5%}"))
    return {
        "image": base64.b64encode(buf.getvalue()).decode("ascii"),
        "telemetry": rows,
        "power": power,
        "preset": preset,
        "trace": trace,
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def _send(self, body: bytes, ctype: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(studio_html().encode("utf-8"), "text/html; charset=utf-8")
            return
        if url.path == "/api/render":
            qs = parse_qs(url.query)
            try:
                preset = qs.get("preset", ["newton-prism"])[0]
                if preset not in list_presets():
                    raise KeyError(f"unknown preset: {preset}")
                material = qs.get("material", [""])[0] or None
                if material is not None and material not in GLASS_CHOICES:
                    raise ValueError(f"unknown material: {material}")
                rays = int(qs["rays"][0]) if "rays" in qs else None
                payload = render_studio_payload(
                    preset,
                    angle=float(qs.get("angle", ["0"])[0]),
                    rays=rays,
                    material=material,
                    dispersion=float(qs.get("dispersion", ["1"])[0]),
                    width=float(qs.get("width", ["1"])[0]),
                )
                self._send(json.dumps(payload, allow_nan=False).encode(), "application/json")
            except (KeyError, ValueError) as exc:
                self._send(
                    json.dumps({"error": str(exc)}).encode(),
                    "application/json",
                    HTTPStatus.BAD_REQUEST,
                )
            return
        self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_studio_server(host, port)
    print(f"rayoptix studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
