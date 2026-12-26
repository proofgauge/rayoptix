"""Dark-mode local web studio for interactive rayoptix optical benches."""

from __future__ import annotations

import base64
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from rayoptix.physics import GLASS_CHOICES, MATERIAL_NAMES, power_report
from rayoptix.presets import PRESET_INFO, get_preset, list_presets
from rayoptix.renderer import build_bench, render_scene, simulate, telemetry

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
#retry {
  background: #17223b; color: white; border: 1px solid #7aa2ff;
  border-radius: 6px; margin-top: 12px; padding: 8px 14px;
}
#hud span + span { margin-left: 8px; text-align: right; }
</style></head><body>
<nav aria-label="Studio sections">
  <a href="#panel">Settings</a>
  <a href="#view">Preview</a>
</nav>
<div id="panel" tabindex="-1"><h1>rayoptix</h1><p class="sub">spectral geometric optics studio</p>
<label for="preset">Preset</label><select id="preset">__PRESETS__</select>
<label for="angle">Beam Angle (deg) <span id="v_angle">0</span></label><input type="range" id="angle" min="-20" max="20" step="0.5" value="0">
<label for="rays">Ray Count <span id="v_rays">default</span></label><input type="range" id="rays" min="0" max="80" step="1" value="0">
<label for="material">Glass Material</label><select id="material"><option value="">preset default</option>__MATS__</select>
<label for="disp">Dispersion Strength <span id="v_disp">1.00</span></label><input type="range" id="disp" min="0" max="3" step="0.05" value="1">
<label for="width">Beam Width <span id="v_width">1.00</span></label><input type="range" id="width" min="0.2" max="1.6" step="0.05" value="1">
<div id="hud" role="status"></div><button id="retry" hidden>Retry preview</button></div>
<div id="view" tabindex="-1"><img id="img" alt="optical bench"></div>
<script>
const $=id=>document.getElementById(id);let timer=null, revision=0;
function upd(){
 $('v_angle').textContent=(+$('angle').value).toFixed(1);
 $('v_rays').textContent=(+$('rays').value)||'default';
 $('v_disp').textContent=(+$('disp').value).toFixed(2);
 $('v_width').textContent=(+$('width').value).toFixed(2);}
async function render(){upd();const id=++revision;
 const q=new URLSearchParams({preset:$('preset').value,angle:$('angle').value,dispersion:$('disp').value,width:$('width').value});
 if(+$('rays').value>0)q.set('rays',$('rays').value);
 if($('material').value)q.set('material',$('material').value);
 $('retry').hidden=true;
 const showError = message => {
   $('hud').textContent=message;
   $('img').removeAttribute('src');
   $('retry').hidden=false;
 };
 let r, j;
 try {
   r=await fetch('/api/render?'+q.toString());
   j=await r.json();
 } catch {
   if(id===revision)showError('Preview unavailable.');
   return;
 }
 if(id!==revision)return;
 if(!r.ok||!j.image){showError(j.error||'Preview unavailable.');return;}
 if(j.image){$('img').src='data:image/png;base64,'+j.image;
  $('hud').innerHTML=j.telemetry.map(t=>'<div><span>'+t[0]+'</span><span>'+t[1]+'</span></div>').join('');}}
function schedule(){revision++;upd();clearTimeout(timer);timer=setTimeout(render,120);}
$('retry').onclick=()=>{clearTimeout(timer);render();};
$('preset').onchange=()=>{clearTimeout(timer);$('rays').value=0;render();};
['angle','rays','material','disp','width'].forEach(id=>{$(id).oninput=schedule;});
render();
</script></body></html>
"""


def studio_html() -> str:
    presets = "".join(
        f'<option value="{k}">{PRESET_INFO[k][0]}</option>' for k in list_presets()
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
    power = power_report(results)
    rows = telemetry(bench, results)
    rows.append(("escaped power", f"{power['escaped']:.6g} / {power['launched']:.6g}"))
    rows.append(("unresolved", f"{power['unresolved_fraction']:.5%}"))
    return {
        "image": base64.b64encode(buf.getvalue()).decode("ascii"),
        "telemetry": rows,
        "power": power,
        "preset": preset,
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
                self._send(json.dumps(payload).encode(), "application/json")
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
