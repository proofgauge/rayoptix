"""Physics, preset, renderer, CLI and studio tests for rayoptix."""

from __future__ import annotations

import json
import math
import threading
import urllib.request

import numpy as np
import pytest
from PIL import Image

from rayoptix import physics as ph
from rayoptix.cli import main
from rayoptix.presets import configure, get_preset, list_presets
from rayoptix.renderer import (
    render_demo_gif,
    render_frame,
    render_proof_sheet,
    simulate,
    telemetry,
)
from rayoptix.studio import create_studio_server, render_studio_payload, studio_html


def test_snell_exact_angle():
    n1, n2 = 1.0, ph.refractive_index("bk7", 587.56)
    theta1 = math.radians(40)
    theta2 = ph.snell_angle(n1, theta1, n2)
    assert theta2 is not None
    assert n1 * math.sin(theta1) == pytest.approx(n2 * math.sin(theta2), abs=1e-12)
    d = np.array([math.sin(theta1), -math.cos(theta1)])
    t = ph.refract(d, np.array([0.0, 1.0]), n1, n2)
    assert math.degrees(math.atan2(t[0], -t[1])) == pytest.approx(math.degrees(theta2), abs=1e-9)


def test_tir_threshold():
    n = ph.refractive_index("bk7", 587.56)
    tc = ph.critical_angle(n, 1.0)
    assert math.degrees(tc) == pytest.approx(41.2, abs=0.2)
    assert ph.snell_angle(n, tc - 1e-3, 1.0) is not None
    assert ph.snell_angle(n, tc + 1e-3, 1.0) is None
    d = np.array([math.sin(tc + 0.05), -math.cos(tc + 0.05)])
    assert ph.refract(d, np.array([0.0, 1.0]), n, 1.0) is None
    # trace through a glass/air interface beyond the critical angle: one TIR event
    # segment normal (e_y, -e_x) points to -y, so the glass below the interface is "front"
    iface = ph.Segment(front="bk7", back="air", a=(-5, 0), b=(5, 0))
    res = ph.TraceResult()
    start = (0.0, -1.0)
    direction = (math.sin(tc + 0.1), math.cos(tc + 0.1))
    ph.trace_ray([iface], start, direction, 587.56, (1, 1, 1), 1.0, "bk7", (-9, 9, -9, 9), res)
    assert res.tir_events == 1
    last = next(s for s in res.segments if s.depth == 1)
    assert last.p1[1] < 0  # reflected back into the glass


def test_fresnel_normal_incidence():
    n = 1.5
    r = ph.fresnel_reflectance(1.0, 1.0, n, 1.0)
    assert r == pytest.approx(((n - 1) / (n + 1)) ** 2)


@pytest.mark.parametrize("mat", ph.GLASS_CHOICES)
def test_sellmeier_dispersion(mat):
    assert ph.refractive_index(mat, 400) > ph.refractive_index(mat, 700)
    assert ph.abbe_number(mat) > 10


def test_known_indices():
    assert ph.refractive_index("bk7", 587.56) == pytest.approx(1.5168, abs=2e-4)
    assert ph.refractive_index("sf11", 587.56) == pytest.approx(1.7847, abs=2e-4)
    assert ph.refractive_index("water", 587.56) == pytest.approx(1.333, abs=1e-3)
    assert ph.refractive_index("diamond", 589.3) == pytest.approx(2.417, abs=3e-3)
    assert ph.refractive_index("bk7", 450, dispersion=0.0) == pytest.approx(
        ph.refractive_index("bk7", 587.56)
    )


def test_parabola_focus_convergence():
    mir = ph.Parabola(xv=0.0, f=3.0, s=-1.0, half=2.5, kind="mirror")
    for y in (0.4, 1.2, 2.3):
        res = ph.TraceResult()
        ph.trace_ray([mir], (-8.0, y), (1, 0), 550, (1, 1, 1), 1.0, "air", (-9, 9, -9, 9), res)
        seg = res.segments[1]
        p0, p1 = np.array(seg.p0), np.array(seg.p1)
        d = p1 - p0
        t = (-3.0 - p0[0]) / d[0]
        assert p0[1] + t * d[1] == pytest.approx(0.0, abs=1e-9)


def test_segment_and_arc_intersection():
    seg = ph.Segment(a=(1, -1), b=(1, 1))
    t, n = seg.hit(np.array([0.0, 0.2]), np.array([1.0, 0.0]))
    assert t == pytest.approx(1.0)
    assert abs(n[0]) == pytest.approx(1.0)
    arc = ph.Arc(c=(0, 0), r=2.0)
    t, n = arc.hit(np.array([-5.0, 0.5]), np.array([1.0, 0.0]))
    assert t == pytest.approx(5.0 - math.sqrt(4 - 0.25))
    assert np.linalg.norm(n) == pytest.approx(1.0)


def test_hyperbola_branch():
    hyp = ph.Hyperbola(xc=3.15, a=1.65, b=2.68, half=1.4)
    hit = hyp.hit(np.array([3.0, 0.5]), np.array([-1.0, 0.0]))
    assert hit is not None
    p = np.array([3.0, 0.5]) + hit[0] * np.array([-1.0, 0.0])
    assert ((p[0] - 3.15) / 1.65) ** 2 - (p[1] / 2.68) ** 2 == pytest.approx(1.0)


def test_presets_table():
    keys = list_presets()
    assert keys == [
        "newton-prism",
        "lens-caustics",
        "rainbow-droplet",
        "cassegrain-telescope",
        "fiber-tir",
        "achromat-doublet",
    ]
    with pytest.raises(KeyError):
        get_preset("nope")


def test_prism_makes_rainbow():
    b = get_preset("newton-prism")
    res = simulate(b)[0]
    outs = {}
    for s in res.segments:
        if s.depth == 2 and s.medium == "air" and s.intensity > 0.005:
            d = np.array(s.p1) - np.array(s.p0)
            outs.setdefault(round(s.lam), []).append(math.degrees(math.atan2(d[1], d[0])))
    assert len(outs) > 10
    blue = np.mean(outs[min(outs)])
    red = np.mean(outs[max(outs)])
    assert abs(blue - red) > 3.0


def test_rainbow_angles():
    from rayoptix.renderer import rainbow_angle

    assert math.degrees(rainbow_angle(1.333, 1)) == pytest.approx(42.0, abs=0.4)
    assert math.degrees(rainbow_angle(1.333, 2)) == pytest.approx(51.0, abs=0.5)
    b = get_preset("rainbow-droplet")
    res = simulate(b)
    # back-scattered primary rays cluster near 180 - 42 = 138 degrees
    angles = []
    for r in res:
        for s in r.segments:
            if s.medium == "air" and s.depth == 3:
                d = np.array(s.p1) - np.array(s.p0)
                angles.append(abs(math.degrees(math.atan2(d[1], d[0]))))
    assert angles
    assert min(angles) == pytest.approx(138.0, abs=1.5)


def test_cassegrain_focus():
    b = get_preset("cassegrain-telescope")
    res = simulate(b)[0]
    meta = next(a.data for a in b.annotations if a.kind == "meta")
    crossings = []
    for s in res.segments:
        if s.depth == 2:
            p0, p1 = np.array(s.p0), np.array(s.p1)
            d = p1 - p0
            t = -p0[1] / d[1]
            crossings.append(p0[0] + t * d[0])
    assert len(crossings) >= 6
    assert np.allclose(crossings, meta["fc"], atol=1e-6)


def test_fiber_guides_by_tir():
    b = get_preset("fiber-tir")
    res = simulate(b)
    assert sum(r.tir_events for r in res) >= 10


def test_achromat_corrects_colour():
    b = get_preset("achromat-doublet")
    rows = dict(telemetry(b, simulate(b)))
    single = abs(float(rows["singlet F−C"]))
    doublet = abs(float(rows["doublet F−C"]))
    assert doublet < single / 3


def test_configure_overrides():
    b = configure(get_preset("lens-caustics"), ray_count=9, material="diamond", dispersion=2.0)
    assert b.material == "diamond"
    assert b.sources[0].rays == 9
    assert b.dispersion == 2.0
    assert all(s.back == "diamond" or s.front == "diamond" for s in b.surfaces if s.group != "rim")


def test_render_frame():
    img = render_frame("newton-prism", 480, 270)
    assert img.size == (480, 270)
    arr = np.asarray(img).astype(int)
    assert arr.max() > 200
    assert arr.std() > 10


def test_proof_sheet_and_gif(tmp_path):
    sheet = render_proof_sheet(tmp_path / "sheet.png", panel_w=320, panel_h=180)
    with Image.open(sheet) as im:
        assert im.size == (320 * 3 + 14 * 4, 64 + 180 * 2 + 14 * 3)
    gif = render_demo_gif(tmp_path / "demo.gif", frames=4, width=240, height=135)
    with Image.open(gif) as im:
        assert im.size == (240, 135)
        assert im.n_frames == 4


def test_cli(tmp_path, capsys):
    assert main(["list"]) == 0
    assert "newton-prism" in capsys.readouterr().out
    out = tmp_path / "x.png"
    assert main(["render", "fiber-tir", "-o", str(out), "--width-px", "320", "--height-px", "180"]) == 0
    with Image.open(out) as im:
        assert im.size == (320, 180)
    capsys.readouterr()
    assert main(["trace", "cassegrain-telescope", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["preset"] == "cassegrain-telescope"
    assert main(["trace", "newton-prism", "--material", "bk7", "--angle", "2"]) == 0


def test_studio_payload_and_html():
    html = studio_html()
    for text in ("Beam Angle", "Ray Count", "Glass Material", "Dispersion Strength", "Beam Width"):
        assert text in html
    payload = render_studio_payload("lens-caustics", angle=3.0, size=(320, 180))
    assert payload["image"]
    assert payload["telemetry"]


def test_studio_server():
    server = create_studio_server("127.0.0.1", 0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
        assert "rayoptix studio" in body
        data = json.loads(
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/render?preset=fiber-tir&material=sf11"
            ).read()
        )
        assert data["preset"] == "fiber-tir"
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/render?preset=bad")
        with exc.value as response:
            assert response.code == 400
    finally:
        server.shutdown()
        server.server_close()
