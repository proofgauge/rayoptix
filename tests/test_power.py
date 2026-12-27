"""Power closure, sampling invariance and ill-conditioned optical intersections."""

import json
import math

import numpy as np
import pytest

from rayoptix import physics as ph
from rayoptix import power_report
from rayoptix.cli import main
from rayoptix.presets import lens_element, list_presets
from rayoptix.renderer import build_bench, simulate
from rayoptix.studio import render_studio_payload

BOUNDS = (-10, 10, -4, 4)


@pytest.mark.parametrize("depth", [0, 1, 2, 3, 6])
def test_slab_matches_incoherent_geometric_series(depth):
    surfaces, _ = lens_element(-1, 2, math.inf, math.inf, 2, "air", "bk7", "air")
    res = ph.TraceResult()
    ph.trace_ray(surfaces, (-3, 0), (1, 0), ph.LAMBDA_D, (1, 1, 1), 1.0, "air", BOUNDS,
                 res, max_depth=depth, min_intensity=0)
    n = ph.refractive_index("bk7", ph.LAMBDA_D)
    reflectance = ((n - 1) / (n + 1)) ** 2
    remaining = 1.0 if depth == 0 else (1 - reflectance) * reflectance ** (depth - 1)
    assert res.power.depth_limited == pytest.approx(remaining, abs=1e-14)
    assert res.power.escaped == pytest.approx(1 - remaining, abs=1e-14)
    assert res.power.below_cutoff == res.power.absorbed == res.power.mirror_loss == 0.0
    assert abs(power_report([res])["balance_error"]) < 1e-14


def test_weak_branch_cutoff_is_not_absorption():
    face = ph.Segment(front="bk7", back="air", a=(0, -1), b=(0, 1))
    result = ph.TraceResult()
    ph.trace_ray([face], (-1, 0), (1, 0), ph.LAMBDA_D, (1, 1, 1), 1, "air", BOUNDS,
                 result, min_intensity=0.1)
    n = ph.refractive_index("bk7", ph.LAMBDA_D)
    r = ((n - 1) / (n + 1)) ** 2
    assert result.power.below_cutoff == pytest.approx(r)
    assert result.power.escaped == pytest.approx(1 - r)
    assert result.power.absorbed == result.power.depth_limited == 0


def test_known_obstruction_and_two_coating_losses():
    # Seven of the fifteen uniformly spaced rays meet the opaque secondary
    # from behind. The other eight are reflected once by each mirror.
    p = power_report(simulate(build_bench("cassegrain-telescope")))
    assert p["absorbed"] == pytest.approx(7 / 15)
    assert p["escaped"] == pytest.approx((8 / 15) * 0.985**2)
    assert p["mirror_loss"] == pytest.approx((8 / 15) * (1 - 0.985**2))
    assert p["unresolved_fraction"] == 0.0


@pytest.mark.parametrize("samples", [1, 3, 25])
@pytest.mark.parametrize("intensity", [1e-7, 2.5])
def test_wavelength_count_does_not_create_power(samples, intensity):
    source = ph.Source((-3, 0), rays=5, wavelengths=samples, intensity=intensity)
    absorber = ph.Segment(kind="absorber", a=(0, -2), b=(0, 2))
    result = ph.trace_source([absorber], source, BOUNDS)
    assert result.hits == samples * 5
    assert result.power.launched == pytest.approx(intensity, rel=1e-12)
    assert result.power.absorbed == pytest.approx(intensity, rel=1e-12)
    assert result.power.escaped == 0


def test_sampling_more_identical_paths_preserves_reflections_and_power():
    first = simulate(build_bench("fiber-tir", ray_count=1))
    repeated = simulate(build_bench("fiber-tir", ray_count=100))
    for a, b in zip(first, repeated, strict=True):
        assert a.tir_events > 0
        assert b.tir_events == 100 * a.tir_events
        assert b.hits == 100 * a.hits
        assert power_report([b]) == pytest.approx(power_report([a]), abs=1e-12)


@pytest.mark.parametrize("name", list_presets())
def test_reports_reconcile_with_raw_escape_paths(name):
    bench = build_bench(name)
    results = simulate(bench)
    report = power_report(results)
    escaped = math.fsum(
        w / src.wavelengths
        for src, result in zip(bench.sources, results, strict=True)
        for _, _, _, w in result.exits
    )
    assert report["launched"] == pytest.approx(sum(s.intensity for s in bench.sources))
    assert report["escaped"] == pytest.approx(escaped, abs=1e-12)
    assert 0 <= report["unresolved_fraction"] <= 1
    assert abs(report["balance_error"]) < 1e-12


def test_depth_experiment_cli_and_studio_agree(capsys):
    def trace(depth):
        assert main(["trace", "newton-prism", "--max-depth", str(depth), "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    shallow, deep = trace(1), trace(14)
    assert shallow["power"]["unresolved_fraction"] > 0.85
    assert shallow["measurements"]["fan_450_650_deg"] is None
    assert deep["power"]["unresolved_fraction"] < 2e-5
    assert deep["termination"] == {"relative_cutoff": 2e-5, "max_depth": 14}
    assert deep["measurements"]["fan_450_650_deg"] == pytest.approx(6.044974, abs=1e-6)
    studio = render_studio_payload("newton-prism", size=(320, 180))
    assert studio["power"] == deep["power"]
    assert dict(studio["telemetry"])["unresolved"] == "0.00116%"


@pytest.mark.parametrize("depth", ["-1", "61"])
def test_unsupported_depth(depth):
    with pytest.raises(SystemExit, match="2"):
        main(["trace", "newton-prism", "--max-depth", depth])


@pytest.mark.parametrize("angle", [0.0, 1e-160, 2e-7, 3e-7, -5e-7, 1e-5])
def test_nearly_axial_ray_lands_on_parabolic_primary(angle):
    primary = ph.Parabola(xv=4, f=4, s=-1, half=3, gap=0.62)
    origin = np.array([-5.8, 2])
    direction = np.array([math.cos(angle), math.sin(angle)])
    t, _ = primary.hit(origin, direction)
    x, y = origin + t * direction
    assert x == pytest.approx(4 - y**2 / 16, abs=1e-12)


@pytest.mark.parametrize("speed", [1.0, 2.0, 0.1])
def test_distant_arc_hit_and_near_miss(speed):
    circle = ph.Arc(r=1.0)
    d = np.array([speed, 0.0])
    assert circle.hit(np.array([-1e8, 1.1]), d) is None
    t, normal = circle.hit(np.array([-1e8, 0.4]), d)
    assert t * speed - 1e8 == pytest.approx(-math.sqrt(0.84), abs=3e-8)
    assert normal == pytest.approx([-math.sqrt(0.84), 0.4], abs=1e-14)


@pytest.mark.parametrize("direction", [(0, 0), (1, np.nan), (1, 2, 3)])
def test_invalid_direction_rejected_before_launch(direction):
    result = ph.TraceResult()
    with pytest.raises(ValueError, match="direction"):
        ph.trace_ray([], (-1, 0), direction, 589, (1, 1, 1), 1, "air", BOUNDS, result)
    assert result.power.launched == 0 and not result.segments


@pytest.mark.parametrize(
    "bad",
    [{"rays": 0}, {"wavelengths": -1}, {"intensity": np.inf}, {"lam": np.nan},
     {"width": -1}, {"angle_deg": np.inf}, {"offset": np.nan}],
)
def test_invalid_source(bad):
    with pytest.raises(ValueError):
        ph.trace_source([], ph.Source((-3, 0), **bad), BOUNDS)


def test_zero_dispersion_is_neutral_at_every_spectral_resolution():
    from rayoptix.renderer import View, accumulate

    face = ph.Segment(front="bk7", back="air", a=(0, -3), b=(0, 3))
    bounds = (-4, 4, -2, 2)
    view = View(bounds, 200, 100)
    reference = None
    for count in (1, 2, 3, 5, 13, 25):
        source = ph.Source((-3, 0), rays=1, wavelengths=count)
        result = ph.trace_source([face], source, bounds, dispersion=0.0)
        hdr = np.zeros((100, 200, 3))
        accumulate(hdr, view, [result], gain=1.0, white_input=True)
        assert hdr[50, 70].min() > 0 and hdr[50, 150].min() > 0
        np.testing.assert_allclose(hdr[..., 0], hdr[..., 1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(hdr[..., 0], hdr[..., 2], rtol=0, atol=1e-12)
        if reference is None:
            reference = hdr
        else:
            np.testing.assert_allclose(hdr, reference, rtol=0, atol=1e-12)


def test_both_focus_labels_fit_on_small_panel():
    from PIL import Image

    from rayoptix.renderer import LabelPlacer, View, draw_annotations

    bench = build_bench("cassegrain-telescope")
    image = Image.new("RGB", (432, 243))
    placer = LabelPlacer()
    draw_annotations(image, View(bench.bounds, *image.size), bench, placer, image.width / 960)
    assert len(placer.boxes) == 2
    for left, top, right, bottom in placer.boxes:
        assert 0 <= left < right < image.width
        assert 0 <= top < bottom < image.height
