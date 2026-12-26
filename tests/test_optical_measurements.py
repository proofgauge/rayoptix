"""Check reference angles against independent geometric paths and the public CLI."""

from __future__ import annotations

import json
import math

import pytest
from PIL import Image

from rayoptix import physics as ph
from rayoptix.cli import main
from rayoptix.presets import lens_element, list_presets
from rayoptix.renderer import build_bench, measurements, simulate, telemetry
from rayoptix.studio import render_studio_payload, studio_html


def _trace(surfaces, origin, direction, medium="air"):
    result = ph.TraceResult()
    ph.trace_ray(surfaces, origin, direction, 589, (1, 1, 1), 1.0, medium, (-9, 9, -9, 9), result)
    return result


@pytest.mark.parametrize("glass, order", [("water", 1), ("water", 2), ("sf11", 2), ("diamond", 2)])
def test_stationary_bow_matches_ray_and_neighbouring_impacts(glass, order):
    n = ph.refractive_index(glass, 589)
    b = math.sqrt(1 - (n * n - 1) / (order * (order + 2)))
    sphere = ph.Arc(front="air", back=glass, r=1.0)

    def scattered(height):
        result = _trace([sphere], (-5, height), (1, 0))
        exit_ray = next(s for s in result.segments if s.depth == order + 2 and s.medium == "air")
        dx = exit_ray.p1[0] - exit_ray.p0[0]
        dy = exit_ray.p1[1] - exit_ray.p0[1]
        return math.atan2(abs(dy), -dx)

    center = scattered(b)
    assert center == pytest.approx(ph.rainbow_angle(n, order), abs=1e-10)
    # Stationarity means the two neighbouring rays deviate to the same side.
    assert (scattered(b - 0.001) - center) * (scattered(b + 0.001) - center) > 0


def test_thresholds_exclude_degenerate_rays():
    assert ph.rainbow_angle(1, 1) is None
    assert ph.rainbow_angle(2, 1) is None
    assert ph.rainbow_angle(2, 2) is not None
    assert ph.rainbow_angle(3, 2) is None
    assert ph.prism_min_deviation(2) is None
    assert ph.prism_min_deviation(1.9999) is not None
    with pytest.raises(ValueError):
        ph.rainbow_angle(1.333, 0)


@pytest.mark.parametrize("offset", [0, 1, 4])
def test_fan_measured_at_actual_incidence(offset):
    # The entrance normal is at -2 degrees. Solve the two scalar Snell equations.
    incidence = math.radians(62 + offset)

    def emergence(wavelength):
        n = ph.refractive_index("sf11", wavelength)
        internal = math.asin(math.sin(incidence) / n)
        return math.asin(n * math.sin(math.pi / 3 - internal))

    expected = math.degrees(emergence(450) - emergence(650))
    bench = build_bench("newton-prism", beam_angle=offset)
    value = measurements(bench, simulate(bench))
    assert value["fan_450_650_deg"] == pytest.approx(expected, abs=1e-9)
    assert value["min_deviation_d_deg"] == pytest.approx(66.342664, abs=1e-6)


@pytest.mark.parametrize("offset", [-4, 15])
def test_no_single_prism_fan_for_multiple_exit_faces_or_missed_beam(offset):
    bench = build_bench("newton-prism", beam_angle=offset)
    assert measurements(bench, simulate(bench))["fan_450_650_deg"] is None


def test_focus_signs_and_scaled_dispersion():
    values = measurements(build_bench("achromat-doublet"), [])
    assert values["singlet_f_minus_c"] < 0  # blue has the shorter focal length
    assert 0 < values["doublet_f_minus_c"] < abs(values["singlet_f_minus_c"]) / 3
    half = measurements(build_bench("achromat-doublet", dispersion=0.5), [])
    assert half["v_d"] == pytest.approx(2 * values["v_d"])
    assert half["flint_v_d"] == pytest.approx(2 * values["flint_v_d"])
    zero = measurements(build_bench("achromat-doublet", dispersion=0), [])
    assert zero["singlet_f_minus_c"] == zero["doublet_f_minus_c"] == 0
    assert zero["v_d"] is None and zero["flint_v_d"] is None


@pytest.mark.parametrize("sign", [-1, 1])
def test_rim_from_inside_has_total_internal_reflection(sign):
    # Inside a flat plate, 60 degrees from the upper or lower rim normal exceeds the critical angle.
    surfaces, _ = lens_element(-3, 6, math.inf, math.inf, 1, "air", "bk7", "air")
    result = _trace(surfaces, (0, 0), (math.sqrt(3), sign), "bk7")
    reflected = result.segments[1]
    assert reflected.medium == "bk7"
    assert reflected.p1[1] * sign < 1
    assert reflected.intensity == 1
    assert result.tir_events >= 1


def test_flat_left_face_transmits_into_plate():
    surfaces, _ = lens_element(-1, 2, math.inf, math.inf, 1, "air", "bk7", "air")
    result = _trace(surfaces, (-5, 0), (1, 0))
    assert [s.medium for s in result.segments[:3]] == ["air", "bk7", "air"]
    with pytest.raises(ValueError, match="cross"):
        lens_element(-1, 0.1, 2, -2, 1, "air", "bk7", "air")


@pytest.mark.parametrize("key", list_presets())
@pytest.mark.parametrize("material", ph.GLASS_CHOICES)
def test_each_material_has_finite_measurements_or_null(key, material):
    bench = build_bench(key, material=material, ray_count=2, dispersion=1.5)
    results = simulate(bench)
    values = measurements(bench, results)
    json.dumps(values, allow_nan=False)
    rows = dict(telemetry(bench, results))
    assert int(rows["surface hits"]) == sum(r.hits for r in results)
    assert int(rows["rays traced"]) == sum(s.depth == 0 for r in results for s in r.segments)


def test_json_is_repeatable_and_chromatic_spread_can_be_zero(capsys):
    args = ["trace", "newton-prism", "--dispersion", "0", "--rays", "4", "--angle", "2", "--json"]
    assert main(args) == 0
    first = capsys.readouterr().out
    assert main(args) == 0
    assert first == capsys.readouterr().out
    data = json.loads(first)
    assert data["settings"] == {
        "angle_offset_deg": 2,
        "width_scale": 1,
        "material": "sf11",
        "dispersion": 0,
        "rays_per_source": 4,
        "wavelengths_per_source": 25,
        "source_count": 1,
    }
    assert data["measurements"]["v_d"] is None
    assert data["measurements"]["fan_450_650_deg"] == pytest.approx(0.0)
    assert data["telemetry"]["rays traced"] == "100"


@pytest.mark.parametrize("key", ["rainbow-droplet", "newton-prism"])
def test_diamond_cli_trace_and_render(key, capsys, tmp_path):
    args = [key, "--material", "diamond", "--dispersion", "1.5", "--rays", "2"]
    assert main(["trace", *args, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    values = data["measurements"]
    if key == "rainbow-droplet":
        assert values["primary_bow_deg"] is None
        assert values["secondary_bow_deg"] == pytest.approx(167.455, abs=0.001)
    else:
        assert values["min_deviation_d_deg"] is None
        assert values["fan_450_650_deg"] is None
        assert data["tir_events"] > 0
    output = tmp_path / "nested" / "diamond.png"
    assert (
        main(["render", *args, "-o", str(output), "--width-px", "480", "--height-px", "270"]) == 0
    )
    with Image.open(output) as image:
        assert image.format == "PNG"
        assert image.size == (480, 270)
        image.verify()


def test_studio_uses_preset_ray_count_and_skips_unavailable_bow():
    assert 'id="rays" min="0"' in studio_html()
    payload = render_studio_payload("rainbow-droplet", material="diamond", rays=2, size=(480, 270))
    assert dict(payload["telemetry"])["primary bow"] == "no bow"


@pytest.mark.parametrize(
    "args",
    [
        ["--rays", "0"],
        ["--rays", "-2"],
        ["--angle", "nan"],
        ["--width", "-1"],
        ["--width", "inf"],
        ["--dispersion", "-1"],
        ["--dispersion", "nan"],
        ["--dispersion", "1e8"],
        ["--width-px", "0"],
        ["--height-px", "-1"],
    ],
)
def test_invalid_parameters_fail_before_writing(args, tmp_path, capsys):
    out = tmp_path / "keep.png"
    out.write_bytes(b"original")
    with pytest.raises(SystemExit) as exc:
        main(["render", "newton-prism", *args, "-o", str(out)])
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert out.read_bytes() == b"original"


@pytest.mark.parametrize("material", ph.GLASS_CHOICES)
def test_paraxial_focus_matches_the_thick_lens_formula(material):
    n = ph.refractive_index(material, ph.LAMBDA_D)
    radius, thickness = 4.2, 1.5
    reduced_power = (n - 1) / radius
    effective_focal_length = 1 / (2 * reduced_power - thickness / n * reduced_power**2)
    back_focus = effective_focal_length * (1 - thickness / n * reduced_power)
    values = measurements(build_bench("lens-caustics", material=material), [])
    assert values["paraxial_focus_x"] == pytest.approx(thickness / 2 + back_focus, abs=1e-8)


def test_focus_insets_are_six_times_the_main_scale():
    from rayoptix.renderer import View, _focus_view

    main = View((-6, 10, -4, 4), 960, 540)
    zoom = _focus_view(6.3, 1.95, 250, 120, main.sx)
    assert zoom.sx == pytest.approx(6 * main.sx)
    assert zoom.sy == pytest.approx(6 * main.sy)
    assert zoom.px((6.3, 1.95)) == pytest.approx((125, 60))


def test_outside_source_crosses_both_edges_of_the_visible_bench():
    transmitted = _trace([], (-12, 0), (1, 0))
    assert transmitted.segments[0].p1 == pytest.approx((9, 0))
    missed = _trace([], (-12, 10), (1, 0))
    assert missed.segments[0].p1 == pytest.approx((-12, 10))
