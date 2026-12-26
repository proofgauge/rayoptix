"""Command-line interface for rayoptix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rayoptix.physics import GLASS_CHOICES, RELATIVE_CUTOFF, power_report
from rayoptix.presets import PRESET_INFO, list_presets
from rayoptix.renderer import (
    build_bench,
    measurements,
    render_demo_gif,
    render_proof_sheet,
    render_scene,
    simulate,
    telemetry,
)
from rayoptix.studio import serve_studio


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _add_overrides(p: argparse.ArgumentParser) -> None:
    p.add_argument("--angle", type=float, default=None, help="Beam angle offset (deg).")
    p.add_argument(
        "--rays", type=_positive_int, help="Spatial rays per source, before spectral sampling."
    )
    p.add_argument("--material", choices=GLASS_CHOICES, default=None, help="Glass material.")
    p.add_argument(
        "--dispersion", type=float, default=None, help="Dispersion strength (1 = physical)."
    )
    p.add_argument("--width", type=float, default=None, help="Beam width scale (1 = preset).")


def _bench_from_args(args: argparse.Namespace):
    base_width = build_bench(args.preset).beam_width
    return build_bench(
        args.preset,
        beam_angle=args.angle,
        ray_count=args.rays,
        material=args.material,
        dispersion=args.dispersion,
        beam_width=None if args.width is None else args.width * base_width,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rayoptix",
        description="CPU-only 2D spectral geometric optics, dispersion and caustics ray tracer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the 6 optical-bench presets.")

    p = sub.add_parser("render", help="Render one preset to a PNG image.")
    p.add_argument("preset", choices=list_presets())
    p.add_argument("-o", "--output", default="rayoptix.png")
    p.add_argument("--width-px", type=_positive_int, default=960)
    p.add_argument("--height-px", type=_positive_int, default=540)
    p.add_argument("--no-hud", action="store_true")
    _add_overrides(p)

    p = sub.add_parser("trace", help="Trace one preset and print optical telemetry.")
    p.add_argument("preset", choices=list_presets())
    p.add_argument(
        "--max-depth", type=int, help="Maximum interactions per path (0–60, default from preset)."
    )
    p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Include settings and unrounded measurements (null when unavailable).",
    )
    _add_overrides(p)

    p = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all presets.")
    p.add_argument("-o", "--output", default="docs/proof-sheet.png")

    p = sub.add_parser("demo", help="Render the animated demo GIF (480x270, 10 fps).")
    p.add_argument("-o", "--output", default="docs/demo.gif")
    p.add_argument("--frames", type=_positive_int, default=40)
    p.add_argument("--fps", type=_positive_int, default=10)

    p = sub.add_parser("studio", help="Launch the dark-mode local web studio.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("render", "trace"):
        try:
            bench = _bench_from_args(args)
        except ValueError as exc:
            parser.error(str(exc))
    if args.command == "demo" and args.fps > 100:
        parser.error("GIF delays are in hundredths of a second, use --fps between 1 and 100")
    if args.command == "list":
        for k in list_presets():
            title, desc = PRESET_INFO[k]
            print(f"{k:22s} {title} — {desc}")
        return 0
    if args.command == "render":
        img = render_scene(bench, args.width_px, args.height_px, hud=not args.no_hud)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        print(f"wrote {out}")
        return 0
    if args.command == "trace":
        if args.max_depth is not None:
            if not 0 <= args.max_depth <= 60:
                parser.error("--max-depth must be between 0 and 60")
            bench.max_depth = args.max_depth
        results = simulate(bench)
        power = power_report(results)
        values = measurements(bench, results)
        rows = telemetry(bench, results, values=values)
        data = {
            "preset": bench.key,
            "settings": {
                "material": bench.material,
                "angle_offset_deg": args.angle or 0.0,
                "width_scale": args.width if args.width is not None else 1.0,
                "dispersion": bench.dispersion,
                "rays_per_source": bench.ray_count,
                "wavelengths_per_source": bench.wavelengths,
                "source_count": len(bench.sources),
            },
            "surface_hits": sum(r.hits for r in results),
            "segments": sum(len(r.segments) for r in results),
            "tir_events": sum(r.tir_events for r in results),
            "termination": {"max_depth": bench.max_depth, "relative_cutoff": RELATIVE_CUTOFF},
            "power": power,
            "measurements": values,
            "telemetry": dict(rows),
        }
        if args.as_json:
            print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(f"{bench.title} ({bench.key})")
            for k, v in rows:
                print(f"  {k:18s} {v}")
            print(f"  {'escaped power':18s} {power['escaped']:.8g} / {power['launched']:.8g}")
            print(f"  {'unresolved':18s} {power['unresolved_fraction']:.5%}")
            print(f"  {'segments':18s} {data['segments']}")
            print(f"  {'TIR events':18s} {data['tir_events']}")
        return 0
    if args.command == "sheet":
        print(f"wrote {render_proof_sheet(args.output)}")
        return 0
    if args.command == "demo":
        try:
            out = render_demo_gif(args.output, frames=args.frames, fps=args.fps)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"wrote {out}")
        return 0
    if args.command == "studio":
        serve_studio(args.host, args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
