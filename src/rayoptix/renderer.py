"""HDR optical-bench renderer: additive spectral accumulation, bloom, glass and HUD."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from rayoptix import _gif
from rayoptix._output import staged_image
from rayoptix.physics import (
    LAMBDA_C,
    LAMBDA_D,
    LAMBDA_F,
    MATERIAL_NAMES,
    RELATIVE_CUTOFF,
    TraceResult,
    abbe_number,
    critical_angle,
    power_report,
    prism_min_deviation,
    rainbow_angle,
    refractive_index,
    trace_source,
)
from rayoptix.presets import Bench, configure, get_preset, list_presets

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
BG = np.array([5.0, 6.0, 12.0])
LOG_GAIN = 24.0
REF_PCT = 99.5
GLASS_TINT = {
    "bk7": (90, 170, 255),
    "sf11": (150, 140, 255),
    "water": (70, 190, 255),
    "diamond": (170, 220, 255),
}


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    if bold:
        name += "-Bold"
    try:
        return ImageFont.truetype(str(FONT_DIR / f"{name}.ttf"), size)
    except OSError:
        return ImageFont.load_default()


@dataclass
class View:
    bounds: tuple[float, float, float, float]
    width: int
    height: int
    ox: float = 0.0
    oy: float = 0.0
    box: tuple[float, float, float, float] | None = None  # pixel rect to clip to

    def __post_init__(self) -> None:
        xmin, xmax, ymin, ymax = self.bounds
        if self.box is None:
            self.box = (self.ox, self.oy, self.ox + self.width, self.oy + self.height)
        bx0, by0, bx1, by1 = self.box
        self.sx = (bx1 - bx0) / (xmax - xmin)
        self.sy = (by1 - by0) / (ymax - ymin)
        s = min(self.sx, self.sy)
        # uniform scale, centred
        self.sx = self.sy = s
        self.cx = 0.5 * (bx0 + bx1) - 0.5 * (xmin + xmax) * s
        self.cy = 0.5 * (by0 + by1) + 0.5 * (ymin + ymax) * s

    def px(self, p) -> tuple[float, float]:
        return (self.cx + p[0] * self.sx, self.cy - p[1] * self.sy)


def _splat_segment(buf: np.ndarray, view: View, p0, p1, rgb: np.ndarray, weight: float) -> None:
    x0, y0 = view.px(p0)
    x1, y1 = view.px(p1)
    bx0, by0, bx1, by1 = view.box
    # Clip before sampling. The zoom panels see only a small part of each ray.
    dx, dy = x1 - x0, y1 - y0
    start, end = 0.0, 1.0
    for point, delta, low, high in ((x0, dx, bx0 - 1, bx1), (y0, dy, by0 - 1, by1)):
        if delta == 0:
            if not low <= point <= high:
                return
            continue
        a, b = (low - point) / delta, (high - point) / delta
        start, end = max(start, min(a, b)), min(end, max(a, b))
        if start >= end:
            return
    x1, y1 = x0 + end * dx, y0 + end * dy
    x0, y0 = x0 + start * dx, y0 + start * dy
    length = math.hypot(x1 - x0, y1 - y0)
    n = int(length * 1.6) + 2
    ts = np.linspace(0.0, 1.0, n)
    xs = x0 + (x1 - x0) * ts
    ys = y0 + (y1 - y0) * ts
    h, w = buf.shape[:2]
    ix = np.floor(xs).astype(int)
    iy = np.floor(ys).astype(int)
    fx = xs - ix
    fy = ys - iy
    amp = weight / 1.6  # per-sample so brightness is independent of sampling density
    for dx in (0, 1):
        for dy in (0, 1):
            xx = ix + dx
            yy = iy + dy
            wgt = (fx if dx else 1 - fx) * (fy if dy else 1 - fy) * amp
            ok = (xx >= max(bx0, 0)) & (xx < min(bx1, w)) & (yy >= max(by0, 0)) & (yy < min(by1, h))
            if not ok.any():
                continue
            for ch in range(3):
                np.add.at(buf[:, :, ch], (yy[ok], xx[ok]), wgt[ok] * rgb[ch])


def accumulate(
    buf: np.ndarray, view: View, results: list[TraceResult], gain: float, white_input: bool
) -> None:
    for res in results:
        for s in res.segments:
            col = np.asarray(s.color, float)
            if white_input and s.depth == 0 and s.medium == "air":
                # Each RGB column already sums to one across wavelengths.
                # Preserve the same total when whitening the shared path.
                col = np.full(3, col.mean())
            _splat_segment(buf, view, s.p0, s.p1, col, s.intensity * gain)


def _background(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w / 2) / w, (yy - h / 2) / h)
    vign = 1.0 - 0.55 * np.clip(r / 0.75, 0, 1) ** 2
    img = BG[None, None, :] * vign[:, :, None]
    return img.astype(np.float32)


def _draw_grid(img: Image.Image, view: View, step: float = 1.0) -> None:
    dr = ImageDraw.Draw(img, "RGBA")
    xmin, xmax, ymin, ymax = view.bounds
    bx0, by0, bx1, by1 = view.box
    x = math.ceil(xmin / step) * step
    while x <= xmax:
        px, _ = view.px((x, 0))
        dr.line([(px, by0), (px, by1)], fill=(70, 90, 130, 26), width=1)
        x += step
    y = math.ceil(ymin / step) * step
    while y <= ymax:
        _, py = view.px((0, y))
        dr.line([(bx0, py), (bx1, py)], fill=(70, 90, 130, 26), width=1)
        y += step
    # optical axis
    _, py = view.px((0, 0))
    if by0 <= py <= by1:
        dr.line([(bx0, py), (bx1, py)], fill=(120, 150, 200, 40), width=1)


def _glass_layer(size: tuple[int, int], view: View, bench: Bench, scale: float) -> Image.Image:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer, "RGBA")
    for body in bench.bodies:
        tint = GLASS_TINT.get(body.material, (120, 180, 255))
        pts = [view.px(p) for p in body.points]
        dr.polygon(pts, fill=(*tint, 34))
    for s in bench.surfaces:
        if not s.outline:
            continue
        if s.kind == "mirror":
            for pl in s.polyline():
                pts = [view.px(p) for p in pl]
                dr.line(pts, fill=(120, 150, 190, 90), width=max(5, int(7 * scale)))
                dr.line(pts, fill=(215, 232, 255, 255), width=max(2, int(2.6 * scale)))
            continue
        tint = GLASS_TINT.get(s.back if s.back != "air" else s.front, (140, 200, 255))
        for pl in s.polyline():
            pts = [view.px(p) for p in pl]
            dr.line(pts, fill=(*tint, 70), width=max(4, int(5 * scale)))
            dr.line(pts, fill=(200, 232, 255, 235), width=max(1, int(1.5 * scale)))
    return layer


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur (NumPy only)."""
    rad = max(1, int(3 * sigma))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = np.zeros_like(img)
    pad = np.pad(img, ((0, 0), (rad, rad), (0, 0)), mode="edge")
    tmp = np.zeros_like(img)
    for i, kv in enumerate(k):
        tmp += kv * pad[:, i : i + img.shape[1], :]
    pad = np.pad(tmp, ((rad, rad), (0, 0), (0, 0)), mode="edge")
    for i, kv in enumerate(k):
        out += kv * pad[i : i + img.shape[0], :, :]
    return out


def tone_map(base: np.ndarray, hdr: np.ndarray, exposure: float) -> np.ndarray:
    b1, b2, b3 = gaussian_blur(hdr, 1.1), gaussian_blur(hdr, 4.0), gaussian_blur(hdr, 12.0)
    lin = hdr * 1.0 + b1 * 0.5 + b2 * 0.32 + b3 * 0.18
    mapped = 1.0 - np.exp(-exposure * lin)
    # core whitening for very bright spots
    lum = (lin @ np.array([0.2126, 0.7152, 0.0722], np.float32))[:, :, None]
    nz = lum[lum > 1e-7]
    ref = float(np.percentile(nz, REF_PCT)) if nz.size else 1.0
    x = lum / max(ref, 1e-9) * exposure
    # logarithmic response keeps faint Fresnel branches and rainbow caustics visible
    # while the brightest caustic cores stay just below clipping.
    comp = np.log1p(LOG_GAIN * x) / math.log1p(LOG_GAIN)
    mapped = lin * comp / np.maximum(lum, 1e-9)
    peak = mapped.max(axis=2, keepdims=True)
    over = np.maximum(peak, 1.0)
    mapped = mapped / over
    # gentle highlight desaturation only where a channel would clip
    w = np.clip(peak - 1.0, 0, 1) * 0.5
    mapped = mapped * (1 - w) + np.minimum(peak, 1.0) * w
    rgb = mapped ** (1 / 2.2) * 255.0
    return base + rgb


# --------------------------------------------------------------------------- telemetry


def _axis_focus(bench: Bench, y0: float, lam: float, yy: float = 1e-4) -> float | None:
    """Probe close to the axis so spherical aberration does not bias the paraxial result."""
    res = TraceResult()
    from rayoptix.physics import trace_ray

    trace_ray(
        bench.surfaces,
        (-20.0, y0 + yy),
        (1.0, 0.0),
        lam,
        (1, 1, 1),
        1.0,
        "air",
        (-21, 80, -10, 10),
        res,
        dispersion=bench.dispersion,
        min_intensity=1e-3,
    )
    best = None
    for s in res.segments:
        if s.medium != "air" or s.p0[0] < 0.2 or s.intensity < 0.3:
            continue
        d = np.array(s.p1) - np.array(s.p0)
        if d[0] <= 0 or abs(d[1]) < 1e-12:
            continue
        xc = s.p0[0] + (y0 - s.p0[1]) / d[1] * d[0]
        if xc > s.p0[0]:
            best = float(xc)
    return best


def _marginal_focus(bench: Bench, lam: float) -> float | None:
    return _axis_focus(bench, 0.0, lam, yy=0.5 * bench.sources[0].width)


def _prism_fan(results: list[TraceResult]) -> float | None:
    """Separation of the direct, twice-transmitted 450 and 650 nm bundles in degrees."""
    directions = {}
    for result in results:
        for seg in result.segments:
            if seg.depth != 2 or seg.medium != "air" or seg.lam not in (450, 650):
                continue
            dx, dy = seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1]
            if dx == 0 and dy == 0:
                continue
            direction = math.atan2(dy, dx)
            previous = directions.setdefault(seg.lam, direction)
            if abs(math.remainder(direction - previous, math.tau)) > 1e-8:
                # Several exit faces are illuminated. There is no single fan to report.
                return None
    if len(directions) != 2:
        return None
    return math.degrees(abs(math.remainder(directions[450] - directions[650], math.tau)))


def _degrees(angle: float | None) -> float | None:
    return None if angle is None else math.degrees(angle)


def measurements(bench: Bench, results: list[TraceResult]) -> dict[str, float | None]:
    """Unrounded optical quantities shared by the CLI, HUD and studio."""
    mat, key = bench.material, bench.key
    values = {}
    if mat != "mirror":
        values["n_d"] = refractive_index(mat, LAMBDA_D, bench.dispersion)
        values["v_d"] = abbe_number(mat, bench.dispersion)
    if key == "newton-prism":
        values["min_deviation_d_deg"] = _degrees(prism_min_deviation(values["n_d"]))
        values["fan_450_650_deg"] = _prism_fan(results)
    elif key == "lens-caustics":
        fp = _axis_focus(bench, 0.0, LAMBDA_D)
        fm = _marginal_focus(bench, LAMBDA_D)
        values["paraxial_focus_x"] = fp
        values["marginal_focus_x"] = fm
        values["longitudinal_spherical_aberration"] = (
            fp - fm if fp is not None and fm is not None else None
        )
    elif key == "rainbow-droplet":
        n = refractive_index(mat, 589, bench.dispersion)
        values["primary_bow_deg"] = _degrees(rainbow_angle(n, 1))
        values["secondary_bow_deg"] = _degrees(rainbow_angle(n, 2))
    elif key == "cassegrain-telescope":
        meta = next(a.data for a in bench.annotations if a.kind == "meta")
        values["primary_focal_length"] = meta["fp"]
        values["secondary_eccentricity"] = meta["ecc"]
        values["magnification"] = meta["mag"]
        values["effective_focal_length"] = meta["fp"] * meta["mag"]
    elif key == "fiber-tir":
        n = refractive_index(mat, 532, bench.dispersion)
        values["critical_angle_532_deg"] = math.degrees(critical_angle(n, 1.0))
    elif key == "achromat-doublet":
        meta = next(a.data for a in bench.annotations if a.kind == "meta")
        for name, axis in (("singlet", "top_y"), ("doublet", "bot_y")):
            xf = _axis_focus(bench, meta[axis], LAMBDA_F)
            xc = _axis_focus(bench, meta[axis], LAMBDA_C)
            values[f"{name}_f_minus_c"] = xf - xc if xf is not None and xc is not None else None
        values["flint_v_d"] = abbe_number("sf11", bench.dispersion)
    return values


def telemetry(
    bench: Bench,
    results: list[TraceResult],
    *,
    values: dict[str, float | None] | None = None,
) -> list[tuple[str, str]]:
    if values is None:
        values = measurements(bench, results)

    def fmt(key, spec=".2f", suffix="", missing="n/a"):
        v = values[key]
        return missing if v is None else format(v, spec) + suffix

    mat, key = bench.material, bench.key
    rows = []
    if mat != "mirror":
        rows.append(("glass", MATERIAL_NAMES[mat]))
        rows.append(("n_d / V_d", f"{fmt('n_d', '.4f')} / {fmt('v_d', '.1f', missing='∞')}"))
    if key == "newton-prism":
        rows.append(("min deviation δ", fmt("min_deviation_d_deg", suffix="°", missing="no path")))
        rows.append(("fan 450–650 nm", fmt("fan_450_650_deg", suffix="°")))
    elif key == "lens-caustics":
        rows.append(("paraxial focus", f"x = {fmt('paraxial_focus_x')}"))
        rows.append(("long. sph. aberr.", fmt("longitudinal_spherical_aberration", ".3f")))
    elif key == "rainbow-droplet":
        rows.append(("primary bow", fmt("primary_bow_deg", suffix="°", missing="no bow")))
        rows.append(("secondary bow", fmt("secondary_bow_deg", suffix="°", missing="no bow")))
    elif key == "cassegrain-telescope":
        rows = [
            ("primary", f"parabola f = {fmt('primary_focal_length')}"),
            ("secondary", f"hyperbola e = {fmt('secondary_eccentricity', '.3f')}"),
            ("magnification", f"m = {fmt('magnification')}"),
            ("eff. focal len.", fmt("effective_focal_length")),
        ]
    elif key == "fiber-tir":
        rows.append(("critical angle", fmt("critical_angle_532_deg", suffix="°")))
        rows.append(("TIR bounces", f"{sum(r.tir_events for r in results)}"))
        rows.append(("lasers", "450 / 532 / 650 nm"))
    elif key == "achromat-doublet":
        rows.append(("singlet F−C", fmt("singlet_f_minus_c", "+.3f")))
        rows.append(("doublet F−C", fmt("doublet_f_minus_c", "+.3f")))
        rows.append(("flint", f"SF11  V_d {fmt('flint_v_d', '.1f', missing='∞')}"))
    if bench.dispersion != 1.0:
        rows.append(("dispersion ×", f"{bench.dispersion:.2f}"))
    rows.append(("rays traced", str(sum(s.rays * s.wavelengths for s in bench.sources))))
    rows.append(("surface hits", str(sum(r.hits for r in results))))
    return rows


def trace_report(
    bench: Bench, results: list[TraceResult], *, angle_offset: float, width_scale: float
) -> dict:
    """Use the same sampled paths for a CLI report or the Studio download."""
    values = measurements(bench, results)
    return {
        "preset": bench.key,
        "settings": {
            "material": bench.material,
            "angle_offset_deg": angle_offset,
            "width_scale": width_scale,
            "dispersion": bench.dispersion,
            "rays_per_source": bench.ray_count,
            "wavelengths_per_source": bench.wavelengths,
            "source_count": len(bench.sources),
        },
        "surface_hits": sum(r.hits for r in results),
        "segments": sum(len(r.segments) for r in results),
        "tir_events": sum(r.tir_events for r in results),
        "termination": {"max_depth": bench.max_depth, "relative_cutoff": RELATIVE_CUTOFF},
        "power": power_report(results),
        "measurements": values,
        "telemetry": dict(telemetry(bench, results, values=values)),
    }


# --------------------------------------------------------------------------- annotations


def _dashed(dr: ImageDraw.ImageDraw, p0, p1, fill, dash: float = 7.0, width: int = 1) -> None:
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if L < 1e-6:
        return
    n = max(1, int(L / dash))
    for i in range(n):
        if i % 2:
            continue
        a = i / n
        b = min(1.0, (i + 1) / n)
        dr.line(
            [
                (p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a),
                (p0[0] + (p1[0] - p0[0]) * b, p0[1] + (p1[1] - p0[1]) * b),
            ],
            fill=fill,
            width=width,
        )


class LabelPlacer:
    """Keeps annotation labels from overlapping each other."""

    def __init__(self) -> None:
        self.boxes: list[tuple[float, float, float, float]] = []

    def reserve(self, box) -> None:
        self.boxes.append(tuple(box))

    def place(self, x: float, y: float, w: float, h: float) -> tuple[float, float]:
        for _ in range(30):
            box = (x, y, x + w, y + h)
            hit = [
                b
                for b in self.boxes
                if not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
            ]
            if not hit:
                break
            y = max(b[3] for b in hit) + 3
        self.boxes.append((x, y, x + w, y + h))
        return x, y


def draw_annotations(
    img: Image.Image, view: View, bench: Bench, placer: LabelPlacer, scale: float
) -> None:
    dr = ImageDraw.Draw(img, "RGBA")
    fs = max(10, int(13 * scale))
    f = font(fs, mono=True)

    def label(p, text, color=(230, 236, 255, 235), dx=6, dy=-6):
        x, y = view.px(p)
        w = dr.textlength(text, font=f)
        if x + dx + w + 6 > img.width:
            dx = -abs(dx) - w - 6
        x = max(0, min(img.width - w - 7, x + dx))
        y = max(0, min(img.height - fs - 5, y + dy - fs))
        x, y = placer.place(x, y, w + 6, fs + 4)
        dr.rectangle([x, y, x + w + 6, y + fs + 4], fill=(6, 8, 16, 170))
        dr.text((x + 3, y + 1), text, font=f, fill=color)

    if bench.key == "rainbow-droplet":
        mat = bench.material
        axis = math.pi + math.radians(bench.sources[0].angle_deg)
        for k, col in ((1, (255, 214, 120, 200)), (2, (170, 210, 255, 170))):
            ang = rainbow_angle(refractive_index(mat, 589, bench.dispersion), k)
            if ang is None:
                continue
            for sgn in (1, -1):
                a = axis - sgn * ang
                p1 = (0.0, 0.0)
                far = 12.0
                p2 = (far * math.cos(a), far * math.sin(a))
                _dashed(dr, view.px(p1), view.px(p2), col, dash=9 * scale, width=1)
            # stacked in the dark lower-left corner, clear of beams and guides
            lp = (-6.9, -3.35) if k == 1 else (-6.9, -3.95)
            label(
                lp,
                f"{'primary' if k == 1 else 'secondary'}"
                f" {math.degrees(ang):.1f}°",
                color=col[:3] + (255,),
                dx=18 * scale,
                dy=0,
            )
            lx, ly = view.px(lp)
            dr.line(
                [(lx + 3 * scale, ly - fs / 2), (lx + 14 * scale, ly - fs / 2)],
                fill=col,
                width=2,
            )
        # antisolar axis
        x, y = math.cos(axis), math.sin(axis)
        _dashed(dr, view.px((0, 0)), view.px((12 * x, 12 * y)), (200, 200, 220, 110), dash=6 * scale)
        label((4.5 * x, 4.5 * y), "antisolar axis", color=(200, 205, 230, 230), dy=16 * scale)
    elif bench.key == "cassegrain-telescope":
        for a in bench.annotations:
            if a.kind == "dot":
                x, y = view.px(a.data["p"])
                r = 4 * scale
                dr.ellipse([x - r, y - r, x + r, y + r], outline=(255, 190, 110, 240), width=2)
                label(a.data["p"], a.data["label"], color=(255, 205, 140, 255), dy=20 * scale)
    elif bench.key == "achromat-doublet":
        meta = next(a.data for a in bench.annotations if a.kind == "meta")
        for y0, name in ((meta["top_y"], "single BK7 lens"), (meta["bot_y"], "achromatic doublet")):
            label((-5.6, y0 + 1.62), name.replace("BK7", MATERIAL_NAMES[bench.material].split()[0]), dy=0)
        for y0 in (meta["top_y"], meta["bot_y"]):
            for lam, col in ((LAMBDA_F, (110, 170, 255, 230)), (LAMBDA_C, (255, 110, 100, 230))):
                xf = _axis_focus(bench, y0, lam)
                if xf is None:
                    continue
                x, y = view.px((xf, y0))
                dr.line([(x, y - 9 * scale), (x, y + 9 * scale)], fill=col, width=2)


# --------------------------------------------------------------------------- frame


def simulate(bench: Bench) -> list[TraceResult]:
    return [
        trace_source(
            bench.surfaces,
            src,
            bench.bounds,
            dispersion=bench.dispersion,
            max_depth=bench.max_depth,
        )
        for src in bench.sources
    ]


def render_scene(
    bench: Bench,
    width: int = 960,
    height: int = 540,
    hud: bool = True,
    results: list[TraceResult] | None = None,
) -> Image.Image:
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if width < 480 or 16 * height < 9 * width:
        # Small inset captions need a minimum layout width. Scale the complete
        # composition uniformly to preserve angles and the 6x magnification.
        layout_w = max(480, min(width, 16 * height // 9))
        layout_h = max((9 * layout_w + 15) // 16, min(480, round(layout_w * height / width)))
        full = render_scene(bench, layout_w, layout_h, hud, results)
        return ImageOps.pad(full, (width, height), method=Image.Resampling.LANCZOS, color=(5, 6, 12))
    scale = width / 960
    if results is None:
        results = simulate(bench)
    view = View(bench.bounds, width, height)
    base_img = Image.fromarray(np.clip(_background(width, height), 0, 255).astype(np.uint8), "RGB")
    _draw_grid(base_img, view)
    glass = _glass_layer((width, height), view, bench, scale)
    base_img = Image.alpha_composite(base_img.convert("RGBA"), glass).convert("RGB")

    hdr = np.zeros((height, width, 3), np.float32)
    n_src_rays = sum(max(1, s.rays) for s in bench.sources)
    gain = 3.2 * n_src_rays / 24.0 * bench.exposure
    if bench.key == "fiber-tir":
        gain = 1.6
    white_input = bench.key not in ("fiber-tir",)
    accumulate(hdr, view, results, gain, white_input)
    if bench.key == "rainbow-droplet":
        # The bows carry only ~4% (primary) and ~1% (secondary) of the incident energy;
        # a separate exposure for the back-scattered branches lets them glow.
        bow = np.zeros_like(hdr)
        _accumulate_bow(bow, view, results, gain * 7.0)
        hdr += bow
    arr = tone_map(np.asarray(base_img, float), hdr, 1.0)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

    placer = LabelPlacer()
    if hud:
        _draw_hud(img, bench, results, scale, placer)
    draw_annotations(img, view, bench, placer, scale)
    if bench.key == "achromat-doublet" and all(s.angle_deg == 0 for s in bench.sources):
        _draw_focus_insets(img, bench, results, scale, view.sx)
    return img


def _accumulate_bow(buf, view: View, results: list[TraceResult], gain: float) -> None:
    for res in results:
        for s in res.segments:
            # A sphere has two transmissions and one or two internal reflections.
            # The secondary bow can scatter forward in high-index materials.
            if s.medium != "air" or s.depth not in (3, 4):
                continue
            col = np.asarray(s.color, float)
            _splat_segment(buf, view, s.p0, s.p1, col, s.intensity * gain)


def _draw_hud(img, bench: Bench, results, scale: float, placer: LabelPlacer) -> None:
    dr = ImageDraw.Draw(img, "RGBA")
    pad = max(3, int(14 * scale))
    rows = telemetry(bench, results)
    if scale < 0.65:
        # At thumbnail size reserve the available lines for optical quantities.
        rows = [(k, v) for k, v in rows if k not in ("rays traced", "surface hits")]
    fm = font(max(8, int(12 * scale)), mono=True)
    lh = max(11, int(17 * scale))
    wlab = max(dr.textlength(k, font=fm) for k, _ in rows)
    wval = max(dr.textlength(v, font=fm) for _, v in rows)
    bw = wlab + wval + max(16, 30 * scale)
    bh = lh * len(rows) + max(5, 12 * scale)
    x1 = img.width - pad
    x0 = x1 - bw
    y0 = max(1, pad - 4)

    title_size = max(11, int(22 * scale))
    ft = font(title_size, bold=True)
    fsub = font(max(9, int(12 * scale)))
    title_width = dr.textlength(bench.title, font=ft)
    subtitle_width = dr.textlength(bench.subtitle, font=fsub)
    show_subtitle = subtitle_width + pad + 12 < x0 and scale >= 0.5
    if show_subtitle:
        title_width = max(title_width, subtitle_width)
    title_height = pad + title_size + (int(20 * scale) if show_subtitle else 3)
    if title_width + pad + 8 < x0:
        title_box = (0, 0, pad + title_width + 8, title_height)
        dr.rounded_rectangle(title_box, radius=6, fill=(8, 10, 20, 200))
        dr.text((pad, pad - 2), bench.title, font=ft, fill=(240, 244, 255, 255))
        if show_subtitle:
            dr.text((pad, pad + int(26 * scale)), bench.subtitle, font=fsub, fill=(150, 170, 205, 255))
        placer.reserve(title_box)

    dr.rounded_rectangle([x0, y0, x1, y0 + bh], radius=6, fill=(8, 10, 20, 190), outline=(90, 120, 170, 150))
    for i, (k, v) in enumerate(rows):
        y = y0 + 6 * scale + i * lh
        dr.text((x0 + 9 * scale, y), k, font=fm, fill=(140, 165, 205, 255))
        dr.text((x1 - 9 * scale - dr.textlength(v, font=fm), y), v, font=fm, fill=(235, 240, 255, 255))
    placer.reserve((x0 - 4, 0, img.width, y0 + bh + 4))
    if scale < 0.65:
        return
    # footer
    footer_size = max(8, int(11 * scale))
    ff = font(footer_size, mono=True)
    foot = "rayoptix · spectral geometric optics · Snell + Fresnel + Sellmeier"
    dr.text((pad, img.height - pad - footer_size), foot, font=ff, fill=(110, 125, 160, 220))
    placer.reserve((0, img.height - pad - 10 * scale, img.width, img.height))


def _focus_view(x: float, y: float, width: int, height: int, pixels_per_unit: float) -> View:
    half_width, half_height = width / (12 * pixels_per_unit), height / (12 * pixels_per_unit)
    return View((x - half_width, x + half_width, y - half_height, y + half_height), width, height)


def _draw_focus_insets(
    img: Image.Image, bench: Bench, results: list[TraceResult], scale: float, pixels_per_unit: float
) -> None:
    meta = next(a.data for a in bench.annotations if a.kind == "meta")
    dr = ImageDraw.Draw(img, "RGBA")
    iw, ih = int(250 * scale), int(120 * scale)
    if not iw or not ih:
        return
    x0 = img.width - iw - int(18 * scale)
    for y0, name, yy in (
        (meta["top_y"], "singlet focus ×6", img.height * 0.30),
        (meta["bot_y"], "doublet focus ×6", img.height * 0.60),
    ):
        fc = _axis_focus(bench, y0, LAMBDA_D)
        if fc is None:
            continue
        y_top = int(yy)
        view = _focus_view(fc, y0, iw, ih, pixels_per_unit)
        sub = np.zeros((ih, iw, 3), np.float32)
        src_results = []
        for src, result in zip(bench.sources, results, strict=True):
            if abs(src.origin[1] - y0) >= 0.5:
                continue
            if view.bounds[1] > bench.bounds[1]:
                # A material override can move the paraxial focus beyond the main frame.
                bounds = (bench.bounds[0], view.bounds[1], *bench.bounds[2:])
                result = trace_source(bench.surfaces, src, bounds, dispersion=bench.dispersion)
            src_results.append(result)
        accumulate(sub, view, src_results, 9.0 * 13 / 24 * 1.6, True)
        panel = tone_map(np.array([4.0, 5.0, 10.0]), sub, 1.0)
        crop = Image.fromarray(np.clip(panel, 0, 255).astype(np.uint8))
        img.paste(crop, (x0, y_top))
        dr.rectangle([x0, y_top, x0 + iw, y_top + ih], outline=(110, 140, 190, 220), width=1)
        font_size = max(9, int(12 * scale))
        f = font(font_size, mono=True)
        dr.rectangle(
            (x0 + 1, y_top + 1, x0 + dr.textlength(name, font=f) + 10, y_top + font_size + 8),
            fill=(8, 10, 20, 200),
        )
        dr.text((x0 + 6, y_top + 4), name, font=f, fill=(220, 228, 250, 255))
        # axis
        ay = y_top + ih / 2
        dr.line([(x0, ay), (x0 + iw, ay)], fill=(150, 170, 210, 70), width=1)


# --------------------------------------------------------------------------- outputs


def build_bench(
    preset: str,
    *,
    beam_angle: float | None = None,
    ray_count: int | None = None,
    material: str | None = None,
    dispersion: float | None = None,
    beam_width: float | None = None,
) -> Bench:
    return configure(
        get_preset(preset),
        beam_angle=beam_angle,
        ray_count=ray_count,
        material=material,
        dispersion=dispersion,
        beam_width=beam_width,
    )


def render_frame(preset: str, width: int = 960, height: int = 540, **overrides) -> Image.Image:
    return render_scene(build_bench(preset, **overrides), width, height)


def render_proof_sheet(path: str | Path, panel_w: int = 800, panel_h: int = 450) -> Path:
    path = Path(path)
    with staged_image(path) as pending:
        _proof_sheet(panel_w, panel_h).save(pending, optimize=True)
    return path


def _proof_sheet(panel_w: int, panel_h: int) -> Image.Image:
    keys = list_presets()
    gap = 14
    head = 64
    W = panel_w * 3 + gap * 4
    H = head + panel_h * 2 + gap * 3
    sheet = Image.new("RGB", (W, H), (3, 4, 9))
    dr = ImageDraw.Draw(sheet)
    dr.text((gap + 4, 14), "rayoptix", font=font(30, bold=True), fill=(240, 244, 255))
    dr.text(
        (gap + 160, 26),
        "2D spectral geometric optics · chromatic dispersion & caustics · 6 optical benches",
        font=font(16),
        fill=(150, 170, 205),
    )
    for i, k in enumerate(keys):
        img = render_scene(get_preset(k), panel_w, panel_h)
        x = gap + (i % 3) * (panel_w + gap)
        y = head + gap + (i // 3) * (panel_h + gap)
        sheet.paste(img, (x, y))
        dr.rectangle([x - 1, y - 1, x + panel_w, y + panel_h], outline=(50, 64, 96), width=1)
    return sheet


def render_demo_gif(
    path: str | Path, frames: int = 40, fps: int = 10, width: int = 480, height: int = 270
) -> Path:
    """Prism incidence sweep followed by lens beam-angle sweep with live caustics."""
    _gif.validate(frames, fps)
    imgs: list[Image.Image] = []
    half = frames // 2
    for i in range(frames):
        if i < half:
            # half-cosine sweep: incidence offset -3.5 deg -> +3.5 deg across the prism half
            ang = -3.5 + 7.0 * (0.5 - 0.5 * math.cos(math.pi * i / max(1, half)))
            bench = build_bench("newton-prism", beam_angle=ang)
        else:
            u = (i - half) / max(1, frames - half)
            ang = 6.0 * math.sin(2 * math.pi * (u + 0.125))
            bench = build_bench("lens-caustics", beam_angle=ang)
        im = render_scene(bench, width * 2, height * 2).resize((width, height), Image.LANCZOS)
        imgs.append(im.convert("P", palette=Image.ADAPTIVE, colors=255))
    return _gif.save(path, imgs, fps)
