"""HDR optical-bench renderer: additive spectral accumulation, bloom, glass and HUD."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rayoptix.physics import (
    LAMBDA_C,
    LAMBDA_D,
    LAMBDA_F,
    MATERIAL_NAMES,
    TraceResult,
    abbe_number,
    critical_angle,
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
            col = np.array(s.color, float)
            if white_input and s.depth == 0 and s.medium == "air":
                col = np.array([1.0, 1.0, 1.0]) / max(1.0, col.sum() and 1.0)
                # whiten: incoming multi-spectral bundle sums to white already, but draw as
                # neutral white with the bundle's total energy
            inten = s.intensity
            if white_input and s.depth == 0 and s.medium == "air":
                pass
            _splat_segment(buf, view, s.p0, s.p1, col, inten * gain)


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


def _axis_focus(bench: Bench, y0: float, lam: float, yy: float = 0.12) -> float | None:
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
    return _axis_focus(bench, 0.0, lam, yy=0.47 * bench.sources[0].width)


def rainbow_angle(n: float, k: int) -> float:
    """Rainbow angle from the antisolar point after k internal reflections (Descartes)."""
    cos_i = math.sqrt((n * n - 1) / (k * (k + 2)))
    i = math.acos(cos_i)
    r = math.asin(math.sin(i) / n)
    dev = 2 * (i - r) + k * (math.pi - 2 * r)
    theta = (k - 1) * math.pi + (-1) ** (k - 1) * 0  # unused
    del theta
    # scattering angle measured from forward direction
    scat = abs(dev) % (2 * math.pi)
    if scat > math.pi:
        scat = 2 * math.pi - scat
    return math.pi - scat if k == 1 else scat - math.pi if scat > math.pi else math.pi - scat


def telemetry(bench: Bench, results: list[TraceResult]) -> list[tuple[str, str]]:
    mat = bench.material
    rows: list[tuple[str, str]] = []
    if mat in MATERIAL_NAMES and mat != "mirror":
        rows.append(("glass", MATERIAL_NAMES[mat]))
        rows.append(
            (
                "n_d / V_d",
                (
                    f"{refractive_index(mat, LAMBDA_D, bench.dispersion):.4f} / "
                    f"{abbe_number(mat):.1f}"
                ),
            )
        )
    key = bench.key
    if key == "newton-prism":
        n = refractive_index(mat, LAMBDA_D, bench.dispersion)
        dmin = math.degrees(2 * math.asin(n * 0.5) - math.pi / 3)
        nb = refractive_index(mat, 450, bench.dispersion)
        nr = refractive_index(mat, 650, bench.dispersion)
        spread = math.degrees(
            (2 * math.asin(min(1, nb * 0.5)) - math.pi / 3)
            - (2 * math.asin(nr * 0.5) - math.pi / 3)
        )
        rows.append(("min deviation δ", f"{dmin:.2f}°"))
        rows.append(("fan 450–650 nm", f"{spread:.2f}°"))
    elif key == "lens-caustics":
        fp = _axis_focus(bench, 0.0, LAMBDA_D)
        fm = _marginal_focus(bench, LAMBDA_D)
        if fp and fm:
            rows.append(("paraxial focus", f"x = {fp:.2f}"))
            rows.append(("long. sph. aberr.", f"{fp - fm:.3f}"))
    elif key == "rainbow-droplet":
        rows.append(("primary bow", f"{math.degrees(rainbow_angle(refractive_index(mat, 589, bench.dispersion), 1)):.2f}°"))
        rows.append(("secondary bow", f"{math.degrees(rainbow_angle(refractive_index(mat, 589, bench.dispersion), 2)):.2f}°"))
    elif key == "cassegrain-telescope":
        meta = next(a.data for a in bench.annotations if a.kind == "meta")
        rows = [
            ("primary", f"parabola f = {meta['fp']:.2f}"),
            ("secondary", f"hyperbola e = {meta['ecc']:.3f}"),
            ("magnification", f"m = {meta['mag']:.2f}"),
            ("eff. focal len.", f"{meta['fp'] * meta['mag']:.2f}"),
        ]
    elif key == "fiber-tir":
        n = refractive_index(mat, 532, bench.dispersion)
        rows.append(("critical angle", f"{math.degrees(critical_angle(n, 1.0)):.2f}°"))
        rows.append(("TIR bounces", f"{sum(r.tir_events for r in results)}"))
        rows.append(("lasers", "450 / 532 / 650 nm"))
    elif key == "achromat-doublet":
        meta = next(a.data for a in bench.annotations if a.kind == "meta")
        st, sb = meta["top_y"], meta["bot_y"]
        s_f = _axis_focus(bench, st, LAMBDA_F)
        s_c = _axis_focus(bench, st, LAMBDA_C)
        d_f = _axis_focus(bench, sb, LAMBDA_F)
        d_c = _axis_focus(bench, sb, LAMBDA_C)
        if None not in (s_f, s_c):
            rows.append(("singlet F−C", f"{s_c - s_f:+.3f}"))
        if None not in (d_f, d_c):
            rows.append(("doublet F−C", f"{d_c - d_f:+.3f}"))
        rows.append(("flint", f"SF11  V_d {abbe_number('sf11'):.1f}"))
    if bench.dispersion != 1.0:
        rows.append(("dispersion ×", f"{bench.dispersion:.2f}"))
    rows.append(("rays traced", f"{sum(r.hits for r in results)} hits"))
    return rows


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
        x, y = placer.place(x + dx, y + dy - fs, w + 6, fs + 4)
        dr.rectangle([x, y, x + w + 6, y + fs + 4], fill=(6, 8, 16, 170))
        dr.text((x + 3, y + 1), text, font=f, fill=color)

    if bench.key == "rainbow-droplet":
        mat = bench.material
        for k, col in ((1, (255, 214, 120, 200)), (2, (170, 210, 255, 170))):
            ang = rainbow_angle(refractive_index(mat, 589, bench.dispersion), k)
            for sgn in (1, -1):
                a = math.pi - sgn * ang
                p1 = (0.0, 0.0)
                far = 12.0
                p2 = (far * math.cos(a), far * math.sin(a))
                _dashed(dr, view.px(p1), view.px(p2), col, dash=9 * scale, width=1)
            a = math.pi - ang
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
        _dashed(dr, view.px((0, 0)), view.px((-12, 0)), (200, 200, 220, 110), dash=6 * scale)
        label((-6.6, 0.0), "antisolar axis", color=(200, 205, 230, 230), dy=16 * scale)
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
    _accumulate_white(hdr, view, results, gain, white_input)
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
    if bench.key == "achromat-doublet":
        _draw_focus_insets(img, bench, scale)
    return img


def _accumulate_white(hdr, view, results, gain, white_input) -> None:
    for res in results:
        for s in res.segments:
            col = np.asarray(s.color, float)
            inten = s.intensity
            if white_input and s.depth == 0 and s.medium == "air":
                # Per-wavelength weights sum to 1 across the spectrum; draw the shared path
                # as neutral light carrying that wavelength's share of the energy.
                _splat_segment(hdr, view, s.p0, s.p1, np.ones(3) * col.sum() / 1.0 * 1.0, inten * gain * 0.0 + inten * gain * (col.sum()))
                continue
            _splat_segment(hdr, view, s.p0, s.p1, col / max(col.max(), 1e-9) * min(1.0, col.sum() * 3.0) ** 0.0, inten * gain * col.sum() * 3.0)


def _accumulate_bow(buf, view: View, results: list[TraceResult], gain: float) -> None:
    for res in results:
        for s in res.segments:
            if s.medium != "air" or s.depth < 3:
                continue
            d = np.array(s.p1) - np.array(s.p0)
            if d[0] >= 0:  # only rays travelling back toward the Sun side
                continue
            col = np.asarray(s.color, float)
            c = col / max(col.max(), 1e-9)
            _splat_segment(buf, view, s.p0, s.p1, c, s.intensity * gain * col.sum() * 3.0)


def _draw_hud(img, bench: Bench, results, scale: float, placer: LabelPlacer) -> None:
    dr = ImageDraw.Draw(img, "RGBA")
    pad = int(14 * scale)
    ft = font(max(13, int(22 * scale)), bold=True)
    fsub = font(max(9, int(12 * scale)))
    dr.text((pad, pad - 2), bench.title, font=ft, fill=(240, 244, 255, 255))
    dr.text((pad, pad + int(26 * scale)), bench.subtitle, font=fsub, fill=(150, 170, 205, 255))
    tb = dr.textbbox((pad, pad), bench.title, font=ft)
    placer.reserve((0, 0, max(tb[2], pad + dr.textlength(bench.subtitle, font=fsub)) + 8, pad + 44 * scale))

    rows = telemetry(bench, results)
    fm = font(max(9, int(12 * scale)), mono=True)
    lh = int(17 * scale)
    wlab = max(dr.textlength(k, font=fm) for k, _ in rows)
    wval = max(dr.textlength(v, font=fm) for _, v in rows)
    bw = wlab + wval + 30 * scale
    bh = lh * len(rows) + 12 * scale
    x1 = img.width - pad
    x0 = x1 - bw
    y0 = pad - 4
    dr.rounded_rectangle([x0, y0, x1, y0 + bh], radius=6, fill=(8, 10, 20, 190), outline=(90, 120, 170, 150))
    for i, (k, v) in enumerate(rows):
        y = y0 + 6 * scale + i * lh
        dr.text((x0 + 9 * scale, y), k, font=fm, fill=(140, 165, 205, 255))
        dr.text((x1 - 9 * scale - dr.textlength(v, font=fm), y), v, font=fm, fill=(235, 240, 255, 255))
    placer.reserve((x0 - 4, 0, img.width, y0 + bh + 4))
    # footer
    ff = font(max(8, int(11 * scale)), mono=True)
    foot = "rayoptix · spectral geometric optics · Snell + Fresnel + Sellmeier"
    dr.text((pad, img.height - pad - 4 * scale), foot, font=ff, fill=(110, 125, 160, 220))
    placer.reserve((0, img.height - pad - 10 * scale, img.width, img.height))


def _draw_focus_insets(img: Image.Image, bench: Bench, scale: float) -> None:
    meta = next(a.data for a in bench.annotations if a.kind == "meta")
    dr = ImageDraw.Draw(img, "RGBA")
    iw, ih = int(250 * scale), int(120 * scale)
    x0 = img.width - iw - int(18 * scale)
    for y0, name, yy in (
        (meta["top_y"], "singlet focus ×6", img.height * 0.30),
        (meta["bot_y"], "doublet focus ×6", img.height * 0.60),
    ):
        fc = _axis_focus(bench, y0, LAMBDA_D) or 6.2
        vb = (fc - 1.1, fc + 1.1, y0 - 0.52, y0 + 0.52)
        y_top = int(yy)
        view = View(vb, iw, ih, box=(x0, y_top, x0 + iw, y_top + ih))
        sub = np.zeros((img.height, img.width, 3), np.float32)
        src_results = []
        for src in bench.sources:
            if abs(src.origin[1] - y0) < 0.5:
                src_results.append(
                    trace_source(
                        bench.surfaces, src, (-6, 12, -4, 4), dispersion=bench.dispersion
                    )
                )
        _accumulate_white(sub, view, src_results, 9.0 * 13 / 24 * 1.6, True)
        panel = np.zeros((img.height, img.width, 3), float) + np.array([4.0, 5.0, 10.0])
        panel = tone_map(panel, sub, 1.0)
        crop = Image.fromarray(np.clip(panel, 0, 255).astype(np.uint8)).crop(
            (x0, y_top, x0 + iw, y_top + ih)
        )
        img.paste(crop, (x0, y_top))
        dr.rectangle([x0, y_top, x0 + iw, y_top + ih], outline=(110, 140, 190, 220), width=1)
        f = font(max(9, int(12 * scale)), mono=True)
        dr.text((x0 + 6, y_top + 4), name, font=f, fill=(220, 228, 250, 255))
        # axis
        _, ay = view.px((fc, y0))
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)
    return path


def render_demo_gif(
    path: str | Path, frames: int = 40, fps: int = 10, width: int = 480, height: int = 270
) -> Path:
    """Prism incidence sweep followed by lens beam-angle sweep with live caustics."""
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(
        path,
        save_all=True,
        append_images=imgs[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=False,  # keep every frame even when neighbours quantise identically
    )
    return path
