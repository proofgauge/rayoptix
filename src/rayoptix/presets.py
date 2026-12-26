"""Declarative optical-bench presets: glass bodies, mirrors, sources and annotations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from rayoptix.physics import (
    GLASS_CHOICES,
    LAMBDA_MAX,
    MATERIAL_NAMES,
    Arc,
    Hyperbola,
    Parabola,
    Segment,
    Source,
    Surface,
    polygon,
    refractive_index,
)

Bounds = tuple[float, float, float, float]


@dataclass
class Body:
    """Closed outline used for drawing the translucent glass."""

    points: list[tuple[float, float]]
    material: str


@dataclass
class Annotation:
    kind: str  # line | angle | label | axis | dot
    data: dict


@dataclass
class Bench:
    key: str
    title: str
    subtitle: str
    bounds: Bounds
    surfaces: list[Surface]
    sources: list[Source]
    bodies: list[Body] = field(default_factory=list)
    annotations: list[Annotation] = field(default_factory=list)
    material: str = "bk7"
    beam_angle: float = 0.0
    beam_width: float = 1.0
    ray_count: int = 24
    wavelengths: int = 15
    dispersion: float = 1.0
    max_depth: int = 14
    exposure: float = 1.0
    hud: list[tuple[str, str]] = field(default_factory=list)


# --------------------------------------------------------------------------- lens helpers


def lens_face(
    vertex_x: float,
    radius: float,
    half: float,
    front: str,
    back: str,
    group: str = "glass",
) -> tuple[Surface, list[tuple[float, float]], tuple[tuple[float, float], tuple[float, float]]]:
    """Spherical (or flat, radius=inf) lens face with signed radius of curvature.

    Sign convention: ``radius`` > 0 means the centre of curvature lies to the right of the
    vertex. Returns (surface, polyline bottom->top, (bottom rim, top rim)).
    ``front`` is the medium on the side the geometric normal points to: outward from the
    centre for curved faces, +x for flat faces.
    """
    if math.isinf(radius):
        pb, pt = (vertex_x, -half), (vertex_x, half)
        return Segment(front=front, back=back, group=group, a=pb, b=pt), [pb, pt], (pb, pt)
    if abs(radius) < half:
        raise ValueError("lens radius must cover the clear aperture")
    cx = vertex_x + radius
    rr = abs(radius)
    dx = math.sqrt(rr * rr - half * half)
    xr = vertex_x + radius - math.copysign(dx, radius)
    pb, pt = (xr, -half), (xr, half)
    ab = math.atan2(-half, xr - cx)
    at = math.atan2(half, xr - cx)
    if radius > 0:  # cap passes through angle pi
        if ab < 0:
            ab += 2 * math.pi
        t0, t1 = at, ab
    else:  # cap passes through angle 0
        t0, t1 = ab, at
    arc = Arc(front=front, back=back, group=group, c=(cx, 0.0), r=rr, t0=t0, t1=t1)
    pts = [(float(x), float(y)) for x, y in arc.polyline()[0]]
    if pts[0][1] > pts[-1][1]:
        pts.reverse()
    return arc, pts, (pb, pt)


def _interface(vertex, radius, half, left, right):
    """Assign materials in physical left-to-right order, independent of the surface normal."""
    # Curved faces point away from their centre. A vertical segment has normal +x.
    front, back = (left, right) if 0 < radius < math.inf else (right, left)
    return lens_face(vertex, radius, half, front, back)


def _rim(left, right, inside, outside="air"):
    # A segment running left to right has a downward normal on *both* rims.
    front, back = (inside, outside) if left[1] > 0 else (outside, inside)
    return Segment(front=front, back=back, group="rim", outline=False, a=left, b=right)


def lens_element(
    x_left: float,
    thickness: float,
    r_left: float,
    r_right: float,
    half: float,
    mat_left: str,
    mat_inside: str,
    mat_right: str,
    y0: float = 0.0,
) -> tuple[list[Surface], Body]:
    """Two-faced lens (or plate) with rim edges, centred vertically at ``y0``.

    ``r_left``/``r_right`` are signed radii; r_left > 0 convex on the left, r_right < 0
    convex on the right.
    """
    fl, pl, (lb, lt) = _interface(x_left, r_left, half, mat_left, mat_inside)
    fr, pr, (rb, rt) = _interface(x_left + thickness, r_right, half, mat_inside, mat_right)
    surfaces: list[Surface] = [fl, fr]
    for left, right in ((lt, rt), (lb, rb)):
        if right[0] < left[0] - 1e-9:
            raise ValueError("lens faces cross inside the clear aperture")
        if right[0] > left[0] + 1e-9:
            surfaces.append(_rim(left, right, mat_inside, mat_left))
    outline = pl + pr[::-1]
    if y0:
        for s in surfaces:
            _shift_surface(s, y0)
        outline = [(x, y + y0) for x, y in outline]
    return surfaces, Body(outline, mat_inside)


def _shift_surface(s: Surface, dy: float) -> None:
    if isinstance(s, Segment):
        s.a = (s.a[0], s.a[1] + dy)
        s.b = (s.b[0], s.b[1] + dy)
    elif isinstance(s, Arc):
        s.c = (s.c[0], s.c[1] + dy)


def doublet(
    x_left: float,
    t1: float,
    t2: float,
    r1: float,
    r2: float,
    r3: float,
    half: float,
    crown: str,
    flint: str,
    y0: float = 0.0,
) -> tuple[list[Surface], list[Body]]:
    """Cemented crown + flint doublet: front radius r1, cemented radius r2, back radius r3."""
    f1, p1, (lb, lt) = _interface(x_left, r1, half, "air", crown)
    xc = x_left + t1
    fc, pc, (cb, ct) = _interface(xc, r2, half, crown, flint)
    f3, p3, (rb, rt) = _interface(xc + t2, r3, half, flint, "air")
    surfaces: list[Surface] = [f1, fc, f3]
    for left, right, mat in ((lt, ct, crown), (lb, cb, crown), (ct, rt, flint), (cb, rb, flint)):
        if right[0] < left[0] - 1e-9:
            raise ValueError("doublet faces cross inside the clear aperture")
        if right[0] > left[0] + 1e-9:
            surfaces.append(_rim(left, right, mat))
    body_crown = Body(p1 + pc[::-1], crown)
    body_flint = Body(pc + p3[::-1], flint)
    if y0:
        for s in surfaces:
            _shift_surface(s, y0)
        for b in (body_crown, body_flint):
            b.points = [(x, y + y0) for x, y in b.points]
    return surfaces, [body_crown, body_flint]


# --------------------------------------------------------------------------- preset builders


def _rot(p: tuple[float, float], deg: float, c: tuple[float, float] = (0.0, 0.0)):
    a = math.radians(deg)
    x, y = p[0] - c[0], p[1] - c[1]
    return (c[0] + x * math.cos(a) - y * math.sin(a), c[1] + x * math.sin(a) + y * math.cos(a))


def build_newton_prism(material: str = "sf11") -> Bench:
    side = 3.0
    h = side * math.sqrt(3) / 2
    # Tilt chosen so a beam travelling up-right at 60 deg meets the entrance face close to
    # minimum deviation (~62.6 deg for SF11 at 550 nm) and leaves down-right as a fan.
    tilt = 28.0
    pts = [_rot(p, tilt) for p in ((0.0, 2 * h / 3), (-side / 2, -h / 3), (side / 2, -h / 3))]
    surfaces = polygon(pts, material, group="prism")
    bounds = (-6.0, 6.0, -3.9, 2.1)
    ang = 60.0
    a = math.radians(ang)
    # start well outside the frame, centred on the entrance face
    target = (-1.25, -0.85)
    origin = (target[0] - 6.0 * math.cos(a), target[1] - 6.0 * math.sin(a))
    src = Source(origin=origin, angle_deg=ang, width=0.5, rays=7, wavelengths=25)
    return Bench(
        key="newton-prism",
        title="Newton Prism",
        subtitle=f"{MATERIAL_NAMES[material]} equilateral prism · white light dispersion",
        bounds=bounds,
        surfaces=surfaces,
        sources=[src],
        bodies=[Body(pts, material)],
        material=material,
        beam_angle=ang,
        beam_width=0.5,
        ray_count=7,
        wavelengths=25,
        exposure=1.0,
    )


def build_lens_caustics(material: str = "bk7") -> Bench:
    half = 1.9
    r = 4.2
    t = 1.5
    surfs, body = lens_element(-t / 2, t, r, -r, half, "air", material, "air")
    bounds = (-5.0, 9.0, -3.5, 3.5)
    src = Source(origin=(-4.8, 0.0), angle_deg=0.0, width=3.6, rays=41, wavelengths=5)
    return Bench(
        key="lens-caustics",
        title="Lens Caustics",
        subtitle="Thick bi-convex spherical lens · spherical aberration cusp",
        bounds=bounds,
        surfaces=surfs,
        sources=[src],
        bodies=[body],
        material=material,
        beam_width=3.6,
        ray_count=41,
        wavelengths=5,
    )


def build_rainbow_droplet(material: str = "water") -> Bench:
    radius = 2.0
    drop = Arc(front="air", back=material, group="droplet", c=(0.0, 0.0), r=radius)
    bounds = (-7.0, 5.0, -4.5, 4.5)
    rays = 70
    src_top = Source(
        origin=(-6.6, radius / 2), angle_deg=0.0, width=radius * 0.985, rays=rays, wavelengths=13
    )
    src_bot = Source(
        origin=(-6.6, -radius / 2), angle_deg=0.0, width=radius * 0.985, rays=rays, wavelengths=13
    )
    pts = [(float(x), float(y)) for x, y in drop.polyline()[0]]
    return Bench(
        key="rainbow-droplet",
        title="Rainbow Droplet",
        subtitle=f"{MATERIAL_NAMES[material]} sphere · stationary rays at 589 nm",
        bounds=bounds,
        surfaces=[drop],
        sources=[src_top, src_bot],
        bodies=[Body(pts, material)],
        material=material,
        beam_width=radius * 0.985,
        ray_count=rays,
        wavelengths=13,
        max_depth=9,
        exposure=1.0,
    )


def build_cassegrain(material: str = "mirror") -> Bench:
    fp = 4.0
    xv = 4.0  # primary vertex
    focus_p = xv - fp
    fc = 6.3  # Cassegrain focus (behind vertex)
    sep = fc - focus_p
    mag = 3.2  # secondary magnification
    ecc = (mag + 1) / (mag - 1)
    c = sep / 2
    a = c / ecc
    b = math.sqrt(c * c - a * a)
    xc = 0.5 * (focus_p + fc)
    sec_vertex = xc - a
    sec_half = 1.42
    prim = Parabola(xv=xv, f=fp, s=-1.0, half=3.0, gap=0.62, kind="mirror", group="primary")
    sec = Hyperbola(
        xc=xc, a=a, b=b, half=sec_half, kind="mirror", group="secondary", one_sided=True
    )
    # spider / support of secondary: nothing. Baffles omitted.
    bounds = (-6.0, 8.0, -3.5, 3.5)
    src = Source(origin=(-5.8, 0.0), angle_deg=0.0, width=5.6, rays=15, wavelengths=3)
    return Bench(
        key="cassegrain-telescope",
        title="Cassegrain Telescope",
        subtitle="Parabolic primary + hyperbolic secondary · starlight focus",
        bounds=bounds,
        surfaces=[prim, sec],
        sources=[src],
        material=material,
        beam_width=5.6,
        ray_count=15,
        wavelengths=3,
        annotations=[
            Annotation("dot", {"p": (focus_p, 0.0), "label": "prime focus"}),
            Annotation("dot", {"p": (fc, 0.0), "label": "Cassegrain focus"}),
            Annotation("meta", {"fp": fp, "fc": fc, "mag": mag, "ecc": ecc, "sec": sec_vertex}),
        ],
    )


def build_fiber_tir(material: str = "bk7") -> Bench:
    rc = 9.0  # bend radius of the centreline
    w = 0.55  # core half-width
    cy = -7.6
    a0, a1 = math.radians(132.0), math.radians(48.0)
    ro, ri = rc + w, rc - w
    c = (0.0, cy)
    outer = Arc(front="air", back=material, group="fiber", c=c, r=ro, t0=a1, t1=a0)
    inner = Arc(front=material, back="air", group="fiber", c=c, r=ri, t0=a1, t1=a0)

    def pol(r: float, a: float) -> tuple[float, float]:
        return (r * math.cos(a), cy + r * math.sin(a))

    entrance = Segment(front=material, back="air", group="end", a=pol(ri, a0), b=pol(ro, a0))
    exit_face = Segment(front="air", back=material, group="end", a=pol(ri, a1), b=pol(ro, a1))
    outline = [(float(x), float(y)) for x, y in outer.polyline()[0]] + [
        (float(x), float(y)) for x, y in inner.polyline()[0]
    ][::-1]
    bounds = (-8.0, 8.0, -1.6, 4.4)
    sources = []
    tangent = a0 - math.pi / 2  # propagation direction at the entrance (angle decreasing)
    for k, off in enumerate((-0.3, 0.0, 0.3)):
        st = pol(rc + off, a0)
        lam = (450.0, 532.0, 650.0)[k]
        back = 2.4
        sources.append(
            Source(
                origin=(st[0] - back * math.cos(tangent), st[1] - back * math.sin(tangent)),
                angle_deg=math.degrees(tangent) + (off * 9.0),
                width=0.0,
                rays=1,
                wavelengths=1,
                intensity=0.34,
                lam=lam,
            )
        )
    return Bench(
        key="fiber-tir",
        title="Fibre TIR Waveguide",
        subtitle="Curved glass core · laser beams trapped by total internal reflection",
        bounds=bounds,
        surfaces=[outer, inner, entrance, exit_face],
        sources=sources,
        bodies=[Body(outline, material)],
        material=material,
        beam_width=1.0,
        ray_count=1,
        wavelengths=1,
        max_depth=60,
        annotations=[Annotation("meta", {"rc": rc, "w": w})],
    )


def build_achromat(material: str = "bk7") -> Bench:
    half = 1.45  # positive edge thickness at the cemented interface
    # top: single BK7 bi-convex lens; bottom: crown + flint cemented doublet
    top_y, bot_y = 1.95, -1.95
    single, b1 = lens_element(-0.4, 0.8, 6.2, -6.2, half, "air", material, "air", y0=top_y)
    dbl, b2 = doublet(-0.45, 0.7, 0.32, 5.2, -2.5, -4.391, half, material, "sf11", y0=bot_y)
    bounds = (-6.0, 10.0, -4.0, 4.0)
    width = 2.7
    src_top = Source(origin=(-5.8, top_y), width=width, rays=13, wavelengths=3)
    src_bot = Source(origin=(-5.8, bot_y), width=width, rays=13, wavelengths=3)
    return Bench(
        key="achromat-doublet",
        title="Achromatic Doublet",
        subtitle=f"Single {MATERIAL_NAMES[material]} lens vs cemented doublet with SF11",
        bounds=bounds,
        surfaces=single + dbl,
        sources=[src_top, src_bot],
        bodies=[b1, *b2],
        material=material,
        beam_width=width,
        ray_count=13,
        wavelengths=3,
        annotations=[
            Annotation("meta", {"top_y": top_y, "bot_y": bot_y}),
        ],
    )


BUILDERS = {
    "newton-prism": build_newton_prism,
    "lens-caustics": build_lens_caustics,
    "rainbow-droplet": build_rainbow_droplet,
    "cassegrain-telescope": build_cassegrain,
    "fiber-tir": build_fiber_tir,
    "achromat-doublet": build_achromat,
}

PRESET_INFO = {
    "newton-prism": ("Newton Prism", "SF11 flint prism splits white light into a rainbow"),
    "lens-caustics": ("Lens Caustics", "Bi-convex lens with spherical-aberration caustic"),
    "rainbow-droplet": ("Rainbow Droplet", "Water drop: 42° primary and 51° secondary bows"),
    "cassegrain-telescope": ("Cassegrain Telescope", "Parabolic + hyperbolic mirrors"),
    "fiber-tir": ("Fibre TIR Waveguide", "Curved glass fibre guiding laser light by TIR"),
    "achromat-doublet": ("Achromatic Doublet", "Crown + flint doublet vs single lens"),
}


def list_presets() -> list[str]:
    return list(BUILDERS)


def get_preset(key: str) -> Bench:
    if key not in BUILDERS:
        raise KeyError(f"unknown preset: {key}")
    return BUILDERS[key]()


def configure(
    bench: Bench,
    *,
    beam_angle: float | None = None,
    ray_count: int | None = None,
    material: str | None = None,
    dispersion: float | None = None,
    beam_width: float | None = None,
) -> Bench:
    """Apply studio/CLI overrides. Material swap rebuilds dielectric bodies."""
    if material is not None and material != bench.material and material not in GLASS_CHOICES:
        raise ValueError("unknown glass material")
    if ray_count is not None and (not isinstance(ray_count, int) or ray_count < 1):
        raise ValueError("ray count must be a positive integer")
    if beam_angle is not None and not math.isfinite(beam_angle):
        raise ValueError("beam angle must be finite")
    if beam_width is not None and (not math.isfinite(beam_width) or beam_width <= 0):
        raise ValueError("beam width must be finite and positive")
    if material and material != bench.material and bench.key != "cassegrain-telescope":
        bench = BUILDERS[bench.key](material)
    if dispersion is not None:
        if not math.isfinite(dispersion) or dispersion < 0:
            raise ValueError("dispersion must be finite and non-negative")
        # All preset glasses have normal dispersion. The red endpoint has the lowest n.
        for glass in {body.material for body in bench.bodies}:
            if refractive_index(glass, LAMBDA_MAX, dispersion) <= 1:
                raise ValueError("dispersion places the glass index at or below air")
        bench.dispersion = dispersion
    for src in bench.sources:
        if beam_angle is not None:
            src.angle_deg += beam_angle
        if ray_count is not None:
            src.rays = ray_count
        if beam_width is not None:
            src.width *= beam_width / bench.beam_width
    if beam_angle is not None:
        bench.beam_angle += beam_angle
    if ray_count is not None:
        bench.ray_count = ray_count
    if beam_width is not None:
        bench.beam_width = beam_width
    return bench
