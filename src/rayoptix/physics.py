"""First-principles 2D spectral geometric optics.

Exact analytic ray-surface intersections (segments, circular arcs, parabolas,
hyperbolas), vector Snell's law, unpolarised Fresnel reflectance with total
internal reflection, Sellmeier chromatic dispersion and CIE-inspired spectral
colour mapping. Every dielectric hit splits the ray into reflected and
transmitted branches (non-sequential recursive tracing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

LAMBDA_MIN = 400.0
LAMBDA_MAX = 700.0
LAMBDA_D = 587.56  # helium d-line
LAMBDA_F = 486.13  # hydrogen F-line
LAMBDA_C = 656.27  # hydrogen C-line
EPS = 1e-9
RELATIVE_CUTOFF = 2e-5
MIRROR_REFLECTANCE = 0.985

# Sellmeier coefficients: n^2 - 1 = sum(B_i * lambda^2 / (lambda^2 - C_i)), lambda in um.
SELLMEIER: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "bk7": (
        (1.03961212, 0.231792344, 1.01046945),
        (0.00600069867, 0.0200179144, 103.560653),
    ),
    "sf11": (
        (1.73759695, 0.313747346, 1.89878101),
        (0.013188707, 0.0623068142, 155.23629),
    ),
    "water": (
        (5.684027565e-1, 1.726177391e-1, 2.086189578e-2, 1.130748688e-1),
        (5.101829712e-3, 1.821153936e-2, 2.620722293e-2, 1.069792721e1),
    ),
    "diamond": ((4.3356, 0.3306), (0.1060**2, 0.1750**2)),
}

MATERIAL_NAMES: dict[str, str] = {
    "air": "Air",
    "bk7": "BK7 crown",
    "sf11": "SF11 flint",
    "water": "Water",
    "diamond": "Diamond",
    "mirror": "Mirror",
}
GLASS_CHOICES = ("bk7", "sf11", "water", "diamond")

Vec = tuple[float, float]


def refractive_index(material: str, lam_nm: float, dispersion: float = 1.0) -> float:
    """Sellmeier index at wavelength ``lam_nm``.

    ``dispersion`` scales the deviation from the d-line index:
    ``n = n_d + dispersion * (n(lambda) - n_d)``; 0 gives a non-dispersive glass.
    """
    if material == "air":
        return 1.0
    if material not in SELLMEIER:
        raise KeyError(f"unknown material: {material}")
    bs, cs = SELLMEIER[material]

    def n_at(lam: float) -> float:
        x = (lam / 1000.0) ** 2
        return math.sqrt(1.0 + sum(b * x / (x - c) for b, c in zip(bs, cs, strict=True)))

    n = n_at(lam_nm)
    if dispersion == 1.0:
        return n
    nd = n_at(LAMBDA_D)
    return nd + dispersion * (n - nd)


def abbe_number(material: str, dispersion: float = 1.0) -> float | None:
    """Effective V_d = (n_d - 1) / (n_F - n_C), or None for zero colour spread."""
    nd = refractive_index(material, LAMBDA_D, dispersion)
    nf = refractive_index(material, LAMBDA_F, dispersion)
    nc = refractive_index(material, LAMBDA_C, dispersion)
    return (nd - 1.0) / (nf - nc) if nf != nc else None


def prism_min_deviation(n: float) -> float | None:
    """Minimum deviation in radians through two faces of a 60° prism in air."""
    # A symmetric path requires sin(i) = n sin(30°). Grazing rays carry no flux.
    if not 1.0 <= n < 2.0:
        return None
    return 2 * math.asin(n / 2) - math.pi / 3


def rainbow_angle(n: float, k: int) -> float | None:
    """Stationary deflection from the antisolar direction in radians, if it exists."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("the number of internal reflections must be a positive integer")
    # An interior extremum needs 0 < cos(i) < 1. At n = k + 1 it collapses to the axis.
    if not 1.0 < n < k + 1:
        return None
    cos_i = math.sqrt((n * n - 1) / (k * (k + 2)))
    i = math.acos(cos_i)
    r = math.asin(math.sin(i) / n)
    deviation = 2 * (i - r) + k * (math.pi - 2 * r)
    return abs(math.remainder(deviation - math.pi, 2 * math.pi))


def critical_angle(n1: float, n2: float) -> float:
    """Critical angle (radians) for rays in medium n1 meeting medium n2 (n1 > n2)."""
    if n1 <= n2:
        return math.pi / 2
    return math.asin(n2 / n1)


def snell_angle(n1: float, theta1: float, n2: float) -> float | None:
    """Refracted angle from Snell's law; ``None`` when total internal reflection occurs."""
    s = n1 * math.sin(theta1) / n2
    if abs(s) > 1.0:
        return None
    return math.asin(s)


def fresnel_reflectance(n1: float, cos_i: float, n2: float, cos_t: float) -> float:
    """Unpolarised Fresnel reflectance R = (R_s + R_p) / 2."""
    rs = ((n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)) ** 2
    rp = ((n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)) ** 2
    return 0.5 * (rs + rp)


def reflect(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    return d - 2.0 * float(np.dot(d, n)) * n


def refract(d: np.ndarray, n: np.ndarray, n1: float, n2: float) -> np.ndarray | None:
    """Vector refraction. ``n`` must point against the incident direction."""
    eta = n1 / n2
    cos_i = -float(np.dot(d, n))
    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    if k < 0.0:
        return None
    t = eta * d + (eta * cos_i - math.sqrt(k)) * n
    return t / np.linalg.norm(t)


def wavelength_to_rgb(lam: float) -> tuple[float, float, float]:
    """Approximate CIE spectral colour (Bruton-style piecewise fit), 0..1."""
    if lam < 380 or lam > 780:
        return (0.0, 0.0, 0.0)
    if lam < 440:
        r, g, b = -(lam - 440) / 60, 0.0, 1.0
    elif lam < 490:
        r, g, b = 0.0, (lam - 440) / 50, 1.0
    elif lam < 510:
        r, g, b = 0.0, 1.0, -(lam - 510) / 20
    elif lam < 580:
        r, g, b = (lam - 510) / 70, 1.0, 0.0
    elif lam < 645:
        r, g, b = 1.0, -(lam - 645) / 65, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    if lam < 420:
        f = 0.3 + 0.7 * (lam - 380) / 40
    elif lam > 700:
        f = 0.3 + 0.7 * (780 - lam) / 80
    else:
        f = 1.0
    return (r * f, g * f, b * f)


def spectral_samples(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Wavelengths across the visible band and linear RGB weights that sum to white."""
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("sample count must be a positive integer")
    if count == 1:
        return np.array([LAMBDA_D]), np.ones((1, 3))
    # Both visible endpoints have zero green response. For two samples
    # use the centres of the half-bands to represent all three channels.
    lams = np.array([475.0, 625.0]) if count == 2 else np.linspace(LAMBDA_MIN, LAMBDA_MAX, count)
    cols = np.array([wavelength_to_rgb(float(w)) for w in lams]) ** 2.2
    cols = cols / np.maximum(cols.sum(axis=0, keepdims=True), 1e-12)
    return lams, cols


# --------------------------------------------------------------------------- surfaces


@dataclass
class Surface:
    """Base optical surface separating ``front`` (normal side) and ``back`` media."""

    front: str = "air"
    back: str = "air"
    kind: str = "dielectric"  # dielectric | mirror | absorber
    group: str = ""
    outline: bool = True
    one_sided: bool = False  # mirrors: absorb rays arriving on the geometric-normal side

    def hit(self, o: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray] | None:
        raise NotImplementedError

    def polyline(self) -> list[np.ndarray]:
        raise NotImplementedError


@dataclass
class Segment(Surface):
    a: Vec = (0.0, 0.0)
    b: Vec = (1.0, 0.0)

    def hit(self, o: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray] | None:
        a = np.asarray(self.a, float)
        e = np.asarray(self.b, float) - a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-14:
            return None
        ao = a - o
        t = (ao[0] * e[1] - ao[1] * e[0]) / den
        u = (ao[0] * d[1] - ao[1] * d[0]) / den
        if t <= EPS or u < -1e-12 or u > 1 + 1e-12:
            return None
        n = np.array([e[1], -e[0]])
        return t, n / np.linalg.norm(n)

    def polyline(self) -> list[np.ndarray]:
        return [np.array([self.a, self.b], float)]


@dataclass
class Arc(Surface):
    """Circular arc: centre, radius, angular range [t0, t1] in radians (CCW).

    The geometric normal points away from the centre, so ``front`` is the outside medium.
    """

    c: Vec = (0.0, 0.0)
    r: float = 1.0
    t0: float = 0.0
    t1: float = 2 * math.pi

    def hit(self, o: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray] | None:
        c = np.asarray(self.c, float)
        oc = o - c
        # Perpendicular distance avoids subtracting two large squared
        # distances when the origin is far from a small circular target.
        a = float(np.dot(d, d))
        if a == 0:
            return None
        b = float(np.dot(oc, d))
        cross = float(oc[0] * d[1] - oc[1] * d[0])
        disc = a * self.r * self.r - cross * cross
        if disc < 0:
            return None
        sq = math.sqrt(disc)
        for offset in (-sq, sq):
            t = (offset - b) / a
            if t <= EPS:
                continue
            radial = (offset * d + cross * np.array([d[1], -d[0]])) / a
            if self._in_range(radial):
                return t, radial / self.r
        return None

    def _in_range(self, v: np.ndarray) -> bool:
        if self.t1 - self.t0 >= 2 * math.pi - 1e-12:
            return True
        ang = math.atan2(v[1], v[0])
        rel = (ang - self.t0) % (2 * math.pi)
        span = self.t1 - self.t0
        return rel <= span + 1e-12 or rel >= 2 * math.pi - 1e-12

    def polyline(self) -> list[np.ndarray]:
        ts = np.linspace(self.t0, self.t1, max(24, int(abs(self.t1 - self.t0) * 40)))
        c = np.asarray(self.c, float)
        return [c + self.r * np.stack([np.cos(ts), np.sin(ts)], axis=1)]


@dataclass
class Parabola(Surface):
    """Mirror x = xv + s * y^2 / (4 f): vertex (xv, 0); s < 0 opens toward -x.

    Focus lies at (xv + s * f, 0). ``half`` limits |y|; ``gap`` cuts out |y| < gap.
    """

    xv: float = 0.0
    f: float = 1.0
    s: float = -1.0
    half: float = 1.0
    gap: float = 0.0
    kind: str = "mirror"

    def x_of(self, y):
        return self.xv + self.s * np.asarray(y) ** 2 / (4 * self.f)

    def hit(self, o: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray] | None:
        k = self.s / (4 * self.f)
        qa = k * d[1] ** 2
        qb = 2 * k * o[1] * d[1] - d[0]
        qc = k * o[1] ** 2 + self.xv - o[0]
        for t in _quadratic_roots(qa, qb, qc):
            if t <= EPS:
                continue
            y = o[1] + t * d[1]
            if abs(y) > self.half + 1e-12 or abs(y) < self.gap - 1e-12:
                continue
            n = np.array([1.0, -2 * k * y])
            return t, n / np.linalg.norm(n)
        return None

    def polyline(self) -> list[np.ndarray]:
        spans = (
            [(-self.half, self.half)]
            if self.gap <= 0
            else [(-self.half, -self.gap), (self.gap, self.half)]
        )
        parts = []
        for ya, yb in spans:
            ys = np.linspace(ya, yb, 120)
            parts.append(np.stack([np.asarray(self.x_of(ys), float), ys], axis=1))
        return parts


@dataclass
class Hyperbola(Surface):
    """Left branch of (x - xc)^2 / a^2 - y^2 / b^2 = 1 with |y| <= half.

    Foci at (xc -/+ c, 0), c = sqrt(a^2 + b^2).
    """

    xc: float = 0.0
    a: float = 1.0
    b: float = 1.0
    half: float = 1.0
    kind: str = "mirror"

    def hit(self, o: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray] | None:
        ox = o[0] - self.xc
        ia, ib = 1 / self.a**2, 1 / self.b**2
        qa = ia * d[0] ** 2 - ib * d[1] ** 2
        qb = 2 * (ia * ox * d[0] - ib * o[1] * d[1])
        qc = ia * ox**2 - ib * o[1] ** 2 - 1
        for t in _quadratic_roots(qa, qb, qc):
            if t <= EPS:
                continue
            p = o + t * d
            if p[0] - self.xc > 0 or abs(p[1]) > self.half + 1e-12:
                continue
            n = np.array([ia * (p[0] - self.xc), -ib * p[1]])
            return t, n / np.linalg.norm(n)
        return None

    def polyline(self) -> list[np.ndarray]:
        ys = np.linspace(-self.half, self.half, 80)
        xs = self.xc - self.a * np.sqrt(1 + ys**2 / self.b**2)
        return [np.stack([xs, ys], axis=1)]


def _quadratic_roots(a: float, b: float, c: float) -> tuple[float, ...]:
    a, b, c = float(a), float(b), float(c)
    if a == 0.0:
        if b == 0.0:
            return ()
        root = -c / b
        return (root,) if math.isfinite(root) else ()
    disc = b * b - 4 * a * c
    if disc < 0:
        return ()
    # Compute the larger root without cancellation and recover the other
    # from their product. Near-axis rays can have roots many orders apart.
    q = -0.5 * (b + math.copysign(math.sqrt(disc), b))
    if q == 0:
        return (0.0,)
    r1, r2 = q / a, c / q
    return tuple(t for t in sorted((r1, r2)) if math.isfinite(t))


def polygon(points: list[Vec], material: str, group: str = "glass") -> list[Surface]:
    """Closed polygon of dielectric edges with explicit inside/outside media."""
    pts = [np.asarray(p, float) for p in points]
    centroid = np.mean(pts, axis=0)
    edges: list[Surface] = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        e = b - a
        n = np.array([e[1], -e[0]])
        mid = 0.5 * (a + b)
        outward = float(np.dot(n, mid - centroid)) > 0
        front, back = ("air", material) if outward else (material, "air")
        edges.append(
            Segment(front=front, back=back, group=group, a=(a[0], a[1]), b=(b[0], b[1]))
        )
    return edges


# --------------------------------------------------------------------------- tracing


@dataclass
class RaySegment:
    p0: Vec
    p1: Vec
    color: tuple[float, float, float]
    intensity: float
    lam: float
    depth: int
    medium: str


@dataclass
class PowerBudget:
    """Terminal branches in scalar source units, independent of RGB display weights."""

    launched: float = 0.0
    escaped: float = 0.0
    absorbed: float = 0.0
    mirror_loss: float = 0.0
    below_cutoff: float = 0.0
    depth_limited: float = 0.0


@dataclass
class TraceResult:
    segments: list[RaySegment] = field(default_factory=list)
    exits: list[tuple[Vec, Vec, float, float]] = field(default_factory=list)
    tir_events: int = 0
    hits: int = 0
    power: PowerBudget = field(default_factory=PowerBudget)


def power_report(results: list[TraceResult]) -> dict[str, float]:
    """Aggregate scalar power, separating absorption from numerical truncation."""
    outcomes = ("escaped", "absorbed", "mirror_loss", "below_cutoff", "depth_limited")
    totals = {
        name: math.fsum(getattr(r.power, name) for r in results)
        for name in ("launched", *outcomes)
    }
    launched = totals["launched"]
    unresolved = totals["below_cutoff"] + totals["depth_limited"]
    totals["unresolved_fraction"] = unresolved / launched if launched else 0.0
    totals["balance_error"] = launched - math.fsum(totals[k] for k in outcomes)
    return totals


@dataclass
class Source:
    """Collimated bundle: origin centre, propagation angle (deg), width, counts."""

    origin: Vec
    angle_deg: float = 0.0
    width: float = 1.0
    rays: int = 21
    wavelengths: int = 15
    intensity: float = 1.0
    offset: float = 0.0
    lam: float | None = None  # monochromatic laser wavelength (nm)
    tint: tuple[float, float, float] | None = None


def _unit(v) -> np.ndarray:
    a = np.asarray(v, float)
    if a.shape != (2,) or not np.isfinite(a).all():
        raise ValueError("direction must be a finite 2D vector")
    length = math.hypot(*a)
    if not 0 < length < math.inf:
        raise ValueError("direction must have finite nonzero length")
    return a / length


def trace_ray(
    surfaces: list[Surface],
    origin,
    direction,
    lam: float,
    color: tuple[float, float, float],
    intensity: float,
    medium: str,
    bounds: tuple[float, float, float, float],
    result: TraceResult,
    dispersion: float = 1.0,
    max_depth: int = 14,
    min_intensity: float = 2e-5,
    skip: Surface | None = None,
    *,
    sample_weight: float = 1.0,
) -> None:
    """Trace one wavelength. min_intensity is absolute in this low-level API.

    sample_weight affects scalar power accounting only. Segment intensities
    are per wavelength, since the renderer applies a separate RGB response.
    """
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError("wavelength must be finite and positive")
    if not math.isfinite(dispersion) or dispersion < 0:
        raise ValueError("dispersion must be finite and nonnegative")
    if any(not math.isfinite(x) or x < 0 for x in (intensity, min_intensity, sample_weight)):
        raise ValueError("intensity, minimum intensity and sample weight must be finite and nonnegative")
    if isinstance(max_depth, bool) or not isinstance(max_depth, (int, np.integer)) or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    origin = np.asarray(origin, float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("origin must be a finite 2D vector")
    stack = [(origin, _unit(direction), intensity, medium, 0, skip)]
    budget = result.power
    budget.launched += intensity * sample_weight
    if intensity == 0:
        return
    while stack:
        o, d, inten, med, depth, _ignore = stack.pop()
        best_t, best_s, best_n = math.inf, None, None
        for s in surfaces:
            h = s.hit(o, d)
            if h is not None and h[0] < best_t:
                best_t, best_n, best_s = h[0], h[1], s
        if best_s is None:
            budget.escaped += inten * sample_weight
            end = exit_point(o, d, bounds)
            result.segments.append(
                RaySegment((o[0], o[1]), (end[0], end[1]), color, inten, lam, depth, med)
            )
            result.exits.append(((end[0], end[1]), (d[0], d[1]), lam, inten))
            continue
        p = o + best_t * d
        result.hits += 1
        result.segments.append(
            RaySegment((o[0], o[1]), (p[0], p[1]), color, inten, lam, depth, med)
        )
        if best_s.kind == "absorber":
            budget.absorbed += inten * sample_weight
            continue
        if depth >= max_depth:
            budget.depth_limited += inten * sample_weight
            continue
        if inten < min_intensity:
            budget.below_cutoff += inten * sample_weight
            continue
        geo_n = best_n
        n = geo_n if float(np.dot(d, geo_n)) < 0 else -geo_n
        if best_s.kind == "mirror":
            if best_s.one_sided and float(np.dot(d, geo_n)) < 0:
                budget.absorbed += inten * sample_weight
                continue  # back of the mirror: central obstruction / coating
            r = reflect(d, n)
            budget.mirror_loss += inten * (1 - MIRROR_REFLECTANCE) * sample_weight
            stack.append((p + r * 1e-7, r, inten * MIRROR_REFLECTANCE, med, depth + 1, best_s))
            continue
        side_is_front = float(np.dot(d, geo_n)) < 0
        m_in, m_out = (
            (best_s.front, best_s.back) if side_is_front else (best_s.back, best_s.front)
        )
        n1 = refractive_index(m_in, lam, dispersion)
        n2 = refractive_index(m_out, lam, dispersion)
        cos_i = -float(np.dot(d, n))
        sin2_t = (n1 / n2) ** 2 * max(0.0, 1 - cos_i * cos_i)
        r_dir = reflect(d, n)
        if sin2_t >= 1.0:
            result.tir_events += 1
            stack.append((p + r_dir * 1e-7, r_dir, inten, m_in, depth + 1, best_s))
            continue
        cos_t = math.sqrt(1 - sin2_t)
        refl = fresnel_reflectance(n1, cos_i, n2, cos_t)
        t_dir = refract(d, n, n1, n2)
        reflected = inten * refl
        transmitted = inten * (1 - refl)
        if reflected > 0 and reflected >= min_intensity:
            stack.append((p + r_dir * 1e-7, r_dir, reflected, m_in, depth + 1, best_s))
        else:
            budget.below_cutoff += reflected * sample_weight
        if t_dir is not None and transmitted > 0 and transmitted >= min_intensity:
            stack.append((p + t_dir * 1e-7, t_dir, transmitted, m_out, depth + 1, best_s))
        else:
            budget.below_cutoff += transmitted * sample_weight


def exit_point(
    o: np.ndarray, d: np.ndarray, bounds: tuple[float, float, float, float]
) -> np.ndarray:
    """Far boundary of the visible ray, including sources outside the view."""
    near, far = 0.0, math.inf
    for low, high, origin, direction in (
        (*bounds[:2], o[0], d[0]),
        (*bounds[2:], o[1], d[1]),
    ):
        if abs(direction) <= 1e-15:
            if not low <= origin <= high:
                return o
            continue
        a, b = (low - origin) / direction, (high - origin) / direction
        near = max(near, min(a, b))
        far = min(far, max(a, b))
        if near > far:
            return o
    return o + far * d if math.isfinite(far) else o


def trace_source(
    surfaces: list[Surface],
    source: Source,
    bounds: tuple[float, float, float, float],
    dispersion: float = 1.0,
    max_depth: int = 14,
    medium: str = "air",
    spectral: bool = True,
) -> TraceResult:
    """Trace equal-power wavelength samples at each spatial position.

    Use a relative cutoff for each launch so refining the sampling does not
    change the number of Fresnel branches followed along the same path.
    """
    for count in (source.rays, source.wavelengths):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("ray and wavelength counts must be positive integers")
    if not math.isfinite(source.angle_deg) or not math.isfinite(source.offset):
        raise ValueError("source angle and offset must be finite")
    if not math.isfinite(source.width) or source.width < 0:
        raise ValueError("source width must be finite and nonnegative")
    if not math.isfinite(source.intensity) or source.intensity < 0:
        raise ValueError("source intensity must be finite and nonnegative")
    result = TraceResult()
    ang = math.radians(source.angle_deg)
    d = np.array([math.cos(ang), math.sin(ang)])
    lat = np.array([-d[1], d[0]])
    if source.lam is not None:
        rgb = np.array(source.tint or wavelength_to_rgb(source.lam), float) ** 2.2
        lams, cols = np.array([source.lam]), np.array([rgb / max(rgb.max(), 1e-9)])
    elif spectral:
        lams, cols = spectral_samples(source.wavelengths)
    else:
        lams, cols = np.array([LAMBDA_D]), np.array([[1.0, 1.0, 1.0]])
    offs = (
        np.linspace(-0.5, 0.5, source.rays) * source.width
        if source.rays > 1
        else np.array([0.0])
    )
    per = source.intensity / source.rays
    for off in offs:
        o = np.asarray(source.origin, float) + lat * (off + source.offset)
        for lam, col in zip(lams, cols, strict=True):
            trace_ray(
                surfaces,
                o,
                d,
                float(lam),
                tuple(float(c) for c in col),
                per,
                medium,
                bounds,
                result,
                dispersion=dispersion,
                max_depth=max_depth,
                min_intensity=per * RELATIVE_CUTOFF,
                sample_weight=1.0 / len(lams),
            )
    return result
