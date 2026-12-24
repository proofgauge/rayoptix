# rayoptix

**CPU-only 2D spectral geometric optics, chromatic dispersion & caustics ray tracer.**

`rayoptix` traces light through prisms, lenses, raindrops, fibres and telescope mirrors from
first principles: exact analytic ray–surface intersections, vector Snell's law, unpolarised
Fresnel splitting, total internal reflection and Sellmeier dispersion. Every wavelength is
painted with a CIE-inspired spectral colour and accumulated additively into an HDR
optical-bench buffer with a logarithmic response, so rainbows and caustics genuinely glow.

![demo](docs/demo.gif)

![proof sheet](docs/proof-sheet.png)

## Physics

### Ray–surface intersections
- **Segments** (prism faces, lens rims, fibre ends): solve $\mathbf{o} + t\mathbf{d} = \mathbf{a} + u(\mathbf{b}-\mathbf{a})$.
- **Circular arcs** (spherical lens surfaces, droplets, curved fibre walls): $|\mathbf{o}+t\mathbf{d}-\mathbf{c}|^2 = R^2$.
- **Parabolic mirrors** $x = x_v + s\,y^2/(4f)$ and **hyperbolic mirrors** $(x-x_c)^2/a^2 - y^2/b^2 = 1$: quadratic substitution of the ray into the conic.

### Snell's law, Fresnel splitting and TIR
$$n_1\sin\theta_1 = n_2\sin\theta_2, \qquad
R_s=\left(\frac{n_1\cos\theta_1-n_2\cos\theta_2}{n_1\cos\theta_1+n_2\cos\theta_2}\right)^2,\quad
R_p=\left(\frac{n_1\cos\theta_2-n_2\cos\theta_1}{n_1\cos\theta_2+n_2\cos\theta_1}\right)^2,\quad
R=\tfrac12(R_s+R_p)$$

Each dielectric hit spawns a reflected branch of energy $R$ and a transmitted branch of
energy $1-R$ (non-sequential recursive tracing). When $n_1\sin\theta_1 > n_2$ the ray undergoes
**total internal reflection** with $R = 1$.

### Sellmeier dispersion
$$n^2(\lambda) = 1 + \sum_i \frac{B_i\lambda^2}{\lambda^2 - C_i}, \qquad \lambda\in[400,700]\ \text{nm}$$

| Glass | $n_d$ (587.56 nm) | Abbe $V_d = (n_d-1)/(n_F-n_C)$ |
|---|---|---|
| BK7 crown | 1.5168 | 64.2 |
| SF11 flint | 1.7847 | 25.7 |
| Water | 1.3334 | 55.8 |
| Diamond | 2.4175 | 55.3 |

### Rainbow angles
For a drop of index $n$ and $k$ internal reflections, the Descartes ray satisfies
$\cos i = \sqrt{(n^2-1)/(k(k+2))}$; the deviation gives the primary bow at **42.0°** and the
secondary bow at **51.0°** from the antisolar point (water, 589 nm).

## Presets

| Key | Bench |
|---|---|
| `newton-prism` | Collimated white light through an SF11 equilateral prism, fanning into a full rainbow |
| `lens-caustics` | Thick bi-convex spherical lens with spherical aberration and a cusp caustic |
| `rainbow-droplet` | Parallel sunlight on a spherical water drop: 42° primary and 51° secondary bows |
| `cassegrain-telescope` | Parabolic primary + hyperbolic secondary focusing starlight on the Cassegrain focal plane |
| `fiber-tir` | Curved glass fibre guiding 450 / 532 / 650 nm lasers by total internal reflection |
| `achromat-doublet` | Single crown lens vs cemented crown + flint achromatic doublet, with ×6 focal insets |

## Installation

```bash
pip install -e .
# with dev tools (pytest, ruff)
pip install -e ".[dev]"
```

## CLI

```bash
rayoptix list
rayoptix render newton-prism -o prism.png
rayoptix render rainbow-droplet -o diamond-drop.png --material diamond --dispersion 1.5
rayoptix trace achromat-doublet --json
rayoptix sheet -o docs/proof-sheet.png
rayoptix demo -o docs/demo.gif
rayoptix studio --port 8765
```

Shared overrides for `render` and `trace`: `--angle` (beam angle offset, deg), `--rays`,
`--material {bk7,sf11,water,diamond}`, `--dispersion` (0 = no dispersion, 1 = physical) and
`--width` (beam-width scale).

## Studio

`rayoptix studio` starts a dark-mode local web UI (standard library only) with controls for
Preset, Beam Angle (deg), Ray Count, Glass Material (BK7 / SF11 / Water / Diamond),
Dispersion Strength and Beam Width, plus live optical telemetry.

## Development

```bash
ruff check .
pytest
```

## License

MIT © 2026 proofgauge
