# rayoptix

**CPU-only 2D spectral geometric optics, chromatic dispersion & caustics ray tracer.**

`rayoptix` traces light through prisms, lenses, raindrops, fibres and telescope mirrors from
first principles: exact analytic ray–surface intersections, vector Snell's law, unpolarised
Fresnel splitting, total internal reflection and Sellmeier dispersion. Every wavelength is
painted with a CIE-inspired spectral colour and accumulated additively into an HDR
optical-bench buffer with a logarithmic response, so rainbows and caustics genuinely glow.

The original v1.0.0 examples below show the six benches. To reproduce the current
measurements and annotations, run the CLI examples below.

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
For a sphere of index $n$ in air and $k$ internal reflections, the Descartes ray satisfies
$\cos i = \sqrt{(n^2-1)/(k(k+2))}$. A stationary ray inside the aperture requires
$1 < n < k+1$. At 589 nm, water gives a **42.03°** primary bow and a **50.98°**
secondary bow measured from the direction opposite the incident beam. Diamond has no
primary bow and has a secondary bow at **167.46°**. Dashed guides rotate with the beam
and appear only for orders that exist. The angles describe the sphere even when a
narrow or tilted beam misses the stationary ray.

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

Use Python 3.11 or later in a virtual environment.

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
rayoptix sheet -o build/proof-sheet.png
rayoptix demo -o build/demo.gif
rayoptix studio --port 8765
```

### Compare two angles of incidence

```bash
rayoptix trace newton-prism --angle 0 --json > nominal.json
rayoptix trace newton-prism --angle 4 --json > tilted.json
rayoptix trace newton-prism --dispersion 0 --json > control.json
```

The 60° SF11 prism has an entrance normal at −2° and a default source direction of
60°. The two scalar Snell equations give the following results for the direct rays.

| Run | Incidence | d-line minimum deviation | 450–650 nm separation |
|---|---:|---:|---:|
| Nominal | 62° | 66.342664° | 6.044974° |
| Tilted | 66° | 66.342664° | 5.268287° |
| Dispersion off | 62° | 66.342664° | 0° |

Minimum deviation is an analytic property of a prism. At the symmetric path,
$\sin i = n_d \sin(30°)$, so there is no direct minimum for $n_d \ge 2$.
The fan separation is measured between the traced exit directions at 450 and
650 nm after two transmissions. The value is unavailable if either wavelength
has no direct exit or if the beam illuminates multiple exit directions.

### Reading a trace

- `settings` records the effective material, angle offset, width scale, dispersion,
  spatial rays per source, wavelengths per source and number of sources.
  `--angle` is a finite offset in degrees. `--width` is a positive scale and `--rays`
  is a positive integer. A single ray samples the centre of each source.
  The fibre uses three monochromatic rays of zero width, so increasing the
  count duplicates each path. The telescope uses mirrors regardless of glass choice.
- `--material` selects `bk7`, `sf11`, `water` or `diamond`. `--dispersion` scales
  the wavelength-dependent part of the index relative to the d line. Use 1 for the
  glass model, 0 for no dispersion or a higher value to exaggerate colour separation.
  The scale must be finite, non-negative and keep every glass index above air.
- `measurements` contains unrounded numbers. Keys ending in `_deg` use degrees.
  `null` marks unavailable values, including the Abbe number `v_d` at zero dispersion.
  The separate `telemetry` object contains the rounded display strings.
- Lens coordinates use the same length units as the bench. Focus values use
  on-axis probes independently of the selected tilt. The spherical lens compares
  a near-axis ray to a ray at half the beam width. The signed colour shift is
  $x_F - x_C$ at 486.13 and 656.27 nm. The sixfold insets appear for on-axis sources.
- `surface_hits` counts intersections including internally reflected branches.
  `segments` counts path segments and `tir_events` counts total internal reflections.
  The HUD ray count includes each wavelength launched. For the default prism,
  7 positions × 25 wavelengths produce 175 incident rays.

These are geometric-optics teaching models. Tracing stops at a depth or brightness
threshold. The rendered colours, glow and exposure are illustrative. Use the numeric
measurements for comparisons across runs, as fonts and image codecs may vary.

### Account for the power in a trace

```bash
rayoptix trace newton-prism --max-depth 1 --json > shallow.json
rayoptix trace newton-prism --max-depth 14 --json > deep.json
rayoptix trace cassegrain-telescope --json > mirrors.json
```

The first trace stops at the second prism face, before the second transmission.
About 85.49% of the input is unresolved, so the fan angle is unavailable. At
depth 14 the unresolved fraction falls to about 0.00116% and the direct fan
spans 6.044974°. The CLI accepts depths from 0 to 60. The `termination` object
records the active depth and cutoff.

The `power` object accounts for equal-power wavelength samples in relative
source units. The Python equivalent is `rayoptix.power_report(results)`.
Each source contributes its configured intensity once across all spatial
positions and wavelengths.

| Field | Interpretation |
| --- | --- |
| `launched` | Total input |
| `escaped` | Power on all paths leaving the optics, including misses and reflections |
| `absorbed` | Opaque stops and mirror backs |
| `mirror_loss` | Coating loss of 1.5% per reflection |
| `below_cutoff` | Weak branches omitted by the tracer |
| `depth_limited` | Power still encountering surfaces at the depth limit |
| `unresolved_fraction` | Sum of the two truncation terms divided by the input |
| `balance_error` | Input minus the five terminal terms, normally close to roundoff |

For the telescope, seven of the fifteen spatial rays strike the back of
the secondary mirror. Eight undergo two reflections. The escaping power
should therefore equal `(8/15) × 0.985² ≈ 0.51745333`. A small balance
error verifies accounting. The unresolved fraction separately describes
the amount of power whose final destination is unknown.

The source tracer now drops a dielectric branch below `2e-5` of its own
incident sample at launch. Repeating the same zero-width fibre path 100
times preserves its bounces per launch. The low-level `trace_ray` API still
takes an absolute `min_intensity`. Individual segments and exit tuples
keep their per-wavelength intensities.

RGB display weights are separate from the scalar budget. At zero dispersion
the overlapping white spectrum stays neutral as the sample count changes.
For custom broadband sources with only one or two samples, the renderer uses
a neutral d-line probe or the centres of two wavelength intervals (475 and
625 nm). Set `Source.lam` for a specific monochromatic source.

## Studio

`rayoptix studio` starts a dark-mode local web UI (standard library only) with controls for
Preset, Beam Angle offset (degrees), Ray Count per source, Glass Material
(BK7 / SF11 / Water / Diamond), Dispersion Strength and Beam Width scale.

### Save a diagram together with its measurements

Choose **Newton Prism** and click **Reset to preset**. The initial ray count
is seven spatial positions. One step to the right gives eight positions,
each sampled at 25 wavelengths. Moving the slider to zero uses the preset
count. Changing benches loads the new ray count. Use **Reset to preset**
to clear all overrides. The mirror bench disables the glass controls.

For a classroom comparison, set the angle offset to 4°, the ray count to 1
and the width scale to 1.20. The centre ray samples 25 wavelengths and
the 450–650 nm fan spans about 5.27°. **Save PNG** downloads the displayed
960 × 540 diagram. **Trace JSON** saves its settings, unrounded
measurements, termination criteria and power accounting. Both files come
from one simulation. During an edit or after an error, the old image,
measurements and download links are unavailable.

Reproduce this example from the CLI with the commands below. The trace
has the same fields as Studio's JSON. Compare the parsed values, since
indentation and numeric formatting can differ.

```sh
rayoptix render newton-prism --angle 4 --rays 1 --width 1.2 -o tilted.png
rayoptix trace newton-prism --angle 4 --rays 1 --width 1.2 --json
rayoptix render achromat-doublet --width-px 320 --height-px 180 -o inset.png
```

For small diagrams the renderer scales the complete layout to keep the
focus labels and readings separate. Extra-wide canvases get side margins
so angles and circles retain their shape. Use 960 × 540 or larger for
reading measurements. Still images and proof sheets are encoded beside
the destination and replace it after a successful save. Use regular files,
avoid concurrent writers and leave space for a temporary copy. A symbolic
link at the final output name is rejected.

## Development

```bash
ruff check .
pytest
```

## License

MIT © 2026 proofgauge

### Using Studio in a narrow window

At widths up to 800 px, use the Settings and Preview links to move between the controls and a full-width image. The browser test checks both links, the rendered preview width and the form labels at eight window sizes. If rendering fails, use Retry preview to keep the selected parameters. The test also checks recovery, a delayed response, reset and both actual downloads.

Run `python -m pytest -q tests/test_studio_exports.py` for the offline CLI,
Studio and file protection checks.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.

## GIF timing and export

Use `demo --fps 24` for a 24 fps timeline. The default is 10 fps. Accepted rates
are integers from 1 to 100. GIF stores time in 10 ms units. Rounding each frame
boundary keeps the cumulative error within 5 ms. For example, six frames at
24 fps take 250 ms. Identical frames may merge. Some viewers impose a longer
minimum delay, especially above 50 fps.

The encoder writes a temporary GIF alongside the destination, then replaces
the target once encoding succeeds. Use a regular file, allow room for the new
GIF and avoid concurrent writers. The frames are still held in memory.

Run `python -m pytest -q tests/test_gif_output.py` for the export checks.
