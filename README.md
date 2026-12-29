# LineIntegralConvolutions (`vegtamr`; alias for Odin the Wanderer)

Arrows and streamlines only show a vector field where they are drawn, so the structure between them is easily lost. A Line Integral Convolution (LIC) shows the field everywhere at once, by smearing noise along its streamlines, and is widely used in areas such as weather modelling and plasma physics. I could not find a simple, up-to-date implementation in Python, so I wrote `vegtamr`, which computes LICs of 2D vector fields on uniform grids and plots them.

| Platform | Name |
|---|---|
| [GitHub](https://github.com/AstroKriel/LineIntegralConvolutions) | `LineIntegralConvolutions` |
| [PyPI](https://pypi.org/project/line-integral-convolutions/) | `line-integral-convolutions` |
| Python (import) | `vegtamr` |

A modified version of the Lotka-Volterra equations (left), and a pattern of swirls (right):

<p align="center">
  <img src="https://raw.githubusercontent.com/AstroKriel/LineIntegralConvolutions/refs/heads/main/gallery/lic_lotka_volterra.png" width="49%" alt="LIC of the modified Lotka-Volterra equations" />
  <img src="https://raw.githubusercontent.com/AstroKriel/LineIntegralConvolutions/refs/heads/main/gallery/lic_swirls.png" width="49%" alt="LIC of a pattern of swirls" />
</p>

---

## Getting set up

To use the library, install it from PyPI:

```bash
pip install line-integral-convolutions
```

To run the demos or change the code, clone the repository and install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AstroKriel/LineIntegralConvolutions.git
cd LineIntegralConvolutions
uv sync
```

To use that clone from another project, run this from the other project:

```bash
uv add --editable <path/to/LineIntegralConvolutions>
```

---

## Quick start

### Running the example

```bash
uv run demos/demo_lic.py
```

This saves smaller versions of the two figures above in `demos/`.

### Using the interface

`lic.compute_lic_with_postprocessing` is the main entry point. It computes the LIC, then sharpens it with a highpass filter and evens out its intensity:

```python
from matplotlib import pyplot as mpl_plot
from vegtamr import lic
from vegtamr.utils import plots, vfields

## generate a sample vector field
num_cells = 500
vfield_config = vfields.generate_swirls_vfield(num_cells)
vfield = vfield_config.vfield
streamlength = vfield_config.streamlength

## apply the lic
sfield = lic.compute_lic_with_postprocessing(
    vfield=vfield,
    streamlength=streamlength,  # brush stroke length
    num_lic_passes=3,  # number of brush strokes
    use_filter=True,
    filter_sigma=5e-2 * num_cells,  # tube thickness
    use_equalize=True,
)

## and now plot!
figure, ax = mpl_plot.subplots()
plots.plot_lic(
    ax=ax,
    sfield=sfield,
    vfield=vfield,
    cmap_name="pink",
)
mpl_plot.show()
```

Streamlines wrap around the edges of the domain by default, which suits periodic fields. If your field is not periodic, set `use_periodic_BCs=False`, which changes pixels within about one `streamlength` of an edge, as `demos/demo_boundaries.py` shows.

> **Note:** for a darker look, pass `plot_lic` a `cmap_range` such as `(0.0, 0.75)`, which uses only that part of the colormap and does not clip the data.

### Matching the axis order of your array

Arrays are read as `[row, col]` by default, where rows run along y and columns along x. If yours is indexed `[x, y]`, as simulation data often is, set `data_format="xy"`, and the LIC comes back as `[x, y]` too. The vector components are ordered (x, y) either way. An array read in the wrong order does not raise an error; its field lines come out mirrored about the diagonal.

> **Note:** NumPy names these the other way around: `numpy.meshgrid` with `indexing="ij"` gives arrays indexed `[x, y]`, which need `data_format="xy"` here. `plot_lic` always reads `[row, col]`.

### Choosing the parameters

Choose a `streamlength` close to the correlation length, in cells, of the structures that you want to highlight. The highpass filter (`use_filter`) sets the thickness of the tubes through `filter_sigma`, and `use_equalize` evens out the intensity. `demos/demo_streamlength.py` compares these:

<img src="https://raw.githubusercontent.com/AstroKriel/LineIntegralConvolutions/refs/heads/main/gallery/effect_of_streamlength.png" width="100%" alt="The effect of streamlength, filtering, and equalisation" />

The width of the brush strokes is set by `seed_smoothing_sigma`, which smooths the noise that seeds the LIC, and scales with the size of the domain by default. `demos/demo_seed_smoothing.py` compares three values:

<img src="https://raw.githubusercontent.com/AstroKriel/LineIntegralConvolutions/refs/heads/main/gallery/effect_of_seed_smoothing.png" width="100%" alt="The effect of smoothing the seed" />

> **Note:** a `seed_smoothing_sigma` that is too large introduces artefacts near saddle points.

### Choosing a backend

The default backend, `"numba-parallel"`, is the fastest, and uses every core unless you set `NUMBA_NUM_THREADS`. `lic.Backends` lists the others, which are there for comparison and are passed as `backend`. One of them, `"rust-serial"`, runs the kernel from [rLIC](https://github.com/neutrinoceros/rLIC) and gives a visibly different texture. `demos/demo_backends.py` times them all.

> **Note:** the Numba backends compile on their first call in each Python process, which takes about a second.

---

## Running the test suite

```bash
uv run pytest
```

---

## Project layout

```text
LineIntegralConvolutions/
├── src/vegtamr/
│   ├── lic/  # the LIC, its backends, and the postprocessing
│   └── utils/  # plotting, and example vector fields
├── demos/  # scripts that show what each option does
├── gallery/  # the figures above
└── utests/  # unit tests
```

---

## Acknowledgements

Both the pre-compiled Rust LIC backend, [rLIC](https://github.com/neutrinoceros/rLIC), and the histogram-equalization backend, [ahe](https://github.com/neutrinoceros/ahe), were implemented by Dr. Clement Robert ([@neutrinoceros](https://github.com/neutrinoceros)). Special thanks also go to Dr. James Beattie ([@AstroJames](https://github.com/AstroJames)) for highlighting how iteration, high-pass filtering, and histogram normalisation improve the final result. Finally, Dr. Philip Mocz ([@pmocz](https://github.com/pmocz)) provided lots of helpful suggestions in restructuring and improving the codebase.

---

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
