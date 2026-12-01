# spectra

**spectra** is a Python package for **2D acoustic (Helmholtz) and elastic (Navier) inverse scattering**.

- **Forward solvers:** high-order **Nyström discretizations** (Kress quadrature) of boundary integral equations, for sound-soft, sound-hard and penetrable obstacles (Helmholtz) and rigid obstacles (Navier), with exact disk solutions for validation.
- **Inverse solvers:** qualitative reconstruction methods: the **Linear Sampling Method (LSM)**, the **Factorization Method (FM, FM#)** and **migration**.
- **Learning-based regularization:** **DeepONet-style neural operators** and a noise-level estimator to guide LSM reconstructions (requires PyTorch).

## Requirements

Python 3.10 or newer. Dependencies (NumPy, SciPy, Matplotlib) are installed automatically; PyTorch is optional.

## Installation

To use the package:

```bash
pip install git+https://github.com/Hadrien-Montanelli/spectra.git
```

To work on the code, clone the repository and install it in editable mode:

```bash
git clone https://github.com/Hadrien-Montanelli/spectra.git
cd spectra
pip install -e ".[dev]"        # spectra + pytest
pip install -e ".[learning]"   # optional: + PyTorch for the DeepONet methods
```

## Quick start

Compute the far field of a sound-soft kite, then reconstruct it with the LSM:

```python
import numpy as np
from spectra.geometry import Kite, Obstacle
from spectra.forward.helmholtz import ForwardHelmholtz, PlaneWave
from spectra.inverse.helmholtz import InverseHelmholtz

k = 2 * np.pi                                        # wavenumber
mu = np.linspace(0, 2 * np.pi, 48, endpoint=False)   # incidence/observation angles

# Forward problem: far field of a sound-soft kite
forward = ForwardHelmholtz(
    obstacle=Obstacle(Kite(scale=0.5), bc="dirichlet"),
    wavenumber=k,
    incident=PlaneWave(wavenumber=k, angle=mu),
    ffp_grid=mu,
)
F, near_field, total_field = forward.solve()         # F has shape (48, 48)

# Inverse problem: LSM reconstruction from the far-field data
inverse = InverseHelmholtz(forward, F, method="lsm")
I, alpha = inverse.solve()                           # indicator on a 64 x 64 grid
```

More complete scripts are in [`examples/`](examples): forward and inverse problems for Helmholtz and Navier, and DeepONet training. Run them from inside the `examples/` folder.

## Tests

From the repository root, after `pip install -e ".[dev]"`:

```bash
pytest
```

The 58 tests (about 3 seconds) check the forward solvers against exact disk solutions and manufactured solutions on non-circular obstacles, and the inverse methods on a kite-shaped obstacle.

## Naming Conventions

`spectra` follows **Python PEP 8 conventions**:

- **Functions / methods:** `snake_case`
  Example: `near_field_exact_dirichlet()`, `far_field_exact_dirichlet()`

- **Classes:** `CamelCase` (acronyms in capitals)
  Example: `ForwardHelmholtz`, `InverseHelmholtz`, `Circle`, `MLP`

- **Variables:** `snake_case`
  Example: `num_points`, `boundary_buffer`

- **Constants:** `UPPER_CASE`
  Example: `EULER_GAMMA`, `POINTS_PER_WAVELENGTH`

- **Modules / packages:** `snake_case`
  Example: `geometry.py`, `forward/`, `inverse/`, `learning/`

**Exception:** matrices and operators follow the mathematical notation of the underlying papers and use capitals, e.g. `S`, `D` (single- and double-layer operators), `F` (far-field operator), `A` (system matrix), `N` (number of quadrature points).

**Docstrings** follow the [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html) format, with `Parameters` and `Returns` sections giving array shapes.

**Type hints** are given for scalar and string arguments (`k: float`, `N: int`, `center: complex`, `method: str`); arrays and objects are described in the docstrings.

**Defaults** shared across modules (resolution, grid sizes, window widths, ...) are named constants in `spectra/core/constants.py`.

Following these conventions keeps the codebase **consistent, readable, and Pythonic**, making it easier to maintain and extend.
