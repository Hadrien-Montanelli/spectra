## About

**spectra** is a Python package for **2D acoustic (Helmholtz) and elastic (Navier) inverse scattering**.

- **Forward solvers:** high-order **Nyström discretizations** (Kress quadrature) of boundary integral equations, for sound-soft, sound-hard and penetrable obstacles (Helmholtz) and rigid obstacles (Navier), with exact disk solutions for validation.
- **Inverse solvers:** qualitative reconstruction methods: the **Linear Sampling Method (LSM)**, the **Factorization Method (FM, FM#)** and **migration**.
- **Learning-based regularization:** **DeepONet-style neural operators** and a noise-level estimator to guide LSM reconstructions (requires PyTorch).

## Installation

```bash
pip install -e .              # core (numpy, scipy, matplotlib)
pip install -e ".[learning]"  # + PyTorch for DeepONet
pip install -e ".[dev]"       # + pytest
```

## Tests

```bash
pytest
```

The test suite checks the forward solvers against exact disk solutions and manufactured solutions on non-circular obstacles, and the inverse methods on a kite-shaped obstacle.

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
