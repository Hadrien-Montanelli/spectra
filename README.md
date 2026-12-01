## About

**spectra** is a Python package for solving **2D inverse scattering problems**.

- **Forward solver:** based on high-order **Nyström discretizations** of boundary integral equations.
- **Inverse solvers:** based on qualitative reconstruction methods such as the **Linear Sampling Method (LSM)**, the **Factorization Method (FM)**, and related variants.
- **Learning-based regularization:** supports data-driven approaches, including **DeepONet-style neural operators**, to accelerate or guide inverse reconstructions.

## Naming Conventions

`spectra` follows **Python PEP 8 conventions**:

- **Functions / methods:** `snake_case`  
  Example: `near_field_exact_dirichlet()`, `far_field_exact_dirichlet()`

- **Classes:** `CamelCase`  
  Example: `ForwardHelmholtz`, `InverseHelmholtz`, `Circle`

- **Variables:** `snake_case`  
  Example: `n_terms`, `curve_points`

- **Constants:** `UPPER_CASE`  
  Example: `TOLERANCE = 1e-10`

- **Modules / packages:** `snake_case`  
  Example: `geometry.py`, `forward/`, `inverse/`, `learning/`

Following these conventions keeps the codebase **consistent, readable, and Pythonic**, making it easier to maintain and extend.