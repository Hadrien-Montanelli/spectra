#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Example: forward Helmholtz scattering with exact comparisons.
"""

# -------------------------
# Standard library imports
# -------------------------
from time import time

# -------------------------
# Third-party imports
# -------------------------
import matplotlib.pyplot as plt
import numpy as np

# -------------------------
# Local imports
# -------------------------
from spectra.forward.helmholtz import (
    ForwardHelmholtz,
    ForwardHelmholtzMulti,
    PlaneWave,
    PointSource,
    far_field_exact_dirichlet,
    far_field_exact_neumann,
    far_field_exact_impedance,
    far_field_exact_penetrable,
    near_field_exact_dirichlet,
    near_field_exact_neumann,
    near_field_exact_impedance,
    near_field_exact_penetrable,
    far_field_exact_dirichlet_point_source,
    far_field_exact_neumann_point_source,
    far_field_exact_penetrable_point_source,
    near_field_exact_dirichlet_point_source,
    near_field_exact_neumann_point_source,
    near_field_exact_penetrable_point_source,
)
from spectra.geometry import (
    Circle,
    Ellipse,
    Kite,
    Obstacle,
)


# -------------------------
# Plane wave
# -------------------------
k = 2 * np.pi
lam = 2 * np.pi / k

test = "fixed"
if test == "random":
    R = np.random.uniform(lam / 2, lam)
    mu = np.array(np.random.uniform(0, 2 * np.pi, 1))
    c = np.random.uniform(-lam, lam) + 1j * np.random.uniform(-lam, lam)
    n = np.random.uniform(2, 4)
elif test == "fixed":
    R, mu, c, n = lam, np.array([0.0]), 1 + 1j, 1.5
else:
    raise ValueError(f"Unknown test mode: {test}")

bc_type = "penetrable"           # "dirichlet" | "neumann" | "impedance" | "penetrable"
lam_imp = 2.0                   # impedance λ of ∂_ν u + iλ u = 0 (bc_type = "impedance")
curve = Circle(radius=R, center=c)
#curve = Ellipse(scale=R, a=1,b=1.5 ,center=c)
#curve = Kite(scale=R ,center=c)

obstacle = Obstacle(curve, bc=bc_type, refractive_index=n, impedance=lam_imp)
u_inc = PlaneWave(wavenumber=k, angle=mu)
forward = ForwardHelmholtzMulti(
    obstacle=[obstacle],
    wavenumber=k,
    incident=u_inc,
    
   )

tic = time()
ffp, nfp, tfp = forward.solve()
toc = time()
print(f"Forward computation: {toc - tic:.3f}s")

Z = forward.nfp_grid
r_obs = np.abs(Z - c)
inside = r_obs < 1.25 * R
theta = forward.ffp_grid

if bc_type == "dirichlet":
    ffp_exact = far_field_exact_dirichlet(c, R, k, theta, mu)
    nfp_exact = near_field_exact_dirichlet(c, R, k, Z, mu)
elif bc_type == "neumann":
    ffp_exact = far_field_exact_neumann(c, R, k, theta, mu)
    nfp_exact = near_field_exact_neumann(c, R, k, Z, mu)
elif bc_type == "impedance":
    ffp_exact = far_field_exact_impedance(c, R, k, lam_imp, theta, mu)
    nfp_exact = near_field_exact_impedance(c, R, k, lam_imp, Z, mu)
elif bc_type == "penetrable":
    ffp_exact = far_field_exact_penetrable(c, R, k, n, theta, mu)
    nfp_exact = near_field_exact_penetrable(c, R, k, n, Z, mu)
else:
    raise ValueError(f"Unknown boundary condition: {bc_type}")

for j in range(len(mu)):
    ffp_difference = ffp[:, j] - ffp_exact[:, j]
    ffp_error = np.linalg.norm(ffp_difference)
    print(f"Far-field error  = {ffp_error:.3e}")

    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.plot(theta, np.real(ffp[:, j]), label=fr"BEM ($\mu$={mu[j]:.2f})")
    ax.plot(theta, np.real(ffp_exact[:, j]), "--k", label=fr"Exact ($\mu$={mu[j]:.2f})")
    ax.set_title("Far field", fontsize=18)
    ax.legend()
    plt.show()

    nfp_difference = np.where(inside, 0, nfp[:, j] - nfp_exact[:, j])
    nfp_error = np.linalg.norm(nfp_difference)
    print(f"Near-field error = {nfp_error:.3e}")

    forward.plot(tfp[:, j], title="Total field")

"""
# -------------------------
# Point source
# -------------------------
k = 2 * np.pi
lam = 2 * np.pi / k

test = "random"
if test == "random":
    R = np.random.uniform(lam / 2, lam)
    y = np.array(
        np.random.uniform(-10, -5, 1)
        + 1j * np.random.uniform(-10, 10, 1)
    )
    c = np.random.uniform(-lam, lam) + 1j * np.random.uniform(-lam, lam)
    n = np.random.uniform(2, 4)
elif test == "fixed":
    R, y, c, n = lam, np.array([-10.0]), 1 + 1j, 2
else:
    raise ValueError(f"Unknown test mode: {test}")

bc_type = "penetrable"
curve = Circle(radius=R, center=c)
obstacle = Obstacle(curve, bc=bc_type, refractive_index=n)
u_inc = PointSource(wavenumber=k, location=y)
forward = ForwardHelmholtz(
    obstacle=obstacle,
    wavenumber=k,
    incident=u_inc,
)

tic = time()
ffp, nfp, tfp = forward.solve()
toc = time()
print(f"Forward computation: {toc - tic:.3f}s")

Z = forward.nfp_grid
r_obs = np.abs(Z - c)
inside = r_obs < 4 * R
theta = forward.ffp_grid

if bc_type == "dirichlet":
    ffp_exact = far_field_exact_dirichlet_point_source(c, R, k, theta, y)
    nfp_exact = near_field_exact_dirichlet_point_source(c, R, k, Z, y)
    ffp_exact = ffp_exact[:, None]
elif bc_type == "neumann":
    ffp_exact = far_field_exact_neumann_point_source(c, R, k, theta, y)
    nfp_exact = near_field_exact_neumann_point_source(c, R, k, Z, y)
    ffp_exact = ffp_exact[:, None]
elif bc_type == "penetrable":
    ffp_exact = far_field_exact_penetrable_point_source(c, R, k, n, theta, y)
    nfp_exact = near_field_exact_penetrable_point_source(c, R, k, n, Z, y)
else:
    raise ValueError(f"Unknown boundary condition: {bc_type}")

for j in range(ffp.shape[1]):
    ffp_difference = ffp[:, j] - ffp_exact[:, j]
    ffp_error = np.linalg.norm(ffp_difference)
    print(f"Far-field error  = {ffp_error:.3e}")

    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.plot(theta, np.real(ffp[:, j]), label=fr"BEM ($\mu$={mu[j]:.2f})")
    ax.plot(theta, np.real(ffp_exact[:, j]), "--k", label=fr"Exact ($\mu$={mu[j]:.2f})")
    ax.set_title("Far field", fontsize=18)
    ax.legend()
    plt.show()

    nfp_difference = np.where(inside, 0, nfp[:, j] - nfp_exact[:, j])
    nfp_error = np.linalg.norm(nfp_difference)
    print(f"Near-field error = {nfp_error:.3e}")

    forward.plot(tfp[:, j], title="Total field")
"""