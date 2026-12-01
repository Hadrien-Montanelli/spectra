#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Example: forward Navier scattering with exact comparisons.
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
from spectra.forward.navier import (
    ForwardNavier,
    NavierPlaneWave,
    NavierPointForce,
    far_field_exact_dirichlet,
    near_field_exact_dirichlet,
    far_field_exact_dirichlet_point_force,
    near_field_exact_dirichlet_point_force,
)
from spectra.geometry import (
    Circle,
    Obstacle,
)
    
# -------------------------
# Dirichlet plane wave
# -------------------------
omega = 2 * np.pi
lam = 2.0
mu = 1.0

kp = omega / np.sqrt(lam + 2.0 * mu)
wavelength = 2.0 * np.pi / kp

R = wavelength
angle = -10
c = 0

wave_type = "p"
bc_type = "dirichlet"

curve = Circle(radius=R, center=c)
obstacle = Obstacle(curve, bc=bc_type)

u_inc = NavierPlaneWave(
    omega=omega,
    lam=lam,
    mu=mu,
    angle=angle,
    wave_type=wave_type,
)

forward = ForwardNavier(
    obstacle=obstacle,
    omega=omega,
    lam=lam,
    mu=mu,
    incident=u_inc,
    formulation="dlp",
)

tic = time()
ffp, nfp, tfp = forward.solve()
toc = time()
print(f"Forward computation: {toc - tic:.3f}s")

Z = forward.nfp_grid
theta = forward.ffp_grid

r_obs = np.abs(Z - c)
inside = r_obs < 1.25 * R

up_exact, us_exact = far_field_exact_dirichlet(
    c,
    R,
    omega,
    lam,
    mu,
    theta,
    angle=angle,
    wave_type=wave_type,
)

nfp_exact = near_field_exact_dirichlet(
    c,
    R,
    omega,
    lam,
    mu,
    Z,
    angle=angle,
    wave_type=wave_type,
)

nfp_difference = np.where(inside[:, None], 0.0, nfp - nfp_exact)
nfp_error = np.linalg.norm(nfp_difference)
print(f"Near-field error = {nfp_error:.2e}")

fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
ax.tick_params(axis="both", which="major", labelsize=14)
ax.plot(theta, np.real(ffp[:, 0]), label="Nyström")
ax.plot(theta, np.real(up_exact[:, 0] + us_exact[:, 0]), "--k", label="Exact")
ax.plot(theta, np.real(ffp[:, 1]), label="Nyström")
ax.plot(theta, np.real(up_exact[:, 1] + us_exact[:, 1]), "--k", label="Exact")
ax.set_title("Far field", fontsize=18)
ax.legend()
plt.show()

ffp_exact = up_exact + us_exact
ffp_error = np.linalg.norm(ffp - ffp_exact)
print(f"Far-field error  = {ffp_error:.2e}")

forward.plot(tfp, title="Total field", data_type="norm")

# -------------------------
# Dirichlet point force
# -------------------------
source = -10.0 + 2.0j
polarization = -np.pi / 9
bc_type = "dirichlet"

curve = Circle(radius=R, center=c)
obstacle = Obstacle(curve, bc=bc_type)

u_inc = NavierPointForce(
    omega=omega,
    lam=lam,
    mu=mu,
    location=source,
    polarization=polarization,
)

forward = ForwardNavier(
    obstacle=obstacle,
    omega=omega,
    lam=lam,
    mu=mu,
    incident=u_inc,
    formulation="slp",
)

tic = time()
ffp, nfp, tfp = forward.solve()
toc = time()
print(f"Forward computation: {toc - tic:.3f}s")

Z = forward.nfp_grid
theta = forward.ffp_grid

r_obs = np.abs(Z - c)
inside = r_obs < 1.25 * R

up_exact, us_exact = far_field_exact_dirichlet_point_force(
    c,
    R,
    omega,
    lam,
    mu,
    theta,
    source,
    polarization=polarization,
)

nfp_exact = near_field_exact_dirichlet_point_force(
    c,
    R,
    omega,
    lam,
    mu,
    Z,
    source,
    polarization=polarization,
)

nfp_difference = np.where(inside[:, None], 0.0, nfp - nfp_exact)
nfp_error = np.linalg.norm(nfp_difference)
print(f"Near-field error = {nfp_error:.2e}")

fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
ax.tick_params(axis="both", which="major", labelsize=14)
ax.plot(theta, np.real(ffp[:, 0]), label="Nyström")
ax.plot(theta, np.real(up_exact[:, 0] + us_exact[:, 0]), "--k", label="Exact")
ax.plot(theta, np.real(ffp[:, 1]), label="Nyström")
ax.plot(theta, np.real(up_exact[:, 1] + us_exact[:, 1]), "--k", label="Exact")
ax.set_title("Far field", fontsize=18)
ax.legend()
plt.show()

ffp_exact = up_exact + us_exact
ffp_error = np.linalg.norm(ffp - ffp_exact)
print(f"Far-field error  = {ffp_error:.2e}")

forward.plot(tfp, title="Total field point force", data_type="norm")