#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Example: classical and DeepONet-assisted inverse Helmholtz scattering.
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
from scipy.special import hankel1, jv

# -------------------------
# Local imports
# -------------------------
from spectra.geometry import Kite, Circle, Ellipse, Obstacle
from spectra.forward.helmholtz import (
    ForwardHelmholtz,
    PlaneWave,
    PointSource,
)
from spectra.inverse.helmholtz import InverseHelmholtz
from spectra.learning.helmholtz import (
    deeponet_path,
    noisenet_path,
    get_device,
    load_model,
)


# -------------------------
# Common setup
# -------------------------
k = 2 * np.pi
lam = 2 * np.pi / k
R = lam * 0.6
#c = np.random.uniform(-lam, lam) + 1j * np.random.uniform(-lam, lam)
c = 2 + 2j
n = 1.0

bc_type = "dirichlet"
experiment="kite"


if experiment == "circ":
    curve = Circle(radius=R, center=c)
   
elif experiment == "kite":
    curve = Kite(scale=R, center=c)
   
elif experiment == "elli":
    curve = Ellipse(scale=R, a=1.5,b=1.0 ,center=c)


obstacle = Obstacle(curve, bc=bc_type, refractive_index=n)


# -------------------------
# Plane wave + far field
# -------------------------
N_theta = 60
theta = np.linspace(0, 2 * np.pi, N_theta, endpoint=False)

N_mu = 50
mu = np.linspace(0, 2 * np.pi, N_mu, endpoint=False)

u_inc = PlaneWave(wavenumber=k, angle=mu)

t0 = time()
forward = ForwardHelmholtz(
    obstacle=obstacle,
    wavenumber=k,
    incident=u_inc,
    ffp_grid=theta,
)
F, N, T = forward.solve()
t1 = time()
print(f"Forward (ffp): {t1 - t0:.2f}s")

eta = 0
noise = 1 + eta * (np.random.randn(*F.shape) + 1j * np.random.randn(*F.shape))
F_delta = F * noise
delta = np.linalg.norm(F - F_delta, 2)

t0 = time()
method = "LSM"
inverse = InverseHelmholtz(
    forward,
    F_delta,
    method=method,
    delta=delta,
)
I_lsm, _ = inverse.solve()
t1 = time()
print(f"Inverse ({method}): {t1 - t0:.2f}s")

plot_ffp = False
if plot_ffp == True:
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    im = ax.imshow(np.imag(F_delta))
    fig.colorbar(im, ax=ax)

title = f"Indicator (far field, {method})"
inverse.plot(I_lsm, title=title, colorbar=True)


# # -------------------------
# # DeepONet + far field
# # -------------------------
# device = get_device()
# deeponet = load_model(deeponet_path(forward.wavenumber), device=device)
# noisenet = load_model(noisenet_path(forward.wavenumber), device=device)

# t0 = time()
# method = "DeepONet"
# inverse = InverseHelmholtz(
#     forward,
#     F_delta,
#     method=method,
#     delta=delta,
#     deeponet_model=deeponet,
#     noisenet_model=noisenet,
# )
# I_nn, alpha_nn, delta_nn = inverse.solve()
# t1 = time()
# print(f"Inverse (NNs): {t1 - t0:.2f}s")

# title = f"Indicator (ffp, {method})"
# inverse.plot(I_nn, title=title, colorbar=True)

# inverse.plot(alpha_nn, title=f"Alpha (ffp, {method})", colorbar=True)


# -------------------------
# Point source + near field
# -------------------------
N_sensors = 128
theta_sensors = np.linspace(0, 2 * np.pi, N_sensors, endpoint=False)
sensors = 5 * np.exp(1j * theta_sensors)

N_sources = 108
theta_sources = np.linspace(0, 2 * np.pi, N_sources, endpoint=False)
sources = 5 * np.exp(1j * theta_sources)

u_inc = PointSource(wavenumber=k, location=sources)

t0 = time()
forward = ForwardHelmholtz(
    obstacle=obstacle,
    wavenumber=k,
    incident=u_inc,
    nfp_grid=sensors,
)
F, N, T = forward.solve()
t1 = time()
print(f"Forward (nfp): {t1 - t0:.2f}s")

eta = 2e-1
noise = 1 + eta * (np.random.randn(*N.shape) + 1j * np.random.randn(*N.shape))
N_delta = N * noise
delta = np.linalg.norm(N - N_delta, 2)

t0 = time()
method = "LSM"
inverse = InverseHelmholtz(
    forward,
    N_delta,
    method=method,
    delta=delta,
)
I_nfp, _ = inverse.solve()
t1 = time()
print(f"Inverse ({method}): {t1 - t0:.2f}s")

plot_nfp = False
if plot_nfp == True:
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    im = ax.imshow(np.abs(N_delta))
    fig.colorbar(im, ax=ax)

title = f"Indicator (near field, {method})"
inverse.plot(I_nfp, title=title, colorbar=True)

# -------------------------
# Random src + correlations
# -------------------------

R_sources = 50.0 * lam
theta_sources = np.linspace(0, 2 * np.pi, N_sources, endpoint=False)
sources = R_sources * np.exp(1j * theta_sources)

u_inc = PointSource(wavenumber=k, location=sources)

t0 = time()
forward = ForwardHelmholtz(
    obstacle=obstacle,
    wavenumber=k,
    incident=u_inc,
    nfp_grid=sensors,
)
F, N, T = forward.solve()
t1 = time()
print(f"Forward (cor): {t1 - t0:.2f}s")

X = sensors[:, None]
Y = sources[None, :]
Phi_XY = 1j / 4.0 * hankel1(0, k * np.abs(X - Y))
N_total = N + Phi_XY

eta = 0
noise = 1 + eta * (np.random.randn(*N_total.shape) + 1j * np.random.randn(*N_total.shape))
N_delta = N_total * noise
delta = np.linalg.norm(N_total - N_delta)

Sigma = 2.0 * np.pi * R_sources
C_delta = (Sigma / N_sources) * (2j * k) * N_delta @ N_delta.conj().T
XX = sensors[:, None]
YY = sensors[None, :]
Psi_XX = 1j / 2.0 * jv(0, k * np.abs(XX - YY))
C_delta = C_delta - Psi_XX

t0 = time()
method = "LSM"
inverse = InverseHelmholtz(
    forward,
    C_delta,
    method=method,
    delta=delta,
)
I_xcor, _ = inverse.solve()
t1 = time()
print(f"Inverse ({method}): {t1 - t0:.2f}s")

plot_xcor = True
if plot_xcor == True:
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    im = ax.imshow(np.imag(C_delta))
    fig.colorbar(im, ax=ax)

title = f"Indicator (correlations, {method})"
inverse.plot(I_xcor, title=title, colorbar=True)
