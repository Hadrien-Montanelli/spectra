#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Example: classical inverse Navier scattering.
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
from spectra.geometry import Kite, Circle, Ellipse, Obstacle
from spectra.forward.navier import (
    ForwardNavier,
    NavierPlaneWave,
    NavierPointForce,
)
from spectra.inverse.navier import InverseNavier


# -------------------------
# Common setup
# -------------------------
omega = 1
kp = 1.5
ks = 4
lam_p = 2 * np.pi / kp
mu_lame = 1/ks**2
lam = 1/kp ** 2 - 2 * mu_lame

R = lam_p * 0.5
c = (-2 - 2j) * lam_p

bc_type = "dirichlet"
experiment = "kite"


if experiment == "circ":
    curve = Circle(radius=R, center=c)
   
elif experiment == "kite":
    curve = Kite(scale=R, center=c)
   
elif experiment == "elli":
    curve = Ellipse(scale=R, a=1.5,b=1.0 ,center=c)


obstacle = Obstacle(curve, bc=bc_type)


# -------------------------
# Plane wave + far field
# -------------------------
N_theta = 50
theta = np.linspace(0, 2 * np.pi, N_theta, endpoint=False)

N_mu = 50
mu = np.linspace(0, 2 * np.pi, N_mu, endpoint=False)

er = np.column_stack((np.cos(theta), np.sin(theta)))
et = np.column_stack((-np.sin(theta), np.cos(theta)))

u_inc = NavierPlaneWave(omega=omega, lam=lam, mu=mu_lame, angle=mu, wave_type="p")

t0 = time()
forward = ForwardNavier(
    obstacle=obstacle,
    omega=omega,
    lam=lam,
    mu=mu_lame,
    incident=u_inc,
    ffp_grid=theta,
)
F_p, N, T = forward.solve()
t1 = time()
print(f"Forward (P incidence): {t1 - t0:.2f}s")

u_inc = NavierPlaneWave(omega=omega, lam=lam, mu=mu_lame, angle=mu, wave_type="s")

t0 = time()
forward_s = ForwardNavier(
    obstacle=obstacle,
    omega=omega,
    lam=lam,
    mu=mu_lame,
    incident=u_inc,
    ffp_grid=theta,
)
F_s, N, T = forward_s.solve()
t1 = time()
print(f"Forward (S incidence): {t1 - t0:.2f}s")

Fpp = np.einsum("ij,ijk->ik", er, F_p)
Fsp = np.einsum("ij,ijk->ik", et, F_p)

Fps = np.einsum("ij,ijk->ik", er, F_s)
Fss = np.einsum("ij,ijk->ik", et, F_s)

app, aps, asp, ass = 1.0, 1.0, 1.0, 1.0
#app, aps, asp, ass = np.sqrt(kp/omega), np.sqrt(ks/omega), np.sqrt(kp/omega), np.sqrt(ks/omega)
F = np.block([
    [app * Fpp, aps * Fps],
    [asp * Fsp, ass * Fss],
])

eta = 0
noise = 1 + eta * (np.random.randn(*F.shape) + 1j * np.random.randn(*F.shape))
F_delta = F * noise
delta = np.linalg.norm((F - F_delta).ravel())

t0 = time()
method = "LSM"
inverse = InverseNavier(
    forward,
    F_delta,
    method=method,
    delta=delta,
    polarization=-np.pi / 9,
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
inverse.plot(I_lsm, title=title, colorbar=False)


# -------------------------
# Point force + near field
# -------------------------
N_sensors = 50
theta_sensors = np.linspace(0, 2 * np.pi, N_sensors, endpoint=False)
sensors = 5 * lam_p * np.exp(1j * theta_sensors)

N_sources = 50
theta_sources = np.linspace(0, 2 * np.pi, N_sources, endpoint=False)
sources = 5 * lam_p * np.exp(1j * theta_sources)

u_inc = NavierPointForce(
    omega=omega,
    lam=lam,
    mu=mu_lame,
    location=sources,
    polarization=0.0,
)

t0 = time()
forward = ForwardNavier(
    obstacle=obstacle,
    omega=omega,
    lam=lam,
    mu=mu_lame,
    incident=u_inc,
    nfp_grid=sensors,
)
_, N_1, _ = forward.solve()
t1 = time()
print(f"Forward (e1 point forces): {t1 - t0:.2f}s")

u_inc = NavierPointForce(
    omega=omega,
    lam=lam,
    mu=mu_lame,
    location=sources,
    polarization=np.pi / 2,
)

t0 = time()
forward_2 = ForwardNavier(
    obstacle=obstacle,
    omega=omega,
    lam=lam,
    mu=mu_lame,
    incident=u_inc,
    nfp_grid=sensors,
)
_, N_2, _ = forward_2.solve()
t1 = time()
print(f"Forward (e2 point forces): {t1 - t0:.2f}s")

N11 = N_1[:, 0, :]
N21 = N_1[:, 1, :]

N12 = N_2[:, 0, :]
N22 = N_2[:, 1, :]

N_mat = np.block([
    [N11, N12],
    [N21, N22],
])

eta = 1e-2
noise = 1 + eta * (np.random.randn(*N_mat.shape) + 1j * np.random.randn(*N_mat.shape))
N_delta = N_mat * noise
delta = np.linalg.norm((N_mat - N_delta).ravel())

t0 = time()
method = "LSM"
inverse = InverseNavier(
    forward,
    N_delta,
    method=method,
    delta=delta,
    polarization=-np.pi / 9,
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
inverse.plot(I_nfp, title=title, colorbar=False)


# -------------------------
# Random src + correlations
# -------------------------
theta_sensors = np.linspace(0, 2 * np.pi, N_sensors, endpoint=False)
sensors = 5 * lam_p * np.exp(1j * theta_sensors)

R_sources = 50.0 * lam_p
theta_sources = np.linspace(0, 2 * np.pi, N_sources, endpoint=False)
sources = R_sources * np.exp(1j * theta_sources)

u_inc = NavierPointForce(
    omega=omega,
    lam=lam,
    mu=mu_lame,
    location=sources,
    polarization=0.0,
)

t0 = time()
forward = ForwardNavier(
    obstacle=obstacle,
    omega=omega,
    lam=lam,
    mu=mu_lame,
    incident=u_inc,
    nfp_grid=sensors,
)
_, N_e1, _ = forward.solve()
Uinc_e1 = u_inc.evaluate(sensors)
t1 = time()
print(f"Forward (e1 sources): {t1 - t0:.2f}s")

u_inc = NavierPointForce(
    omega=omega,
    lam=lam,
    mu=mu_lame,
    location=sources,
    polarization=np.pi / 2,
)

t0 = time()
forward_e2 = ForwardNavier(
    obstacle=obstacle,
    omega=omega,
    lam=lam,
    mu=mu_lame,
    incident=u_inc,
    nfp_grid=sensors,
)
_, N_e2, _ = forward_e2.solve()
Uinc_e2 = u_inc.evaluate(sensors)
t1 = time()
print(f"Forward (e2 sources): {t1 - t0:.2f}s")

pol_p = np.angle(sources) + np.pi
pol_s = pol_p + np.pi / 2
cp = np.cos(pol_p)[None, :]
sp = np.sin(pol_p)[None, :]
cs = np.cos(pol_s)[None, :]
ss = np.sin(pol_s)[None, :]
Usc1p = N_e1[:, 0, :] * cp + N_e2[:, 0, :] * sp
Usc2p = N_e1[:, 1, :] * cp + N_e2[:, 1, :] * sp
Usc1s = N_e1[:, 0, :] * cs + N_e2[:, 0, :] * ss
Usc2s = N_e1[:, 1, :] * cs + N_e2[:, 1, :] * ss
Uinc1p = Uinc_e1[:, 0, :] * cp + Uinc_e2[:, 0, :] * sp
Uinc2p = Uinc_e1[:, 1, :] * cp + Uinc_e2[:, 1, :] * sp
Uinc1s = Uinc_e1[:, 0, :] * cs + Uinc_e2[:, 0, :] * ss
Uinc2s = Uinc_e1[:, 1, :] * cs + Uinc_e2[:, 1, :] * ss
Utot1p = Uinc1p + Usc1p
Utot2p = Uinc2p + Usc2p
Utot1s = Uinc1s + Usc1s
Utot2s = Uinc2s + Usc2s
Utot = np.block([
    [Utot1p, Utot1s],
    [Utot2p, Utot2s],
])

eta = 0
noise = 1 + eta * (np.random.randn(*Utot.shape) + 1j * np.random.randn(*Utot.shape))
Utot_delta = Utot * noise
delta = np.linalg.norm((Utot - Utot_delta).ravel())
Utot1p = Utot_delta[:N_sensors, :N_sources]
Utot1s = Utot_delta[:N_sensors, N_sources:]
Utot2p = Utot_delta[N_sensors:, :N_sources]
Utot2s = Utot_delta[N_sensors:, N_sources:]

cste_p = 2j * omega**2 * 2.0 * np.pi * R_sources / (kp * N_sources)
cste_s = 2j * omega**2 * 2.0 * np.pi * R_sources / (ks * N_sources)
A11 = cste_p * Utot1p @ Utot1p.conj().T + cste_s * Utot1s @ Utot1s.conj().T
A12 = cste_p * Utot1p @ Utot2p.conj().T + cste_s * Utot1s @ Utot2s.conj().T
A21 = cste_p * Utot2p @ Utot1p.conj().T + cste_s * Utot2s @ Utot1s.conj().T
A22 = cste_p * Utot2p @ Utot2p.conj().T + cste_s * Utot2s @ Utot2s.conj().T
A_delta = np.block([
    [A11, A12],
    [A21, A22],
])
B11 = cste_p * Uinc1p @ Uinc1p.conj().T + cste_s * Uinc1s @ Uinc1s.conj().T
B12 = cste_p * Uinc1p @ Uinc2p.conj().T + cste_s * Uinc1s @ Uinc2s.conj().T
B21 = cste_p * Uinc2p @ Uinc1p.conj().T + cste_s * Uinc2s @ Uinc1s.conj().T
B22 = cste_p * Uinc2p @ Uinc2p.conj().T + cste_s * Uinc2s @ Uinc2s.conj().T
B_delta = np.block([
    [B11, B12],
    [B21, B22],
])
C_delta = A_delta - B_delta

t0 = time()
method = "LSM"
inverse = InverseNavier(
    forward,
    C_delta,
    method=method,
    delta=delta,
    polarization=-np.pi / 9,
)
I_cor, _ = inverse.solve()
t1 = time()
print(f"Inverse ({method}): {t1 - t0:.2f}s")

plot_cor = False
if plot_cor == True:
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    im = ax.imshow(np.abs(C_delta))
    fig.colorbar(im, ax=ax)

title = f"Indicator (correlations, {method})"
inverse.plot(I_cor, title=title, colorbar=False)