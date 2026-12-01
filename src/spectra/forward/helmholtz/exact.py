#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Exact solutions for circular Helmholtz scattering problems.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp


# -------------------------
# Dirichlet, plane wave
# -------------------------
def far_field_exact_dirichlet(c, r: float, k: float, theta, mu, tol: float = 1e-10):
    """
    Exact far-field for a Dirichlet disk under plane-wave incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    r : float
        Disk radius.
    k : float
        Wavenumber.
    theta : ndarray
        Observation angles.
    mu : ndarray
        Incident angles.
    tol : float
        Truncation tolerance.

    Returns
    -------
    ndarray
        Far-field matrix of shape [len(theta), len(mu)].
    """
    c_vec = np.array([np.real(c), np.imag(c)])
    theta = np.atleast_1d(theta)
    mu = np.atleast_1d(mu)

    N, M = len(theta), len(mu)
    u = np.zeros((N, M), dtype=complex)

    B = -jv(0, k * r) / hankel1(0, k * r)
    u[:] = B

    # Always sum past p ~ kR: a single small coefficient (e.g. J_0(kR) = 0)
    # must not stop the series early.
    p = 1
    p_min = int(np.ceil(k * r + 10))
    while p <= p_min or abs(B) > tol:
        B = -jv(p, k * r) / hankel1(p, k * r)
        phase = (
            (1j**p) * np.exp(1j * p * (theta[:, None] - mu[None, :] - np.pi / 2))
            + (1j**(-p)) * np.exp(-1j * p * (theta[:, None] - mu[None, :] - np.pi / 2))
        )
        u += B * phase
        p += 1

    u *= np.exp(-1j * np.pi / 4) * np.sqrt(2 / (np.pi * k))

    xx = np.column_stack((np.cos(theta), np.sin(theta)))
    dd = np.column_stack((np.cos(mu), np.sin(mu)))
    dots = -xx @ c_vec[:, None] + dd @ c_vec

    u *= np.exp(1j * k * dots)

    return u




def near_field_exact_dirichlet(c, R: float, k: float, z, mu):
    """
    Exact scattered near-field for a Dirichlet disk under plane-wave incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    R : float
        Disk radius.
    k : float
        Wavenumber.
    z : ndarray
        Observation points.
    mu : ndarray
        Incident angles.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), len(mu)].
    """
    z = np.atleast_1d(z).astype(complex)
    mu = np.atleast_1d(mu)
    c = np.complex128(c)

    z_rel = z - c
    r_obs = np.abs(z_rel)
    theta_obs = np.angle(z_rel)

    N, M = len(z), len(mu)
    u = np.zeros((N, M), dtype=complex)

    p_max = int(np.ceil(k * R + 10))

    B0 = -jv(0, k * R) / hankel1(0, k * R)
    u += B0 * hankel1(0, k * r_obs)[:, None]

    for p in range(1, p_max + 1):
        Bp = -(1j**p) * jv(p, k * R) / hankel1(p, k * R)
        Hp = hankel1(p, k * r_obs)[:, None]
        phase = np.cos(p * (theta_obs[:, None] - mu[None, :]))
        u += 2 * Bp * Hp * phase

    phase_center = np.exp(
        1j * k * (np.real(c) * np.cos(mu) + np.imag(c) * np.sin(mu))
    )
    u *= phase_center[None, :]
    u[r_obs < R, :] = 0.0

    return u


# -------------------------
# Neumann, plane wave
# -------------------------
def far_field_exact_neumann(c, r: float, k: float, theta, mu, p_max=None):
    """
    Exact far-field for a Neumann disk under plane-wave incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    r : float
        Disk radius.
    k : float
        Wavenumber.
    theta : ndarray
        Observation angles.
    mu : ndarray
        Incident angles.
    p_max : int, optional
        Fourier truncation level.

    Returns
    -------
    ndarray
        Far-field matrix of shape [len(theta), len(mu)].
    """
    theta = np.atleast_1d(theta)
    mu = np.atleast_1d(mu)

    N, M = len(theta), len(mu)
    u = np.zeros((N, M), dtype=complex)

    if p_max is None:
        p_max = int(np.ceil(k * r + 10))

    c_vec = np.array([np.real(c), np.imag(c)])
    xx = np.column_stack((np.cos(theta), np.sin(theta)))
    dd = np.column_stack((np.cos(mu), np.sin(mu)))

    for p in range(p_max + 1):
        B = -jvp(p, k * r) / h1vp(p, k * r)

        if p == 0:
            phase = np.ones((N, M))
        else:
            phase = 2 * np.cos(p * (theta[:, None] - mu[None, :]))

        u += B * phase

    u *= np.exp(-1j * np.pi / 4) * np.sqrt(2 / (np.pi * k))
    shift = np.exp(1j * k * ((dd[None, :, :] - xx[:, None, :]) @ c_vec))
    u *= shift

    return u


def near_field_exact_neumann(c, R: float, k: float, z, mu):
    """
    Exact scattered near-field for a Neumann disk under plane-wave incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    R : float
        Disk radius.
    k : float
        Wavenumber.
    z : ndarray
        Observation points.
    mu : ndarray
        Incident angles.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), len(mu)].
    """
    z = np.atleast_1d(z).astype(complex)
    mu = np.atleast_1d(mu)
    c = np.complex128(c)

    z_rel = z - c
    r_obs = np.abs(z_rel)
    theta_obs = np.angle(z_rel)

    N, M = len(z), len(mu)
    u = np.zeros((N, M), dtype=complex)

    p_max = int(np.ceil(k * R + 10))

    B0 = -jvp(0, k * R) / h1vp(0, k * R)
    u += B0 * hankel1(0, k * r_obs)[:, None]

    for p in range(1, p_max + 1):
        Bp = -(1j**p) * jvp(p, k * R) / h1vp(p, k * R)
        Hp = hankel1(p, k * r_obs)[:, None]
        phase = np.cos(p * (theta_obs[:, None] - mu[None, :]))
        u += 2 * Bp * Hp * phase

    phase_center = np.exp(
        1j * k * (np.real(c) * np.cos(mu) + np.imag(c) * np.sin(mu))
    )
    u *= phase_center[None, :]

    return u


# -------------------------
# Impedance, plane wave
# -------------------------
def _impedance_coefficient(p: int, R: float, k: float, lam):
    """Coefficient −(k J'_p(kR) + iλ J_p(kR)) / (k H'_p(kR) + iλ H_p(kR)) of the condition ∂_r u + iλ u = 0."""
    return -(k * jvp(p, k * R) + 1j * lam * jv(p, k * R)) / (k * h1vp(p, k * R) + 1j * lam * hankel1(p, k * R))


def far_field_exact_impedance(c, r: float, k: float, lam, theta, mu, p_max=None):
    """
    Exact far-field for an impedance disk (∂_ν u + iλ u = 0) under plane-wave incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    r : float
        Disk radius.
    k : float
        Wavenumber.
    lam : complex
        Impedance λ (λ = 0: Neumann).
    theta : ndarray
        Observation angles.
    mu : ndarray
        Incident angles.
    p_max : int, optional
        Fourier truncation level.

    Returns
    -------
    ndarray
        Far-field matrix of shape [len(theta), len(mu)].
    """
    theta = np.atleast_1d(theta)
    mu = np.atleast_1d(mu)

    N, M = len(theta), len(mu)
    u = np.zeros((N, M), dtype=complex)

    if p_max is None:
        p_max = int(np.ceil(k * r + 10))

    c_vec = np.array([np.real(c), np.imag(c)])
    xx = np.column_stack((np.cos(theta), np.sin(theta)))
    dd = np.column_stack((np.cos(mu), np.sin(mu)))

    for p in range(p_max + 1):
        B = _impedance_coefficient(p, r, k, lam)
        phase = np.ones((N, M)) if p == 0 else 2 * np.cos(p * (theta[:, None] - mu[None, :]))
        u += B * phase

    u *= np.exp(-1j * np.pi / 4) * np.sqrt(2 / (np.pi * k))
    u *= np.exp(1j * k * ((dd[None, :, :] - xx[:, None, :]) @ c_vec))

    return u


def near_field_exact_impedance(c, R: float, k: float, lam, z, mu):
    """
    Exact scattered near-field for an impedance disk (∂_ν u + iλ u = 0) under plane-wave incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    R : float
        Disk radius.
    k : float
        Wavenumber.
    lam : complex
        Impedance λ (λ = 0: Neumann).
    z : ndarray
        Observation points.
    mu : ndarray
        Incident angles.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), len(mu)].
    """
    z = np.atleast_1d(z).astype(complex)
    mu = np.atleast_1d(mu)
    c = np.complex128(c)

    z_rel = z - c
    r_obs = np.abs(z_rel)
    theta_obs = np.angle(z_rel)

    u = _impedance_coefficient(0, R, k, lam) * hankel1(0, k * r_obs)[:, None] * np.ones(len(mu))
    for p in range(1, int(np.ceil(k * R + 10)) + 1):
        u = u + 2 * (1j**p) * _impedance_coefficient(p, R, k, lam) * hankel1(p, k * r_obs)[:, None] \
            * np.cos(p * (theta_obs[:, None] - mu[None, :]))

    u = u * np.exp(1j * k * (np.real(c) * np.cos(mu) + np.imag(c) * np.sin(mu)))[None, :]

    return u


# -------------------------
# Penetrable, plane wave
# -------------------------
def far_field_exact_penetrable(c, R: float, k: float, n: float, theta, mu):
    """
    Exact far-field for a penetrable disk under plane-wave incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    R : float
        Disk radius.
    k : float
        Exterior wavenumber.
    n : float
        Refractive index.
    theta : ndarray
        Observation angles.
    mu : ndarray
        Incident angles.

    Returns
    -------
    ndarray
        Far-field matrix of shape [len(theta), len(mu)].
    """
    theta = np.atleast_1d(theta)
    mu = np.atleast_1d(mu)

    N, M = len(theta), len(mu)
    u = np.zeros((N, M), dtype=complex)

    k_ext = k
    k_int = k * np.sqrt(n)
    p_max = int(np.ceil(k_ext * R + 10))
    #p_max=60

    for p in range(p_max + 1):
        J_ext = jv(p, k_ext * R)
        J_int = jv(p, k_int * R)
        H_ext = hankel1(p, k_ext * R)

        dJ_ext = jv(p - 1, k_ext * R)
        dJ_int = jv(p - 1, k_int * R)
        dH_ext = hankel1(p - 1, k_ext * R)

        sqrt_n = np.sqrt(n)
        Bp = (
            (sqrt_n * dJ_int * J_ext - dJ_ext * J_int)
            / (J_int * dH_ext - sqrt_n * dJ_int * H_ext)
        )

        if p == 0:
            u[:] = Bp
        else:
            phase = np.cos(p * (theta[:, None] - mu[None, :]))
            u += 2 * Bp * phase

    u *= np.exp(-1j * np.pi / 4) * np.sqrt(2 / (np.pi * k_ext))

    if c != 0:
        xx = np.column_stack((np.cos(theta), np.sin(theta)))
        dd = np.column_stack((np.cos(mu), np.sin(mu)))
        c_vec = np.array([c.real, c.imag])
        dots = -xx @ c_vec[:, None] + dd @ c_vec
        u *= np.exp(1j * k * dots)

    return u

def far_field_born_penetrable(c, R: float, k: float, n: float, theta, mu):
    theta = np.atleast_1d(theta)
    mu = np.atleast_1d(mu)
    
    # 1. Geometry
    ex, ey = np.cos(mu), np.sin(mu)
    dx, dy = np.cos(theta), np.sin(theta)
    
    # Momentum transfer vector q = k(dx - ex)
    diff_x = dx[:, None] - ex[None, :]
    diff_y = dy[:, None] - ey[None, :]
    norm_de = np.sqrt(diff_x**2 + diff_y**2)
    
    # 2. Form factor
    arg = k * R * norm_de
    val = np.zeros_like(arg, dtype=complex)
    mask = arg > 1e-12
    val[mask] = 2 * jv(1, arg[mask]) / arg[mask]
    val[~mask] = 1.0
    
    # 3. Consistent scaling matching your A0 kernel
    Ck = np.exp(1j * np.pi / 4) / np.sqrt(8 * np.pi * k)
    u = (k**2 * (n - 1) * (np.pi * R**2)) * Ck * val
    
    # 4. Correct Phase Shift
    # Based on the kernel A0 = exp(-1j * k * (xhat @ points.T)) * exp(1j * k * (mu_vec @ points.T))
    # The phase shift for center c should be exp(-1j * k * (xhat - mu) @ c)
    c_vec = np.array([c.real, c.imag])
    
    # Projection of center onto (xhat - mu_vec)
    # dots = (xhat - mu_vec) @ c
    phase_dots = (dx[:, None] - ex[None, :]) * c_vec[0] + (dy[:, None] - ey[None, :]) * c_vec[1]
    
    # This must match the phase of your kernel: exp(-1j * k * dots)
    u *= np.exp(-1j * k * phase_dots)
        
    return u

def near_field_exact_penetrable(c, R: float, k: float, n: float, z, mu):
    """
    Exact scattered near-field for a penetrable disk under plane-wave incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    R : float
        Disk radius.
    k : float
        Exterior wavenumber.
    n : float
        Refractive index.
    z : ndarray
        Observation points.
    mu : ndarray
        Incident angles.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), len(mu)].
    """
    z = np.atleast_1d(z).astype(complex)
    mu = np.atleast_1d(mu)
    c = np.complex128(c)

    z_rel = z - c
    r_obs = np.abs(z_rel)
    theta_obs = np.angle(z_rel)

    N, M = len(z), len(mu)
    u = np.zeros((N, M), dtype=complex)

    k_ext = k
    k_int = k * np.sqrt(n)
    p_max = int(np.ceil(k * R + 10))

    for p in range(p_max + 1):
        J_ext = jv(p, k_ext * R)
        J_int = jv(p, k_int * R)
        H_ext = hankel1(p, k_ext * R)

        dJ_ext = jvp(p, k_ext * R)
        dJ_int = jvp(p, k_int * R)
        dH_ext = h1vp(p, k_ext * R)

        sqrt_n = np.sqrt(n)
        Bp = (
            (sqrt_n * dJ_int * J_ext - dJ_ext * J_int)
            / (J_int * dH_ext - sqrt_n * dJ_int * H_ext)
        )

        Hp_r = hankel1(p, k * r_obs)[:, None]
        phase = np.cos(p * (theta_obs[:, None] - mu[None, :]))

        if p == 0:
            u += Bp * Hp_r
        else:
            u += 2 * (1j**p) * Bp * Hp_r * phase

    phase_center = np.exp(
        1j * k * (np.real(c) * np.cos(mu) + np.imag(c) * np.sin(mu))
    )
    u *= phase_center[None, :]

    return u


# -------------------------
# Dirichlet, point source
# -------------------------
def far_field_exact_dirichlet_point_source(c, R: float, k: float, theta, y):
    """
    Exact far-field for a Dirichlet disk under point-source incidence.

    Notes
    -----
    This implementation is not correct for non-centered disks.
    """
    theta = np.atleast_1d(theta)
    u_inf = np.zeros_like(theta, dtype=complex)

    r_cy = abs(c - y)
    theta_c = np.angle(y - c)
    p_max = int(np.ceil(k * R) + 10)

    for p in range(-p_max, p_max + 1):
        coef = hankel1(p, k * r_cy) * jv(p, k * R) / hankel1(p, k * R)
        u_inf += coef * np.exp(1j * p * (theta - theta_c - np.pi / 2))

    u_inf *= (-1j / 4) * np.sqrt(2 / (np.pi * k)) * np.exp(-1j * np.pi / 4)
    u_inf *= np.exp(-1j * k * (c.real * np.cos(theta) + c.imag * np.sin(theta)))

    return u_inf


def near_field_exact_dirichlet_point_source(c, R: float, k: float, z, y):
    """
    Exact scattered near-field for a Dirichlet disk under point-source incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    R : float
        Disk radius.
    k : float
        Wavenumber.
    z : ndarray
        Observation points.
    y : complex
        Point source location.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), 1].
    """
    z = np.atleast_1d(z).astype(complex)
    c = np.complex128(c)
    y = np.complex128(y)

    r_obs = np.abs(z - c)
    theta_obs = np.angle(z - c)

    r_cy = abs(c - y)
    theta_c = np.angle(c - y) + np.pi

    N = len(z)
    u = np.zeros((N, 1), dtype=complex)

    p_max = int(np.ceil(k * R) + 10)

    for p in range(-p_max, p_max + 1):
        Bp = -(1j / 4) * jv(p, k * R) / hankel1(p, k * R)
        Bp *= hankel1(p, k * r_cy)
        Bp *= np.exp(-1j * p * theta_c)

        u += Bp * hankel1(p, k * r_obs)[:, None] * np.exp(1j * p * theta_obs)[:, None]

    u[r_obs < R] = 0.0

    return u


# -------------------------
# Neumann, point source
# -------------------------
def far_field_exact_neumann_point_source(c, R: float, k: float, theta, y):
    """
    Exact far-field for a Neumann disk under point-source incidence.

    Notes
    -----
    This implementation is not correct for non-centered disks.
    """
    theta = np.atleast_1d(theta)
    u_inf = np.zeros_like(theta, dtype=complex)

    r_cy = abs(c - y)
    theta_c = np.angle(y - c)
    p_max = int(np.ceil(k * R) + 10)

    for p in range(-p_max, p_max + 1):
        coef = hankel1(p, k * r_cy) * jvp(p, k * R) / h1vp(p, k * R)
        u_inf += coef * np.exp(1j * p * (theta - theta_c - np.pi / 2))

    u_inf *= (-1j / 4) * np.sqrt(2 / (np.pi * k)) * np.exp(-1j * np.pi / 4)
    u_inf *= np.exp(-1j * k * (c.real * np.cos(theta) + c.imag * np.sin(theta)))

    return u_inf


def near_field_exact_neumann_point_source(c, R: float, k: float, z, y):
    """
    Exact scattered near-field for a Neumann disk under point-source incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    R : float
        Disk radius.
    k : float
        Wavenumber.
    z : ndarray
        Observation points.
    y : complex
        Point source location.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), 1].
    """
    z = np.atleast_1d(z).astype(complex)
    c = np.complex128(c)
    y = np.complex128(y)

    r_obs = np.abs(z - c)
    theta_obs = np.angle(z - c)

    r_cy = abs(c - y)
    theta_c = np.angle(c - y) + np.pi

    N = len(z)
    u = np.zeros((N, 1), dtype=complex)

    p_max = int(np.ceil(k * R) + 10)

    for p in range(-p_max, p_max + 1):
        Bp = -(1j / 4) * jvp(p, k * R) / h1vp(p, k * R)
        Bp *= hankel1(p, k * r_cy)
        Bp *= np.exp(-1j * p * theta_c)

        u += Bp * hankel1(p, k * r_obs)[:, None] * np.exp(1j * p * theta_obs)[:, None]

    u[r_obs < R] = 0.0

    return u


# -------------------------
# Penetrable, point source
# -------------------------
def far_field_exact_penetrable_point_source(c, R: float, k: float, n: float, theta, y):
    """
    Exact far-field for a penetrable disk under point-source incidence.
    """
    theta = np.atleast_1d(theta)
    u = np.zeros((len(theta), 1), dtype=complex)

    r_cy = abs(c - y)
    theta_c = np.angle(y - c)

    k_ext = k
    k_int = k * np.sqrt(n)
    p_max = int(np.ceil(k_ext * R + 10))

    for p in range(-p_max, p_max + 1):
        J_ext = jv(p, k_ext * R)
        J_int = jv(p, k_int * R)
        H_ext = hankel1(p, k_ext * R)

        dJ_ext = jvp(p, k_ext * R)
        dJ_int = jvp(p, k_int * R)
        dH_ext = h1vp(p, k_ext * R)

        sqrt_n = np.sqrt(n)
        Bp = (
            (sqrt_n * dJ_int * J_ext - dJ_ext * J_int)
            / (J_int * dH_ext - sqrt_n * dJ_int * H_ext)
        )
        Bp *= hankel1(p, k * r_cy)

        phase = np.exp(1j * p * (theta[:, None] - theta_c - np.pi / 2))
        u += Bp * phase

    u *= (1j / 4) * np.exp(-1j * np.pi / 4) * np.sqrt(2 / (np.pi * k_ext))

    if c != 0:
        xx = np.column_stack((np.cos(theta), np.sin(theta)))
        c_vec = np.array([c.real, c.imag])
        dots = -xx @ c_vec[:, None]
        u *= np.exp(1j * k * dots)

    return u


def near_field_exact_penetrable_point_source(c, R: float, k: float, n: float, z, y):
    """
    Exact scattered near-field for a penetrable disk under point-source incidence.

    Parameters
    ----------
    c : complex
        Disk center.
    R : float
        Disk radius.
    k : float
        Exterior wavenumber.
    n : float
        Refractive index.
    z : ndarray
        Observation points.
    y : complex
        Point source location.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), 1].
    """
    z = np.atleast_1d(z).astype(complex)
    c = np.complex128(c)
    y = np.complex128(y)

    r_obs = np.abs(z - c)
    theta_obs = np.angle(z - c)

    r_cy = np.abs(c - y)
    theta_cy = np.angle(c - y) + np.pi

    N = len(z)
    u = np.zeros((N, 1), dtype=complex)

    k_ext = k
    k_int = k * np.sqrt(n)
    p_max = int(np.ceil(k * R) + 10)

    for p in range(p_max + 1):
        J_ext = jv(p, k_ext * R)
        J_int = jv(p, k_int * R)
        H_ext = hankel1(p, k_ext * R)

        dJ_ext = jvp(p, k_ext * R)
        dJ_int = jvp(p, k_int * R)
        dH_ext = h1vp(p, k_ext * R)

        sqrt_n = np.sqrt(n)
        Bp = (
            (sqrt_n * dJ_int * J_ext - dJ_ext * J_int)
            / (J_int * dH_ext - sqrt_n * dJ_int * H_ext)
        )
        Bp *= hankel1(p, k * r_cy)

        Hp_r = hankel1(p, k_ext * r_obs)[:, None]

        if p == 0:
            u += (1j / 4) * Bp * Hp_r
        else:
            phase = np.cos(p * (theta_obs[:, None] - theta_cy))
            u += 2 * (1j / 4) * Bp * Hp_r * phase

    u[r_obs < R] = 0.0

    return u