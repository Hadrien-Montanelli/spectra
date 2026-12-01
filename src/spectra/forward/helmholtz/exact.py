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
# Local imports
# -------------------------
from ...core import SERIES_EXTRA_TERMS


# -------------------------
# Dirichlet, plane wave
# -------------------------
def far_field_exact_dirichlet(
    center: complex,
    radius: float,
    k: float,
    theta,
    mu,
    tol: float = 1e-10,
):
    """
    Exact far-field for a Dirichlet disk under plane-wave incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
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
    c_vec = np.array([np.real(center), np.imag(center)])
    theta = np.atleast_1d(theta)
    mu = np.atleast_1d(mu)

    N, M = len(theta), len(mu)
    u = np.zeros((N, M), dtype=complex)

    B = -jv(0, k * radius) / hankel1(0, k * radius)
    u[:] = B

    p = 1
    while abs(B) > tol:
        B = -jv(p, k * radius) / hankel1(p, k * radius)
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


def near_field_exact_dirichlet(center: complex, radius: float, k: float, z, mu):
    """
    Exact scattered near-field for a Dirichlet disk under plane-wave incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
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
    center = np.complex128(center)

    z_rel = z - center
    r_obs = np.abs(z_rel)
    theta_obs = np.angle(z_rel)

    N, M = len(z), len(mu)
    u = np.zeros((N, M), dtype=complex)

    p_max = int(np.ceil(k * radius)) + SERIES_EXTRA_TERMS

    B0 = -jv(0, k * radius) / hankel1(0, k * radius)
    u += B0 * hankel1(0, k * r_obs)[:, None]

    for p in range(1, p_max + 1):
        Bp = -(1j**p) * jv(p, k * radius) / hankel1(p, k * radius)
        Hp = hankel1(p, k * r_obs)[:, None]
        phase = np.cos(p * (theta_obs[:, None] - mu[None, :]))
        u += 2 * Bp * Hp * phase

    phase_center = np.exp(
        1j * k * (np.real(center) * np.cos(mu) + np.imag(center) * np.sin(mu))
    )
    u *= phase_center[None, :]
    u[r_obs < radius, :] = 0.0

    return u


# -------------------------
# Neumann, plane wave
# -------------------------
def far_field_exact_neumann(
    center: complex,
    radius: float,
    k: float,
    theta,
    mu,
    p_max: int | None = None,
):
    """
    Exact far-field for a Neumann disk under plane-wave incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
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
        p_max = int(np.ceil(k * radius)) + SERIES_EXTRA_TERMS

    c_vec = np.array([np.real(center), np.imag(center)])
    xx = np.column_stack((np.cos(theta), np.sin(theta)))
    dd = np.column_stack((np.cos(mu), np.sin(mu)))

    for p in range(p_max + 1):
        B = -jvp(p, k * radius) / h1vp(p, k * radius)

        if p == 0:
            phase = np.ones((N, M))
        else:
            phase = 2 * np.cos(p * (theta[:, None] - mu[None, :]))

        u += B * phase

    u *= np.exp(-1j * np.pi / 4) * np.sqrt(2 / (np.pi * k))
    shift = np.exp(1j * k * ((dd[None, :, :] - xx[:, None, :]) @ c_vec))
    u *= shift

    return u


def near_field_exact_neumann(center: complex, radius: float, k: float, z, mu):
    """
    Exact scattered near-field for a Neumann disk under plane-wave incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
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
    center = np.complex128(center)

    z_rel = z - center
    r_obs = np.abs(z_rel)
    theta_obs = np.angle(z_rel)

    N, M = len(z), len(mu)
    u = np.zeros((N, M), dtype=complex)

    p_max = int(np.ceil(k * radius)) + SERIES_EXTRA_TERMS

    B0 = -jvp(0, k * radius) / h1vp(0, k * radius)
    u += B0 * hankel1(0, k * r_obs)[:, None]

    for p in range(1, p_max + 1):
        Bp = -(1j**p) * jvp(p, k * radius) / h1vp(p, k * radius)
        Hp = hankel1(p, k * r_obs)[:, None]
        phase = np.cos(p * (theta_obs[:, None] - mu[None, :]))
        u += 2 * Bp * Hp * phase

    phase_center = np.exp(
        1j * k * (np.real(center) * np.cos(mu) + np.imag(center) * np.sin(mu))
    )
    u *= phase_center[None, :]

    return u


# -------------------------
# Penetrable, plane wave
# -------------------------
def far_field_exact_penetrable(center: complex, radius: float, k: float, n: float, theta, mu):
    """
    Exact far-field for a penetrable disk under plane-wave incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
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
    p_max = int(np.ceil(k_ext * radius)) + SERIES_EXTRA_TERMS

    for p in range(p_max + 1):
        J_ext = jv(p, k_ext * radius)
        J_int = jv(p, k_int * radius)
        H_ext = hankel1(p, k_ext * radius)

        dJ_ext = jv(p - 1, k_ext * radius)
        dJ_int = jv(p - 1, k_int * radius)
        dH_ext = hankel1(p - 1, k_ext * radius)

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

    if center != 0:
        xx = np.column_stack((np.cos(theta), np.sin(theta)))
        dd = np.column_stack((np.cos(mu), np.sin(mu)))
        c_vec = np.array([center.real, center.imag])
        dots = -xx @ c_vec[:, None] + dd @ c_vec
        u *= np.exp(1j * k * dots)

    return u


def near_field_exact_penetrable(center: complex, radius: float, k: float, n: float, z, mu):
    """
    Exact scattered near-field for a penetrable disk under plane-wave incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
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
    center = np.complex128(center)

    z_rel = z - center
    r_obs = np.abs(z_rel)
    theta_obs = np.angle(z_rel)

    N, M = len(z), len(mu)
    u = np.zeros((N, M), dtype=complex)

    k_ext = k
    k_int = k * np.sqrt(n)
    p_max = int(np.ceil(k * radius)) + SERIES_EXTRA_TERMS

    for p in range(p_max + 1):
        J_ext = jv(p, k_ext * radius)
        J_int = jv(p, k_int * radius)
        H_ext = hankel1(p, k_ext * radius)

        dJ_ext = jvp(p, k_ext * radius)
        dJ_int = jvp(p, k_int * radius)
        dH_ext = h1vp(p, k_ext * radius)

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
        1j * k * (np.real(center) * np.cos(mu) + np.imag(center) * np.sin(mu))
    )
    u *= phase_center[None, :]

    return u


# -------------------------
# Dirichlet, point source
# -------------------------
def far_field_exact_dirichlet_point_source(
    center: complex,
    radius: float,
    k: float,
    theta,
    location: complex,
):
    """
    Exact far-field for a Dirichlet disk under point-source incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    k : float
        Wavenumber.
    theta : ndarray
        Observation angles.
    location : complex
        Point source location.

    Returns
    -------
    ndarray
        Far-field pattern of shape [len(theta)].
    """
    theta = np.atleast_1d(theta)
    u_inf = np.zeros_like(theta, dtype=complex)

    r_cy = abs(center - location)
    theta_c = np.angle(location - center)
    p_max = int(np.ceil(k * radius)) + SERIES_EXTRA_TERMS

    for p in range(-p_max, p_max + 1):
        coef = hankel1(p, k * r_cy) * jv(p, k * radius) / hankel1(p, k * radius)
        u_inf += coef * np.exp(1j * p * (theta - theta_c - np.pi / 2))

    u_inf *= (-1j / 4) * np.sqrt(2 / (np.pi * k)) * np.exp(-1j * np.pi / 4)
    u_inf *= np.exp(-1j * k * (center.real * np.cos(theta) + center.imag * np.sin(theta)))

    return u_inf


def near_field_exact_dirichlet_point_source(
    center: complex,
    radius: float,
    k: float,
    z,
    location: complex,
):
    """
    Exact scattered near-field for a Dirichlet disk under point-source incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    k : float
        Wavenumber.
    z : ndarray
        Observation points.
    location : complex
        Point source location.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), 1].
    """
    z = np.atleast_1d(z).astype(complex)
    center = np.complex128(center)
    location = np.complex128(location)

    r_obs = np.abs(z - center)
    theta_obs = np.angle(z - center)

    r_cy = abs(center - location)
    theta_c = np.angle(center - location) + np.pi

    N = len(z)
    u = np.zeros((N, 1), dtype=complex)

    p_max = int(np.ceil(k * radius)) + SERIES_EXTRA_TERMS

    for p in range(-p_max, p_max + 1):
        Bp = -(1j / 4) * jv(p, k * radius) / hankel1(p, k * radius)
        Bp *= hankel1(p, k * r_cy)
        Bp *= np.exp(-1j * p * theta_c)

        u += Bp * hankel1(p, k * r_obs)[:, None] * np.exp(1j * p * theta_obs)[:, None]

    u[r_obs < radius] = 0.0

    return u


# -------------------------
# Neumann, point source
# -------------------------
def far_field_exact_neumann_point_source(
    center: complex,
    radius: float,
    k: float,
    theta,
    location: complex,
):
    """
    Exact far-field for a Neumann disk under point-source incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    k : float
        Wavenumber.
    theta : ndarray
        Observation angles.
    location : complex
        Point source location.

    Returns
    -------
    ndarray
        Far-field pattern of shape [len(theta)].
    """
    theta = np.atleast_1d(theta)
    u_inf = np.zeros_like(theta, dtype=complex)

    r_cy = abs(center - location)
    theta_c = np.angle(location - center)
    p_max = int(np.ceil(k * radius)) + SERIES_EXTRA_TERMS

    for p in range(-p_max, p_max + 1):
        coef = hankel1(p, k * r_cy) * jvp(p, k * radius) / h1vp(p, k * radius)
        u_inf += coef * np.exp(1j * p * (theta - theta_c - np.pi / 2))

    u_inf *= (-1j / 4) * np.sqrt(2 / (np.pi * k)) * np.exp(-1j * np.pi / 4)
    u_inf *= np.exp(-1j * k * (center.real * np.cos(theta) + center.imag * np.sin(theta)))

    return u_inf


def near_field_exact_neumann_point_source(
    center: complex,
    radius: float,
    k: float,
    z,
    location: complex,
):
    """
    Exact scattered near-field for a Neumann disk under point-source incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    k : float
        Wavenumber.
    z : ndarray
        Observation points.
    location : complex
        Point source location.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), 1].
    """
    z = np.atleast_1d(z).astype(complex)
    center = np.complex128(center)
    location = np.complex128(location)

    r_obs = np.abs(z - center)
    theta_obs = np.angle(z - center)

    r_cy = abs(center - location)
    theta_c = np.angle(center - location) + np.pi

    N = len(z)
    u = np.zeros((N, 1), dtype=complex)

    p_max = int(np.ceil(k * radius)) + SERIES_EXTRA_TERMS

    for p in range(-p_max, p_max + 1):
        Bp = -(1j / 4) * jvp(p, k * radius) / h1vp(p, k * radius)
        Bp *= hankel1(p, k * r_cy)
        Bp *= np.exp(-1j * p * theta_c)

        u += Bp * hankel1(p, k * r_obs)[:, None] * np.exp(1j * p * theta_obs)[:, None]

    u[r_obs < radius] = 0.0

    return u


# -------------------------
# Penetrable, point source
# -------------------------
def far_field_exact_penetrable_point_source(
    center: complex, radius: float, k: float, n: float, theta, location: complex
):
    """
    Exact far-field for a penetrable disk under point-source incidence.
    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    k : float
        Wavenumber.
    n : float
        Refractive index.
    theta : ndarray
        Observation angles.
    location : complex
        Point source location.

    Returns
    -------
    ndarray
        Far-field pattern of shape [len(theta), 1].
    """
    theta = np.atleast_1d(theta)
    u = np.zeros((len(theta), 1), dtype=complex)

    r_cy = abs(center - location)
    theta_c = np.angle(location - center)

    k_ext = k
    k_int = k * np.sqrt(n)
    p_max = int(np.ceil(k_ext * radius)) + SERIES_EXTRA_TERMS

    for p in range(-p_max, p_max + 1):
        J_ext = jv(p, k_ext * radius)
        J_int = jv(p, k_int * radius)
        H_ext = hankel1(p, k_ext * radius)

        dJ_ext = jvp(p, k_ext * radius)
        dJ_int = jvp(p, k_int * radius)
        dH_ext = h1vp(p, k_ext * radius)

        sqrt_n = np.sqrt(n)
        Bp = (
            (sqrt_n * dJ_int * J_ext - dJ_ext * J_int)
            / (J_int * dH_ext - sqrt_n * dJ_int * H_ext)
        )
        Bp *= hankel1(p, k * r_cy)

        phase = np.exp(1j * p * (theta[:, None] - theta_c - np.pi / 2))
        u += Bp * phase

    u *= (1j / 4) * np.exp(-1j * np.pi / 4) * np.sqrt(2 / (np.pi * k_ext))

    if center != 0:
        xx = np.column_stack((np.cos(theta), np.sin(theta)))
        c_vec = np.array([center.real, center.imag])
        dots = -xx @ c_vec[:, None]
        u *= np.exp(1j * k * dots)

    return u


def near_field_exact_penetrable_point_source(
    center: complex, radius: float, k: float, n: float, z, location: complex
):
    """
    Exact scattered near-field for a penetrable disk under point-source incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    k : float
        Exterior wavenumber.
    n : float
        Refractive index.
    z : ndarray
        Observation points.
    location : complex
        Point source location.

    Returns
    -------
    ndarray
        Near-field matrix of shape [len(z), 1].
    """
    z = np.atleast_1d(z).astype(complex)
    center = np.complex128(center)
    location = np.complex128(location)

    r_obs = np.abs(z - center)
    theta_obs = np.angle(z - center)

    r_cy = np.abs(center - location)
    theta_cy = np.angle(center - location) + np.pi

    N = len(z)
    u = np.zeros((N, 1), dtype=complex)

    k_ext = k
    k_int = k * np.sqrt(n)
    p_max = int(np.ceil(k * radius)) + SERIES_EXTRA_TERMS

    for p in range(p_max + 1):
        J_ext = jv(p, k_ext * radius)
        J_int = jv(p, k_int * radius)
        H_ext = hankel1(p, k_ext * radius)

        dJ_ext = jvp(p, k_ext * radius)
        dJ_int = jvp(p, k_int * radius)
        dH_ext = h1vp(p, k_ext * radius)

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

    u[r_obs < radius] = 0.0

    return u
