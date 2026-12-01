#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Exact solutions for circular Navier scattering problems.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
from scipy.special import hankel1, jv


# -------------------------
# Helpers
# -------------------------
def _wavenumbers(omega: float, lam: float, mu: float):
    """
    Return the compressional and shear wavenumbers (unit density).

    Parameters
    ----------
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter.

    Returns
    -------
    kp : float
        Compressional wavenumber omega / sqrt(lam + 2 mu).
    ks : float
        Shear wavenumber omega / sqrt(mu).
    """
    kp = omega / np.sqrt(lam + 2.0 * mu)
    ks = omega / np.sqrt(mu)

    return kp, ks


def _linsys_dirichlet(n: int, kp: float, ks: float, R: float, Ap: complex, As: complex):
    """
    Solve the 2x2 modal Dirichlet system for the near-field coefficients.

    The scattered field is written as u = grad(phi) + curl(psi) with
    phi = alpha H_n(kp r) e^{in theta} and psi = beta H_n(ks r) e^{in theta};
    the coefficients are chosen so that u + u_inc = 0 on the circle r = R.

    Parameters
    ----------
    n : int
        Fourier mode.
    kp, ks : float
        Compressional and shear wavenumbers.
    R : float
        Disk radius.
    Ap, As : complex
        Amplitudes of the incident P and S plane waves.

    Returns
    -------
    alpha, beta : complex
        Coefficients of the P and S scattered potentials (including the i^n factor).
    """
    a = kp * (hankel1(n - 1, kp * R) - hankel1(n + 1, kp * R))
    b = -1j * ks * (hankel1(n - 1, ks * R) + hankel1(n + 1, ks * R))
    c = 1j * kp * (hankel1(n - 1, kp * R) + hankel1(n + 1, kp * R))
    d = ks * (hankel1(n - 1, ks * R) - hankel1(n + 1, ks * R))

    A = (1j**n) * (
        -1j * Ap * (jv(n - 1, kp * R) - jv(n + 1, kp * R))
        - As * (jv(n - 1, ks * R) + jv(n + 1, ks * R))
    )

    B = (1j**n) * (
        Ap * (jv(n - 1, kp * R) + jv(n + 1, kp * R))
        - 1j * As * (jv(n - 1, ks * R) - jv(n + 1, ks * R))
    )

    det = a * d - c * b

    alpha = -(A * d - b * B) / det
    beta = (A * c - a * B) / det

    return alpha, beta


def _linsys_dirichlet_far(n: int, kp: float, ks: float, R: float, Ap: complex, As: complex):
    """
    Solve the 2x2 modal Dirichlet system for the far-field coefficients.

    Same as ``_linsys_dirichlet`` but without the i^n factor, which cancels
    with the large-argument asymptotics of the Hankel functions.

    Parameters
    ----------
    n : int
        Fourier mode.
    kp, ks : float
        Compressional and shear wavenumbers.
    R : float
        Disk radius.
    Ap, As : complex
        Amplitudes of the incident P and S plane waves.

    Returns
    -------
    alpha, beta : complex
        Coefficients of the P and S scattered potentials.
    """
    a = kp * (hankel1(n - 1, kp * R) - hankel1(n + 1, kp * R))
    b = -1j * ks * (hankel1(n - 1, ks * R) + hankel1(n + 1, ks * R))
    c = 1j * kp * (hankel1(n - 1, kp * R) + hankel1(n + 1, kp * R))
    d = ks * (hankel1(n - 1, ks * R) - hankel1(n + 1, ks * R))

    A = (
        -1j * Ap * (jv(n - 1, kp * R) - jv(n + 1, kp * R))
        - As * (jv(n - 1, ks * R) + jv(n + 1, ks * R))
    )

    B = (
        Ap * (jv(n - 1, kp * R) + jv(n + 1, kp * R))
        - 1j * As * (jv(n - 1, ks * R) - jv(n + 1, ks * R))
    )

    det = a * d - c * b

    alpha = -(A * d - b * B) / det
    beta = (A * c - a * B) / det

    return alpha, beta


def _mode_fields(alpha: complex, beta: complex, n: int, kp: float, ks: float, r):
    """
    Evaluate the polar components of one Fourier mode of the scattered field.

    Parameters
    ----------
    alpha, beta : complex
        Coefficients of the P and S potentials.
    n : int
        Fourier mode.
    kp, ks : float
        Compressional and shear wavenumbers.
    r : ndarray
        Radial distances from the disk center.

    Returns
    -------
    up_r, up_t, us_r, us_t : ndarray
        Radial and angular components of the P part and of the S part,
        each of shape [len(r)] (without the angular phase e^{in theta}).
    """
    up_r = alpha * kp * (hankel1(n - 1, kp * r) - hankel1(n + 1, kp * r)) / 2.0
    up_t = 1j * alpha * kp * (hankel1(n - 1, kp * r) + hankel1(n + 1, kp * r)) / 2.0

    us_r = -1j * beta * ks * (hankel1(n - 1, ks * r) + hankel1(n + 1, ks * r)) / 2.0
    us_t = beta * ks * (hankel1(n - 1, ks * r) - hankel1(n + 1, ks * r)) / 2.0

    return up_r, up_t, us_r, us_t


def _centered_far_field_dirichlet(
    R: float,
    kp: float,
    ks: float,
    theta,
    angle: float,
    Ap: complex,
    As: complex,
    tol: float,
):
    """
    Compute the far-field P/S amplitudes for a centered Dirichlet disk.

    Parameters
    ----------
    R : float
        Disk radius.
    kp, ks : float
        Compressional and shear wavenumbers.
    theta : ndarray
        Observation angles.
    angle : float
        Incidence angle.
    Ap, As : complex
        Amplitudes of the incident P and S plane waves.
    tol : float
        The Fourier series is truncated once all modal amplitudes fall below tol.

    Returns
    -------
    up, us : ndarray
        Scalar P and S far-field amplitudes, each of shape [len(theta)].

    Raises
    ------
    RuntimeError
        If the series has not converged after 500 modes.
    """
    up = np.zeros_like(theta, dtype=complex)
    us = np.zeros_like(theta, dtype=complex)

    n = 0
    max_mode = np.inf

    while max_mode > tol:
        mode_values = []
        modes = [0] if n == 0 else [n, -n]

        for m in modes:
            alpha, beta = _linsys_dirichlet_far(m, kp, ks, R, Ap, As)

            phase = np.exp(1j * m * (theta - angle))

            up_m = alpha * kp * np.sqrt(2.0 / (np.pi * kp)) * np.exp(1j * np.pi / 4.0)
            us_m = beta * ks * np.sqrt(2.0 / (np.pi * ks)) * np.exp(1j * np.pi / 4.0)

            up += up_m * phase
            us += us_m * phase

            mode_values.append(np.max(np.abs(up_m)))
            mode_values.append(np.max(np.abs(us_m)))

        max_mode = max(mode_values)
        n += 1

        if n > 500:
            raise RuntimeError("Fourier series did not converge.")

    return up, us


# -------------------------
# Dirichlet, plane wave
# -------------------------
def near_field_exact_dirichlet(
    center: complex,
    radius: float,
    omega: float,
    lam: float,
    mu: float,
    z,
    angle: float = 0.0,
    wave_type: str = "p",
    tol: float = 1e-12,
):
    """
    Exact scattered near field for a Dirichlet (rigid) elastic disk.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter (shear modulus).
    z : ndarray
        Observation points in complex form.
    angle : float
        Incidence angle.
    wave_type : {"p", "s"}
        Type of the incident plane wave.
    tol : float
        Truncation tolerance for the Fourier series.

    Returns
    -------
    ndarray
        Scattered displacement of shape [len(z), 2] (Cartesian components),
        set to zero inside the disk.
    """
    z = np.atleast_1d(z).astype(complex)
    center = np.complex128(center)
    wave_type = wave_type.lower()

    kp, ks = _wavenumbers(omega, lam, mu)

    r = np.abs(z - center)
    theta = np.angle(z - center)

    phase_p = np.exp(1j * kp * (center.real * np.cos(angle) + center.imag * np.sin(angle)))
    phase_s = np.exp(1j * ks * (center.real * np.cos(angle) + center.imag * np.sin(angle)))

    Ap = phase_p if wave_type == "p" else 0.0
    As = phase_s if wave_type == "s" else 0.0

    up_r = np.zeros_like(r, dtype=complex)
    up_t = np.zeros_like(r, dtype=complex)
    us_r = np.zeros_like(r, dtype=complex)
    us_t = np.zeros_like(r, dtype=complex)

    n = 0
    alpha, beta = _linsys_dirichlet(n, kp, ks, radius, Ap, As)
    a, b, cc, d = _mode_fields(alpha, beta, n, kp, ks, r)

    up_r += a
    up_t += b
    us_r += cc
    us_t += d

    max_mode = np.max(np.abs([a, b, cc, d]))

    n = 1
    while max_mode > tol:
        alpha, beta = _linsys_dirichlet(n, kp, ks, radius, Ap, As)
        a, b, cc, d = _mode_fields(alpha, beta, n, kp, ks, r)
        phase = np.exp(1j * n * (theta - angle))

        up_r += a * phase
        up_t += b * phase
        us_r += cc * phase
        us_t += d * phase

        max_plus = np.max(np.abs([a, b, cc, d]))

        alpha, beta = _linsys_dirichlet(-n, kp, ks, radius, Ap, As)
        a, b, cc, d = _mode_fields(alpha, beta, -n, kp, ks, r)
        phase = np.exp(-1j * n * (theta - angle))

        up_r += a * phase
        up_t += b * phase
        us_r += cc * phase
        us_t += d * phase

        max_minus = np.max(np.abs([a, b, cc, d]))
        max_mode = max(max_plus, max_minus)

        n += 1

        if n > 500:
            raise RuntimeError("Fourier series did not converge.")

    u_r = up_r + us_r
    u_t = up_t + us_t

    ux = u_r * np.cos(theta) - u_t * np.sin(theta)
    uy = u_r * np.sin(theta) + u_t * np.cos(theta)

    u = np.column_stack((ux, uy))
    u[r < radius, :] = 0.0

    return u


def far_field_exact_dirichlet(
    center: complex,
    radius: float,
    omega: float,
    lam: float,
    mu: float,
    theta_eval,
    angle: float = 0.0,
    wave_type: str = "p",
    tol: float = 1e-12,
):
    """
    Exact scattered far field for a Dirichlet (rigid) elastic disk.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter (shear modulus).
    theta_eval : ndarray
        Observation angles.
    angle : float
        Incidence angle.
    wave_type : {"p", "s"}
        Type of the incident plane wave.
    tol : float
        Truncation tolerance for the Fourier series.

    Returns
    -------
    up_inf : ndarray
        Compressional far field (radial direction), shape [len(theta_eval), 2].
    us_inf : ndarray
        Shear far field (tangential direction), shape [len(theta_eval), 2].
        The numerical far field of ForwardNavier corresponds to up_inf + us_inf.
    """
    theta_eval = np.atleast_1d(theta_eval)
    center = np.complex128(center)
    wave_type = wave_type.lower()

    kp, ks = _wavenumbers(omega, lam, mu)

    rc = np.abs(center)
    phi_c = np.angle(center)

    inc_p = rc * np.cos(angle - phi_c)
    obs_p = rc * np.cos(theta_eval - phi_c)

    inc_s = inc_p
    obs_s = obs_p

    trans_pp = np.exp(1j * kp * inc_p - 1j * kp * obs_p)
    trans_ss = np.exp(1j * ks * inc_s - 1j * ks * obs_s)
    trans_ps = np.exp(1j * ks * inc_s - 1j * kp * obs_p)
    trans_sp = np.exp(1j * kp * inc_p - 1j * ks * obs_s)

    up_p, us_p = _centered_far_field_dirichlet(
        radius,
        kp,
        ks,
        theta_eval,
        angle,
        Ap=1.0,
        As=0.0,
        tol=tol,
    )

    up_s, us_s = _centered_far_field_dirichlet(
        radius,
        kp,
        ks,
        theta_eval,
        angle,
        Ap=0.0,
        As=1.0,
        tol=tol,
    )

    if wave_type == "p":
        up = up_p * trans_pp
        us = us_p * trans_sp

    elif wave_type == "s":
        up = up_s * trans_ps
        us = us_s * trans_ss

    else:
        raise ValueError("wave_type must be 'p' or 's'.")

    er = np.column_stack((np.cos(theta_eval), np.sin(theta_eval)))
    et = np.column_stack((-np.sin(theta_eval), np.cos(theta_eval)))

    up_inf = up[:, None] * er
    us_inf = us[:, None] * et

    return up_inf, us_inf

# -------------------------
# Dirichlet, point force
# -------------------------


def _linsys_dirichlet_point_force(
    n: int,
    kp: float,
    ks: float,
    R: float,
    dist_cs: float,
    dephas: float,
):
    """
    Solve the 2x2 modal Dirichlet system for point-force incidence.

    Parameters
    ----------
    n : int
        Fourier mode.
    kp, ks : float
        Compressional and shear wavenumbers.
    R : float
        Disk radius.
    dist_cs : float
        Distance between the disk center and the point force.
    dephas : float
        Angle between the force polarization and the center-to-source direction.

    Returns
    -------
    alpha, beta : complex
        Coefficients of the P and S scattered potentials.
    """
    a = kp * (hankel1(n - 1, kp * R) - hankel1(n + 1, kp * R))
    b = -1j * ks * (hankel1(n - 1, ks * R) + hankel1(n + 1, ks * R))
    c = 1j * kp * (hankel1(n - 1, kp * R) + hankel1(n + 1, kp * R))
    d = ks * (hankel1(n - 1, ks * R) - hankel1(n + 1, ks * R))

    A = kp * (jv(n - 1, kp * R) - jv(n + 1, kp * R))
    B = -1j * ks * (jv(n - 1, ks * R) + jv(n + 1, ks * R))
    C = 1j * kp * (jv(n - 1, kp * R) + jv(n + 1, kp * R))
    D = ks * (jv(n - 1, ks * R) - jv(n + 1, ks * R))

    gamma = 0.5 * kp * (
        np.exp(1j * dephas) * hankel1(n + 1, kp * dist_cs)
        - np.exp(-1j * dephas) * hankel1(n - 1, kp * dist_cs)
    )

    delta = (ks / (2j)) * (
        np.exp(1j * dephas) * hankel1(n + 1, ks * dist_cs)
        + np.exp(-1j * dephas) * hankel1(n - 1, ks * dist_cs)
    )

    rhs_r = A * gamma + B * delta
    rhs_t = C * gamma + D * delta

    det = a * d - c * b

    alpha = -(rhs_r * d - b * rhs_t) / det
    beta = (rhs_r * c - a * rhs_t) / det

    return alpha, beta


def near_field_exact_dirichlet_point_force(
    center: complex,
    radius: float,
    omega: float,
    lam: float,
    mu: float,
    z,
    location: complex,
    polarization=0.0,
    tol: float = 1e-12,
):
    """
    Exact scattered near field for a Dirichlet elastic disk under point-force incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter (shear modulus).
    z : ndarray
        Observation points in complex form.
    location : complex
        Point-force location (outside the disk).
    polarization : float or ndarray
        Force direction, as an angle or a vector of shape [2].
    tol : float
        Truncation tolerance for the Fourier series.

    Returns
    -------
    ndarray
        Scattered displacement of shape [len(z), 2], set to zero inside the disk.
    """
    z = np.atleast_1d(z).astype(complex)
    center = np.complex128(center)
    location = np.complex128(location)

    kp, ks = _wavenumbers(omega, lam, mu)

    A0 = 1j / (4.0 * omega**2)

    theta_s = np.angle(location - center)
    chi_c = np.angle(center - location)

    r = np.abs(z - center)
    theta = np.angle(z - center)
    dist_cs = np.abs(center - location)

    if np.ndim(polarization) == 0:
        pol = float(polarization)
    else:
        p = np.asarray(polarization)
        pol = np.angle(p[0] + 1j * p[1])

    dephas = pol - chi_c

    up_r = np.zeros_like(r, dtype=complex)
    up_t = np.zeros_like(r, dtype=complex)
    us_r = np.zeros_like(r, dtype=complex)
    us_t = np.zeros_like(r, dtype=complex)

    n = 0
    alpha, beta = _linsys_dirichlet_point_force(
        n,
        kp,
        ks,
        radius,
        dist_cs,
        dephas,
    )
    a, b, cc, d = _mode_fields(alpha, beta, n, kp, ks, r)

    up_r += a
    up_t += b
    us_r += cc
    us_t += d

    max_mode = np.max(np.abs([a, b, cc, d]))

    n = 1
    while max_mode > tol:
        alpha, beta = _linsys_dirichlet_point_force(
            n,
            kp,
            ks,
            radius,
            dist_cs,
            dephas,
        )
        a, b, cc, d = _mode_fields(alpha, beta, n, kp, ks, r)
        phase = np.exp(1j * n * (theta - theta_s))

        up_r += a * phase
        up_t += b * phase
        us_r += cc * phase
        us_t += d * phase

        max_plus = np.max(np.abs([a, b, cc, d]))

        alpha, beta = _linsys_dirichlet_point_force(
            -n,
            kp,
            ks,
            radius,
            dist_cs,
            dephas,
        )
        a, b, cc, d = _mode_fields(alpha, beta, -n, kp, ks, r)
        phase = np.exp(-1j * n * (theta - theta_s))

        up_r += a * phase
        up_t += b * phase
        us_r += cc * phase
        us_t += d * phase

        max_minus = np.max(np.abs([a, b, cc, d]))
        max_mode = max(max_plus, max_minus)

        n += 1

        if n > 500:
            raise RuntimeError("Fourier series did not converge.")

    up_r *= A0
    up_t *= A0
    us_r *= A0
    us_t *= A0

    u_r = up_r + us_r
    u_t = up_t + us_t

    ux = u_r * np.cos(theta) - u_t * np.sin(theta)
    uy = u_r * np.sin(theta) + u_t * np.cos(theta)

    u = np.column_stack((ux, uy))
    u[r < radius, :] = 0.0

    return u


def far_field_exact_dirichlet_point_force(
    center: complex,
    radius: float,
    omega: float,
    lam: float,
    mu: float,
    theta_eval,
    location: complex,
    polarization=0.0,
    tol: float = 1e-12,
):
    """
    Exact scattered far field for a Dirichlet elastic disk under point-force incidence.

    Parameters
    ----------
    center : complex
        Disk center.
    radius : float
        Disk radius.
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter (shear modulus).
    theta_eval : ndarray
        Observation angles.
    location : complex
        Point-force location (outside the disk).
    polarization : float or ndarray
        Force direction, as an angle or a vector of shape [2].
    tol : float
        Truncation tolerance for the Fourier series.

    Returns
    -------
    up_inf : ndarray
        Compressional far field, shape [len(theta_eval), 2].
    us_inf : ndarray
        Shear far field, shape [len(theta_eval), 2].
    """
    theta_eval = np.atleast_1d(theta_eval)
    center = np.complex128(center)
    location = np.complex128(location)

    kp, ks = _wavenumbers(omega, lam, mu)

    A0 = 1j / (4.0 * omega**2)

    theta_s = np.angle(location - center)
    chi_c = np.angle(center - location)
    dist_cs = np.abs(center - location)

    if np.ndim(polarization) == 0:
        pol = float(polarization)
    else:
        p = np.asarray(polarization)
        pol = np.angle(p[0] + 1j * p[1])

    dephas = pol - chi_c

    up = np.zeros_like(theta_eval, dtype=complex)
    us = np.zeros_like(theta_eval, dtype=complex)

    n = 0
    max_mode = np.inf

    while max_mode > tol:
        mode_values = []
        modes = [0] if n == 0 else [n, -n]

        for m in modes:
            alpha, beta = _linsys_dirichlet_point_force(
                m,
                kp,
                ks,
                radius,
                dist_cs,
                dephas,
            )

            phase = np.exp(1j * m * (theta_eval - theta_s))
            hankel_phase = np.exp(-1j * m * np.pi / 2.0)

            up_m = (
                alpha
                * kp
                * hankel_phase
                * np.sqrt(2.0 / (np.pi * kp))
                * np.exp(1j * np.pi / 4.0)
            )

            us_m = (
                beta
                * ks
                * hankel_phase
                * np.sqrt(2.0 / (np.pi * ks))
                * np.exp(1j * np.pi / 4.0)
            )

            up += up_m * phase
            us += us_m * phase

            mode_values.append(np.max(np.abs(A0 * up_m)))
            mode_values.append(np.max(np.abs(A0 * us_m)))

        max_mode = max(mode_values)
        n += 1

        if n > 500:
            raise RuntimeError("Fourier series did not converge.")

    up *= A0
    us *= A0

    er = np.column_stack((np.cos(theta_eval), np.sin(theta_eval)))
    et = np.column_stack((-np.sin(theta_eval), np.cos(theta_eval)))

    up_inf = up[:, None] * er
    us_inf = us[:, None] * et

    return up_inf, us_inf
