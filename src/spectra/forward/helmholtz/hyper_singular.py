#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Hypersingular CFIE operator assembly for Helmholtz boundary integral operators.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
from scipy.special import hankel1, jv

# -------------------------
# Local imports
# -------------------------
from ...core import (
    EULER_GAMMA,
    uniform_trapezoid,
    weighted_trapezoid,
)

# -------------------------
# Single obstacle
# -------------------------


def assemble_hyp(curve, k: float, N: int):
    """
    Assemble the Neumann CFIE hypersingular boundary operator for one obstacle.

    Parameters
    ----------
    curve : Curve
        Boundary curve.
    k : float
        Wavenumber.
    N : int
        Number of quadrature points.

    Returns
    -------
    ndarray
        Neumann CFIE hypersingular matrix of shape [N, N].
    """
    if N % 2 != 0:
        raise ValueError("N must be even for Kress quadrature.")

    t, h = uniform_trapezoid(N)
    pts, _ = weighted_trapezoid(curve, N)

    n = N // 2
    eta = k
    z_vals = pts
    dz = curve.derivative(t)
    ddz = curve.second_derivative(t)
    dddz = curve.third_derivative(t)
    normals = curve.normals(t)
    abs_dz = np.abs(dz)

    Z1 = z_vals[:, None]
    Z2 = z_vals[None, :]
    D = Z1 - Z2
    Rdist = np.abs(D)
    np.fill_diagonal(Rdist, 1.0)

    T1, T2 = np.meshgrid(t, t, indexing="ij")
    diff = T1 - T2

    sin2 = np.sin(0.5 * diff) ** 2
    np.fill_diagonal(sin2, 1.0)

    log_term = np.log(4.0 * sin2)
    np.fill_diagonal(log_term, 0.0)

    H0 = hankel1(0, k * Rdist)
    H1 = hankel1(1, k * Rdist)
    J0 = jv(0, k * Rdist)
    J1 = jv(1, k * Rdist)

    M_full = 0.5j * H0
    M1 = -J0 / (2.0 * np.pi)
    np.fill_diagonal(M1, -1.0 / (2.0 * np.pi))

    M2 = M_full - M1 * log_term
    diag_M2 = 0.5j - EULER_GAMMA / np.pi - np.log(k * abs_dz / 2.0) / np.pi
    np.fill_diagonal(M2, diag_M2)

    dot_dz = np.real(np.conj(dz)[:, None] * dz[None, :])

    M10 = k * k * dot_dz * M1
    M20 = k * k * dot_dz * M2

    dot_i_D = np.real(np.conj(dz)[:, None] * D)
    dot_j_D = np.real(np.conj(dz)[None, :] * D)
    Ntilde = dot_i_D * dot_j_D / (Rdist * Rdist)

    N_full = (
        0.5j * Ntilde * (k * k * H0 - 2.0 * k * H1 / Rdist)
        + 0.5j * k * H1 * dot_dz / Rdist
        + 1.0 / (4.0 * np.pi * sin2)
    )

    N1 = (
        -Ntilde * (k * k * J0 - 2.0 * k * J1 / Rdist) / (2.0 * np.pi)
        - k * J1 * dot_dz / (2.0 * np.pi * Rdist)
    )

    N2 = N_full - N1 * log_term

    dot_dz_ddz = np.real(np.conj(dz) * ddz)
    dot_dz_dddz = np.real(np.conj(dz) * dddz)

    diag_N1 = -k * k * abs_dz * abs_dz / (4.0 * np.pi)
    diag_N2 = (
        k * k * abs_dz * abs_dz
        * (np.pi * 1j - 1.0 - 2.0 * EULER_GAMMA - 2.0 * np.log(k * abs_dz / 2.0))
        / (4.0 * np.pi)
        + 1.0 / (12.0 * np.pi)
        + dot_dz_ddz**2 / (2.0 * np.pi * abs_dz**4)
        - np.abs(ddz)**2 / (4.0 * np.pi * abs_dz**2)
        - dot_dz_dddz / (6.0 * np.pi * abs_dz**2)
    )

    np.fill_diagonal(N1, diag_N1)
    np.fill_diagonal(N2, diag_N2)

    dot_H = np.real(-np.conj(normals)[:, None] * abs_dz[:, None] * D)

    H_full = 0.5j * k * dot_H * H1 * abs_dz[None, :] / Rdist
    H1_split = -k * dot_H * J1 * abs_dz[None, :] / (2.0 * np.pi * Rdist)
    H2_split = H_full - H1_split * log_term

    np.fill_diagonal(H1_split, 0.0)
    np.fill_diagonal(H2_split, np.real(np.conj(normals) * ddz) / (2.0 * np.pi))

    K1 = M10 - N1 - 1j * eta * H1_split
    K2 = M20 - N2 - 1j * eta * H2_split

    Tmat = -0.5 * np.cos(n * diff)
    for m in range(1, n):
        Tmat -= (m / n) * np.cos(m * diff)

    Rmat = -np.pi * np.cos(n * diff) / (n * n)
    for m in range(1, n):
        Rmat -= 2.0 * np.pi * np.cos(m * diff) / (n * m)

    A = Tmat + K1 * Rmat + h * K2 + np.diag(1j * eta * abs_dz)

    return A


# -------------------------
# Multiple obstacles
# -------------------------
def assemble_hyp_multi(curves, k: float, N_list):
    """
    Placeholder for multi-obstacle hypersingular assembly.

    Parameters
    ----------
    curves : sequence of Curve
        Boundary curves.
    k : float
        Wavenumber.
    N_list : sequence of int
        Numbers of quadrature points for each curve.

    Raises
    ------
    NotImplementedError
        Always; multiple obstacles are not supported yet.
    """
    raise NotImplementedError()
