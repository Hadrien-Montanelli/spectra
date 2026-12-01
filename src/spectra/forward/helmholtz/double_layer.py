#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Double-layer potential assembly for Helmholtz boundary integral operators.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
from scipy.special import hankel1, j1

# -------------------------
# Local imports
# -------------------------
from ...core import (
    uniform_trapezoid,
    weighted_trapezoid,
)
from .kernels import (
    dlp_kernel,
    dlp_kernel_far,
)


# -------------------------
# Single obstacle
# -------------------------
def assemble_dlp(curve, k: float, N: int):
    """
    Assemble the double-layer boundary operator for one obstacle.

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
        Double-layer matrix of shape [N, N].
    ndarray
        Adjoint of the double-layer matrix of shape [N, N].
    """
    if N % 2 != 0:
        raise ValueError("N must be even for Kress quadrature.")

    t, h = uniform_trapezoid(N)
    pts, _ = weighted_trapezoid(curve, N)

    n = N // 2
    z_vals = pts
    dz = curve.derivative(t)
    abs_dz = np.abs(dz)

    s = np.zeros(N, dtype=float)
    for m in range(1, n):
        s += np.cos(m * t) / m

    r_vec = -2.0 * np.pi / n * s - (np.pi / n**2) * np.cos(n * t)
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    Rmat = r_vec[idx]

    Z1 = z_vals[:, None]
    Z2 = z_vals[None, :]
    Rdist = np.abs(Z1 - Z2)
    np.fill_diagonal(Rdist, 1.0)

    Rx_full = Z2.real - Z1.real
    Ry_full = Z2.imag - Z1.imag
    Rx_log = Z1.real - Z2.real
    Ry_log = Z1.imag - Z2.imag

    dx = dz.real
    dy = dz.imag

    L1 = k / (2.0 * np.pi) * (dy * Rx_log - dx * Ry_log) * j1(k * Rdist) / Rdist
    np.fill_diagonal(L1, 0.0)

    L_full = 0.5j * k * hankel1(1, k * Rdist) * (dy * Rx_full - dx * Ry_full) / Rdist

    T1, T2 = np.meshgrid(t, t, indexing="ij")
    diff = T1 - T2
    sin2 = np.sin(0.5 * diff) ** 2
    np.fill_diagonal(sin2, 1.0)

    log_term = np.log(4.0 * sin2)
    np.fill_diagonal(log_term, 0.0)

    L2 = L_full - L1 * log_term

    zpp = curve.second_derivative(t)
    diag_vals = (dz.real * zpp.imag - dz.imag * zpp.real) / (2.0 * np.pi * abs_dz**2)
    np.fill_diagonal(L2, diag_vals)

    D = -0.5 * (L1 * Rmat + L2 * h)
    D_adj = (D / abs_dz[None, :]).T * abs_dz[None, :]

    return D, D_adj


def assemble_dlp_near(curve, k: float, N: int, z_eval):
    """
    Assemble the near-field double-layer evaluation operator.

    Parameters
    ----------
    curve : Curve
        Boundary curve.
    k : float
        Wavenumber.
    N : int
        Number of quadrature points.
    z_eval : ndarray
        Evaluation points.

    Returns
    -------
    ndarray
        Near-field evaluation matrix.
    """
    t, _ = uniform_trapezoid(N)
    pts, wts = weighted_trapezoid(curve, N)
    normals = curve.normals(t)

    K_near = dlp_kernel(k, z_eval, pts, normals)
    D_near = K_near * wts

    return D_near


def assemble_dlp_far(curve, k: float, N: int, theta_eval):
    """
    Assemble the far-field double-layer evaluation operator.

    Parameters
    ----------
    curve : Curve
        Boundary curve.
    k : float
        Wavenumber.
    N : int
        Number of quadrature points.
    theta_eval : ndarray
        Observation angles.

    Returns
    -------
    ndarray
        Far-field evaluation matrix.
    """
    t, _ = uniform_trapezoid(N)
    pts, wts = weighted_trapezoid(curve, N)
    normals = curve.normals(t)

    K_far = dlp_kernel_far(k, theta_eval, pts, normals)
    D_far = K_far * wts

    return D_far


# -------------------------
# Multiple obstacles
# -------------------------
def assemble_dlp_multi(curves, k: float, N_list):
    """
    Placeholder for multi-obstacle double-layer assembly.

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


def assemble_dlp_near_multi(curves, k: float, N_list, z_eval):
    """
    Placeholder for multi-obstacle near-field double-layer evaluation.

    Parameters
    ----------
    curves : sequence of Curve
        Boundary curves.
    k : float
        Wavenumber.
    N_list : sequence of int
        Numbers of quadrature points for each curve.
    z_eval : ndarray
        Evaluation points.

    Raises
    ------
    NotImplementedError
        Always; multiple obstacles are not supported yet.
    """
    raise NotImplementedError()


def assemble_dlp_far_multi(curves, k: float, N_list, theta_eval):
    """
    Placeholder for multi-obstacle far-field double-layer evaluation.

    Parameters
    ----------
    curves : sequence of Curve
        Boundary curves.
    k : float
        Wavenumber.
    N_list : sequence of int
        Numbers of quadrature points for each curve.
    theta_eval : ndarray
        Observation angles.

    Raises
    ------
    NotImplementedError
        Always; multiple obstacles are not supported yet.
    """
    raise NotImplementedError()
