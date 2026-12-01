#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Single-layer potential assembly for Helmholtz boundary integral operators.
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
from .kernels import (
    slp_kernel,
    slp_kernel_far,
)

# -------------------------
# Single obstacle
# -------------------------


def assemble_slp(curve, k: float, N: int):
    """
    Assemble the single-layer boundary operator for one obstacle.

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
        Single-layer matrix of shape [N, N].
    """
    if N % 2 != 0:
        raise ValueError("N must be even for Kress quadrature.")

    t, h = uniform_trapezoid(N)
    pts, _ = weighted_trapezoid(curve, N)

    n = N // 2
    z_vals = pts
    abs_dz = np.abs(curve.derivative(t))

    s = np.zeros(N, dtype=float)
    for m in range(1, n):
        s += np.cos(m * t) / m

    r_vec = -2.0 * np.pi / n * s - (np.pi / n**2) * np.cos(n * t)
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    Rmat = r_vec[idx]

    Z1 = z_vals[:, None]
    Z2 = z_vals[None, :]
    Rdist = np.abs(Z1 - Z2)

    M1 = -(1.0 / (2.0 * np.pi)) * jv(0, k * Rdist) * abs_dz
    M_full = 0.5j * hankel1(0, k * Rdist) * abs_dz

    T1, T2 = np.meshgrid(t, t, indexing="ij")
    diff = T1 - T2
    sin2 = np.sin(0.5 * diff) ** 2
    np.fill_diagonal(sin2, 1.0)

    log_term = np.log(4.0 * sin2)
    np.fill_diagonal(log_term, 0.0)

    M2 = M_full - M1 * log_term

    diag_vals = abs_dz * (
        0.5j
        - EULER_GAMMA / np.pi
        - (1.0 / np.pi) * np.log(k * abs_dz / 2.0)
    )
    np.fill_diagonal(M2, diag_vals)

    S = 0.5 * (M1 * Rmat + M2 * h)

    return S


def assemble_slp_near(curve, k: float, N: int, z_eval):
    """
    Assemble the near-field single-layer evaluation operator.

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
    pts, wts = weighted_trapezoid(curve, N)
    K_near = slp_kernel(k, z_eval, pts)
    S_near = K_near * wts

    return S_near


def assemble_slp_far(curve, k: float, N: int, theta_eval):
    """
    Assemble the far-field single-layer evaluation operator.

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
    pts, wts = weighted_trapezoid(curve, N)
    K_far = slp_kernel_far(k, theta_eval, pts)
    S_far = K_far * wts

    return S_far


# -------------------------
# Multiple obstacles
# -------------------------
def assemble_slp_multi(curves, k: float, N_list):
    """
    Assemble the single-layer boundary operator for multiple obstacles.

    Parameters
    ----------
    curves : sequence
        Boundary curves.
    k : float
        Wavenumber.
    N_list : sequence of int
        Numbers of quadrature points for each curve.

    Returns
    -------
    ndarray
        Global single-layer matrix.
    """
    M = len(curves)
    if len(N_list) != M:
        raise ValueError("N_list must match number of curves.")

    z_list = []
    w_list = []
    N_nodes = []

    for curve, N in zip(curves, N_list):
        _, _ = uniform_trapezoid(N)
        pts, wts = weighted_trapezoid(curve, N)

        z_list.append(pts)
        w_list.append(wts)
        N_nodes.append(N)

    offsets = np.zeros(M + 1, dtype=int)
    for m in range(M):
        offsets[m + 1] = offsets[m] + N_nodes[m]

    Ntot = offsets[-1]
    S = np.zeros((Ntot, Ntot), dtype=np.complex128)

    for p in range(M):
        i0 = offsets[p]
        Np = N_nodes[p]
        S_pp = assemble_slp(curves[p], k, Np)
        S[i0:i0 + Np, i0:i0 + Np] = S_pp

    for p in range(M):
        i0 = offsets[p]
        Np = N_nodes[p]
        zp = z_list[p]

        for q in range(M):
            if p == q:
                continue

            j0 = offsets[q]
            Nq = N_nodes[q]
            zq = z_list[q]
            wq = w_list[q]

            Rdist = np.abs(zp[:, None] - zq[None, :])
            M_full = 0.5j * hankel1(0, k * Rdist)
            S_pq = M_full * wq[None, :]

            S[i0:i0 + Np, j0:j0 + Nq] = S_pq

    return S


def assemble_slp_near_multi(curves, k: float, N_list, z_eval):
    """
    Assemble the near-field single-layer evaluation operator
    for multiple obstacles.

    Parameters
    ----------
    curves : sequence
        Boundary curves.
    k : float
        Wavenumber.
    N_list : sequence of int
        Numbers of quadrature points for each curve.
    z_eval : ndarray
        Evaluation points.

    Returns
    -------
    ndarray
        Near-field evaluation matrix.
    """
    raise NotImplementedError()


def assemble_slp_far_multi(curves, k: float, N_list, theta_eval):
    """
    Assemble the far-field single-layer evaluation operator for multiple obstacles.

    Parameters
    ----------
    curves : sequence
        Boundary curves.
    k : float
        Wavenumber.
    N_list : sequence of int
        Numbers of quadrature points for each curve.
    theta_eval : ndarray
        Observation angles.

    Returns
    -------
    ndarray
        Global far-field evaluation matrix.
    """
    S_far_blocks = []

    for curve, N in zip(curves, N_list):
        pts, wts = weighted_trapezoid(curve, N)
        K_far = slp_kernel_far(k, theta_eval, pts)
        S_far_blocks.append(K_far * wts[None, :])

    S_far = np.hstack(S_far_blocks)

    return S_far
