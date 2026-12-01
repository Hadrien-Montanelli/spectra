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
    kress_log_weights,
    uniform_trapezoid,
    weighted_trapezoid,
)
from .kernels import (
    slp_kernel,
    slp_kernel_far,
)

_EULER_GAMMA = 0.5772156649015328606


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
    t, h = uniform_trapezoid(N)
    pts, _ = weighted_trapezoid(curve, N)
    abs_dz = np.abs(curve.derivative(t))
    Rmat, log_term = kress_log_weights(N)

    Rdist = np.abs(pts[:, None] - pts[None, :])

    M1 = -(1.0 / (2.0 * np.pi)) * jv(0, k * Rdist) * abs_dz
    M_full = 0.5j * hankel1(0, k * Rdist) * abs_dz
    M2 = M_full - M1 * log_term

    diag_vals = abs_dz * (
        0.5j
        - _EULER_GAMMA / np.pi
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

    # 1. Precompute points and weights for all curves
    z_list = []
    w_list = []
    N_nodes = []

    for curve, N in zip(curves, N_list):
        pts, wts = weighted_trapezoid(curve, N)

        z_list.append(pts)
        w_list.append(wts)
        N_nodes.append(N)

    offsets = np.zeros(M + 1, dtype=int)
    for m in range(M):
        offsets[m + 1] = offsets[m] + N_nodes[m]

    Ntot = offsets[-1]
    S = np.zeros((Ntot, Ntot), dtype=np.complex128)

    # 2. Fill the matrix blocks
    for p in range(M):
        i0, Np = offsets[p], N_nodes[p]
        zp = z_list[p]

        for q in range(M):
            j0, Nq = offsets[q], N_nodes[q]
            zq, wq = z_list[q], w_list[q]

            if p == q:
                # Self-interaction: use specialized quadrature
                S_block = assemble_slp(curves[p], k, Np)
                S[i0:i0 + Np, j0:j0 + Nq] = S_block
            else:
                # Interaction between different obstacles: smooth kernel
                # (i/4) H0(k|zp - zq|), same normalization as assemble_slp.
                K_pq = slp_kernel(k, zp, zq)
                S[i0:i0 + Np, j0:j0 + Nq] = K_pq * wq[None, :]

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
        Near-field evaluation matrix of shape [len(z_eval), sum(N_list)].
    """
    S_near_blocks = []

    for curve, N in zip(curves, N_list):
        # 1. Get quadrature points and weights for the current curve
        pts, wts = weighted_trapezoid(curve, N)
        
        # 2. Compute the kernel between eval points and curve points
        # slp_kernel should handle the Green's function evaluation: 
        # G(z_eval, pts) = (i/4) * H0(k * |z_eval - pts|)
        K_near = slp_kernel(k, z_eval, pts)
        
        # 3. Apply quadrature weights (broadcast over rows)
        # Resulting block has shape [len(z_eval), N]
        S_near_blocks.append(K_near * wts[None, :])

    # 4. Concatenate blocks along the column axis to form the global operator
    S_near = np.hstack(S_near_blocks)

    return S_near
    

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