#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Double-layer potential assembly for Helmholtz boundary integral operators.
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
    dlp_kernel,
    dlp_kernel_far,
)


# -------------------------
# Single obstacle
# -------------------------



def assemble_dlp(curve, k: float, N: int):
    """
    Assemble the double-layer boundary operator (D) and 
    its adjoint (D_adj) using the weighted transpose motif.
    """
    t, h = uniform_trapezoid(N)
    pts, _ = weighted_trapezoid(curve, N)

    dz = curve.derivative(t)
    abs_dz = np.abs(dz)
    Rmat, log_term = kress_log_weights(N)

    Z1 = pts[:, None]
    Z2 = pts[None, :]
    Rdist = np.abs(Z1 - Z2)
    np.fill_diagonal(Rdist, 1.0)

    # n(tau)|z'(tau)| . (z(t) - z(tau)), with n|z'| = (y', -x')
    cross = dz.imag * (Z1.real - Z2.real) - dz.real * (Z1.imag - Z2.imag)

    L1 = k / (2.0 * np.pi) * cross * jv(1, k * Rdist) / Rdist
    np.fill_diagonal(L1, 0.0)

    L_full = -0.5j * k * hankel1(1, k * Rdist) * cross / Rdist
    L2 = L_full - L1 * log_term

    zpp = curve.second_derivative(t)
    diag_vals = (dz.real * zpp.imag - dz.imag * zpp.real) / (2.0 * np.pi * abs_dz**2)
    np.fill_diagonal(L2, diag_vals)

    # Final Double Layer Matrices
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
    Assemble the double-layer boundary operator (D) and its adjoint (D_adj)
    for multiple obstacles.
    """
    M = len(curves)
    if len(N_list) != M:
        raise ValueError("N_list must match number of curves.")

    # 1. Precompute points, weights, and normals for all curves
    z_list = []
    w_list = []
    n_list = [] # Unit normals
    N_nodes = []

    for curve, N in zip(curves, N_list):
        t, _ = uniform_trapezoid(N)
        pts, wts = weighted_trapezoid(curve, N)
        normals = curve.normals(t)
        
        z_list.append(pts)
        w_list.append(wts)
        n_list.append(normals)
        N_nodes.append(N)

    offsets = np.zeros(M + 1, dtype=int)
    for m in range(M):
        offsets[m + 1] = offsets[m] + N_nodes[m]

    Ntot = offsets[-1]
    D = np.zeros((Ntot, Ntot), dtype=np.complex128)

    # 2. Fill the matrix blocks
    for p in range(M):
        i0, Np = offsets[p], N_nodes[p]
        zp = z_list[p]

        for q in range(M):
            j0, Nq = offsets[q], N_nodes[q]
            zq, wq, nq = z_list[q], w_list[q], n_list[q]

            if p == q:
                # Self-interaction: use specialized quadrature
                D_block, _ = assemble_dlp(curves[p], k, Np)
                D[i0:i0+Np, j0:j0+Nq] = D_block
            else:
                # Interaction between different obstacles: smooth kernel
                # Kernel: (i*k/4) * H1(k|zp-zq|) * <nq, zp-zq>/|zp-zq|
                K_pq = dlp_kernel(k, zp, zq, nq)
                D[i0:i0+Np, j0:j0+Nq] = K_pq * wq[None, :]

    # 3. Adjoint via weighted transpose: D_adj_ij = D_ji * w_j / w_i.
    # The full quadrature weights w = h|z'| are required: h differs between
    # obstacles when their numbers of points differ.
    w_vec = np.concatenate(w_list)
    D_adj = (D / w_vec[None, :]).T * w_vec[None, :]

    return D, D_adj


def assemble_dlp_near_multi(curves, k: float, N_list, z_eval):
    """
    Assemble the near-field double-layer evaluation operator for multiple obstacles.
    """
    D_near_blocks = []

    for curve, N in zip(curves, N_list):
        t, _ = uniform_trapezoid(N)
        pts, wts = weighted_trapezoid(curve, N)
        normals = curve.normals(t)
        
        # Evaluate kernel from this curve to evaluation points
        K_near = dlp_kernel(k, z_eval, pts, normals)
        D_near_blocks.append(K_near * wts[None, :])

    # Stack horizontally: [N_eval, N_total]
    return np.hstack(D_near_blocks)


def assemble_dlp_far_multi(curves, k: float, N_list, theta_eval):
    """
    Assemble the far-field double-layer evaluation operator for multiple obstacles.
    """
    D_far_blocks = []

    for curve, N in zip(curves, N_list):
        t, _ = uniform_trapezoid(N)
        pts, wts = weighted_trapezoid(curve, N)
        normals = curve.normals(t)
        
        K_far = dlp_kernel_far(k, theta_eval, pts, normals)
        D_far_blocks.append(K_far * wts[None, :])

    # Stack horizontally: [len(theta_eval), N_total]
    return np.hstack(D_far_blocks)

# -------------------------
# Hypersingular operator (normal derivative of the double layer)
# -------------------------
def _arclength_derivative(curve, N: int):
    """Spectral derivative d/ds on the N-point grid of a closed curve (Nyquist mode set to zero)."""
    t, _ = uniform_trapezoid(N)
    m = np.fft.fftfreq(N, d=1.0 / N)
    if N % 2 == 0:
        m[N // 2] = 0.0
    Dt = np.real(np.fft.ifft(1j * m[:, None] * np.fft.fft(np.eye(N), axis=0), axis=0))
    return Dt / np.abs(curve.derivative(t))[:, None]


def _hypersingular_from_slp(S, Ds, normals, k):
    """Maue's formula  T φ = d/ds S (dφ/ds) + k² ν·S(ν φ)."""
    nn = np.real(normals[:, None] * np.conj(normals[None, :]))
    return Ds @ S @ Ds + k**2 * nn * S


def assemble_hypersingular(curve, k: float, N: int):
    """
    Assemble the hypersingular operator T φ = ∂_ν ∫ ∂_ν(y) Φ(x, y) φ(y) ds(y) for one obstacle,
    by Maue's formula with Kress-quadrature single layers and spectral tangential derivatives.
    """
    from .single_layer import assemble_slp

    t, _ = uniform_trapezoid(N)
    S = assemble_slp(curve, k, N)
    return _hypersingular_from_slp(S, _arclength_derivative(curve, N), curve.normals(t), k)


def assemble_hypersingular_multi(curves, k: float, N_list):
    """
    Hypersingular operator for multiple obstacles. Maue's formula also holds for the interaction
    blocks (the target derivative is tangential along the target curve), so the global operator is
    obtained from the global single layer and block-diagonal tangential derivatives.
    """
    from .single_layer import assemble_slp_multi

    S = assemble_slp_multi(curves, k, N_list)
    normals = np.concatenate([cv.normals(uniform_trapezoid(N)[0]) for cv, N in zip(curves, N_list)])
    T = k**2 * np.real(normals[:, None] * np.conj(normals[None, :])) * S

    # d/ds S d/ds, with the block-diagonal derivative applied block by block
    offsets = np.concatenate([[0], np.cumsum(N_list)])
    Ds = [_arclength_derivative(cv, N) for cv, N in zip(curves, N_list)]
    DSD = np.empty_like(S)
    for p, Dp in enumerate(Ds):
        DSD[offsets[p]:offsets[p + 1], :] = Dp @ S[offsets[p]:offsets[p + 1], :]
    for q, Dq in enumerate(Ds):
        DSD[:, offsets[q]:offsets[q + 1]] = DSD[:, offsets[q]:offsets[q + 1]] @ Dq
    return T + DSD
