#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Single-layer potential assembly for Navier boundary integral operators.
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
# Helpers
# -------------------------


def _block_matrix(A11, A12, A21, A22):
    """
    Assemble a 2x2 block matrix [[A11, A12], [A21, A22]].

    Parameters
    ----------
    A11, A12, A21, A22 : ndarray
        Blocks of identical shape [M, N].

    Returns
    -------
    ndarray
        Block matrix of shape [2M, 2N].
    """
    return np.block([
        [A11, A12],
        [A21, A22],
    ])


def _tensor_to_block_matrix(K, wts=None):
    """
    Convert a kernel tensor into a block evaluation matrix.

    Parameters
    ----------
    K : ndarray
        Kernel tensor of shape [M, N, 2, 2].
    wts : ndarray, optional
        Source quadrature weights of shape [N], applied to the columns.

    Returns
    -------
    ndarray
        Block matrix of shape [2M, 2N], ordered as (x-components, y-components).
    """
    if wts is not None:
        K = K * wts[None, :, None, None]

    M, N, _, _ = K.shape

    return _block_matrix(
        K[:, :, 0, 0],
        K[:, :, 0, 1],
        K[:, :, 1, 0],
        K[:, :, 1, 1],
    )

# -------------------------
# Single obstacle
# -------------------------


def assemble_slp(curve, omega: float, lam: float, mu: float, N: int):
    """
    Assemble the Navier single-layer boundary operator using Kress quadrature.

    Parameters
    ----------
    curve : Curve
        Boundary curve.
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter.
    N : int
        Number of quadrature points.

    Returns
    -------
    ndarray
        Single-layer matrix of shape [2N, 2N].
    """
    if N % 2 != 0:
        raise ValueError("N must be even for Kress quadrature.")

    # -------------------------
    # Boundary grid
    # -------------------------
    t, h = uniform_trapezoid(N)

    y = curve.parametrization(t)
    dy = curve.derivative(t)
    speed = np.abs(dy)
    tangent = dy / speed

    # -------------------------
    # Wavenumbers
    # -------------------------
    kp = omega / np.sqrt(lam + 2.0 * mu)
    ks = omega / np.sqrt(mu)

    # -------------------------
    # Pairwise geometry
    # -------------------------
    diff = -y[None, :] + y[:, None]
    r = np.abs(y[:, None] - y[None, :])

    r_safe = np.where(r == 0.0, 1.0, r)

    theta_diff = t[:, None] - t[None, :]

    # -------------------------
    # Kupradze tensor scalar parts
    # -------------------------
    phi1 = (
        ks**2 * hankel1(0, ks * r_safe)
        - ks * hankel1(1, ks * r_safe) / r_safe
        + kp * hankel1(1, kp * r_safe) / r_safe
    ) * 1j / (4.0 * omega**2)

    phi2 = (
        -ks**2 * hankel1(0, ks * r_safe)
        + 2.0 * ks * hankel1(1, ks * r_safe) / r_safe
        + kp**2 * hankel1(0, kp * r_safe)
        - 2.0 * kp * hankel1(1, kp * r_safe) / r_safe
    ) * 1j / (4.0 * omega**2)

    # -------------------------
    # Logarithmic coefficients
    # -------------------------
    psi1 = (
        -ks**2 * jv(0, ks * r_safe)
        + ks * jv(1, ks * r_safe) / r_safe
        - kp * jv(1, kp * r_safe) / r_safe
    ) / (2.0 * np.pi * omega**2)

    psi2 = (
        ks**2 * jv(0, ks * r_safe)
        - 2.0 * ks * jv(1, ks * r_safe) / r_safe
        - kp**2 * jv(0, kp * r_safe)
        + 2.0 * kp * jv(1, kp * r_safe) / r_safe
    ) / (2.0 * np.pi * omega**2)

    gamma1 = (
        ks**2 * np.log(ks / 2.0)
        + kp**2 * np.log(kp / 2.0)
        + 0.5 * (ks**2 - kp**2)
        + (EULER_GAMMA - 0.5j * np.pi) * (ks**2 + kp**2)
    ) / (-4.0 * np.pi * omega**2)

    gamma2 = (ks**2 - kp**2) / (4.0 * np.pi * omega**2)

    lim_psi1 = -(ks**2 + kp**2) / (4.0 * np.pi * omega**2)
    lim_psi2 = 0.0

    # -------------------------
    # Kress R matrix
    # -------------------------
    n = N // 2

    R = -(np.pi / n**2) * np.cos(n * theta_diff)

    for m in range(1, n):
        R -= (2.0 * np.pi / (n * m)) * np.cos(m * theta_diff)

    # -------------------------
    # Smooth log correction
    # -------------------------
    sin_term = 2.0 * np.abs(np.sin(0.5 * theta_diff))
    sin_term = np.where(sin_term == 0.0, 1.0, sin_term)

    B = np.log(r_safe) - np.log(sin_term)

    # -------------------------
    # J matrix components
    # -------------------------
    ex = diff.real / r_safe
    ey = diff.imag / r_safe

    for j in range(N):
        ex[j, j] = tangent[j].real
        ey[j, j] = tangent[j].imag

    # -------------------------
    # Log quadrature, isotropic part
    # -------------------------
    S01 = (0.5 * R + h * B) * psi1

    for j in range(N):
        S01[j, j] = (0.5 * R[j, j] + h * np.log(speed[j])) * lim_psi1

    S1 = _block_matrix(
        S01,
        np.zeros_like(S01),
        np.zeros_like(S01),
        S01,
    )

    # -------------------------
    # Smooth remainder, isotropic part
    # -------------------------
    B02 = phi1 - psi1 * np.log(r_safe)

    for j in range(N):
        B02[j, j] = gamma1

    S2 = h * _block_matrix(
        B02,
        np.zeros_like(B02),
        np.zeros_like(B02),
        B02,
    )

    # -------------------------
    # Log quadrature, anisotropic part
    # -------------------------
    S03 = (0.5 * R + h * B) * psi2

    for j in range(N):
        S03[j, j] = (0.5 * R[j, j] + h * np.log(speed[j])) * lim_psi2

    S3 = _block_matrix(
        S03 * ex * ex,
        S03 * ex * ey,
        S03 * ex * ey,
        S03 * ey * ey,
    )

    # -------------------------
    # Smooth remainder, anisotropic part
    # -------------------------
    B04 = phi2 - psi2 * np.log(r_safe)

    for j in range(N):
        B04[j, j] = gamma2

    S4 = h * _block_matrix(
        B04 * ex * ex,
        B04 * ex * ey,
        B04 * ex * ey,
        B04 * ey * ey,
    )

    # -------------------------
    # Source-speed weight
    # -------------------------
    W = np.concatenate([speed, speed])
    S = (S1 + S2 + S3 + S4) * W[None, :]

    return S


def assemble_slp_near(curve, omega: float, lam: float, mu: float, N: int, z_eval):
    """
    Assemble the near-field Navier single-layer evaluation operator.

    Parameters
    ----------
    curve : Curve
        Boundary curve.
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter.
    N : int
        Number of quadrature points.
    z_eval : ndarray
        Evaluation points.

    Returns
    -------
    ndarray
        Near-field evaluation matrix of shape [2M, 2N].
    """
    pts, wts = weighted_trapezoid(curve, N)

    K = slp_kernel(omega, lam, mu, z_eval, pts)
    S_near = _tensor_to_block_matrix(K, wts)

    return S_near


def assemble_slp_far(curve, omega: float, lam: float, mu: float, N: int, theta_eval):
    """
    Assemble the far-field Navier single-layer evaluation operator.

    Parameters
    ----------
    curve : Curve
        Boundary curve.
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter.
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

    K_far = slp_kernel_far(omega, lam, mu, theta_eval, pts)
    S_far = _tensor_to_block_matrix(K_far, wts)

    return S_far
