#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Double-layer potential assembly for Navier boundary integral operators.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np

# -------------------------
# Local imports
# -------------------------
from ...core import uniform_trapezoid
from .kernels import (
    dlp_kernel,
    dlp_kernel_far,
    dlp_log_coefficient,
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

    return _block_matrix(
        K[:, :, 0, 0],
        K[:, :, 0, 1],
        K[:, :, 1, 0],
        K[:, :, 1, 1],
    )


def _trig_shift_matrix(N: int, t, t_shift):
    """
    Interpolate values from an even base grid to its half-grid shift.

    The interpolation space is

        span{1, cos(t), ..., cos(n t), sin(t), ..., sin((n-1) t)},

    where N = 2n.

    Parameters
    ----------
    N : int
        Number of grid points (even).
    t : ndarray
        Base grid of shape [N].
    t_shift : ndarray
        Shifted grid of shape [N].

    Returns
    -------
    ndarray
        Interpolation matrix P of shape [N, N] such that f(t_shift) = P f(t)
        for trigonometric polynomials in the space above.

    Raises
    ------
    ValueError
        If N is odd.
    """
    if N % 2 != 0:
        raise ValueError("The double-layer Kress rule requires an even N.")

    n = N // 2
    t = np.asarray(t).reshape(-1)
    t_shift = np.asarray(t_shift).reshape(-1)

    B = [np.ones(N)]
    Bs = [np.ones(N)]

    for m in range(1, n + 1):
        B.append(np.cos(m * t))
        Bs.append(np.cos(m * t_shift))

    for m in range(1, n):
        B.append(np.sin(m * t))
        Bs.append(np.sin(m * t_shift))

    B = np.column_stack(B)
    Bs = np.column_stack(Bs)

    return np.linalg.solve(B.T, Bs.T).T


def _kress_log_weights(N: int, theta_diff):
    """
    Kress quadrature weights for log(4 sin^2((t - tau) / 2)).

    Parameters
    ----------
    N : int
        Number of quadrature points (even).
    theta_diff : ndarray
        Matrix of parameter differences t_i - t_j, shape [N, N].

    Returns
    -------
    ndarray
        Weight matrix R of shape [N, N].

    Raises
    ------
    ValueError
        If N is odd.
    """
    if N % 2 != 0:
        raise ValueError("The double-layer Kress rule requires an even N.")

    n = N // 2
    R = -(np.pi / n**2) * np.cos(n * theta_diff)

    for m in range(1, n):
        R -= (2.0 * np.pi / (n * m)) * np.cos(m * theta_diff)

    return R


# -------------------------
# Single obstacle
# -------------------------
def assemble_dlp(curve, omega: float, lam: float, mu: float, N: int):
    """
    Assemble the principal-value Navier double-layer boundary operator.

    The singular kernel is split exactly into D = D_pv + D_log + D_reg,
    using a half-grid rule for the Cauchy term, Kress weights for the
    logarithmic term, and a shifted trapezoidal rule for the smooth remainder.
    The returned matrix is the principal-value operator D only; for the
    exterior Dirichlet problem, the forward solver adds +1/2 I.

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
        Number of quadrature points (even).

    Returns
    -------
    ndarray
        Double-layer matrix of shape [2N, 2N].

    Raises
    ------
    ValueError
        If N is odd.
    """
    if N % 2 != 0:
        raise ValueError("assemble_dlp requires an even number of points.")

    # -------------------------
    # Base and shifted grids
    # -------------------------
    t, h = uniform_trapezoid(N)
    t_shift = t + 0.5 * h

    y = curve.parametrization(t)
    dy = curve.derivative(t)
    speed = np.abs(dy)
    tangent = dy / speed
    normal = -1j * tangent

    y_shift = curve.parametrization(t_shift)
    dy_shift = curve.derivative(t_shift)
    speed_shift = np.abs(dy_shift)
    tangent_shift = dy_shift / speed_shift
    normal_shift = -1j * tangent_shift

    P = _trig_shift_matrix(N, t, t_shift)

    # -------------------------
    # Full kernel on shifted sources
    # -------------------------
    K_shift = dlp_kernel(
        omega,
        lam,
        mu,
        y,
        y_shift,
        tangent_shift,
        normal_shift,
    )
    K_shift = K_shift * speed_shift[None, :, None, None]

    theta_shift = t[:, None] - t_shift[None, :]
    logsin_shift = np.log(4.0 * np.sin(0.5 * theta_shift) ** 2)

    # -------------------------
    # Logarithmic coefficient
    # -------------------------
    H_shift = dlp_log_coefficient(
        omega,
        lam,
        mu,
        y,
        y_shift,
        tangent_shift,
        normal_shift,
    )
    H_shift = 0.5 * H_shift * speed_shift[None, :, None, None]

    # -------------------------
    # Cauchy principal part
    # -------------------------
    kp = omega / np.sqrt(lam + 2.0 * mu)
    ks = omega / np.sqrt(mu)
    alpha = kp**2 / ks**2

    cot_shift = 1.0 / np.tan(0.5 * (t_shift[None, :] - t[:, None]))
    P12 = -alpha / (4.0 * np.pi) * cot_shift
    P21 = alpha / (4.0 * np.pi) * cot_shift

    principal = np.zeros_like(K_shift)
    principal[:, :, 0, 1] = P12
    principal[:, :, 1, 0] = P21

    # -------------------------
    # Smooth shifted remainder
    # -------------------------
    remainder = K_shift - principal - H_shift * logsin_shift[:, :, None, None]

    S11 = h * remainder[:, :, 0, 0] @ P
    S12 = h * remainder[:, :, 0, 1] @ P
    S21 = h * remainder[:, :, 1, 0] @ P
    S22 = h * remainder[:, :, 1, 1] @ P

    # -------------------------
    # Shifted principal-value rule
    # -------------------------
    Hpv = alpha / (4.0 * np.pi) * h * cot_shift @ P

    C11 = np.zeros((N, N), dtype=complex)
    C12 = -Hpv
    C21 = Hpv
    C22 = np.zeros((N, N), dtype=complex)

    # -------------------------
    # Kress logarithmic rule
    # -------------------------
    H = dlp_log_coefficient(
        omega,
        lam,
        mu,
        y,
        y,
        tangent,
        normal,
    )
    H = 0.5 * H * speed[None, :, None, None]

    idx = np.arange(N)
    H[idx, idx, :, :] = 0.0

    theta_diff = t[:, None] - t[None, :]
    Wlog = _kress_log_weights(N, theta_diff)

    L11 = Wlog * H[:, :, 0, 0]
    L12 = Wlog * H[:, :, 0, 1]
    L21 = Wlog * H[:, :, 1, 0]
    L22 = Wlog * H[:, :, 1, 1]

    D = _block_matrix(
        C11 + L11 + S11,
        C12 + L12 + S12,
        C21 + L21 + S21,
        C22 + L22 + S22,
    )

    return D


def assemble_dlp_near(curve, omega: float, lam: float, mu: float, N: int, z_eval):
    """
    Assemble the off-boundary Navier double-layer evaluation operator.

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
        Evaluation points in complex form, shape [M] (off the boundary).

    Returns
    -------
    ndarray
        Near-field evaluation matrix of shape [2M, 2N].
    """
    t, h = uniform_trapezoid(N)

    pts = curve.parametrization(t)
    dpts = curve.derivative(t)
    speed = np.abs(dpts)
    tangent = dpts / speed
    normal = -1j * tangent
    wts = h * speed

    K = dlp_kernel(
        omega,
        lam,
        mu,
        z_eval,
        pts,
        tangent,
        normal,
    )

    return _tensor_to_block_matrix(K, wts)


def assemble_dlp_far(curve, omega: float, lam: float, mu: float, N: int, theta_eval):
    """
    Assemble the far-field Navier double-layer evaluation operator.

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
        Observation angles, shape [M].

    Returns
    -------
    ndarray
        Far-field evaluation matrix of shape [2M, 2N].
    """
    t, h = uniform_trapezoid(N)

    pts = curve.parametrization(t)
    dpts = curve.derivative(t)
    speed = np.abs(dpts)
    tangent = dpts / speed
    normal = -1j * tangent
    wts = h * speed

    K_far = dlp_kernel_far(
        omega,
        lam,
        mu,
        theta_eval,
        pts,
        normal,
    )

    return _tensor_to_block_matrix(K_far, wts)
