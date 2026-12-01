#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quadrature utilities.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np


# -------------------------
# Uniform trapezoidal rule
# -------------------------
def uniform_trapezoid(N: int):
    """
    Uniform trapezoidal quadrature on [0, 2π).

    Parameters
    ----------
    N : int
        Number of quadrature points.

    Returns
    -------
    t : ndarray
        Sample points.
    h : float
        Uniform weight.
    """
    t = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    h = 2.0 * np.pi / N

    return t, h


# -------------------------
# Weighted trapezoidal rule
# -------------------------
def weighted_trapezoid(curve, N: int):
    """
    Trapezoidal quadrature on a parametrized curve.

    Parameters
    ----------
    curve : Curve
        Parametrized curve object.
    N : int
        Number of quadrature points.

    Returns
    -------
    pts : ndarray
        Sample points on the curve.
    wts : ndarray
        Quadrature weights.
    """
    t, h = uniform_trapezoid(N)

    pts = curve.parametrization(t)
    wts = h * np.abs(curve.derivative(t))

    return pts, wts


# -------------------------
# Kress logarithmic quadrature
# -------------------------
def kress_log_weights(N: int):
    """
    Kress quadrature weights for logarithmically singular periodic kernels.

    A kernel K(t, tau) = K1(t, tau) log(4 sin^2((t - tau) / 2)) + K2(t, tau)
    is integrated as sum_j [R_ij K1(t_i, t_j) + h K2(t_i, t_j)].

    Parameters
    ----------
    N : int
        Number of quadrature points (even).

    Returns
    -------
    Rmat : ndarray
        Weight matrix R_ij for the logarithmic part, shape [N, N].
    log_term : ndarray
        log(4 sin^2((t_i - t_j) / 2)) with zero diagonal, shape [N, N].
    """
    if N % 2:
        raise ValueError(f"Kress quadrature requires an even number of points, got N={N}.")

    t, _ = uniform_trapezoid(N)
    n = N // 2

    s = np.zeros(N, dtype=float)
    for m in range(1, n):
        s += np.cos(m * t) / m

    r_vec = -2.0 * np.pi / n * s - (np.pi / n**2) * np.cos(n * t)
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    Rmat = r_vec[idx]

    T1, T2 = np.meshgrid(t, t, indexing="ij")
    sin2 = np.sin(0.5 * (T1 - T2)) ** 2
    np.fill_diagonal(sin2, 1.0)

    log_term = np.log(4.0 * sin2)
    np.fill_diagonal(log_term, 0.0)

    return Rmat, log_term
