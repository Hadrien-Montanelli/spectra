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
