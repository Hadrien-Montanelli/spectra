#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Core numerical utilities.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np


# -------------------------
# Far-field interpolation
# -------------------------
def interpolate_far_field(F, x, y, xx, yy):
    """
    Interpolate far-field data on a new angular grid using FFT.

    Parameters
    ----------
    F : ndarray
        Input far-field matrix sampled on (x, y).
    x, y : ndarray
        Original angular grids.
    xx, yy : ndarray
        Target angular grids.

    Returns
    -------
    ndarray
        Interpolated far-field matrix on (xx, yy).
    """
    # -------------------------
    # FFT coefficients (F sampled on the uniform grids 2πj/n, starting at 0)
    # -------------------------
    n = len(y)
    w = np.fft.fftn(F) / n**2

    # -------------------------
    # Separable reconstruction: rows of F <-> grid y, columns <-> grid x,
    # FF[p, q] = Σ_{a,b} w[a, b] exp(i (k_a yy[p] + k_b xx[q]))
    # -------------------------
    k = np.fft.fftfreq(n, d=1.0 / n)
    E_rows = np.exp(1j * np.outer(yy, k))
    E_cols = np.exp(1j * np.outer(xx, k))

    return E_rows @ w @ E_cols.T





   

