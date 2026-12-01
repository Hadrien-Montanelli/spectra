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
    # Meshgrids
    # -------------------------
    X, Y = np.meshgrid(x, y)
    XX, YY = np.meshgrid(xx, yy)

    n = X.shape[0]
    nn = XX.shape[0]

    # -------------------------
    # FFT coefficients
    # -------------------------
    w = np.fft.fftn(F) / n**2

    # -------------------------
    # Frequencies
    # -------------------------
    k = np.concatenate((np.arange(0, n // 2), np.arange(-n // 2, 0)))
    kx, ky = np.meshgrid(k, k)

    # -------------------------
    # Exponentials
    # -------------------------
    exponentials = np.exp(
        1j * (np.outer(kx, XX) + np.outer(ky, YY))
    )

    # -------------------------
    # Reconstruction
    # -------------------------
    FF = (w.flatten() @ exponentials).reshape(nn, nn)

    return FF
