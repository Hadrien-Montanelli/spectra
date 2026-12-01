#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Kernel functions for Helmholtz boundary integral operators.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
from scipy.special import hankel1


# -------------------------
# Single-layer kernels
# -------------------------
def slp_kernel(k: float, z_eval, z_src):
    """
    Evaluate the near-field single-layer kernel.

    Parameters
    ----------
    k : float
        Wavenumber.
    z_eval : ndarray
        Evaluation points in complex form.
    z_src : ndarray
        Source points in complex form.

    Returns
    -------
    ndarray
        Kernel matrix.
    """
    z_eval = np.atleast_1d(z_eval)
    z_src = np.atleast_1d(z_src)

    diff = z_eval[:, None] - z_src[None, :]
    r = np.abs(diff)
    r = np.where(r == 0, 1e-300, r)

    K = 0.25j * hankel1(0, k * r)

    return K


def slp_kernel_far(k: float, theta_eval, z_src):
    """
    Evaluate the far-field single-layer kernel.

    Parameters
    ----------
    k : float
        Wavenumber.
    theta_eval : ndarray
        Observation angles.
    z_src : ndarray
        Source points in complex form.

    Returns
    -------
    ndarray
        Far-field kernel matrix C exp(−ik θ̂·z), C = e^{iπ/4} / √(8πk).

    Notes
    -----
    The phase factorizes, exp(−ik θ̂·z) = exp(−ik x cos θ) exp(−ik y sin θ). When the points lie on a few distinct
    abscissae and ordinates (sampling grids), the exponentials are computed on those values only and combined by
    products (about 3 times faster on a 100 x 100 grid). Otherwise the phase is computed through its cosine and sine.
    """
    alpha = np.exp(1j * np.pi / 4.0) / np.sqrt(8.0 * np.pi * k)
    cos_theta = np.cos(theta_eval)[:, None]
    sin_theta = np.sin(theta_eval)[:, None]

    z = np.asarray(z_src)
    sample = z.ravel()[:: max(1, z.size // 256)]
    if z.ndim == 1 and z.size >= 64 and np.unique(sample.real).size < 0.75 * sample.size:   # cheap pre-check
        ux, ix = np.unique(z.real, return_inverse=True)
        uy, iy = np.unique(z.imag, return_inverse=True)
        if 8 * (ux.size + uy.size) <= z.size:                      # grid-like: separable phase
            ex = alpha * np.exp(-1j * k * (cos_theta * ux))
            ey = np.exp(-1j * k * (sin_theta * uy))
            return ex[:, ix] * ey[:, iy]

    arg = k * (cos_theta * z.real + sin_theta * z.imag)
    K = np.empty(arg.shape, dtype=complex)
    K.real = np.cos(arg)
    K.imag = -np.sin(arg)
    K *= alpha
    return K


# -------------------------
# Double-layer kernels
# -------------------------
def dlp_kernel(k: float, z_eval, z_src, normals):
    """
    Evaluate the near-field double-layer kernel.

    Parameters
    ----------
    k : float
        Wavenumber.
    z_eval : ndarray
        Evaluation points in complex form.
    z_src : ndarray
        Source points in complex form.
    normals : ndarray
        Source normals in complex form.

    Returns
    -------
    ndarray
        Kernel matrix.
    """
    diff = z_eval[:, None] - z_src[None, :]
    r = np.abs(diff)
    r = np.where(r == 0, 1.0, r)

    dot = np.real(diff * np.conj(normals)[None, :])
    K = 0.25j * k * hankel1(1, k * r) * dot / r

    return K


def dlp_kernel_far(k: float, theta_eval, z_src, normals):
    """
    Evaluate the far-field double-layer kernel.

    Parameters
    ----------
    k : float
        Wavenumber.
    theta_eval : ndarray
        Observation angles.
    z_src : ndarray
        Source points in complex form.
    normals : ndarray
        Source normals in complex form.

    Returns
    -------
    ndarray
        Far-field kernel matrix.
    """
    x = z_src.real
    y = z_src.imag
    nx = normals.real
    ny = normals.imag

    cos_theta = np.cos(theta_eval)[:, None]
    sin_theta = np.sin(theta_eval)[:, None]

    alpha = np.exp(-1j * np.pi / 4.0) / np.sqrt(8.0 * np.pi * k)
    phase = np.exp(-1j * k * (cos_theta * x + sin_theta * y))
    ndot = cos_theta * nx + sin_theta * ny

    K = k * alpha * phase * ndot

    return K