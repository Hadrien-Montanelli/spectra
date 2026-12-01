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
        Far-field kernel matrix.
    """
    x = z_src.real
    y = z_src.imag

    cos_theta = np.cos(theta_eval)[:, None]
    sin_theta = np.sin(theta_eval)[:, None]

    alpha = np.exp(1j * np.pi / 4.0) / np.sqrt(8.0 * np.pi * k)
    phase = np.exp(-1j * k * (cos_theta * x + sin_theta * y))

    K = alpha * phase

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
