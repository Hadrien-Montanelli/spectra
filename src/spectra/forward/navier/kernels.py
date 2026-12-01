#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Kernel functions for Navier boundary integral operators.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
from scipy.special import hankel1, jv


# -------------------------
# Single-layer kernels
# -------------------------
def slp_kernel(omega: float, lam: float, mu: float, z_eval, z_src):
    """
    Evaluate the near-field Navier single-layer kernel.

    Parameters
    ----------
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter.
    z_eval : ndarray
        Evaluation points in complex form.
    z_src : ndarray
        Source points in complex form.

    Returns
    -------
    ndarray
        Kernel tensor of shape [M, N, 2, 2].
    """
    z_eval = np.atleast_1d(z_eval).astype(complex)
    z_src = np.atleast_1d(z_src).astype(complex)

    kp = omega / np.sqrt(lam + 2.0 * mu)
    ks = omega / np.sqrt(mu)

    diff = z_eval[:, None] - z_src[None, :]
    r = np.abs(diff)
    r = np.where(r == 0.0, 1e-300, r)

    ex = diff.real / r
    ey = diff.imag / r

    phi1 = (
        ks**2 * hankel1(0, ks * r)
        - ks * hankel1(1, ks * r) / r
        + kp * hankel1(1, kp * r) / r
    ) * 1j / (4.0 * omega**2)

    phi2 = (
        -ks**2 * hankel1(0, ks * r)
        + 2.0 * ks * hankel1(1, ks * r) / r
        + kp**2 * hankel1(0, kp * r)
        - 2.0 * kp * hankel1(1, kp * r) / r
    ) * 1j / (4.0 * omega**2)

    M = len(z_eval)
    N = len(z_src)
    K = np.zeros((M, N, 2, 2), dtype=complex)

    K[:, :, 0, 0] = phi1 + phi2 * ex * ex
    K[:, :, 0, 1] = phi2 * ex * ey
    K[:, :, 1, 0] = phi2 * ex * ey
    K[:, :, 1, 1] = phi1 + phi2 * ey * ey

    return K


def slp_kernel_far(omega: float, lam: float, mu: float, theta_eval, z_src):
    """
    Evaluate the far-field Navier single-layer kernel.

    Parameters
    ----------
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter.
    theta_eval : ndarray
        Observation angles.
    z_src : ndarray
        Source points in complex form.

    Returns
    -------
    ndarray
        Far-field kernel tensor of shape [M, N, 2, 2].
    """
    theta_eval = np.atleast_1d(theta_eval)
    z_src = np.atleast_1d(z_src).astype(complex)

    kp = omega / np.sqrt(lam + 2.0 * mu)
    ks = omega / np.sqrt(mu)

    x = z_src.real
    y = z_src.imag

    dx = np.cos(theta_eval)[:, None]
    dy = np.sin(theta_eval)[:, None]

    tx = -dy
    ty = dx

    phase_p = np.exp(-1j * kp * (dx * x + dy * y))
    phase_s = np.exp(-1j * ks * (dx * x + dy * y))

    alpha_p = np.exp(1j * np.pi / 4.0) / ((lam + 2.0 * mu) * np.sqrt(8.0 * np.pi * kp))
    alpha_s = np.exp(1j * np.pi / 4.0) / (mu * np.sqrt(8.0 * np.pi * ks))

    M = len(theta_eval)
    N = len(z_src)
    K = np.zeros((M, N, 2, 2), dtype=complex)

    K[:, :, 0, 0] = alpha_p * phase_p * dx * dx + alpha_s * phase_s * tx * tx
    K[:, :, 0, 1] = alpha_p * phase_p * dx * dy + alpha_s * phase_s * tx * ty
    K[:, :, 1, 0] = alpha_p * phase_p * dy * dx + alpha_s * phase_s * ty * tx
    K[:, :, 1, 1] = alpha_p * phase_p * dy * dy + alpha_s * phase_s * ty * ty

    return K


# -------------------------
# Double-layer kernels
# -------------------------
def _dlp_scalar_coefficients(kp: float, ks: float, r):
    """
    Return the three scalar coefficients of the traction kernel [T_y Gamma]^T.

    Parameters
    ----------
    kp, ks : float
        Compressional and shear wavenumbers.
    r : ndarray
        Distances |x - y| (nonzero).

    Returns
    -------
    C1, C2, C3 : ndarray
        Scalar coefficient functions, each with the shape of r.
    """
    C1 = (
        1j * ks / 8.0
        * (-hankel1(1, ks * r) + hankel1(3, ks * r))
        + 1j * kp**3 / (8.0 * ks**2)
        * (-hankel1(1, kp * r) - hankel1(3, kp * r))
    )

    C2 = (
        -1j * ks / 4.0 * hankel1(3, ks * r)
        + 1j / 4.0
        * (
            (-kp + kp**3 / ks**2) * hankel1(1, kp * r)
            + kp**3 / ks**2 * hankel1(3, kp * r)
        )
    )

    C3 = (
        1j * ks / 8.0
        * (-hankel1(1, ks * r) - hankel1(3, ks * r))
        + 1j / 8.0
        * (
            (2.0 * kp - 3.0 * kp**3 / ks**2) * hankel1(1, kp * r)
            + kp**3 / ks**2 * hankel1(3, kp * r)
        )
    )

    return C1, C2, C3


def _dlp_log_scalar_coefficients(kp: float, ks: float, r):
    """
    Return the coefficients of log(r) in the DLP scalar functions.

    Since H_n = J_n + i Y_n and Y_n contains (2/pi) J_n log(r), the
    coefficient of log(r) is (2i/pi) times the J_n-version of the
    coefficients; the factor 2i/pi is essential.

    Parameters
    ----------
    kp, ks : float
        Compressional and shear wavenumbers.
    r : ndarray
        Distances |x - y|.

    Returns
    -------
    L1, L2, L3 : ndarray
        Logarithmic coefficients, each with the shape of r.
    """
    D1 = (
        1j * ks / 8.0
        * (-jv(1, ks * r) + jv(3, ks * r))
        + 1j * kp**3 / (8.0 * ks**2)
        * (-jv(1, kp * r) - jv(3, kp * r))
    )

    D2 = (
        -1j * ks / 4.0 * jv(3, ks * r)
        + 1j / 4.0
        * (
            (-kp + kp**3 / ks**2) * jv(1, kp * r)
            + kp**3 / ks**2 * jv(3, kp * r)
        )
    )

    D3 = (
        1j * ks / 8.0
        * (-jv(1, ks * r) - jv(3, ks * r))
        + 1j / 8.0
        * (
            (2.0 * kp - 3.0 * kp**3 / ks**2) * jv(1, kp * r)
            + kp**3 / ks**2 * jv(3, kp * r)
        )
    )

    factor = 2j / np.pi
    return factor * D1, factor * D2, factor * D3


def _assemble_dlp_tensor(C1, C2, C3, diff, tangent_src, normal_src):
    """
    Assemble the Cartesian tensor blocks of [T_y Gamma(x, y)]^T.

    Parameters
    ----------
    C1, C2, C3 : ndarray
        Scalar coefficient functions of shape [M, N].
    diff : ndarray
        Differences x - y in complex form, shape [M, N].
    tangent_src : ndarray
        Unit tangents at the sources in complex form, shape [N].
    normal_src : ndarray
        Unit outward normals at the sources in complex form, shape [N].

    Returns
    -------
    ndarray
        Kernel tensor of shape [M, N, 2, 2].
    """
    r = np.abs(diff)
    r_safe = np.where(r == 0.0, 1.0, r)

    ex = diff.real / r_safe
    ey = diff.imag / r_safe

    tangent_src = np.atleast_1d(tangent_src).astype(complex)
    normal_src = np.atleast_1d(normal_src).astype(complex)

    nr = np.real(np.conj(normal_src)[None, :] * diff) / r_safe
    tr = np.real(np.conj(tangent_src)[None, :] * diff) / r_safe

    e1 = C1 * nr
    e2 = C2 * nr
    e3 = C3 * tr
    e4 = -C1 * tr

    M, N = diff.shape
    K = np.zeros((M, N, 2, 2), dtype=complex)

    # Transposed traction blocks [T_y Gamma]^T.
    K[:, :, 0, 0] = -(
        e1
        + e2 * ex * ex
        - e3 * ex * ey
        - e4 * ex * ey
    )
    K[:, :, 0, 1] = -(
        e2 * ex * ey
        + e3 * ex * ex
        - e4 * ey * ey
    )
    K[:, :, 1, 0] = -(
        e2 * ex * ey
        - e3 * ey * ey
        + e4 * ex * ex
    )
    K[:, :, 1, 1] = -(
        e1
        + e2 * ey * ey
        + e3 * ex * ey
        + e4 * ex * ey
    )

    return K


def dlp_kernel(
    omega: float,
    lam: float,
    mu: float,
    z_eval,
    z_src,
    tangent_src,
    normal_src,
):
    """
    Evaluate the Navier double-layer kernel [T_y Gamma(x, y)]^T.

    The source arclength weight is not included.

    Parameters
    ----------
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter.
    z_eval : ndarray
        Evaluation points in complex form, shape [M].
    z_src : ndarray
        Source points in complex form, shape [N].
    tangent_src : ndarray
        Unit tangents at the sources, shape [N].
    normal_src : ndarray
        Unit outward normals at the sources, shape [N].

    Returns
    -------
    ndarray
        Kernel tensor of shape [M, N, 2, 2].

    Raises
    ------
    ValueError
        If an evaluation point coincides with a source point.
    """
    z_eval = np.atleast_1d(z_eval).astype(complex)
    z_src = np.atleast_1d(z_src).astype(complex)

    kp = omega / np.sqrt(lam + 2.0 * mu)
    ks = omega / np.sqrt(mu)

    diff = z_eval[:, None] - z_src[None, :]
    r = np.abs(diff)

    if np.any(r == 0.0):
        raise ValueError("dlp_kernel must be evaluated away from coincidence points.")

    C1, C2, C3 = _dlp_scalar_coefficients(kp, ks, r)
    return _assemble_dlp_tensor(C1, C2, C3, diff, tangent_src, normal_src)


def dlp_log_coefficient(
    omega: float,
    lam: float,
    mu: float,
    z_eval,
    z_src,
    tangent_src,
    normal_src,
):
    """
    Evaluate the coefficient of log(|x - y|) in [T_y Gamma(x, y)]^T.

    The source arclength weight is not included. The coefficient has a
    removable zero at x = y; diagonal entries are returned as zero.

    Parameters
    ----------
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter.
    z_eval : ndarray
        Evaluation points in complex form, shape [M].
    z_src : ndarray
        Source points in complex form, shape [N].
    tangent_src : ndarray
        Unit tangents at the sources, shape [N].
    normal_src : ndarray
        Unit outward normals at the sources, shape [N].

    Returns
    -------
    ndarray
        Coefficient tensor of shape [M, N, 2, 2].
    """
    z_eval = np.atleast_1d(z_eval).astype(complex)
    z_src = np.atleast_1d(z_src).astype(complex)

    kp = omega / np.sqrt(lam + 2.0 * mu)
    ks = omega / np.sqrt(mu)

    diff = z_eval[:, None] - z_src[None, :]
    r = np.abs(diff)
    zero_mask = r == 0.0
    r_safe = np.where(zero_mask, 1.0, r)

    L1, L2, L3 = _dlp_log_scalar_coefficients(kp, ks, r_safe)
    H = _assemble_dlp_tensor(L1, L2, L3, diff, tangent_src, normal_src)
    H[zero_mask, :, :] = 0.0

    return H


def dlp_kernel_far(
    omega: float,
    lam: float,
    mu: float,
    theta_eval,
    z_src,
    normal_src,
):
    """
    Evaluate the far-field Navier double-layer kernel.

    This is the far-field pattern of [T_y Gamma(x, y)]^T. The source
    arclength weight is not included.

    Parameters
    ----------
    omega : float
        Angular frequency.
    lam : float
        First Lamé parameter.
    mu : float
        Second Lamé parameter.
    theta_eval : ndarray
        Observation angles, shape [M].
    z_src : ndarray
        Source points in complex form, shape [N].
    normal_src : ndarray
        Unit outward normals at the sources, shape [N].

    Returns
    -------
    ndarray
        Far-field kernel tensor of shape [M, N, 2, 2].
    """
    theta_eval = np.atleast_1d(theta_eval)
    z_src = np.atleast_1d(z_src).astype(complex)
    normal_src = np.atleast_1d(normal_src).astype(complex)

    kp = omega / np.sqrt(lam + 2.0 * mu)
    ks = omega / np.sqrt(mu)

    dx = np.cos(theta_eval)[:, None]
    dy = np.sin(theta_eval)[:, None]
    tx = -dy
    ty = dx

    nx = normal_src.real[None, :]
    ny = normal_src.imag[None, :]

    x = z_src.real[None, :]
    y = z_src.imag[None, :]

    dn = dx * nx + dy * ny
    tn = tx * nx + ty * ny

    phase_p = np.exp(-1j * kp * (dx * x + dy * y))
    phase_s = np.exp(-1j * ks * (dx * x + dy * y))

    alpha_p = np.exp(1j * np.pi / 4.0) / (
        (lam + 2.0 * mu) * np.sqrt(8.0 * np.pi * kp)
    )
    alpha_s = np.exp(1j * np.pi / 4.0) / (
        mu * np.sqrt(8.0 * np.pi * ks)
    )

    # Pressure traction vector: lam*n + 2*mu*(d.n)*d.
    bp_x = lam * nx + 2.0 * mu * dn * dx
    bp_y = lam * ny + 2.0 * mu * dn * dy

    # Shear traction vector: (d.n)*t + (t.n)*d.
    bs_x = dn * tx + tn * dx
    bs_y = dn * ty + tn * dy

    cp = -1j * kp * alpha_p * phase_p
    cs = -1j * ks * mu * alpha_s * phase_s

    M = len(theta_eval)
    N = len(z_src)
    K = np.zeros((M, N, 2, 2), dtype=complex)

    K[:, :, 0, 0] = cp * dx * bp_x + cs * tx * bs_x
    K[:, :, 0, 1] = cp * dx * bp_y + cs * tx * bs_y
    K[:, :, 1, 0] = cp * dy * bp_x + cs * ty * bs_x
    K[:, :, 1, 1] = cp * dy * bp_y + cs * ty * bs_y

    return K
