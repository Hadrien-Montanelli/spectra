#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Training-free estimation of the noise level δ = ‖F − F_δ‖₂ of a data matrix from its singular values.

The noise is assumed additive with i.i.d. zero-mean entries of common variance s². The singular values of F_δ then split
into r "signal" values (r ≈ 2kR + 1 for a scene of radius R) and a noise plateau that follows the singular values q of a
pure-noise matrix of size (m − r) × (n − r): σ_{r+i} ≈ s q_i. For each candidate rank r, the ratios σ_{r+i} / q_i are
computed; the plateau is the rank where they are the flattest (smallest spread of their logarithm), s is their median
and δ = s E‖N₁‖₂ (N₁: noise of unit variance per entry). When even the flattest tail varies by more than a factor
2^FLATNESS, there is no plateau (signal rank ≈ min(m, n): too few measurement directions for the size of the scene).
The quantiles q are calibrated by Monte-Carlo on pure-noise matrices (fixed seed, cached) for min(m, n) <= MC_MAX, and
given by the Marchenko–Pastur law beyond (no calibration cost; the finite-size corrections are then negligible).
"""

# -------------------------
# Standard library imports
# -------------------------
import warnings

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
from scipy.linalg import svd

_CALIBRATION = {}
FLATNESS = 0.5                                       # maximal spread (std of log₂) of the plateau ratios
MC_MAX = 100                                         # Monte-Carlo calibration up to this size, Marchenko–Pastur beyond


def _marchenko_pastur(m: int, n: int):
    """Expected sorted singular values of an m × n matrix with i.i.d. unit-variance entries (Marchenko–Pastur
    quantiles, σ = √(max(m, n)) y, density of y ∝ √((b − y²)(y² − a)) / y on [√a, √b], a, b = (1 ∓ √β)², β = min/max),
    and the mean of its spectral norm √m + √n + ½ (1/√m + 1/√n)^{1/3} E[TW₂] (Tracy–Widom correction, E[TW₂] ≈ −1.771)."""
    M, N = max(m, n), min(m, n)
    beta = N / M
    a, b = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
    y = np.linspace(np.sqrt(a), np.sqrt(b), 20001)
    dens = np.sqrt(np.clip((b - y ** 2) * (y ** 2 - a), 0, None)) / np.maximum(y, 1e-12)
    cdf = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(y))])
    cdf /= cdf[-1]
    norm = np.sqrt(m) + np.sqrt(n) - 0.5 * (1 / np.sqrt(m) + 1 / np.sqrt(n)) ** (1 / 3) * 1.7711
    return np.sqrt(M) * np.interp(1 - (np.arange(N) + 0.5) / N, cdf, y), norm


def _noise_singular_values(m: int, n: int, n_draws: int = 10):
    """Mean sorted singular values of an m × n complex Gaussian matrix with unit variance per entry, and E‖N₁‖₂."""
    if min(m, n) > MC_MAX and (m, n) not in _CALIBRATION:
        _CALIBRATION[m, n] = _marchenko_pastur(m, n)
    if (m, n) not in _CALIBRATION:
        rng = np.random.default_rng(0)
        S = np.array([svd((rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))) / np.sqrt(2), compute_uv=False)
                      for _ in range(n_draws)])
        _CALIBRATION[m, n] = (S.mean(axis=0), S[:, 0].mean())
    return _CALIBRATION[m, n]


def estimate_noise_level(F, margin: int | None = None, warn: bool = True) -> float:
    """
    Estimate δ = ‖F − F_δ‖₂ from the singular values of the noisy matrix F (= F_δ), without training.

    Parameters
    ----------
    F : ndarray
        Noisy data matrix (far field or near field), m × n.
    margin : int, optional
        Minimal number of plateau singular values (default max(8, min(m, n) // 5)).
    warn : bool
        Warn when no noise plateau is found (signal rank close to min(m, n): too few measurement directions for the
        size of the scene, δ is then not identifiable from the spectrum and the estimate is unreliable).

    Returns
    -------
    float
        Estimated noise level δ.
    """
    m, n = F.shape
    margin = max(8, min(m, n) // 5) if margin is None else margin
    sv = svd(F, compute_uv=False)
    _, norm1 = _noise_singular_values(m, n)
    best = None
    for r in range(min(m, n) - margin + 1):
        q, _ = _noise_singular_values(m - r, n - r)
        ratio = np.log2(sv[r:r + len(q)] / q)[: int(0.9 * len(q))]          # smallest q of a square matrix are ≈ 0
        if best is None or ratio.std() < best[0]:
            best = (ratio.std(), r, 2 ** np.median(ratio))
    spread, r, s = best
    if warn and (spread > FLATNESS or min(m, n) - r < 2 * margin):
        warnings.warn(f"No clear noise plateau in the singular values of the {m} × {n} data matrix (plateau of "
                      f"{min(m, n) - r} values, spread factor {2 ** spread:.1f}): the noise level may be unreliable; use more "
                      "measurement directions (≳ 2kR + 1 + 2 · margin for a scene of radius R).", stacklevel=2)
    return float(s * norm1)
