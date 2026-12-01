#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Numerical constants and default parameters shared across spectra.
"""

# -------------------------
# Mathematical constants
# -------------------------
EULER_GAMMA = 0.5772156649015328606
"""Euler–Mascheroni constant (appears in the logarithmic splitting of H_0)."""

# -------------------------
# Forward-solver defaults
# -------------------------
POINTS_PER_WAVELENGTH = 8
"""Default boundary resolution, in points per (shortest) wavelength."""

DEFAULT_NUM_ANGLES = 128
"""Default number of far-field angles and near-field points on a circle."""

DEFAULT_GRID_SIZE = 128
"""Default number of points per side of the total-field plotting grid."""

DEFAULT_WINDOW = 4.0
"""Default half-width of evaluation/reconstruction windows, in wavelengths."""

# -------------------------
# Exact solutions
# -------------------------
SERIES_EXTRA_TERMS = 10
"""Fourier modes kept beyond k*R when truncating exact disk series."""

# -------------------------
# Inverse-solver defaults
# -------------------------
DELTA_MIN = 1e-2
"""Lower bound on the noise level used in the Morozov discrepancy principle."""

DEEPONET_NUM_ANGLES = 30
"""Number of incidence/observation angles the DeepONet and NoiseNet are trained on."""
