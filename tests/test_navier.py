#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tests for the Navier forward and inverse solvers.

Reference solutions:
- exact series solutions for disks (P and S plane-wave incidence);
- manufactured solutions: a point force placed inside the obstacle radiates
  u = Gamma(., x0) p outside, so the scattered field of a rigid (Dirichlet)
  obstacle is exactly -Gamma(., x0) p.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
import pytest

# -------------------------
# Local imports
# -------------------------
from spectra.forward.navier import (
    ForwardNavier,
    NavierPlaneWave,
    NavierPointForce,
    assemble_slp,
    far_field_exact_dirichlet,
)
from spectra.forward.navier.kernels import slp_kernel, slp_kernel_far
from spectra.geometry import Circle, Ellipse, Kite, Obstacle

# -------------------------
# Constants
# -------------------------
OMEGA, LAM, MU = 2 * np.pi, 2.0, 1.0
THETA = np.linspace(0, 2 * np.pi, 48, endpoint=False)
X0 = 0.1 + 0.2j
P = np.array([0.6, 0.8])
Z_TEST = np.array([3 + 0.5j, -2.5 + 2j, 1 - 3j])


# -------------------------
# Helpers
# -------------------------
def _solve(forward):
    return np.linalg.solve(forward.assemble_operator(), forward.assemble_rhs())


def _rel_err(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


# -------------------------
# Disk, plane wave
# -------------------------
@pytest.mark.parametrize("c", [0j, 0.3 + 0.2j])
@pytest.mark.parametrize("wave_type", ["p", "s"])
@pytest.mark.parametrize("formulation", ["slp", "dlp"])
def test_disk_plane_wave(formulation, wave_type, c):
    fw = ForwardNavier(
        Obstacle(Circle(1.0, c)), OMEGA, LAM, MU, 64,
        NavierPlaneWave(OMEGA, LAM, MU, 0.4, wave_type), formulation=formulation,
    )
    ff = fw.far_field(_solve(fw), THETA)
    up, us = far_field_exact_dirichlet(c, 1.0, OMEGA, LAM, MU, THETA, 0.4, wave_type=wave_type)
    assert _rel_err(ff, up + us) < 1e-10


# -------------------------
# Non-circular obstacles (manufactured solutions)
# -------------------------
@pytest.mark.parametrize("curve", [Ellipse(), Kite()])
@pytest.mark.parametrize("formulation", ["slp", "dlp"])
def test_manufactured(curve, formulation):
    fw = ForwardNavier(
        Obstacle(curve), OMEGA, LAM, MU, 128,
        NavierPointForce(OMEGA, LAM, MU, X0, P), formulation=formulation,
    )
    phi = _solve(fw)
    gamma_far = slp_kernel_far(OMEGA, LAM, MU, THETA, np.array([X0]))[:, 0]
    gamma_near = slp_kernel(OMEGA, LAM, MU, Z_TEST, np.array([X0]))[:, 0]
    ff_exact = -np.einsum("mij,j->mi", gamma_far, P)
    nf_exact = -np.einsum("mij,j->mi", gamma_near, P)
    assert np.max(np.abs(fw.far_field(phi, THETA) - ff_exact)) < 1e-12
    assert np.max(np.abs(fw.near_field(phi, Z_TEST) - nf_exact)) < 1e-12


# -------------------------
# Input checks and dependencies
# -------------------------
def test_odd_number_of_points_rejected():
    with pytest.raises(ValueError):
        assemble_slp(Kite(), OMEGA, LAM, MU, 127)


def test_inverse_navier_imports_without_torch():
    """The Navier inverse module must not require PyTorch."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['torch'] = None\n"
        "from spectra.inverse.navier import InverseNavier\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
