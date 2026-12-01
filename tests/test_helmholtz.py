#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tests for the Helmholtz forward and inverse solvers.

Reference solutions:
- exact series solutions for disks (plane-wave and point-source incidence);
- manufactured solutions for non-circular obstacles: a point source placed
  inside the obstacle radiates u = Phi(., x0) outside, so the scattered field
  of a sound-soft (resp. sound-hard) obstacle is exactly -Phi(., x0).
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
import pytest
from scipy.special import hankel1

# -------------------------
# Local imports
# -------------------------
from spectra.core import uniform_trapezoid
from spectra.forward.helmholtz import (
    ForwardHelmholtz,
    PlaneWave,
    PointSource,
    assemble_dlp,
    assemble_slp,
    far_field_exact_dirichlet,
    far_field_exact_dirichlet_point_source,
    far_field_exact_neumann,
    far_field_exact_neumann_point_source,
    far_field_exact_penetrable,
    near_field_exact_dirichlet,
)
from spectra.geometry import Circle, Ellipse, Kite, Obstacle

# -------------------------
# Constants
# -------------------------
K = 2 * np.pi
THETA = np.linspace(0, 2 * np.pi, 64, endpoint=False)
X0 = 0.1 + 0.2j                       # interior source for manufactured tests
Z_TEST = np.array([3 + 0.5j, -2.5 + 2j, 1 - 3j])
MU = np.array([0.3, 1.7])           # incidence angles


# -------------------------
# Helpers
# -------------------------
def _solve(forward):
    return np.linalg.solve(forward.assemble_operator(), forward.assemble_rhs())


def _rel_err(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def _phi_far(theta, x0):
    """Far-field pattern of Phi(., x0) = i/4 H0(k|. - x0|)."""
    alpha = np.exp(1j * np.pi / 4) / np.sqrt(8 * np.pi * K)
    return alpha * np.exp(-1j * K * (np.cos(theta) * x0.real + np.sin(theta) * x0.imag))


def _phi_near(z, x0):
    return 0.25j * hankel1(0, K * np.abs(z - x0))


# -------------------------
# Geometry
# -------------------------
def test_perimeter_circle():
    assert abs(Circle(radius=1.0).perimeter() - 2 * np.pi) < 1e-12


@pytest.mark.parametrize("curve", [Circle(), Ellipse(), Kite()])
def test_inside(curve):
    z = curve.parametrization(np.linspace(0, 2 * np.pi, 50, endpoint=False))
    assert np.all(curve.inside(0.9 * (z - curve.center) + curve.center))
    assert not np.any(curve.inside(1.1 * (z - curve.center) + curve.center))


# -------------------------
# Boundary operators (Green identities)
# -------------------------
@pytest.mark.parametrize("curve", [Ellipse(), Kite()])
def test_operators_green_identities(curve):
    N = 128
    t, _ = uniform_trapezoid(N)
    z = curve.parametrization(t)
    nu = curve.normals(t)
    S = assemble_slp(curve, K, N)
    D, D_adj = assemble_dlp(curve, K, N)
    I = np.eye(N)

    # Exterior radiating field u = Phi(., x0), x0 inside: u/2 = D u - S du/dn.
    src = PointSource(K, X0)
    u = src.evaluate(z)[:, 0]
    dudn = src.normal_derivative(z, nu)[:, 0]
    assert np.max(np.abs(D @ u - S @ dudn - 0.5 * u)) < 1e-10

    # Interior entire field v (plane wave): v/2 = S dv/dn - D v.
    pw = PlaneWave(K, 0.4)
    v = pw.evaluate(z)
    dvdn = pw.normal_derivative(z, nu)
    assert np.max(np.abs(S @ dvdn - D @ v - 0.5 * v)) < 1e-10

    # Adjoint: exterior Neumann problem with single-layer ansatz.
    phi = np.linalg.solve(-0.5 * I + D_adj, dudn)
    assert np.max(np.abs(S @ phi - u)) < 1e-10


@pytest.mark.parametrize("assemble", [assemble_slp, assemble_dlp])
def test_odd_number_of_points_rejected(assemble):
    with pytest.raises(ValueError):
        assemble(Kite(), K, 127)


# -------------------------
# Disk, plane wave
# -------------------------
@pytest.mark.parametrize("formulation", ["cfie", "slp", "dlp"])
def test_disk_dirichlet(formulation):
    fw = ForwardHelmholtz(
        Obstacle(Circle(), "dirichlet"), K, 64, PlaneWave(K, MU), formulation=formulation
    )
    phi = _solve(fw)
    assert fw.far_field(phi, THETA).shape == (len(THETA), len(MU))
    exact = far_field_exact_dirichlet(0.0, 1.0, K, THETA, MU)
    assert _rel_err(fw.far_field(phi, THETA), exact) < 1e-10
    exact_nf = near_field_exact_dirichlet(0.0, 1.0, K, Z_TEST, MU)
    assert _rel_err(fw.near_field(phi, Z_TEST), exact_nf) < 1e-10


@pytest.mark.parametrize("formulation", ["cfie", "slp"])
def test_disk_neumann(formulation):
    fw = ForwardHelmholtz(
        Obstacle(Circle(), "neumann"), K, 64, PlaneWave(K, MU), formulation=formulation
    )
    exact = far_field_exact_neumann(0.0, 1.0, K, THETA, MU)
    assert _rel_err(fw.far_field(_solve(fw), THETA), exact) < 1e-10


def test_disk_penetrable():
    n = 2.0
    fw = ForwardHelmholtz(
        Obstacle(Circle(), "penetrable", refractive_index=n), K, 64, PlaneWave(K, MU)
    )
    exact = far_field_exact_penetrable(0.0, 1.0, K, n, THETA, MU)
    assert _rel_err(fw.far_field(_solve(fw), THETA), exact) < 1e-10


def test_disk_off_center():
    c = 0.3 - 0.2j
    fw = ForwardHelmholtz(Obstacle(Circle(1.0, c), "dirichlet"), K, 64, PlaneWave(K, MU))
    exact = far_field_exact_dirichlet(c, 1.0, K, THETA, MU)
    assert _rel_err(fw.far_field(_solve(fw), THETA), exact) < 1e-10


# -------------------------
# Disk, point source (exterior source)
# -------------------------
@pytest.mark.parametrize("c", [0j, 0.3 + 0.2j])
@pytest.mark.parametrize(
    "bc, exact_fn",
    [("dirichlet", far_field_exact_dirichlet_point_source),
     ("neumann", far_field_exact_neumann_point_source)],
)
def test_disk_point_source(bc, exact_fn, c):
    y = 2.5 - 1j
    fw = ForwardHelmholtz(Obstacle(Circle(1.0, c), bc), K, 128, PointSource(K, y))
    ff = fw.far_field(_solve(fw), THETA)[:, 0]
    assert _rel_err(ff, exact_fn(c, 1.0, K, THETA, y)) < 1e-10


# -------------------------
# Non-circular obstacles (manufactured solutions)
# -------------------------
@pytest.mark.parametrize("curve", [Ellipse(), Kite()])
@pytest.mark.parametrize(
    "bc, formulation",
    [("dirichlet", "cfie"), ("dirichlet", "slp"), ("dirichlet", "dlp"),
     ("neumann", "cfie"), ("neumann", "slp")],
)
def test_manufactured(curve, bc, formulation):
    fw = ForwardHelmholtz(
        Obstacle(curve, bc), K, 128, PointSource(K, X0), formulation=formulation
    )
    phi = _solve(fw)
    assert np.max(np.abs(fw.far_field(phi, THETA)[:, 0] + _phi_far(THETA, X0))) < 1e-12
    assert np.max(np.abs(fw.near_field(phi, Z_TEST)[:, 0] + _phi_near(Z_TEST, X0))) < 1e-12


@pytest.mark.parametrize("bc", ["dirichlet", "neumann", "penetrable"])
def test_multiple_plane_waves_on_kite(bc):
    fw = ForwardHelmholtz(
        Obstacle(Kite(), bc, refractive_index=2.0), K, 128, PlaneWave(K, MU)
    )
    ff = fw.far_field(_solve(fw), THETA)
    for j, m in enumerate(MU):
        fw1 = ForwardHelmholtz(
            Obstacle(Kite(), bc, refractive_index=2.0), K, 128, PlaneWave(K, float(m))
        )
        ff1 = np.asarray(fw1.far_field(_solve(fw1), THETA)).reshape(-1)
        assert _rel_err(ff[:, j], ff1) < 1e-12


# -------------------------
# Shapes and defaults
# -------------------------
@pytest.mark.parametrize("bc", ["dirichlet", "neumann", "penetrable"])
def test_scalar_angle_shapes(bc):
    z = np.array([3 + 0j, 0j, -3 + 1j])
    fw = ForwardHelmholtz(
        Obstacle(Circle(), bc, refractive_index=2.0), K, 64, PlaneWave(K, 0.0),
        nfp_grid=z, tfp_grid=z,
    )
    ff, nf, tf = fw.solve()
    assert ff.shape[0] == len(fw.ffp_grid) and ff.size == len(fw.ffp_grid)
    assert nf.size == len(z)
    assert tf.size == len(z)


def test_default_constructor_solves():
    fw = ForwardHelmholtz(tfp_grid=np.array([3 + 0j]))
    ff, nf, tf = fw.solve()
    exact = far_field_exact_dirichlet(0.0, 1.0, K, fw.ffp_grid, 0.0)
    assert _rel_err(np.reshape(ff, exact.shape), exact) < 1e-6


# -------------------------
# Inverse methods
# -------------------------
@pytest.fixture(scope="module")
def kite_far_field():
    mu = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    fw = ForwardHelmholtz(
        Obstacle(Kite(scale=0.5), "dirichlet"), K, 96, PlaneWave(K, mu),
        ffp_grid=mu.copy(),
    )
    return fw, fw.far_field(_solve(fw))


@pytest.mark.parametrize("method", ["lsm", "fm", "fm#", "migration"])
@pytest.mark.parametrize("eta", [0.0, 0.05])
def test_inverse_methods(kite_far_field, method, eta):
    from spectra.inverse.helmholtz import InverseHelmholtz

    fw, F = kite_far_field
    rng = np.random.default_rng(0)
    F_delta = F * (1 + eta * (rng.standard_normal(F.shape) + 1j * rng.standard_normal(F.shape)))
    delta = np.linalg.norm(F - F_delta, 2)

    x = np.linspace(-1.5, 1.5, 20)
    X, Y = np.meshgrid(x, x)
    Z = X + 1j * Y
    I = InverseHelmholtz(fw, F_delta, Z, method=method, delta=delta).solve()[0]

    assert np.all(np.isfinite(I))
    inside = Kite(scale=0.5).inside(Z.ravel()).reshape(Z.shape)
    assert I[inside].mean() > 1.5 * I[~inside].mean()
