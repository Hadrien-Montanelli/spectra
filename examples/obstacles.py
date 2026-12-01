#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Random sound-soft obstacles, their far fields and their smoothed indicator, used by generate_training_data.py and
article/article_metrics.py (k = 2π, λ = 1, 50 directions of incidence and observation, full aperture).

  random_obstacles(rng): N_OBSTACLES[0] to N_OBSTACLES[1] non-overlapping obstacles, shapes drawn among SHAPES
                         ("circ", "elli", "kite", "star"), inside [-3λ, 3λ]²: bounding radius in [λ/2, 1.5λ] for a
                         single obstacle, in [0.4λ, λ] for several obstacles, gap ≥ 0.3λ between obstacles;
  smooth_indicator(curves, xy): 1 / (1 + exp(-d / ε)), d = signed distance to the boundary (> 0 inside), ε = λ/8,
                         union of the obstacles;
  far_field(curves):     far-field matrix of sound-soft obstacles (boundary integral equation, Nyström method).
"""

import numpy as np
from matplotlib.path import Path as Polygon

from spectra.geometry import Circle, Ellipse, Kite, StarShape, Obstacle
from spectra.forward.helmholtz import ForwardHelmholtzMulti, PlaneWave
from spectra.learning.helmholtz import aperture_grids

k = 2 * np.pi
lam = 2 * np.pi / k
L = 3 * lam                                  # obstacles inside [-L, L]^2
h = lam / 2.0
SHAPES = ("circ", "elli", "kite", "star")   # shapes drawn uniformly for each obstacle
N_OBSTACLES = (1, 2)                         # number of obstacles per configuration (drawn uniformly)
STAR_AMPLITUDE = (0.3, 0.3)                  # "star": radial perturbation Σ |a_j| + |b_j| drawn in this range
STAR_DECAY = 1.0                             # "star": coefficients of order j ∝ j^(−decay)
STAR_MODES = 4                               # "star": number of Fourier modes
R_RANGE = (lam / 2, 1.5 * lam)              # bounding radius of a single obstacle
R_RANGE_2 = (0.4 * lam, 1.0 * lam)          # bounding radius of each obstacle when there are several
GAP = 0.3 * lam                              # minimal gap between two obstacles
theta, mu = aperture_grids(1.0, 50)          # directions of observation and of incidence


def random_curve(rng, shape, R, center):
    """Curve of the given shape, inscribed in the disk of radius R about center."""
    angle = rng.uniform(0, 2 * np.pi)
    if shape == "circ":
        return Circle(radius=R, center=center)
    if shape == "elli":
        return Ellipse(a=1.0, b=rng.uniform(0.4, 1.0), scale=R, center=center, angle=angle)
    if shape == "kite":                      # |kite| <= 1.5 scale about its center
        return Kite(scale=R / 1.5, center=center, angle=angle)
    if shape == "star":                      # r(t) <= scale (1 + amplitude)
        amp = rng.uniform(*STAR_AMPLITUDE)
        return StarShape.random(rng, scale=R / (1 + amp), center=center, amplitude=amp, decay=STAR_DECAY,
                                n_modes=STAR_MODES)
    raise ValueError(f"Unknown shape '{shape}'.")


def random_obstacles(rng):
    """N_OBSTACLES[0] to N_OBSTACLES[1] non-overlapping obstacles inside [-L, L]^2 (gap >= GAP)."""
    n_obs = rng.integers(N_OBSTACLES[0], N_OBSTACLES[1] + 1)
    while True:
        R = rng.uniform(*(R_RANGE if n_obs == 1 else R_RANGE_2), size=n_obs)
        c = [complex(*rng.uniform(-L + r, L - r, size=2)) for r in R]
        if all(abs(c[i] - c[j]) > R[i] + R[j] + GAP for i in range(n_obs) for j in range(i)):
            return [random_curve(rng, rng.choice(SHAPES), r, ci) for r, ci in zip(R, c)]


def smooth_indicator(curves, xy, eps=h / 4):
    """Smoothed indicator 1 / (1 + exp(−d / eps)), d = signed distance to the boundary (> 0 inside), union of the
    obstacles, at the points xy (array [m, 2])."""
    alpha = np.zeros(len(xy))
    for curve in curves:
        b = curve.parametrization(np.linspace(0, 2 * np.pi, 400, endpoint=False))
        dist = np.min(np.abs((xy[:, 0] + 1j * xy[:, 1])[:, None] - b[None, :]), axis=1)
        inside = Polygon(np.column_stack((b.real, b.imag))).contains_points(xy)
        alpha = np.maximum(alpha, 1.0 / (1.0 + np.exp(-np.where(inside, dist, -dist) / eps)))
    return alpha


def far_field(curves):
    """Far-field matrix of sound-soft obstacles, rows: directions of observation theta, columns: incidences mu."""
    forward = ForwardHelmholtzMulti(obstacle=[Obstacle(c, bc="dirichlet") for c in curves], wavenumber=k,
                                    incident=PlaneWave(wavenumber=k, angle=mu), ffp_grid=theta)
    return forward.far_field(np.linalg.solve(forward.assemble_operator(), forward.assemble_rhs()))
