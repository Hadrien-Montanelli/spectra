#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Training data of the article (section "Training"): noise-free far-field matrices F (50 x 50, full aperture, k = 2π)
of sound-soft disks, and the smoothed indicator of the disks (target) on the 41 x 41 grid of [-4λ, 4λ]².
Disks: centers uniform in [-3λ, 3λ]², radii uniform in [0.2λ, λ]; configurations in which two disks intersect are
rejected and drawn again. The noise is added during the training (train_networks.py).

  regime S (single disk):     5 000 training + 1 000 test samples, analytical far fields, exact smoothed indicator
                              1 / (1 + exp(-(r - |z - c|) / ε)), ε = λ/8;
  regime M (multiple disks): 20 000 training + 4 000 test samples, N_c ~ U{1, 2, 3} disks, far fields computed with
                              the boundary integral equation solver (Nyström), smoothed indicator of the union.

Usage (from this folder):  python generate_training_data.py S      (about 2 s with 8 processes)
                           python generate_training_data.py M      (about 45 s with 8 processes)
Output: data/training_<regime>_n50.npz (B: [Re F, Im F] flattened, T: targets, points: grid, n_train).
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import time

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE))
import obstacles                                                          # far-field solver, smoothed indicator
from spectra.geometry import Circle
from spectra.forward.helmholtz.exact import far_field_exact_dirichlet

REGIMES = {"S": dict(n_max=1, n_train=5000, n_test=1000, analytic=True),
           "M": dict(n_max=3, n_train=20000, n_test=4000, analytic=False)}
REGIME = sys.argv[1] if len(sys.argv) > 1 else "S"
CFG = REGIMES[REGIME]
N_DIR = 50                                                                 # obstacles.theta, obstacles.mu: 50 directions
SEED = 0
LAM = obstacles.lam
x = np.arange(-4.0 * LAM, 4.0 * LAM + 1e-9, LAM / 5)                       # 41 x 41 grid of [-4λ, 4λ]², step λ/5
X, Y = np.meshgrid(x, x)
GRID = np.column_stack([X.flatten(), Y.flatten()])
R_RANGE, C_MAX = (0.2 * LAM, LAM), 3.0 * LAM
EPS = LAM / 8                                                               # width of the smoothed indicator


def random_disks(rng):
    """N_c ~ U{1, ..., n_max} non-intersecting disks."""
    n = rng.integers(1, CFG["n_max"] + 1)
    while True:
        R = rng.uniform(*R_RANGE, size=n)
        c = rng.uniform(-C_MAX, C_MAX, size=(n, 2)) @ np.array([1, 1j])
        if all(abs(c[i] - c[j]) > R[i] + R[j] for i in range(n) for j in range(i)):
            return [Circle(radius=r, center=ci) for r, ci in zip(R, c)]


def sample(seed):
    curves = random_disks(np.random.default_rng(seed))
    if CFG["analytic"]:                                                    # single disk: exact far field and target
        c = curves[0]
        F = far_field_exact_dirichlet(c.center, c.radius, obstacles.k, obstacles.theta, obstacles.mu).flatten()
        P = GRID[:, 0] + 1j * GRID[:, 1]
        T = 1.0 / (1.0 + np.exp(-(c.radius - np.abs(P - c.center)) / EPS))
    else:
        F = obstacles.far_field(curves).flatten()
        T = obstacles.smooth_indicator(curves, GRID)
    return np.concatenate([F.real, F.imag]), T


if __name__ == "__main__":
    n = CFG["n_train"] + CFG["n_test"]
    tic = time()
    with ProcessPoolExecutor(8) as pool:
        out = list(pool.map(sample, range(SEED, SEED + n), chunksize=50))
    B, T = (np.array(a, dtype=np.float32) for a in zip(*out))
    path = HERE / "data" / f"training_{REGIME}_n{N_DIR}.npz"
    np.savez(path, B=B, T=T, points=GRID, n_train=CFG["n_train"])
    print(f"Regime {REGIME}: {n} samples in {time() - tic:.0f}s → {path.relative_to(HERE)}")
