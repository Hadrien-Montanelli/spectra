#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quantitative results of the section "Numerical results" of the article: boundary IoU and IoU (section "Evaluation
metrics") of the network outputs χ_θ and of the LSM indicators I_Mor (Morozov's principle) and I_θ (rule (alpha_nn),
whole Morozov bracket, exponent χ_θ), for the four networks MLP-S, MLP-M, CNN-S and CNN-M.

For a map f with values in [0, 1] (χ_θ, or an LSM indicator normalized to a maximum of one), S_t = {f ≥ t},
B = {dist(z, ∂D) < λ/8} (band around the boundary), D⁻ = D \\ B:
  boundary IoU = max_t |S_t ∩ B| / |(S_t ∪ B) \\ D⁻|,       IoU = max_t |S_t ∩ D| / |S_t ∪ D|,
t ∈ {0.05, 0.10, ..., 0.95}, optimized separately for each metric and each configuration.

Tables (random sound-soft configurations, shapes drawn as in obstacles.py, multiplicative noise):
  single     : 50 single disks / ellipses / kites, η = 10 %                       (table of single obstacles)
  multiple   : 50 configurations of two / three / four obstacles among disks, ellipses and kites, η = 10 %
                                                                                    (table of multiple obstacles)
  noise      : 100 single obstacles, shape drawn among disk / ellipse / kite, η = 1, 5, 20, 50 %   (noise study)

Usage (from any folder): python article_metrics.py [single|multiple|noise|all]   (default: all, ~1 min, 8 processes)
Prints mean ± standard deviation of (boundary IoU, IoU) for each method.
"""

import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
EX = Path(__file__).resolve().parents[1]                                  # spectra/examples
sys.path.insert(0, str(EX))
import obstacles as shapes                                                 # random obstacles, smoothed indicator
from spectra.geometry import Obstacle
from spectra.forward.helmholtz import ForwardHelmholtzMulti, PlaneWave
from spectra.inverse.helmholtz import InverseHelmholtz
from spectra.learning.helmholtz import aperture_grids, load_model

K, N_DIR, LAM = 2 * np.pi, 50, 1.0
THETA, MU = aperture_grids(1.0, N_DIR)
THRESHOLDS = np.linspace(0.05, 0.95, 19)
NETS = {"MLP-S": "mlp_F_dirichlet_circle", "MLP-M": "mlp_F_dirichlet_circles",
        "CNN-S": "cnn_F_dirichlet_circle", "CNN-M": "cnn_F_dirichlet_circles"}
TABLES = {"single": [(s, 0.1) for s in ("circ", "elli", "kite")],
          "multiple": [(f"multi{m}", 0.1) for m in (2, 3, 4)],
          "noise": [("mixed", e) for e in (0.01, 0.05, 0.2, 0.5)]}
N_CONF = {"mixed": 100}                                                   # number of configurations (default 50)
models = {}


def init():
    torch.set_num_threads(1)
    for name, f in NETS.items():
        models[name] = load_model(EX / "data" / f"{f}_square_k_{K:.6f}_n{N_DIR}.pth", device="cpu")


def network_output(model, Fd, Z):
    x = np.column_stack([Z.real.ravel(order="F"), Z.imag.ravel(order="F")])
    b = torch.tensor(np.concatenate([Fd.ravel().real, Fd.ravel().imag]), dtype=torch.float32)[None, None]
    with torch.no_grad():
        chi = model(b, torch.tensor(x, dtype=torch.float32)[None])[..., 0].squeeze().numpy()
    return np.clip(chi, 0, 1).reshape(Z.shape, order="F")


def task(t):
    case, eta, i = t
    rng = np.random.default_rng([2026, zlib.crc32(case.encode()), i])     # same configurations for all noise levels
    if case == "mixed":                                                    # one obstacle, shape drawn among the three
        shapes.SHAPES, shapes.N_OBSTACLES = ("circ", "elli", "kite"), (1, 1)
    elif case.startswith("multi"):
        shapes.SHAPES, shapes.N_OBSTACLES = ("circ", "elli", "kite"), (int(case[-1]), int(case[-1]))
    else:
        shapes.SHAPES, shapes.N_OBSTACLES = (case,), (1, 1)
    curves = shapes.random_obstacles(rng)
    fw = ForwardHelmholtzMulti(obstacle=[Obstacle(c, bc="dirichlet") for c in curves], wavenumber=K,
                               incident=PlaneWave(wavenumber=K, angle=MU), ffp_grid=THETA)
    F = fw.far_field(np.linalg.solve(fw.assemble_operator(), fw.assemble_rhs()))
    Fd = F * (1 + eta * (rng.standard_normal(F.shape) + 1j * rng.standard_normal(F.shape)))
    delta = np.linalg.norm(F - Fd, 2)
    inv = InverseHelmholtz(fw, Fd, method="LSM", delta=delta)
    I_mor, _ = inv.solve()
    Z = inv.indicator_grid
    inside = (shapes.smooth_indicator(curves, np.column_stack([Z.real.ravel(), Z.imag.ravel()])) > 0.5).reshape(Z.shape)
    pts = np.concatenate([c.parametrization(np.linspace(0, 2 * np.pi, 2000)) for c in curves])
    dist = np.min(np.abs(Z.ravel()[:, None] - pts[None, :]), 1).reshape(Z.shape)
    band = dist < LAM / 8
    keep = ~(inside & ~band)                                               # complement of D⁻

    def metrics(f):
        b = max(np.sum((f >= s) & band) / max(np.sum(((f >= s) | band) & keep), 1) for s in THRESHOLDS)
        d = max(np.sum((f >= s) & inside) / max(np.sum((f >= s) | inside), 1) for s in THRESHOLDS)
        return b, d

    out = {("Morozov", "I"): metrics(I_mor / I_mor.max())}
    for name, m in models.items():
        out[(name, "chi")] = metrics(network_output(m, Fd, Z))
        I, _, _ = InverseHelmholtz(fw, Fd, method="DeepONet", delta=delta, model=m, prior_rule="log",
                                   prior_range=(0.0, 1.0)).solve()
        out[(name, "I")] = metrics(I / I.max())
    return (case, eta), out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    columns = sorted({c for tab in (TABLES if which == "all" else [which]) for c in TABLES[tab]}, key=str)
    with ProcessPoolExecutor(8, initializer=init) as pool:
        R = list(pool.map(task, [(c, e, i) for c, e in columns for i in range(N_CONF.get(c, 50))], chunksize=1))
    rows = [("Morozov", "I")] + [(n, w) for n in NETS for w in ("chi", "I")]
    for tab in (TABLES if which == "all" else [which]):
        print(f"\n=== {tab}: boundary IoU / IoU (mean ± std over the configurations)")
        print(f"{'':16s}" + "".join(f"{c} η={e:g}".rjust(34) for c, e in TABLES[tab]))
        for r in rows:
            cells = []
            for col in TABLES[tab]:
                v = np.array([o[r] for key, o in R if key == col])
                cells.append(f"{v[:, 0].mean():.2f}±{v[:, 0].std():.2f} / {v[:, 1].mean():.2f}±{v[:, 1].std():.2f}")
            label = f"{r[0]} {'χ_θ' if r[1] == 'chi' else 'I'}"
            print(f"{label:16s}" + "".join(c.rjust(34) for c in cells))
