#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Reconstruction figures of the section "Numerical results" of the article, computed with example_LSM.py itself: its
source is executed (the file is not modified) with only the run parameters replaced (obstacles, noise level η,
network, training regime, whole Morozov bracket, exponent χ_θ, no constant-α run).

For each configuration and each network, the following PDFs are written:
  {case}_morozov_alpha.pdf, {case}_morozov.pdf : log10 α_Mor (Morozov's principle) and the indicator I_Mor;
  {case}_{net}_{training}_alpha.pdf            : log10 α_θ given by the network through the rule (alpha_nn);
  {case}_{net}_{training}_lsm.pdf              : the corresponding LSM indicator I_θ;
with net = mlp | cnn and training = circle (regime S) | circles (regime M). The maps log10 α share the color scale
[log10(δσ_n), log10(δσ_1)] (Morozov's bracket); the indicators are normalized to a maximum of one.

Studies (subfolders of the output folder):
  single     → results_networks   : one sound-soft disk, ellipse and kite, η = 10 %, the four networks;
  multiple   → results_multiple   : two well-separated, three closer, and four obstacles, η = 10 %, the four networks;
  noise      → results_noise      : one sound-soft kite, η = 1, 5, 20, 50 %, MLP-M only;
  impedance  → results_impedance  : one impedance kite (β = 2), a sound-soft kite with an impedance ellipse (β = 2),
                                    and three impedance obstacles: a disk (β = 0, Neumann), a kite (β = 3) and an
                                    ellipse (β = 10), η = 10 %, the four networks;
  elongated  → results_ood        : one very elongated sound-soft ellipse (semi-axes 2.6λ and 0.31λ), out of the
                                    training distribution, η = 10 %, the four networks.

Usage (from any folder): python article_figures.py [single|multiple|noise|impedance|elongated|all]   (default: all, ~2 min)
Output folder: the environment variable ARTICLE_IMAGES, by default the folder Article/images next to spectra.
"""

import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

EX = Path(__file__).resolve().parents[1]                                  # spectra/examples
OUT_ROOT = Path(os.environ.get("ARTICLE_IMAGES", EX.parents[1] / "Article" / "images"))
NETS = [(n, t) for n in ("mlp", "cnn") for t in ("circle", "circles")]   # MLP-S, MLP-M, CNN-S, CNN-M
KITE = 'dict(shape="kite", center=1.0 - 0.5j, size=0.9 * lam, bc="dirichlet", n=2)'
TICK_SIZE = 34                         # tick labels: the 6-inch panels are shown about 0.9 inch wide in the article
TICK_POS = (-3, 0, 3)                  # tick positions (in λ), away from the corners (the panels span [−4λ, 4λ]²)

# study: (output subfolder, {case: [obstacle specs of example_LSM.py]}, noise levels, networks)
STUDIES = {
    "single": ("results_networks", {
        "circle": ['dict(shape="circ", center=1.0 + 0.5j, size=0.8 * lam, bc="dirichlet", n=2)'],
        "ellipse": ['dict(shape="elli", center=-1.0 + 0.5j, size=0.8 * lam, bc="dirichlet", n=2, a=1.6, b=0.7, angle=0.5)'],
        "kite": [KITE]}, (0.1,), NETS),
    "multiple": ("results_multiple", {
        "two": ['dict(shape="kite", center=2.2 - 2.0j, size=0.7 * lam, bc="dirichlet", n=2)',
                'dict(shape="elli", center=-2.2 + 2.0j, size=0.7 * lam, bc="dirichlet", n=2, a=1.6, b=0.7, angle=0.5)'],
        "three": ['dict(shape="circ", center=-1.5 - 1.5j, size=0.6 * lam, bc="dirichlet", n=2)',
                  'dict(shape="kite", center=1.5 + 1.2j, size=0.6 * lam, bc="dirichlet", n=2, angle=1.0)',
                  'dict(shape="elli", center=-1.2 + 1.5j, size=0.6 * lam, bc="dirichlet", n=2, a=1.6, b=0.7, angle=-0.4)'],
        "four": ['dict(shape="circ", center=0.0 + 0.0j, size=0.6 * lam, bc="dirichlet", n=2)',
                 'dict(shape="elli", center=0.0 + 2.5j, size=0.6 * lam, bc="dirichlet", n=2, a=1.6, b=0.7, angle=0.0)',
                 'dict(shape="kite", center=-2.2 - 1.3j, size=0.6 * lam, bc="dirichlet", n=2, angle=-0.5)',
                 'dict(shape="elli", center=2.2 - 1.3j, size=0.6 * lam, bc="dirichlet", n=2, a=1.2, b=0.9, angle=0.3)']},
        (0.1,), NETS),
    "noise": ("results_noise", {
        "kite": ['dict(shape="kite", center=1.0 - 0.5j, size=0.8 * lam, bc="dirichlet", n=2)']},
        (0.01, 0.05, 0.2, 0.5), [("mlp", "circles")]),
    "impedance": ("results_impedance", {
        "kite": ['dict(shape="kite", center=1.0 - 0.5j, size=0.9 * lam, bc="impedance", n=2, imp=2.0)'],
        "mixed1": ['dict(shape="kite", center=1.5 - 1.0j, size=0.7 * lam, bc="dirichlet", n=2)',
                   'dict(shape="elli", center=-1.5 + 1.0j, size=0.7 * lam, bc="impedance", n=2, imp=2.0, a=1.6, b=0.7, angle=0.5)'],
        "mixed2": ['dict(shape="circ", center=-1.5 - 1.5j, size=0.6 * lam, bc="neumann", n=2)',
                   'dict(shape="kite", center=1.5 + 1.2j, size=0.6 * lam, bc="impedance", n=2, imp=3.0, angle=1.0)',
                   'dict(shape="elli", center=-1.5 + 1.5j, size=0.6 * lam, bc="impedance", n=2, imp=10.0, a=1.6, b=0.7, '
                   'angle=-0.4)']},
        (0.1,), NETS),
    "elongated": ("results_ood", {
        "long_ellipse": ['dict(shape="elli", center=0.0 + 0.3j, size=2.6 * lam, bc="dirichlet", n=2, a=1.0, b=0.12, '
                         'angle=0.5)']},
        (0.1,), NETS),
}


def sub(pattern, repl, s):
    s2, n = re.subn(pattern, repl, s, count=1, flags=re.M)
    assert n == 1, f"example_LSM.py: '{pattern}' not found"
    return s2


def plot_map(inverse, A, path, vmin, vmax, fmt="{:.1f}"):
    """A (log10 α, or an indicator normalized to a maximum of one) in the style of InverseHelmholtz.plot, color scale
    [vmin, vmax], with large tick labels (TICK_SIZE) at TICK_POS."""
    Z = inverse.indicator_grid
    X, Y = Z.real, Z.imag
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=TICK_SIZE)
    ax.set_xticks(TICK_POS)
    ax.set_yticks(TICK_POS)
    im = ax.imshow(A, extent=[X.min(), X.max(), Y.min(), Y.max()], cmap="inferno", interpolation="bilinear",
                   origin="lower", aspect="equal", vmin=vmin, vmax=vmax)
    curves = inverse.forward.curve if isinstance(inverse.forward.curve, list) else [inverse.forward.curve]
    for c in curves:
        z = c.parametrization(np.linspace(0, 2 * np.pi, 500))
        ax.plot(z.real, z.imag, "--", color="white", linewidth=2)
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.2)
    cbar = plt.colorbar(im, cax=cax)
    ticks = [vmin, (vmin + vmax) / 2, vmax]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([fmt.format(t) for t in ticks])
    cbar.ax.tick_params(labelsize=TICK_SIZE)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run(study):
    folder, cases, etas, nets = STUDIES[study]
    out = OUT_ROOT / folder
    out.mkdir(parents=True, exist_ok=True)
    src = open("example_LSM.py", encoding="utf-8").read()
    for pattern, repl in [(r"^run_constant = \w+", "run_constant = False"), (r"^run_lsm = \w+", "run_lsm = True"),
                          (r"^run_deeponet = \w+", "run_deeponet = True"), (r"^plot_data = \w+", "plot_data = False"),
                          (r"^prior_range = .*$", "prior_range = (0.0, 1.0)"),
                          (r"^plt\.show\(\)", 'plt.close("all")')]:
        src = sub(pattern, repl, src)
    for case, spec in cases.items():
        for eta in etas:
            tag = case if len(etas) == 1 else f"{case}_eta{round(100 * eta):02d}"
            for k, (net, training) in enumerate(nets):
                s = sub(r"^obstacle_specs = \[", "obstacle_specs = [\n    " + ",\n    ".join(spec) + ",", src)
                s = sub(r"^n_obstacles = \d+", f"n_obstacles = {len(spec)}", s)
                s = sub(r"^eta = .*$", f"eta = {eta!r}", s)
                s = sub(r"^network = .*$", f"network = {net!r}", s)
                s = sub(r"^training = .*$", f"training = {training!r}", s)
                ns = {"__name__": "__article_figures__"}
                exec(compile(s, "example_LSM.py", "exec"), ns)
                sv = np.linalg.svd(ns["F_delta"], compute_uv=False)
                lo, hi = np.log10(ns["delta"] * sv.min()), np.log10(ns["delta"] * sv.max())   # Morozov's bracket
                if k == 0:
                    plot_map(ns["inverse"], ns["I_lsm"] / ns["I_lsm"].max(), out / f"{tag}_morozov.pdf", 0.0, 1.0)
                    plot_map(ns["inverse"], np.log10(ns["alpha"]), out / f"{tag}_morozov_alpha.pdf", lo, hi)
                plot_map(ns["inverse"], np.log10(ns["alpha_nn"]), out / f"{tag}_{net}_{training}_alpha.pdf", lo, hi)
                plot_map(ns["inverse"], ns["I_nn"] / ns["I_nn"].max(), out / f"{tag}_{net}_{training}_lsm.pdf", 0.0, 1.0)
                plt.close("all")
                print(f"{study}: {tag}, {net}-{'S' if training == 'circle' else 'M'} done", flush=True)
    print(f"→ {out}")


if __name__ == "__main__":
    os.chdir(EX)
    sys.path.insert(0, str(EX))
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for study in (STUDIES if which == "all" else [which]):
        run(study)
