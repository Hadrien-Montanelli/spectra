#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Example: linear sampling method (LSM), classical (Tikhonov regularization chosen pointwise by Morozov's principle, or
the rule of the article with a constant exponent; or its variants LSM#, FM, FM#, see method) and network-guided (the
network output χ gives the regularization parameter α through the rule of the article), for one to three obstacles,
each with its own nature (Dirichlet, Neumann, impedance or penetrable). The data are corrupted by multiplicative noise
F_δ = F (1 + η (X + iY)), and the LSM uses the true noise level δ = ‖F − F_δ‖₂.
"""

# -------------------------
# Standard library imports
# -------------------------
from pathlib import Path
from time import time

# -------------------------
# Third-party imports
# -------------------------
import matplotlib.pyplot as plt
import numpy as np

# -------------------------
# Local imports
# -------------------------
from spectra.geometry import Kite, Circle, Ellipse, Obstacle
from spectra.forward.helmholtz import ForwardHelmholtzMulti, PlaneWave, PointSource
from spectra.inverse.helmholtz import InverseHelmholtz
from spectra.learning.helmholtz import get_device, load_model, aperture_grids


# -------------------------
# Parameters
# -------------------------
k = 2 * np.pi
lam = 2 * np.pi / k

n_obstacles = 2               # 1 to 3: the first n_obstacles entries below are used
obstacle_specs = [
    # shape: "circ" | "kite" | "elli";  bc: "dirichlet" | "neumann" | "impedance" | "penetrable" (n used if penetrable, imp (λ of ∂_ν u + iλ u = 0) if impedance)
    # optional: angle (rotation, radians), a and b (semi-axes of "elli" before scaling by size; default 1.5 and 1)
    dict(shape="kite", center=1.8 - 1.0j, size= 0.6 * lam, bc="dirichlet", n=2),

    #dict(shape="elli", center=-1.8 + 1j, size=0.8 * lam, bc="impe",imp=1),
    
    
    dict(shape="elli", center=-1.5 + 1.0j, size=0.6 * lam, bc="dirichlet", n=2),
]

data_type = "far_field"         # "far_field" (plane waves) | "near_field" (point sources, LSM only)
N_theta = 50                    # far field: number of directions of observation (= of incidence)
# Far-field aperture, as a fraction of π: 1 = full aperture; < 1 : theta ∈ [−aperture·π, aperture·π),
# mu = theta + π. The networks are trained on the full aperture with N_theta = 50.
aperture = 1
N_sensors = N_theta                 # near field: sensors = sources, on a circle of radius r_sensors
r_sensors = 5.0

eta = 1e-1                      # relative noise level of the multiplicative noise F_δ = F (1 + η (X + iY))

# Sampling method of the two runs below: "LSM" (indicator 1 / ‖g‖) | "LSM#" (LSM solution g, indicator
# 1 / ((F# g, g) + δ ‖g‖²), far field only) | "FM" ((F*F)^{1/4}) | "FM#" (F# = |Re F| + |Im F|)
method = "LSM"
run_lsm = True                  # α chosen pointwise by Morozov's principle
run_constant = True             # LSM / LSM#: rule of the article with a constant exponent, α = δ σ_min^(1−e) σ_max^e
e_constant = 0.2                # e ∈ [0, 1] (χ_θ ≡ e): 0 weakest, 1 strongest regularization of Morozov's bracket
run_deeponet = False            # network-guided LSM (far field only)

network = "cnn"                 # "mlp" | "cnn"
training = "circle"             # "circle" (regime S, single disks) | "circles" (regime M, multiple disks)
# LSM regularization from the network output χ, placed in Morozov's bracket [δσ_min, δσ_max] with the exponent
# e = e_min + (e_max − e_min) χ: "log": α = δ σ_min^(1−e) σ_max^e (log-scale mean) | "arith": α = δ ((1−e) σ_min + e σ_max)
# (arithmetic mean: any χ > σ_min/σ_max is almost as strong as χ = 1, larger blobs)
prior_rule = "log"
# exponent range (e_min, e_max): (0, 1): whole Morozov bracket (best mean IoU with the CNN); narrower, e.g. (0.2, 0.8):
# less abrupt, the obstacles missed by the network come out more, those it sees dominate less
prior_range = (0.2, 0.8)

plot_data = False
SEED = 0


# -------------------------
# Obstacles
# -------------------------
def make_curve(shape, size, center, angle=0.0, a=1.5, b=1.0):
    if shape == "circ":
        return Circle(radius=size, center=center)
    if shape == "kite":
        return Kite(scale=size, center=center, angle=angle)
    if shape == "elli":
        return Ellipse(scale=size, a=a, b=b, center=center, angle=angle)
    raise ValueError(f"Unknown shape '{shape}'.")


if not 1 <= n_obstacles <= len(obstacle_specs):
    raise ValueError(f"n_obstacles must be between 1 and {len(obstacle_specs)} (number of entries of obstacle_specs).")
specs = obstacle_specs[:n_obstacles]
obstacles = [
    Obstacle(make_curve(s["shape"], s["size"], s["center"], s.get("angle", 0.0), s.get("a", 1.5), s.get("b", 1.0)), bc=s["bc"],
             refractive_index=s["n"] if s["bc"] == "penetrable" else 1.0, impedance=s.get("imp", 0.0))
    for s in specs
]
print("Obstacles: " + ", ".join(
    f"{s['shape']} ({s['bc']}{', n = ' + str(s['n']) if s['bc'] == 'penetrable' else ''})" for s in specs))


# -------------------------
# Synthetic data
# -------------------------
rng = np.random.default_rng(SEED)

if data_type == "far_field":
    theta, mu = aperture_grids(aperture, N_theta)       # same grids as the DeepONet training
    forward = ForwardHelmholtzMulti(obstacle=obstacles, wavenumber=k,
                                    incident=PlaneWave(wavenumber=k, angle=mu), ffp_grid=theta)
elif data_type == "near_field":
    sensors = r_sensors * np.exp(1j * np.linspace(0, 2 * np.pi, N_sensors, endpoint=False))
    forward = ForwardHelmholtzMulti(obstacle=obstacles, wavenumber=k,
                                    incident=PointSource(wavenumber=k, location=sensors), nfp_grid=sensors)
else:
    raise ValueError(f"Unknown data_type '{data_type}'.")

t0 = time()
phi = np.linalg.solve(forward.assemble_operator(), forward.assemble_rhs())
F = forward.far_field(phi) if data_type == "far_field" else forward.near_field(phi)
print(f"Forward ({data_type}): {time() - t0:.2f}s")

F_delta = F * (1 + eta * (rng.standard_normal(F.shape) + 1j * rng.standard_normal(F.shape)))    # multiplicative noise
delta = np.linalg.norm(F - F_delta, 2)                                                           # true noise level
print(f"δ = {delta:.3g}")
if method not in ("LSM", "LSM#", "FM", "FM#"):
    raise ValueError(f"Unknown method '{method}': choose 'LSM', 'LSM#', 'FM' or 'FM#'.")
if method == "LSM#" and data_type != "far_field":
    raise ValueError("LSM#: far-field data only.")

if plot_data:
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    im = ax.imshow(np.abs(F_delta))
    fig.colorbar(im, ax=ax)
    ax.set_title(f"|data| ({data_type})")

# -------------------------
# Sampling method (LSM, LSM#, FM or FM#), α by Morozov
# -------------------------
if run_lsm:
    t0 = time()
    inverse = InverseHelmholtz(forward, F_delta, method=method, delta=delta)
    I_lsm, alpha = inverse.solve()
    print(f"Inverse ({method}): {time() - t0:.2f}s")
    inverse.plot(I_lsm, title=f"{method} indicator, α by Morozov ({data_type})", colorbar=True)
    inverse.plot(np.log10(alpha), title=f"{method} log₁₀ α, by Morozov ({data_type})", colorbar=True, normalize=False)


# -------------------------
# LSM / LSM# with the rule of the article and a constant exponent: α = δ σ_min^(1−e) σ_max^e at every sampling point
# (σ: singular values of F_δ; e = χ_θ ≡ e_constant in the network-guided rule)
# -------------------------
if run_constant and method in ("LSM", "LSM#"):
    t0 = time()
    inverse = InverseHelmholtz(forward, F_delta, method=method, delta=delta)
    svals = np.linalg.svd(F_delta, compute_uv=False)
    a_in = np.full(inverse.indicator_grid.size, svals.min() ** (1 - e_constant) * svals.max() ** e_constant)
    I_cst, alpha_cst = (inverse.lsm(alpha_in=a_in) if method == "LSM" else inverse.lsm_sharp(alpha_in=a_in))[:2]
    print(f"Inverse ({method}, constant e = {e_constant:g}): {time() - t0:.2f}s | α = {np.ravel(alpha_cst)[0]:.3g}")
    inverse.plot(I_cst, title=f"{method} indicator, constant e = {e_constant:g} ({data_type})", colorbar=True)


# -------------------------
# Network-guided LSM
# -------------------------
if run_deeponet and data_type == "far_field":
    if aperture < 1:
        raise ValueError("The networks are trained on the full aperture: set aperture = 1.")
    for name, value, allowed in (("network", network, ("mlp", "cnn")), ("training", training, ("circle", "circles"))):
        if value not in allowed:
            raise ValueError(f"Unknown {name} '{value}': choose " + " or ".join(f"'{a}'" for a in allowed) + ".")
    path = Path("data") / f"{network}_F_dirichlet_{training}_square_k_{k:.6f}_n50.pth"
    if not path.exists():
        raise FileNotFoundError(f"No model {path} (trained at k = 2π only).")
    print(f"Network ({network}, trained on {training}): {path}")

    model = load_model(path, device=get_device())

    t0 = time()
    inverse = InverseHelmholtz(forward, F_delta, method="DeepONet", delta=delta, model=model,
                               prior_rule=prior_rule, prior_range=prior_range)
    I_nn, alpha_nn, _ = inverse.solve()
    rule_name = f"{prior_rule} mean, exponents [{prior_range[0]:g}, {prior_range[1]:g}]"
    print(f"Inverse ({network}, {rule_name}): {time() - t0:.2f}s")
    inverse.plot(I_nn, title=f"LSM, α from {network} ({prior_rule})", colorbar=True)
    inverse.plot(np.log10(alpha_nn), title=f"log₁₀ α, from {network}", colorbar=True, normalize=False)

plt.show()
