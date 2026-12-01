#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Inverse Helmholtz scattering methods.
"""

# -------------------------
# Standard library imports
# -------------------------

# -------------------------
# Third-party imports
# -------------------------
import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.linalg import eigh
from scipy.linalg import svd
from scipy.optimize import root_scalar

# -------------------------
# Local imports
# -------------------------
from ...core.quadrature import uniform_trapezoid
from ...core.utils import interpolate_far_field
from ...geometry import Circle
from ...forward.helmholtz import (
    PlaneWave,
    PointSource,
    assemble_slp,
)
from ...forward.helmholtz.kernels import slp_kernel, slp_kernel_far
from .noise import estimate_noise_level


# -------------------------
# Inverse Helmholtz
# -------------------------
class InverseHelmholtz:
    """
    Inverse methods for 2D Helmholtz scattering.

    Supported methods include:
    - LSM
    - LSM# (LSM solution, indicator 1 / ((F# g, g) + δ ‖g‖²))
    - FM
    - FM#
    - migration
    - DeepONet-assisted LSM
    """

    def __init__(
        self,
        forward,
        data,
        indicator_grid=None,
        method: str = "lsm",
        delta: float = 0.0,
        branch_type: str = "MLP",
        model=None,
        noisenet=None,
        noise_estimator: str | None = None,
        regularization: str = "morozov",
        alpha_constant: float = 0.3,
        prior_rule: str = "log",
        prior_range: tuple = (0.0, 1.0),
    ):
        """
        Parameters
        ----------
        forward : object
            Forward Helmholtz solver instance.
        data : ndarray
            Measured far-field or near-field data.
        indicator_grid : ndarray, optional
            Reconstruction grid.
        method : str
            Inverse method name.
        delta : float or None
            Noise level δ = ‖F − F_δ‖₂; None: estimated from the data with noise_estimator (all methods).
        branch_type : str
            DeepONet branch type.
        model : torch.nn.Module, optional
            Trained DeepONet model.
        noisenet : torch.nn.Module, optional
            Trained NoiseNet (noise_estimator = "noisenet"): MLP on the singular values of the data interpolated on
            30 × 30.
        noise_estimator : str or None
            Noise-level estimate when delta is None: "noisenet" (noisenet_level) or "tail" (training-free, noise
            plateau of the singular values, see noise.py); None: "noisenet" if a NoiseNet is given, else "tail".
        regularization : str
            Tikhonov parameter of the LSM and LSM# when no field is prescribed: "morozov" (pointwise, Morozov's
            principle) or "constant" (α = alpha_constant · δ² at every sampling point).
        alpha_constant : float
            Constant c of α = c δ² (regularization = "constant"); 0.3 is Morozov's value away from the obstacles.
        prior_rule : str
            Regularization field of the network-informed LSM (method = "deeponet"): the network output χ, clipped to
            [0, 1], placed in Morozov's bracket [δσ_min, δσ_max] (σ_min, σ_max: extreme singular values of the data),
            with the exponent e = e_min + (e_max − e_min) χ (prior_range = (e_min, e_max)):
            "log": α = δ σ_min^(1−e) σ_max^e (log-scale mean) | "arith": α = δ ((1−e) σ_min + e σ_max) (arithmetic
            mean). No constant, scale invariant. With the log mean, χ moves α uniformly across the decades of the
            bracket; with the arithmetic mean any χ > σ_min/σ_max is already almost as strong as χ = 1 (the blurred
            edges of χ are fully regularized: larger blobs). The network dominates (large contrast): where it is right
            the image follows it, where it misses an obstacle (χ = 0, α = δσ_min) the LSM recovers it, but an obstacle
            invented by the network would be displayed.
        prior_range : tuple of two floats
            Exponent range (e_min, e_max), 0 ≤ e_min ≤ e_max ≤ 1, of prior_rule: α goes from its value at e_min
            (χ = 0) to its value at e_max (χ = 1), a sub-interval of Morozov's bracket. (0, 1): the whole bracket (best
            mean IoU with the CNN); a narrower range is less abrupt: the obstacles seen by the network dominate less,
            those it misses come out more, at the cost of the IoU of the obstacles it sees well.
        """
        if regularization not in ("morozov", "constant"):
            raise ValueError(f"Unknown regularization '{regularization}': choose 'morozov' or 'constant'.")
        if prior_rule not in ("log", "arith"):
            raise ValueError(f"Unknown prior_rule '{prior_rule}': choose 'log' or 'arith'.")
        if len(prior_range) != 2 or not 0 <= prior_range[0] <= prior_range[1] <= 1:
            raise ValueError(f"prior_range must be (e_min, e_max) with 0 <= e_min <= e_max <= 1, got {prior_range}.")
        if noise_estimator is None:
            noise_estimator = "noisenet" if noisenet is not None else "tail"
        if noise_estimator not in ("noisenet", "tail"):
            raise ValueError(f"Unknown noise_estimator '{noise_estimator}': choose 'noisenet' or 'tail'.")
        if indicator_grid is None:
            n_x = 64
            r = 4
            wavelength = 2 * np.pi / forward.wavenumber
            x = np.linspace(-r * wavelength, r * wavelength, n_x)
            X, Y = np.meshgrid(x, x)
            indicator_grid = X + 1j * Y

        self.forward = forward
        self.data = data
        self.delta = delta
        self.indicator_grid = indicator_grid
        self.method = method
        self.branch_type = branch_type
        self.model = model
        self.noisenet = noisenet
        self.noise_estimator = noise_estimator
        self.regularization = regularization
        self.alpha_constant = alpha_constant
        self.prior_rule = prior_rule
        self.prior_range = tuple(prior_range)
        self._delta_est = None

    def noise_level(self):
        """δ given at construction, else the estimate of noise_estimator (computed once)."""
        if self.delta is not None:
            return self.delta
        return self.estimated_noise_level()

    def estimated_noise_level(self):
        """δ estimated from the data with noise_estimator ("noisenet" or "tail"), computed once."""
        if self._delta_est is None:
            self._delta_est = self.noisenet_level() if self.noise_estimator == "noisenet" else estimate_noise_level(self.data)
        return self._delta_est

    def noisenet_level(self):
        """δ predicted by the NoiseNet (MLP) from the singular values of the data on the 30 x 30 training grid."""
        from ...learning.helmholtz.train import aperture_grids

        if self.noisenet is None:
            raise ValueError("No NoiseNet given (noisenet=...).")
        net = self.noisenet.eval()
        aperture = getattr(net, "aperture", 1.0)
        F = self.data
        if aperture >= 1:                            # partial aperture: data already on the training grid
            F = interpolate_far_field(F, self.forward.ffp_grid, self.forward.incident.angle, *aperture_grids(aperture, 30))
        svals = self.svd_decompose(F)[1]
        m, n = np.shape(self.data)
        x = torch.tensor(np.log(svals), dtype=torch.float32, device=next(net.parameters()).device).unsqueeze(0)
        with torch.no_grad():
            pred_log = net(x).squeeze().cpu().numpy()
        return float(np.exp(pred_log) * (np.sqrt(m) + np.sqrt(n)))

    def svd_decompose(self, A):
        """
        Compute the singular value decomposition of A.

        Parameters
        ----------
        A : ndarray
            Input matrix.

        Returns
        -------
        tuple
            U, singular values, Vh, and squared singular values.
        """
        U, svals, Vh = svd(A, full_matrices=False)
        svals_sq = svals**2
        return U, svals, Vh, svals_sq

    def solve(self):
        """
        Solve the inverse problem with the selected method.

        Returns
        -------
        tuple
            Indicator and auxiliary regularization field.
        """
        method = self.method.lower()

        if method == "lsm":
            I, alpha = self.lsm()

        elif method == "lsm#":
            I, alpha = self.lsm_sharp()

        elif method == "migration":
            I = self.migration()
            alpha = None

        elif method == "fm":
            I, alpha = self.fm()

        elif method == "fm#":
            I, alpha = self.fm_sharp()

        elif method == "glsm":
            raise NotImplementedError()

        elif method == "deeponet":
            I, alpha, delta_nn = self.deeponet()
            return I, alpha, delta_nn 

        else:
            raise ValueError(f"Unknown method '{self.method}'.")

        return I, alpha

    def deeponet(self):
        """
        Predict a regularization field with DeepONet and feed it into LSM.

        Returns
        -------
        tuple
            Indicator and learned regularization field.
        """
        if self.model is None:
            raise ValueError("DeepONet model must be provided for method='deeponet'.")

        model = self.model
        model.eval()
        device = next(model.parameters()).device
        noise_net = self.noisenet
        if self.noise_estimator == "noisenet":
            if noise_net is None:
                raise ValueError("noise_estimator='noisenet' needs a NoiseNet (noisenet=...); or use noise_estimator='tail'.")
            noise_net.eval()
        F_delta = self.data
        #F_delta=F_delta/np.linalg.norm(F_delta,2)
        theta = self.forward.ffp_grid

        if not isinstance(self.forward.incident, PlaneWave):
            raise NotImplementedError(
                "DeepONet inverse currently implemented only for plane-wave far-field data."
            )

        mu = self.forward.incident.angle

        from ...learning.helmholtz.train import aperture_grids

        # Measurement grids of the trained model (full aperture for models trained before the option existed)
        aperture = getattr(model, "aperture", 1.0)
        if noise_net is not None and getattr(noise_net, "aperture", 1.0) != aperture:
            raise ValueError(f"DeepONet (aperture {aperture:g}) and NoiseNet "
                             f"(aperture {getattr(noise_net, 'aperture', 1.0):g}) were trained on different apertures.")
        # number of directions of the training grid (30 for the DeepONet, the NoiseNet and models without the attribute)
        n_dir = getattr(model, "n_dir", getattr(model, "config", {}).get("n_dir", 30))
        theta_target, mu_target = aperture_grids(aperture, n_dir)

        if aperture >= 1:
            # full aperture: periodic data, Fourier interpolation onto the n_dir x n_dir training grid
            F_target = interpolate_far_field(F_delta, theta, mu, theta_target, mu_target)
        else:
            # partial aperture: the data are not periodic, they must be measured on the training grid
            same = lambda a, b: len(a) == len(b) and np.allclose(np.angle(np.exp(1j * (np.asarray(a) - b))), 0)
            if not (same(theta, theta_target) and same(mu, mu_target)):
                raise ValueError(
                    f"DeepONet trained on a partial aperture (±{aperture:g}π): the data must be measured on "
                    f"aperture_grids({aperture:g}, {n_dir}), i.e. theta = linspace(−{aperture:g}π, {aperture:g}π, {n_dir}, "
                    f"endpoint=False) and mu = theta + π.")
            F_target = F_delta
       # F_target = F_delta

        branch_type = getattr(model, "branch_type", self.branch_type).upper()     # DeepONet: stored in the model
        if branch_type == "MLP":
            flat_F = F_target.reshape(1, -1)
            flat_F = np.hstack([flat_F.real, flat_F.imag])
            B = torch.tensor(flat_F, dtype=torch.float32, device=device).unsqueeze(0)

        elif branch_type == "CNN":
            F_channels = np.stack([F_target.real, F_target.imag], axis=0)
            B = torch.tensor(F_channels, dtype=torch.float32, device=device).unsqueeze(0)
           
        else:
            raise ValueError(f"Unknown branch_type '{self.branch_type}'.")

        Z = self.indicator_grid
        X = Z.real
        Y = Z.imag
        x = np.column_stack([X.ravel(order="F"), Y.ravel(order="F")])
        T = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(0)
        
        with torch.no_grad():
            alpha_nn = model(B, T)[..., 0].squeeze().cpu().numpy()     # first output channel (χ for 2-channel models)
            
            
        delta_nn = self.noise_level()                # δ used in the LSM (α = δ · alpha_nn): the given δ, else its estimate

        alpha_nn = alpha_nn.reshape(X.shape, order="F")
        # χ (network output, clipped to [0, 1]) placed in Morozov's bracket [δσ_min, δσ_max], exponent
        # e = e_min + (e_max − e_min) χ: "log": α = δ σ_min^(1−e) σ_max^e | "arith": α = δ ((1−e) σ_min + e σ_max).
        # Where the network sees nothing (χ = 0), α = δσ_min > 0: the LSM can still recover a missed obstacle.
        # self.lsm multiplies alpha_in by max(δ, 1e-2).
        svals = np.linalg.svd(F_delta, compute_uv=False)
        e_min, e_max = self.prior_range
        self.network_output = np.clip(alpha_nn, 0.0, 1.0)   # χ on the indicator grid (kept for plotting)
        e = e_min + (e_max - e_min) * self.network_output
        if self.prior_rule == "log":
            alpha_nn = svals.min() ** (1 - e) * svals.max() ** e
        else:
            alpha_nn = (1 - e) * svals.min() + e * svals.max()

        I, alpha = self.lsm(alpha_in=alpha_nn)
        return I, alpha, delta_nn

    def migration(self):
        """
        Compute the migration indicator.

        Returns
        -------
        ndarray
            Migration indicator on the reconstruction grid.

        Notes
        -----
        Plane waves: I(z) = |Σ_ij conj(φ_z(x̂_i)) F_ij φ_z(d̂_j)|, φ_z(ŷ) = C e^{−ik ŷ·z}, with the observation
        directions x̂_i (ffp_grid) for the rows and the incidence directions d̂_j (incident.angle) for the columns
        (the far field of a point scatterer at z is ∝ e^{−ik x̂·z} e^{ik d̂·z}). With full aperture both grids coincide.
        Point sources: I(z) = |Σ_ij F_ij conj(Φ(x_i, z)) conj(Φ(y_j, z))| on the sensors (sources = receivers).
        Vectorized over blocks of sampling points.
        """
        A = self.data
        k = self.forward.wavenumber
        Z = self.indicator_grid
        z = Z.ravel()
        I = np.empty(z.size)

        if isinstance(self.forward.incident, PlaneWave):
            theta_obs = self.forward.ffp_grid
            theta_inc = np.atleast_1d(self.forward.incident.angle)
            same = np.array_equal(theta_inc, theta_obs)                         # full aperture: one kernel
            for j in range(0, z.size, 4096):
                sl = slice(j, j + 4096)
                phi_obs = slp_kernel_far(k, theta_obs, z[sl])                   # [n_obs, block]
                phi_inc = phi_obs if same else slp_kernel_far(k, theta_inc, z[sl])   # [n_inc, block]
                I[sl] = np.abs(np.sum(phi_obs.conj() * (A @ phi_inc), axis=0))
        elif isinstance(self.forward.incident, PointSource):
            sensors = self.forward.nfp_grid
            AH = A.conj().T
            for j in range(0, z.size, 4096):
                sl = slice(j, j + 4096)
                phi = slp_kernel(k, sensors, z[sl])                             # [n, block]
                I[sl] = np.abs(np.sum((AH @ phi) * phi, axis=0))
        else:
            raise ValueError("Unsupported incident field.")

        return I.reshape(Z.shape)

    def lsm(self, alpha_in=None, morozov_solver="bisection"):
        """
        Compute the LSM indicator.

        Parameters
        ----------
        alpha_in : ndarray, optional
            Prescribed regularization field, α = δ · alpha_in (δ floored at 1e-2); None: α from the rule
            self.regularization (Morozov's principle, or the constant alpha_constant · δ²).
        morozov_solver : str
            Root-finding for Morozov's equation at each sampling point: "bisection" (on log α, relative tolerance
            1e-3 on α, about 12 iterations; used in the article) or "fast" (bracket from a matrix product on a
            log-grid of α, then one false-position step; about 3 times faster, relative error ~ 1e-4).

        Returns
        -------
        tuple
            Indicator and regularization field.
        """
        Z = self.indicator_grid
        k = self.forward.wavenumber
        delta = max(self.noise_level(), 1e-2)
        if isinstance(self.forward.incident, PlaneWave):
            kernel = lambda z: slp_kernel_far(k, self.forward.ffp_grid, z)
        elif isinstance(self.forward.incident, PointSource):
            kernel = lambda z: slp_kernel(k, self.forward.nfp_grid, z)
        else:
            raise ValueError("Unsupported incident field.")

        U, svals, Vh, svals_sq = self.svd_decompose(self.data)
        s2 = svals_sq[:, None]
        log_amin, log_amax = np.log(delta * np.min(svals)), np.log(delta * np.max(svals))

        def morozov(t, weights):
            # f(α) = ‖F g_z − φ_z‖² − δ²‖g_z‖² at α = e^t, for each column of the weights w = |U* φ_z|²
            a = np.exp(t)
            return np.sum(weights * (a**2 - delta**2 * s2) / (a + s2) ** 2, axis=0)

        # f(α) = Σ_j g_j(α) w_j with g_j(α) = (α² − δ²σ_j²) / (α + σ_j²)² independent of z: on a log-grid of n_grid
        # values of α spanning [δ σ_min, δ σ_max], f is evaluated at every sampling point by one matrix product.
        n_grid = 64
        t_grid = np.linspace(log_amin, log_amax, n_grid)
        a_grid = np.exp(t_grid)[:, None]
        G = (a_grid**2 - delta**2 * svals_sq[None, :]) / (a_grid + svals_sq[None, :]) ** 2       # [n_grid, rank]

        def morozov_root_bisection(weights, rtol=1e-3):
            # f is strictly increasing in α (see morozov_root): unique root in [δ σ_min, δ σ_max]. Bisection on
            # t = log α until the bracket has width 2·rtol: relative error on α ≤ rtol, hence on the indicator
            # 1/‖g_z‖ ≤ rtol (|d log‖g_z‖ / d log α| ≤ 1). About 12 iterations.
            lo = np.full(weights.shape[1], log_amin)
            hi = np.full(weights.shape[1], log_amax)
            if np.any(morozov(lo, weights) * morozov(hi, weights) > 0):
                raise ValueError("Morozov: no sign change of the discrepancy in [δ σ_min, δ σ_max].")
            n_iter = max(int(np.ceil(np.log2((log_amax - log_amin) / (2 * rtol)))), 0)
            for _ in range(n_iter):
                t = (lo + hi) / 2
                pos = morozov(t, weights) > 0
                hi, lo = np.where(pos, t, hi), np.where(pos, lo, t)
            return np.exp((lo + hi) / 2)

        def morozov_root(weights):
            # f is strictly increasing in α, f'(α) = 2 Σ w σ² (α + δ²) / (α + σ²)³ > 0: unique root in [δ σ_min, δ σ_max].
            # 1) bracket [t_{k−1}, t_k] (width log(σ_max/σ_min)/63 in t = log α) from the signs of f on the grid;
            # 2) one false-position step and a final linear interpolation in t. Relative error on α ~ 1e-5 to 1e-4
            #    (the former bisection with tolerance 1e-3: ~ 1e-3), at the cost of a matrix product and one evaluation.
            FG = G @ weights                                                     # [n_grid, block]
            if np.any(FG[0] * FG[-1] > 0):
                raise ValueError("Morozov: no sign change of the discrepancy in [δ σ_min, δ σ_max].")
            k = np.clip(np.sum(FG < 0, axis=0), 1, n_grid - 1)                   # f(α_{k−1}) < 0 ≤ f(α_k)
            cols = np.arange(weights.shape[1])
            lo, hi, f_lo, f_hi = t_grid[k - 1], t_grid[k], FG[k - 1, cols], FG[k, cols]
            t = lo - f_lo * (hi - lo) / (f_hi - f_lo)                            # false position
            f_t = morozov(t, weights)
            pos = f_t > 0
            hi, f_hi = np.where(pos, t, hi), np.where(pos, f_t, f_hi)
            lo, f_lo = np.where(pos, lo, t), np.where(pos, f_lo, f_t)
            return np.exp(lo - f_lo * (hi - lo) / (f_hi - f_lo))

        if morozov_solver not in ("bisection", "fast"):
            raise ValueError(f"Unknown morozov_solver '{morozov_solver}' ('bisection' or 'fast').")
        z = Z.ravel()
        I = np.empty(z.size)
        alpha_out = np.empty(z.size)
        a_in = None if alpha_in is None else np.asarray(alpha_in).ravel()
        UH = U.conj().T
        for j in range(0, z.size, 4096):                     # blocks of sampling points (memory)
            sl = slice(j, j + 4096)
            Uphi = UH @ kernel(z[sl])                           # [rank, block]
            Uphi2 = Uphi.real**2 + Uphi.imag**2
            if a_in is not None:
                a = delta * a_in[sl]
            elif self.regularization == "morozov":
                a = morozov_root(Uphi2) if morozov_solver == "fast" else morozov_root_bisection(Uphi2)
            else:
                a = np.full(Uphi.shape[1], self.alpha_constant * delta**2)
            alpha_out[sl] = a
            # ‖g_z‖² = Σ σ_j² / (α + σ_j²)² |⟨u_j, φ_z⟩|², in real arithmetic
            I[sl] = 1.0 / np.sqrt(np.sum(s2 / (a + s2) ** 2 * Uphi2, axis=0))

        return I.reshape(Z.shape), alpha_out.reshape(Z.shape)

    def lsm_sharp(self, alpha_in=None):
        """
        Compute the LSM# indicator: g_z is the Tikhonov solution of the LSM (α by Morozov's principle or prescribed),
        the indicator is 1 / ((F# g_z, g_z) + δ ‖g_z‖²) instead of 1 / ‖g_z‖. Since (F# g, g) ≍ ‖Hg‖² (Herglotz
        operator H), it tends to the FM# indicator as δ → 0; the term δ ‖g_z‖² stabilizes it against the noise
        (indicator of the GLSM, Audibert & Haddar 2014).

        Parameters
        ----------
        alpha_in : ndarray, optional
            Prescribed regularization field.

        Returns
        -------
        tuple
            Indicator and regularization field.
        """
        if not isinstance(self.forward.incident, PlaneWave):
            raise NotImplementedError("LSM# implemented only for plane-wave far-field data.")
        Z = self.indicator_grid
        X = Z.real
        Y = Z.imag
        theta_obs = self.forward.ffp_grid
        k = self.forward.wavenumber
        delta = max(self.noise_level(), 1e-2)

        _, alpha_out = self.lsm(alpha_in=alpha_in)
        U, svals, Vh, svals_sq = self.svd_decompose(self.data)
        Fsharp = self.f_sharp(self.data)

        nx, ny = X.shape[1], X.shape[0]
        I = np.zeros((ny, nx))

        for ix in range(nx):
            for iy in range(ny):
                xp, yp = X[iy, ix], Y[iy, ix]
                phi_vec = slp_kernel_far(k, theta_obs, xp + 1j * yp).ravel()
                Vg = (svals / (alpha_out[iy, ix] + svals_sq)) * (U.conj().T @ phi_vec)
                g = Vh.conj().T @ Vg
                I[iy, ix] = 1.0 / (np.vdot(g, Fsharp @ g).real + delta * np.linalg.norm(Vg) ** 2)

        return I, alpha_out

    @staticmethod
    def f_sharp(F):
        """
        F# = |Re F| + |Im F|, Re F = (F + F*)/2, Im F = (F − F*)/(2i) (absolute values by spectral calculus).
        """
        ReF = 0.5 * (F + F.conj().T)
        ImF = (F - F.conj().T) / (2j)

        lamR, QR = eigh(ReF)
        lamI, QI = eigh(ImF)

        Fsharp = QR @ np.diag(np.abs(lamR)) @ QR.conj().T
        Fsharp += QI @ np.diag(np.abs(lamI)) @ QI.conj().T
        return Fsharp

    def glsm(self):
        """
        Placeholder for GLSM.
        """
        raise NotImplementedError()

    def fm(self, alpha_in=None):
        """
        Compute the factorization method indicator.

        Parameters
        ----------
        alpha_in : ndarray, optional
            Prescribed regularization field.

        Returns
        -------
        tuple
            Indicator and regularization field.
        """
        Z = self.indicator_grid
        X = Z.real
        Y = Z.imag
        theta_obs = self.forward.ffp_grid
        z_obs = self.forward.nfp_grid
        k = self.forward.wavenumber
        delta = max(self.noise_level(), 1e-2)

        if isinstance(self.forward.incident, PlaneWave):
            U, svals, Vh, svals_sq = self.svd_decompose(self.data)

        elif isinstance(self.forward.incident, PointSource):
            r = np.abs(z_obs)[0]
            curve = Circle(radius=r)
            S = assemble_slp(curve, k, z_obs.shape[0])

            H = np.exp(
                1j * k * (
                    np.outer(np.cos(theta_obs), z_obs.real)
                    + np.outer(np.sin(theta_obs), z_obs.imag)
                )
            )

            _, dtheta = uniform_trapezoid(z_obs.shape[0])
            F = H.conj().T @ np.linalg.solve(S, self.data @ np.linalg.solve(S, H))
            F *= (r * dtheta) ** 2
            F *= np.exp(1j * np.pi / 4.0) / np.sqrt(8 * np.pi * k)

            U, svals, Vh, svals_sq = self.svd_decompose(F)

        else:
            raise ValueError("Unsupported incident field.")

        def morozov(a, weights):
            return np.sum((weights * (a**2 - (delta**2) * svals)) / (a + svals) ** 2)

        nx, ny = X.shape[1], X.shape[0]
        I = np.zeros((ny, nx))
        alpha_out = np.zeros((ny, nx))

        amin = delta * np.min(svals)
        amax = delta * np.max(svals)

        for ix in range(nx):
            for iy in range(ny):
                xp, yp = X[iy, ix], Y[iy, ix]
                phi_vec = slp_kernel_far(k, theta_obs, xp + 1j * yp).ravel()

                Vphi2 = np.abs(Vh @ phi_vec) ** 2

                if alpha_in is None:
                    sol = root_scalar(
                        lambda a: morozov(a, Vphi2),
                        bracket=[amin, amax],
                        method="brenth",
                    )
                    a = sol.root if sol.converged else 0.0
                else:
                    a = delta * alpha_in[iy, ix]

                alpha_out[iy, ix] = a
                Vg = (np.sqrt(svals) / (a + svals)) * (Vh @ phi_vec)
                I[iy, ix] = 1.0 / np.linalg.norm(Vg)

        return I, alpha_out

    def fm_sharp(self, alpha_in=None):
        """
        Compute the FM# indicator.

        Parameters
        ----------
        alpha_in : ndarray, optional
            Prescribed regularization field.

        Returns
        -------
        tuple
            Indicator and regularization field.
        """
        Z = self.indicator_grid
        X = Z.real
        Y = Z.imag
        theta_obs = self.forward.ffp_grid
        z_obs = self.forward.nfp_grid
        k = self.forward.wavenumber
        delta = max(self.noise_level(), 1e-2)

        if isinstance(self.forward.incident, PlaneWave):
            F = self.data

        elif isinstance(self.forward.incident, PointSource):
            r = np.abs(z_obs)[0]
            curve = Circle(radius=r)
            S = assemble_slp(curve, k, z_obs.shape[0])

            H = np.exp(
                1j * k * (
                    np.outer(np.cos(theta_obs), z_obs.real)
                    + np.outer(np.sin(theta_obs), z_obs.imag)
                )
            )

            _, dtheta = uniform_trapezoid(z_obs.shape[0])
            F = H.conj().T @ np.linalg.solve(S, self.data @ np.linalg.solve(S, H))
            F *= (r * dtheta) ** 2
            F *= np.exp(1j * np.pi / 4.0) / np.sqrt(8 * np.pi * k)

        else:
            raise ValueError("Unsupported incident field.")

        lam, Q = eigh(self.f_sharp(F))

        def morozov(a, weights):
            return np.sum((weights * (a**2 - (delta**2) * lam)) / (a + lam) ** 2)

        nx, ny = X.shape[1], X.shape[0]
        I = np.zeros((ny, nx))
        alpha_out = np.zeros((ny, nx))

        amin = delta * np.min(lam)
        amax = delta * np.max(lam)

        for ix in range(nx):
            for iy in range(ny):
                xp, yp = X[iy, ix], Y[iy, ix]
                phi_vec = slp_kernel_far(k, theta_obs, xp + 1j * yp).ravel()

                Qphi2 = np.abs(Q.conj().T @ phi_vec) ** 2

                if alpha_in is None:
                    sol = root_scalar(
                        lambda a: morozov(a, Qphi2),
                        bracket=[amin, amax],
                        method="brenth",
                    )
                    a = sol.root if sol.converged else 0.0
                else:
                    a = delta * alpha_in[iy, ix]

                alpha_out[iy, ix] = a
                Qg = (np.sqrt(lam) / (a + lam)) * (Q.conj().T @ phi_vec)
                I[iy, ix] = 1.0 / np.linalg.norm(Qg)

        return I, alpha_out

    def plot(self, I, title: str = "", colorbar: bool = False, normalize=True):
        """
        Plot a normalized indicator function. Handles single or multiple curves.
    
        Parameters
        ----------
        I : ndarray
            Indicator values (flat or 2D).
        title : str
            Figure title.
        colorbar : bool
            Whether to display a colorbar.
        """
        # Get the curve(s) from the forward object
        # Based on your last update, this is self.forward.curve
        curves = self.forward.curve
        
        # Force single curve into a list for uniform processing
        if not isinstance(curves, list):
            curves = [curves]
            
        Z = self.indicator_grid
        X = Z.real
        Y = Z.imag
    
        # -------------------------
        # Normalize and Reshape
        # -------------------------
        if I.ndim == 1:
            m = int(np.sqrt(I.size))
            I_reshaped = I.reshape(m, m)
        else:
            I_reshaped = I

        Imax = np.max(I_reshaped)
        if normalize:
            I_plot = I_reshaped / Imax if Imax > 0 else I_reshaped
        else:
            I_plot = I_reshaped
    
        # -------------------------
        # Plot parameters
        # -------------------------
        labelsize_ax = 16
        fontsize_title = 18
        ax_nticks = 5
        interp_method = "bilinear"
    
        # -------------------------
        # Figure
        # -------------------------
        fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=labelsize_ax)
        ax.set_xticks(np.linspace(X.min(), X.max(), ax_nticks))
        ax.set_yticks(np.linspace(Y.min(), Y.max(), ax_nticks))
    
        # -------------------------
        # Image
        # -------------------------
        if normalize: 
          im = ax.imshow(
            I_plot,
            extent=[X.min(), X.max(), Y.min(), Y.max()],
            cmap="inferno",
            interpolation=interp_method,
            origin="lower",
            aspect="equal",
            vmin=0,
            vmax=1,
          )
          
        else:
             im = ax.imshow(
               I_plot,
               extent=[X.min(), X.max(), Y.min(), Y.max()],
               cmap="inferno",
               interpolation=interp_method,
               origin="lower",
               aspect="equal",
               
             )
    
        # -------------------------
        # Overlay Obstacles (handles list or single)
        # -------------------------
        tvals = np.linspace(0, 2 * np.pi, 500)
        for c in curves:
            z_pts = c.parametrization(tvals)
            ax.plot(np.real(z_pts), np.imag(z_pts), "--", color="white", linewidth=2)
    
        # -------------------------
        # Optional colorbar
        # -------------------------
        if colorbar and normalize:
            from mpl_toolkits.axes_grid1 import make_axes_locatable
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.2)
            cbar = plt.colorbar(im, cax=cax)
            cbar.set_ticks([0.0, 0.5, 1.0])
            cbar.ax.tick_params(labelsize=labelsize_ax)
            
        if colorbar and not normalize:
            from mpl_toolkits.axes_grid1 import make_axes_locatable
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.2)
            cbar = plt.colorbar(im, cax=cax)
            cbar.ax.tick_params(labelsize=labelsize_ax)
    
        # -------------------------
        # Title and save
        # -------------------------
        #ax.set_title(title, fontsize=fontsize_title)
        
        import os
        if not os.path.exists("images"):
            os.makedirs("images")
            
        plt.savefig(f"images/{title}.pdf", bbox_inches="tight")
        ax.set_title(title, fontsize=fontsize_title)          # on screen only: the saved figure has no title
        plt.show()