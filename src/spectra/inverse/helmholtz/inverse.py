#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Inverse Helmholtz scattering methods.
"""

# -------------------------
# Third-party imports
# -------------------------
import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import eigh
from scipy.linalg import svd
from scipy.optimize import root_scalar

# -------------------------
# Local imports
# -------------------------
from ...core import (
    DEEPONET_NUM_ANGLES,
    DEFAULT_WINDOW,
    DELTA_MIN,
    uniform_trapezoid,
)
from ...core.utils import interpolate_far_field
from ...geometry import Circle
from ...forward.helmholtz import (
    PlaneWave,
    PointSource,
    assemble_slp,
)
from ...forward.helmholtz.kernels import slp_kernel, slp_kernel_far


# -------------------------
# Constants
# -------------------------
INDICATOR_GRID_SIZE = 64
"""Default number of points per side of the reconstruction grid."""


# -------------------------
# Inverse Helmholtz
# -------------------------
class InverseHelmholtz:
    """
    Inverse methods for 2D Helmholtz scattering.

    Supported methods include:
    - LSM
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
        deeponet_model=None,
        noisenet_model=None,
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
        delta : float
            Noise level.
        branch_type : str
            DeepONet branch type.
        deeponet_model : torch.nn.Module, optional
            Trained DeepONet model.
        noisenet_model : torch.nn.Module, optional
            Trained MLP model.
        """
        if indicator_grid is None:
            wavelength = 2 * np.pi / forward.wavenumber
            x = np.linspace(-DEFAULT_WINDOW * wavelength, DEFAULT_WINDOW * wavelength,
                            INDICATOR_GRID_SIZE)
            X, Y = np.meshgrid(x, x)
            indicator_grid = X + 1j * Y

        self.forward = forward
        self.data = data
        self.delta = delta
        self.indicator_grid = indicator_grid
        self.method = method
        self.branch_type = branch_type
        self.deeponet_model = deeponet_model
        self.noisenet_model = noisenet_model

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
        # PyTorch is only needed here; import lazily so that the other inverse
        # methods (and the Navier module) work without it.
        try:
            import torch
        except ImportError as err:
            raise ImportError(
                "method='deeponet' requires PyTorch: pip install 'spectra[learning]'."
            ) from err

        if self.deeponet_model is None:
            raise ValueError("DeepONet model must be provided for method='deeponet'.")

        deeponet_model = self.deeponet_model
        deeponet_model.eval()

        noisenet_model = self.noisenet_model
        noisenet_model.eval()

        device = next(deeponet_model.parameters()).device
        F_delta = self.data
        theta = self.forward.ffp_grid

        if not isinstance(self.forward.incident, PlaneWave):
            raise NotImplementedError(
                "DeepONet inverse currently implemented only for plane-wave far-field data."
            )

        mu = self.forward.incident.angle

        theta_target = np.linspace(0, 2 * np.pi, DEEPONET_NUM_ANGLES, endpoint=False)
        mu_target = np.linspace(0, 2 * np.pi, DEEPONET_NUM_ANGLES, endpoint=False)

        F_target = interpolate_far_field(F_delta, theta, mu, theta_target, mu_target)

        if self.branch_type == "MLP":
            flat_F = F_target.reshape(1, -1)
            flat_F = np.hstack([flat_F.real, flat_F.imag])
            B = torch.tensor(flat_F, dtype=torch.float32, device=device).unsqueeze(0)

        elif self.branch_type == "CNN":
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
            alpha_nn = deeponet_model(B, T).squeeze().cpu().numpy()

        U, svals, Vh, svals_sq = self.svd_decompose(F_target)
        m, n = np.shape(self.data)
        scl = np.sqrt(n) + np.sqrt(m)
        x = torch.tensor(np.log(svals), dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            pred_log = noisenet_model(x).squeeze().cpu().numpy()
        delta_nn = np.exp(pred_log) * scl

        alpha_nn = alpha_nn.reshape(X.shape, order="F") * delta_nn

        I, alpha = self.lsm(alpha_in=alpha_nn)
        return I, alpha, delta_nn

    def migration(self):
        """
        Compute the migration indicator.

        Returns
        -------
        ndarray
            Migration indicator on the reconstruction grid.
        """
        A = self.data
        k = self.forward.wavenumber
        Z = self.indicator_grid
        X, Y = Z.real, Z.imag

        I = np.zeros(X.shape)

        if isinstance(self.forward.incident, PlaneWave):
            theta = np.atleast_1d(self.forward.ffp_grid)
            mu = np.atleast_1d(self.forward.incident.angle)

            for iy in range(X.shape[0]):
                for ix in range(X.shape[1]):
                    z0 = X[iy, ix] + 1j * Y[iy, ix]

                    phi_obs = slp_kernel_far(k, theta, z0).ravel()
                    phi_inc = slp_kernel_far(k, mu, z0).ravel()

                    I[iy, ix] = np.abs(np.vdot(phi_obs, A @ phi_inc))

        elif isinstance(self.forward.incident, PointSource):
            x_obs = np.atleast_1d(self.forward.nfp_grid)
            y_src = np.atleast_1d(self.forward.incident.location)

            for iy in range(X.shape[0]):
                for ix in range(X.shape[1]):
                    z0 = X[iy, ix] + 1j * Y[iy, ix]

                    phi_obs = slp_kernel(k, x_obs, z0).ravel()
                    phi_src = slp_kernel(k, y_src, z0).ravel()

                    I[iy, ix] = np.abs(np.dot(phi_obs, A.conj() @ phi_src))

        else:
            raise RuntimeError("Unknown incident field type.")

        return I

    def lsm(self, alpha_in=None):
        """
        Compute the LSM indicator.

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
        delta = max(self.delta, DELTA_MIN)

        U, svals, Vh, svals_sq = self.svd_decompose(self.data)

        def morozov(a: float, weights):
            """
            Morozov discrepancy function, whose root in a is the Tikhonov parameter.

            Parameters
            ----------
            a : float
                Tikhonov regularization parameter.
            weights : ndarray
                Squared moduli of the right-hand side in the singular basis.

            Returns
            -------
            float
                sum_j weights_j (a^2 - delta^2 sigma^2_j) / (a + sigma^2_j)^2.
            """
            return np.sum((weights * (a**2 - (delta**2) * svals_sq)) / (a + svals_sq) ** 2)

        nx, ny = X.shape[1], X.shape[0]
        I = np.zeros((ny, nx))
        alpha_out = np.zeros((ny, nx))

        amin = delta * np.min(svals)
        amax = delta * np.max(svals)

        for ix in range(nx):
            for iy in range(ny):
                xp, yp = X[iy, ix], Y[iy, ix]

                if isinstance(self.forward.incident, PlaneWave):
                    phi_vec = slp_kernel_far(k, theta_obs, xp + 1j * yp).ravel()
                elif isinstance(self.forward.incident, PointSource):
                    phi_vec = slp_kernel(k, z_obs, xp + 1j * yp).ravel()
                else:
                    raise ValueError("Unsupported incident field.")

                Uphi2 = np.abs(U.conj().T @ phi_vec) ** 2

                if alpha_in is None:
                    sol = root_scalar(
                        lambda a: morozov(a, Uphi2),
                        bracket=[amin, amax],
                        method="brenth",
                    )
                    a = sol.root if sol.converged else 0.0
                else:
                    a = delta * alpha_in[iy, ix]

                alpha_out[iy, ix] = a
                Vg = (svals / (a + svals_sq)) * (U.conj().T @ phi_vec)
                I[iy, ix] = 1.0 / np.linalg.norm(Vg)

        return I, alpha_out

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
        delta = max(self.delta, DELTA_MIN)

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

        def morozov(a: float, weights):
            """
            Morozov discrepancy function, whose root in a is the Tikhonov parameter.

            Parameters
            ----------
            a : float
                Tikhonov regularization parameter.
            weights : ndarray
                Squared moduli of the right-hand side in the singular basis.

            Returns
            -------
            float
                sum_j weights_j (a^2 - delta^2 sigma_j) / (a + sigma_j)^2.
            """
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
        delta = max(self.delta, DELTA_MIN)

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

        F_re = 0.5 * (F + F.conj().T)
        F_im = (F - F.conj().T) / (2j)

        lam_re, Q_re = eigh(F_re)
        lam_im, Q_im = eigh(F_im)

        F_sharp = Q_re @ np.diag(np.abs(lam_re)) @ Q_re.conj().T
        F_sharp += Q_im @ np.diag(np.abs(lam_im)) @ Q_im.conj().T

        lam, Q = eigh(F_sharp)

        # F# is positive semi-definite; clip round-off negatives (which occur
        # for noise-free data) so that sqrt(lam) and the Morozov bracket stay real.
        lam = np.clip(lam, 0.0, None)

        def morozov(a: float, weights):
            """
            Morozov discrepancy function, whose root in a is the Tikhonov parameter.

            Parameters
            ----------
            a : float
                Tikhonov regularization parameter.
            weights : ndarray
                Squared moduli of the right-hand side in the singular basis.

            Returns
            -------
            float
                sum_j weights_j (a^2 - delta^2 lambda_j) / (a + lambda_j)^2.
            """
            return np.sum((weights * (a**2 - (delta**2) * lam)) / (a + lam) ** 2)

        nx, ny = X.shape[1], X.shape[0]
        I = np.zeros((ny, nx))
        alpha_out = np.zeros((ny, nx))

        # Lower bracket from the smallest *positive* eigenvalue: a = 0 would
        # give 0/0 in the Morozov function when lam contains exact zeros.
        amin = delta * np.min(lam[lam > 0.0])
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

    def plot(self, I, title: str = "", colorbar: bool = False):
        """
        Plot a normalized indicator function and save it to ``images/<title>.pdf``.

        Parameters
        ----------
        I : ndarray
            Indicator values.
        title : str
            Figure title.
        colorbar : bool
            Whether to display a colorbar.
        """
        curve = self.forward.obstacle.curve
        Z = self.indicator_grid
        X = Z.real
        Y = Z.imag

        # -------------------------
        # Normalize
        # -------------------------
        Imax = np.max(I)
        I_plot = I / Imax if Imax > 0 else I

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
        fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=labelsize_ax)
        ax.set_xticks(np.linspace(X.min(), X.max(), ax_nticks))
        ax.set_yticks(np.linspace(Y.min(), Y.max(), ax_nticks))

        # -------------------------
        # Image
        # -------------------------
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

        # -------------------------
        # Overlay obstacle
        # -------------------------
        tvals = np.linspace(0, 2 * np.pi, 500)
        z = curve.parametrization(tvals)
        ax.plot(np.real(z), np.imag(z), "--", color="white", linewidth=2)

        # -------------------------
        # Optional colorbar
        # -------------------------
        if colorbar:
            from mpl_toolkits.axes_grid1 import make_axes_locatable

            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.2)

            cbar = plt.colorbar(im, cax=cax)
            cbar.set_ticks([0.0, 0.5, 1.0])
            cbar.ax.tick_params(labelsize=labelsize_ax)

        # -------------------------
        # Title and save
        # -------------------------
        ax.set_title(title, fontsize=fontsize_title)
        plt.savefig(f"images/{title}.pdf", bbox_inches="tight")
        plt.show()
