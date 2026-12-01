#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Inverse Navier scattering methods.
"""

# -------------------------
# Third-party imports
# -------------------------
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import svd
from scipy.optimize import root_scalar


# -------------------------
# Local imports
# -------------------------
from ...core import (
    DEFAULT_WINDOW,
    DELTA_MIN,
)
from ...forward.navier import (
    NavierPlaneWave,
    NavierPointForce,
)
from ...forward.navier.kernels import slp_kernel_far


# -------------------------
# Constants
# -------------------------
INDICATOR_GRID_SIZE = 32
"""Default number of points per side of the reconstruction grid."""


# -------------------------
# Inverse Navier
# -------------------------
class InverseNavier:
    """
    Inverse methods for 2D Navier scattering.

    Supported methods include:
    - LSM
    - migration
    """

    def __init__(
        self,
        forward,
        data,
        indicator_grid=None,
        method: str = "lsm",
        delta: float = 0.0,
        polarization=0.0,
    ):
        """
        Parameters
        ----------
        forward : object
            Forward Navier solver instance.
        data : ndarray
            Measured far-field or near-field data.
        indicator_grid : ndarray, optional
            Reconstruction grid.
        method : str
            Inverse method name.
        delta : float
            Noise level.
        polarization : float or ndarray
            Fictive polarization used in the LSM right-hand side.
        """
        if indicator_grid is None:
            kp = forward.omega / np.sqrt(forward.lam + 2.0 * forward.mu)
            wavelength = 2.0 * np.pi / kp
            x = np.linspace(-DEFAULT_WINDOW * wavelength, DEFAULT_WINDOW * wavelength,
                            INDICATOR_GRID_SIZE)
            X, Y = np.meshgrid(x, x)
            indicator_grid = X + 1j * Y

        self.forward = forward
        self.data = np.asarray(data)
        self.delta = delta
        self.indicator_grid = indicator_grid
        self.method = method
        self.polarization = polarization

    def svd_decompose(self, A):
        """
        Compute the singular value decomposition of the (rescaled) data matrix.

        For plane-wave data, the P and S rows and columns are first rescaled by
        D^(1/2) A D^(-1/2) with D = diag(ks/kp, ..., 1, ...), and D^(1/2) is stored
        in ``self._Dsqrt`` so that ``lsm`` can rescale the right-hand side
        consistently. For point-force data, ``self._Dsqrt`` is set to None.

        Parameters
        ----------
        A : ndarray
            Data matrix of shape [2M, 2P] (P/S or x/y blocks).

        Returns
        -------
        U : ndarray
            Left singular vectors.
        svals : ndarray
            Singular values.
        Vh : ndarray
            Conjugate-transposed right singular vectors.
        svals_sq : ndarray
            Squared singular values.
        """
        if isinstance(self.forward.incident, NavierPlaneWave):
            kp = self.forward.omega / np.sqrt(self.forward.lam + 2.0 * self.forward.mu)
            ks = self.forward.omega / np.sqrt(self.forward.mu)

            M = np.atleast_1d(self.forward.ffp_grid).size
            D = np.r_[ks / kp * np.ones(M), np.ones(M)]

            Dsqrt = np.sqrt(D)
            Disqrt = 1.0 / Dsqrt

            A = Dsqrt[:, None] * A * Disqrt[None, :]

            self._Dsqrt = Dsqrt
        else:
            self._Dsqrt = None

        U, svals, Vh = svd(A, full_matrices=False)
        svals_sq = svals**2

        return U, svals, Vh, svals_sq

    def solve(self):
        """
        Solve the inverse problem with the selected method.

        Returns
        -------
        I : ndarray
            Indicator on the reconstruction grid.
        alpha : ndarray or None
            Regularization field (None for migration).
        """
        method = self.method.lower()

        if method == "lsm":
            I, alpha = self.lsm()

        elif method == "migration":
            I = self.migration()
            alpha = None

        else:
            raise ValueError(f"Unknown method '{self.method}'.")

        return I, alpha

    def _polarization_angle(self):
        """
        Return the fictive polarization angle.

        Returns
        -------
        float
            Polarization angle in radians.
        """
        if np.ndim(self.polarization) == 0:
            return float(self.polarization)

        p = np.asarray(self.polarization)
        return np.angle(p[0] + 1j * p[1])

    def _far_vector(self, z: complex, angles):
        """
        Assemble a P/S far-field test vector on prescribed angles (used by migration).

        Parameters
        ----------
        z : complex
            Sampling point.
        angles : ndarray
            Angles of shape [M].

        Returns
        -------
        ndarray
            Test vector of shape [2M], ordered as (P part, S part).
        """
        omega = self.forward.omega
        lam = self.forward.lam
        mu = self.forward.mu

        kp = omega / np.sqrt(lam + 2.0 * mu)
        ks = omega / np.sqrt(mu)

        angles = np.atleast_1d(angles)
        x = np.real(z)
        y = np.imag(z)
        pol = self._polarization_angle()

        cst_p = kp**2 * np.exp(1j * np.pi / 4.0) / np.sqrt(8.0 * np.pi * kp) * np.sqrt(ks)
        cst_s = ks**2 * np.exp(1j * np.pi / 4.0) / np.sqrt(8.0 * np.pi * ks) * np.sqrt(kp)

        phase_p = np.exp(-1j * kp * (x * np.cos(angles) + y * np.sin(angles)))
        phase_s = np.exp(-1j * ks * (x * np.cos(angles) + y * np.sin(angles)))

        phi_p = cst_p * phase_p * np.cos(angles - pol)
        phi_s = cst_s * phase_s * np.sin(angles - pol)

        return np.concatenate([phi_p, phi_s])

    def _near_vector(self, z: complex, points):
        """
        Assemble a Cartesian near-field test vector on prescribed points (used by migration).

        Parameters
        ----------
        z : complex
            Sampling point (location of the fictive point force).
        points : ndarray
            Sensor or source points of shape [M].

        Returns
        -------
        ndarray
            Test vector of shape [2M], ordered as (x-components, y-components).
        """
        u_inc = NavierPointForce(
            omega=self.forward.omega,
            lam=self.forward.lam,
            mu=self.forward.mu,
            location=z,
            polarization=self.polarization,
        )

        phi = u_inc.evaluate(points)

        return np.concatenate([phi[:, 0], phi[:, 1]])

    def migration(self):
        """
        Compute the migration indicator.

        Returns
        -------
        ndarray
            Migration indicator on the reconstruction grid.
        """
        A = self.data
        Z = self.indicator_grid
        X, Y = Z.real, Z.imag

        I = np.zeros(X.shape)

        if isinstance(self.forward.incident, NavierPlaneWave):
            theta_obs = np.atleast_1d(self.forward.ffp_grid)
            theta_inc = np.atleast_1d(self.forward.incident.angle)

            for iy in range(X.shape[0]):
                for ix in range(X.shape[1]):
                    z0 = X[iy, ix] + 1j * Y[iy, ix]

                    phi_obs = self._far_vector(z0, theta_obs)
                    phi_inc = self._far_vector(z0, theta_inc)

                    I[iy, ix] = np.abs(np.vdot(phi_obs, A @ phi_inc))

        elif isinstance(self.forward.incident, NavierPointForce):
            sensors = np.atleast_1d(self.forward.nfp_grid)
            sources = np.atleast_1d(self.forward.incident.location)

            for iy in range(X.shape[0]):
                for ix in range(X.shape[1]):
                    z0 = X[iy, ix] + 1j * Y[iy, ix]

                    phi_obs = self._near_vector(z0, sensors)
                    phi_src = self._near_vector(z0, sources)

                    I[iy, ix] = np.abs(np.dot(phi_obs, A.conj() @ phi_src))

        else:
            raise RuntimeError("Unknown incident field type.")

        return I

    def far_rhs(self, z: complex):
        """
        Assemble the P/S far-field LSM right-hand side.

        This is the far-field pattern of a point force at z with the fictive
        polarization, projected onto the radial (P) and tangential (S) directions.

        Parameters
        ----------
        z : complex
            Sampling point.

        Returns
        -------
        ndarray
            Right-hand side vector of shape [2M], ordered as (P part, S part).
        """
        theta = np.atleast_1d(self.forward.ffp_grid)

        if np.ndim(self.polarization) == 0:
            pol = float(self.polarization)
            p = np.array([np.cos(pol), np.sin(pol)], dtype=complex)
        else:
            p = np.asarray(self.polarization, dtype=complex)

        K = slp_kernel_far(
            self.forward.omega,
            self.forward.lam,
            self.forward.mu,
            theta,
            np.atleast_1d(z),
        )

        phi = K[:, 0, :, :] @ p

        er = np.column_stack((np.cos(theta), np.sin(theta)))
        et = np.column_stack((-np.sin(theta), np.cos(theta)))

        phi_p = np.einsum("ij,ij->i", er, phi)
        phi_s = -np.einsum("ij,ij->i", et, phi)

        return np.concatenate([phi_p, phi_s])

    def near_rhs(self, z: complex):
        """
        Assemble the Cartesian near-field LSM right-hand side.

        Parameters
        ----------
        z : complex
            Sampling point.

        Returns
        -------
        ndarray
            Right-hand side vector of shape [2M], ordered as (x-components, y-components).
        """
        sensors = np.atleast_1d(self.forward.nfp_grid)

        u_inc = NavierPointForce(
            omega=self.forward.omega,
            lam=self.forward.lam,
            mu=self.forward.mu,
            location=z,
            polarization=self.polarization,
        )

        phi = u_inc.evaluate(sensors)

        return np.concatenate([phi[:, 0], phi[:, 1]])

    def rhs(self, z: complex):
        """
        Assemble the LSM right-hand side for the current incident-field type.

        Parameters
        ----------
        z : complex
            Sampling point.

        Returns
        -------
        ndarray
            Far-field (plane waves) or near-field (point forces) right-hand side.

        Raises
        ------
        ValueError
            If the incident field is neither NavierPlaneWave nor NavierPointForce.
        """
        if isinstance(self.forward.incident, NavierPlaneWave):
            return self.far_rhs(z)

        if isinstance(self.forward.incident, NavierPointForce):
            return self.near_rhs(z)

        raise ValueError("Unsupported Navier incident field.")

    def _expected_rows(self):
        """
        Return the expected number of data rows.

        Returns
        -------
        int
            Twice the number of observation angles (plane waves) or sensors (point forces).
        """
        if isinstance(self.forward.incident, NavierPlaneWave):
            return 2 * np.atleast_1d(self.forward.ffp_grid).size

        if isinstance(self.forward.incident, NavierPointForce):
            return 2 * np.atleast_1d(self.forward.nfp_grid).size

        raise ValueError("Unsupported Navier incident field.")

    def _choose_alpha(self, svals, svals_sq, weights, delta: float):
        """
        Choose the Tikhonov parameter by the Morozov discrepancy principle.

        Parameters
        ----------
        svals : ndarray
            Singular values of the data matrix.
        svals_sq : ndarray
            Squared singular values.
        weights : ndarray
            Squared moduli of the right-hand side in the left singular basis.
        delta : float
            Noise level.

        Returns
        -------
        float
            Tikhonov parameter (0 if the root finder did not converge).
        """
        def morozov(a: float):
            """
            Morozov discrepancy function, whose root in a is the Tikhonov parameter.

            Parameters
            ----------
            a : float
                Tikhonov regularization parameter.

            Returns
            -------
            float
                sum_j weights_j (a^2 - delta^2 sigma_j^2) / (a + sigma_j^2)^2.
            """
            return np.sum(
                weights
                * (a**2 - delta**2 * svals_sq)
                / (a + svals_sq) ** 2
            )

        amin = delta * np.min(svals)
        amax = delta * np.max(svals)

        if amin == amax:
            amax = amin + 1e-14

        sol = root_scalar(
            morozov,
            bracket=[amin, amax],
            method="brenth",
        )

        return sol.root if sol.converged else 0.0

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
        A = self.data
        Z = self.indicator_grid
        X = Z.real
        Y = Z.imag
        delta = max(self.delta, DELTA_MIN)

        expected = self._expected_rows()
        if A.shape[0] != expected:
            raise ValueError(
                f"Data matrix has {A.shape[0]} rows, expected {expected}."
            )

        U, svals, Vh, svals_sq = self.svd_decompose(A)

        nx, ny = X.shape[1], X.shape[0]
        I = np.zeros((ny, nx))
        alpha_out = np.zeros((ny, nx))

        for ix in range(nx):
            for iy in range(ny):
                z0 = X[iy, ix] + 1j * Y[iy, ix]

                phi = self.rhs(z0)
                if self._Dsqrt is not None:
                    phi = self._Dsqrt * phi
                Uphi = U.conj().T @ phi
                weights = np.abs(Uphi) ** 2

                if alpha_in is None:
                    a = self._choose_alpha(svals, svals_sq, weights, delta)
                else:
                    a = delta * alpha_in[iy, ix]

                alpha_out[iy, ix] = a

                Vg = (svals / (a + svals_sq)) * Uphi
                I[iy, ix] = 1.0 / np.linalg.norm(Vg)

        return I, alpha_out

    def plot(self, I, title: str = "", colorbar: bool = False):
        """
        Plot a normalized indicator function and save it to ``images/<title>.pdf``.

        Parameters
        ----------
        I : ndarray
            Indicator values on the reconstruction grid.
        title : str
            Figure title (also used as the file name).
        colorbar : bool
            Whether to display a colorbar.
        """
        curve = self.forward.obstacle.curve
        Z = self.indicator_grid
        X = Z.real
        Y = Z.imag

        Imax = np.max(I)
        I_plot = I / Imax if Imax > 0 else I

        labelsize_ax = 16
        fontsize_title = 18
        ax_nticks = 5
        interp_method = "bilinear"

        fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=labelsize_ax)
        ax.set_xticks(np.linspace(X.min(), X.max(), ax_nticks))
        ax.set_yticks(np.linspace(Y.min(), Y.max(), ax_nticks))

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

        tvals = np.linspace(0, 2 * np.pi, 500)
        z = curve.parametrization(tvals)
        ax.plot(np.real(z), np.imag(z), "--", color="white", linewidth=2)

        if colorbar:
            from mpl_toolkits.axes_grid1 import make_axes_locatable

            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.2)

            cbar = plt.colorbar(im, cax=cax)
            cbar.set_ticks([0.0, 0.5, 1.0])
            cbar.ax.tick_params(labelsize=labelsize_ax)

        ax.set_title(title, fontsize=fontsize_title)
        plt.savefig(f"images/{title}.pdf", bbox_inches="tight")
        plt.show()
