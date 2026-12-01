#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Forward Navier scattering for a single obstacle.
"""

# -------------------------
# Third-party imports
# -------------------------
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

# -------------------------
# Local imports
# -------------------------
from ...core import (
    DEFAULT_GRID_SIZE,
    DEFAULT_NUM_ANGLES,
    DEFAULT_WINDOW,
    POINTS_PER_WAVELENGTH,
)
from ...geometry import (
    BoundaryCondition,
    Circle,
    Obstacle,
)
from .incident_field import NavierPlaneWave
from .single_layer import (
    assemble_slp,
    assemble_slp_far,
    assemble_slp_near,
)
from .double_layer import (
    assemble_dlp,
    assemble_dlp_far,
    assemble_dlp_near,
)


# -------------------------
# Forward Navier
# -------------------------
class ForwardNavier:
    """
    Forward 2D Navier scattering for a single obstacle.

    Currently implemented:
    - Dirichlet boundary condition
    - single- and double-layer potential formulations
    """

    def __init__(
        self,
        obstacle=None,
        omega: float = 2 * np.pi,
        lam: float = 2.0,
        mu: float = 1.0,
        num_points: int | None = None,
        incident=None,
        nfp_grid=None,
        tfp_grid=None,
        ffp_grid=None,
        formulation: str = "slp",
    ):
        """
        Parameters
        ----------
        obstacle : Obstacle, optional
            Scattering obstacle.
        omega : float
            Angular frequency.
        lam : float
            First Lamé parameter.
        mu : float
            Second Lamé parameter.
        num_points : int, optional
            Number of boundary discretization points.
        incident : object, optional
            Incident elastic field.
        nfp_grid : ndarray, optional
            Near-field evaluation grid.
        tfp_grid : ndarray, optional
            Total-field plotting grid.
        ffp_grid : ndarray, optional
            Far-field observation angles.
        formulation : {"slp", "dlp"}
            Integral-equation formulation.
        """
        if obstacle is None:
            obstacle = Obstacle(Circle(), bc="dirichlet")

        if obstacle.bc is not BoundaryCondition.DIRICHLET:
            raise NotImplementedError("ForwardNavier currently supports only Dirichlet BC.")

        formulation = formulation.lower()
        if formulation not in {"slp", "dlp"}:
            raise ValueError("formulation must be 'slp' or 'dlp'.")

        if incident is None:
            incident = NavierPlaneWave(
                omega=omega,
                lam=lam,
                mu=mu,
                angle=0.0,
                wave_type="p",
            )

        if ffp_grid is None:
            ffp_grid = np.linspace(0.0, 2.0 * np.pi, DEFAULT_NUM_ANGLES, endpoint=False)

        if nfp_grid is None:
            wavelength = 2.0 * np.pi / self._compressional_wavenumber(omega, lam, mu)
            theta = np.linspace(0.0, 2.0 * np.pi, DEFAULT_NUM_ANGLES, endpoint=False)
            nfp_grid = DEFAULT_WINDOW * wavelength * np.exp(1j * theta)

        if tfp_grid is None:
            wavelength = 2.0 * np.pi / self._compressional_wavenumber(omega, lam, mu)
            x = np.linspace(-DEFAULT_WINDOW * wavelength, DEFAULT_WINDOW * wavelength,
                            DEFAULT_GRID_SIZE)
            X, Y = np.meshgrid(x, x)
            tfp_grid = (X + 1j * Y).ravel()

        self.obstacle = obstacle
        self.curve = obstacle.curve
        self.bc = obstacle.bc
        self.incident = incident
        self.omega = omega
        self.lam = lam
        self.mu = mu
        self.nfp_grid = nfp_grid
        self.tfp_grid = tfp_grid
        self.ffp_grid = ffp_grid
        self.formulation = formulation

        if num_points is None:
            L = self.curve.perimeter()
            # Resolve the shortest elastic wavelength, namely the
            # shear wavelength, because ks > kp for strongly elliptic media.
            wavelength = 2.0 * np.pi / self._shear_wavenumber(omega, mu)
            N = int(np.ceil(POINTS_PER_WAVELENGTH * L / wavelength))
            if N % 2 == 1:
                N += 1
            self.num_points = N
        else:
            self.num_points = num_points

        self._operator = None

    @staticmethod
    def _compressional_wavenumber(omega: float, lam: float, mu: float) -> float:
        """
        Return the compressional wavenumber (unit density).

        Parameters
        ----------
        omega : float
            Angular frequency.
        lam : float
            First Lamé parameter.
        mu : float
            Second Lamé parameter.

        Returns
        -------
        float
            kp = omega / sqrt(lam + 2 mu).
        """
        return omega / np.sqrt(lam + 2.0 * mu)

    @staticmethod
    def _shear_wavenumber(omega: float, mu: float) -> float:
        """
        Return the shear wavenumber (unit density).

        Parameters
        ----------
        omega : float
            Angular frequency.
        mu : float
            Second Lamé parameter.

        Returns
        -------
        float
            ks = omega / sqrt(mu).
        """
        return omega / np.sqrt(mu)

    @staticmethod
    def _reshape_vector_field(u, m: int):
        """
        Reshape a flattened vector field.

        Parameters
        ----------
        u : ndarray
            Array of shape [2m] or [2m, P].
        m : int
            Number of evaluation points.

        Returns
        -------
        ndarray
            Vector field of shape [m, 2] or [m, 2, P].
        """
        if u.ndim == 1:
            return u.reshape(m, 2, order="F")

        p = u.shape[1]
        u = u.reshape(m, 2, p, order="F")

        if p == 1:
            return u[:, :, 0]

        return u

    @staticmethod
    def _match_incident_shape(u_inc, u_scat):
        """
        Match the incident-field shape to the scattered-field shape.

        Parameters
        ----------
        u_inc : ndarray
            Incident field of shape [M, 2] or [M, 2, P].
        u_scat : ndarray
            Scattered field of shape [M, 2] or [M, 2, P].

        Returns
        -------
        ndarray
            Incident field broadcastable against u_scat.
        """
        if u_scat.ndim == 3 and u_inc.ndim == 2:
            return u_inc[:, :, None]

        if u_scat.ndim == 2 and u_inc.ndim == 3 and u_inc.shape[2] == 1:
            return u_inc[:, :, 0]

        return u_inc

    def assemble_operator(self):
        """
        Assemble the boundary integral operator.

        Returns
        -------
        ndarray
            Boundary operator matrix.
        """
        if self._operator is not None:
            return self._operator

        if self.formulation == "slp":
            A = assemble_slp(
                self.curve,
                self.omega,
                self.lam,
                self.mu,
                self.num_points,
            )
        else:
            # assemble_dlp returns the principal-value operator D.
            # For exterior Dirichlet scattering, gamma^+ D = 1/2 I + D.
            A = assemble_dlp(
                self.curve,
                self.omega,
                self.lam,
                self.mu,
                self.num_points,
            )
            A = A + 0.5 * np.eye(2 * self.num_points, dtype=complex)

        self._operator = A
        return A

    def assemble_rhs(self):
        """
        Assemble the Dirichlet right-hand side.

        Returns
        -------
        ndarray
            Right-hand side matrix of shape [2N, P].
        """
        t = np.linspace(0.0, 2.0 * np.pi, self.num_points, endpoint=False)
        pts = self.curve.parametrization(t)

        u_inc = self.incident.evaluate(pts)
        rhs = -u_inc.reshape(2 * self.num_points, -1, order="F")

        return rhs

    def solve(self):
        """
        Solve the forward scattering problem.

        Returns
        -------
        tuple
            Far field, near field, and total field.
        """
        A = self.assemble_operator()
        rhs = self.assemble_rhs()
        phi = np.linalg.solve(A, rhs)

        far_field = self.far_field(phi)
        near_field = self.near_field(phi)
        total_field = self.total_field(phi)

        return far_field, near_field, total_field

    def near_field(self, phi, z=None, boundary_buffer: float = 1e-2):
        """
        Evaluate the scattered near field.

        Parameters
        ----------
        phi : ndarray
            Boundary density.
        z : ndarray, optional
            Evaluation points.
        boundary_buffer : float
            Distance from the boundary where values are masked.

        Returns
        -------
        ndarray
            Scattered near field of shape [M, 2] or [M, 2, P].
        """
        if z is None:
            z = self.nfp_grid

        if self.formulation == "slp":
            potential = assemble_slp_near(
                self.curve,
                self.omega,
                self.lam,
                self.mu,
                self.num_points,
                z,
            )
        else:
            potential = assemble_dlp_near(
                self.curve,
                self.omega,
                self.lam,
                self.mu,
                self.num_points,
                z,
            )

        u_scat = potential @ phi
        u_scat = self._reshape_vector_field(u_scat, len(z))

        if u_scat.ndim == 2:
            inside = self.curve.inside(z)[:, None]
            if boundary_buffer > 0.0:
                close = self.curve.near_boundary(z, boundary_buffer)[:, None]
                mask = inside | close
            else:
                mask = inside

        else:
            inside = self.curve.inside(z)[:, None, None]
            if boundary_buffer > 0.0:
                close = self.curve.near_boundary(z, boundary_buffer)[:, None, None]
                mask = inside | close
            else:
                mask = inside

        return np.where(mask, 0.0, u_scat)

    def total_field(self, phi, z=None, boundary_buffer: float = 1e-2):
        """
        Evaluate the total field.

        Parameters
        ----------
        phi : ndarray
            Boundary density.
        z : ndarray, optional
            Evaluation points.
        boundary_buffer : float
            Distance from the boundary where values are masked.

        Returns
        -------
        ndarray
            Total field of shape [M, 2] or [M, 2, P].
        """
        if z is None:
            z = self.tfp_grid

        u_inc = self.incident.evaluate(z)
        u_scat = self.near_field(phi, z=z, boundary_buffer=boundary_buffer)
        u_inc = self._match_incident_shape(u_inc, u_scat)

        if u_scat.ndim == 2:
            inside = self.curve.inside(z)[:, None]
            if boundary_buffer > 0.0:
                close = self.curve.near_boundary(z, boundary_buffer)[:, None]
                mask = inside | close
            else:
                mask = inside

        else:
            inside = self.curve.inside(z)[:, None, None]
            if boundary_buffer > 0.0:
                close = self.curve.near_boundary(z, boundary_buffer)[:, None, None]
                mask = inside | close
            else:
                mask = inside

        u_tot = np.where(mask, 0.0, u_scat + u_inc)

        return u_tot

    def far_field(self, phi, theta=None):
        """
        Evaluate the far field.

        Parameters
        ----------
        phi : ndarray
            Boundary density.
        theta : ndarray, optional
            Observation angles.

        Returns
        -------
        ndarray
            Far-field pattern of shape [M, 2] or [M, 2, P].
        """
        if theta is None:
            theta = self.ffp_grid

        if self.formulation == "slp":
            potential_far = assemble_slp_far(
                self.curve,
                self.omega,
                self.lam,
                self.mu,
                self.num_points,
                theta,
            )
        else:
            potential_far = assemble_dlp_far(
                self.curve,
                self.omega,
                self.lam,
                self.mu,
                self.num_points,
                theta,
            )

        u_far = potential_far @ phi
        u_far = self._reshape_vector_field(u_far, len(theta))

        return u_far

    def plot(
        self,
        u,
        title: str = "",
        data_type: str = "norm",
        colorbar: bool = True,
    ):
        """
        Plot a vector field on the total-field grid and save it to ``images/<title>.pdf``.

        Parameters
        ----------
        u : ndarray
            Field values on the plotting grid.
        title : str
            Figure title.
        data_type : {"norm", "x", "y", "real_x", "real_y", "abs_x", "abs_y"}
            Quantity to display.
        colorbar : bool
            Whether to display a colorbar.
        """
        Z = self.tfp_grid
        X = Z.real
        Y = Z.imag
        curve = self.curve

        if u.ndim == 3:
            u = u[:, :, 0]

        m = int(np.sqrt(Z.size))
        u = u.reshape(m * m, 2)

        if data_type == "norm":
            u_plot = np.linalg.norm(u, axis=1)
        elif data_type in ("x", "real_x"):
            u_plot = np.real(u[:, 0])
        elif data_type in ("y", "real_y"):
            u_plot = np.real(u[:, 1])
        elif data_type == "abs_x":
            u_plot = np.abs(u[:, 0])
        elif data_type == "abs_y":
            u_plot = np.abs(u[:, 1])
        else:
            raise ValueError(f"Unknown data_type: {data_type}")

        u_plot = u_plot.reshape(m, m)

        labelsize_ax = 16
        fontsize_title = 18
        ax_nticks = 5
        interp_method = "bilinear"

        fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=labelsize_ax)
        ax.set_xticks(np.linspace(X.min(), X.max(), ax_nticks))
        ax.set_yticks(np.linspace(Y.min(), Y.max(), ax_nticks))

        vmax = float(np.max(u_plot))
        vmin = float(np.min(u_plot))

        im = ax.imshow(
            u_plot,
            extent=[X.min(), X.max(), Y.min(), Y.max()],
            cmap="seismic",
            interpolation=interp_method,
            origin="lower",
            aspect="equal",
            vmin=vmin,
            vmax=vmax,
        )

        tvals = np.linspace(0.0, 2.0 * np.pi, 500)
        z = curve.parametrization(tvals)
        ax.plot(np.real(z), np.imag(z), "-", color="black", linewidth=3)

        if colorbar:
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.2)
            cbar = plt.colorbar(im, cax=cax)
            cbar.ax.tick_params(labelsize=labelsize_ax)

        ax.set_title(title, fontsize=fontsize_title)
        plt.savefig(f"images/{title}.pdf", bbox_inches="tight")
        plt.show()
