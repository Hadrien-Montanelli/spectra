#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Forward Helmholtz scattering for a single obstacle.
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
    assemble_rhs_dirichlet,
    assemble_rhs_neumann,
    assemble_rhs_neumann_hyp,
)
from ...geometry import (
    BoundaryCondition,
    Circle,
    Obstacle,
)
from .double_layer import (
    assemble_dlp,
    assemble_dlp_far,
    assemble_dlp_near,
)
from .hyper_singular import assemble_hyp
from .incident_field import PlaneWave
from .single_layer import (
    assemble_slp,
    assemble_slp_far,
    assemble_slp_near,
)


# -------------------------
# Forward Helmholtz
# -------------------------
class ForwardHelmholtz:
    """
    Forward 2D Helmholtz scattering for a single obstacle.
    """

    def __init__(
        self,
        obstacle=None,
        wavenumber: float = 2 * np.pi,
        num_points: int | None = None,
        incident=None,
        nfp_grid=None,
        tfp_grid=None,
        ffp_grid=None,
        formulation: str = "auto",
    ):
        """
        Parameters
        ----------
        obstacle : Obstacle, optional
            Scattering obstacle.
        wavenumber : float
            Exterior wavenumber.
        num_points : int, optional
            Number of boundary discretization points.
        incident : object, optional
            Incident field.
        nfp_grid : ndarray, optional
            Near-field evaluation grid.
        tfp_grid : ndarray, optional
            Total-field plotting grid.
        ffp_grid : ndarray, optional
            Far-field observation angles.
        formulation : str
            Integral-equation formulation.

            For Dirichlet:
                "auto", "cfie", "slp", "dlp"

            For Neumann:
                "auto", "cfie", "slp"

            For penetrable:
                "auto", "slp"
        """
        if obstacle is None:
            obstacle = Obstacle(Circle(), bc="dirichlet")

        if incident is None:
            incident = PlaneWave(wavenumber=wavenumber, angle=0.0)

        if ffp_grid is None:
            ffp_grid = np.linspace(0.0, 2.0 * np.pi, DEFAULT_NUM_ANGLES, endpoint=False)

        if nfp_grid is None:
            wavelength = 2.0 * np.pi / wavenumber
            theta = np.linspace(0.0, 2.0 * np.pi, DEFAULT_NUM_ANGLES, endpoint=False)
            nfp_grid = DEFAULT_WINDOW * wavelength * np.exp(1j * theta)

        if tfp_grid is None:
            wavelength = 2.0 * np.pi / wavenumber
            x = np.linspace(-DEFAULT_WINDOW * wavelength, DEFAULT_WINDOW * wavelength,
                            DEFAULT_GRID_SIZE)
            X, Y = np.meshgrid(x, x)
            tfp_grid = (X + 1j * Y).ravel()

        self.obstacle = obstacle
        self.curve = obstacle.curve
        self.bc = obstacle.bc
        self.incident = incident
        self.wavenumber = wavenumber
        self.nfp_grid = nfp_grid
        self.tfp_grid = tfp_grid
        self.ffp_grid = ffp_grid
        self.formulation = formulation.lower()

        if num_points is None:
            L = self.curve.perimeter()
            wavelength = 2.0 * np.pi / self.wavenumber
            N = int(np.ceil(POINTS_PER_WAVELENGTH * L / wavelength))
            if N % 2 == 1:
                N += 1
            self.num_points = N
        else:
            self.num_points = num_points

        self._operator = None

    def _resolve_formulation(self) -> str:
        """
        Return the effective formulation.

        Returns
        -------
        str
            The formulation passed to the constructor, or the default for the
            boundary condition when it is "auto" ("cfie" for Dirichlet and
            Neumann, "slp" for penetrable).
        """
        if self.formulation != "auto":
            return self.formulation

        if self.bc is BoundaryCondition.DIRICHLET:
            return "cfie"

        if self.bc is BoundaryCondition.NEUMANN:
            return "cfie"

        if self.bc is BoundaryCondition.PENETRABLE:
            return "slp"

        raise RuntimeError("Unknown boundary condition.")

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

        formulation = self._resolve_formulation()
        I = np.eye(self.num_points)

        if self.bc is BoundaryCondition.DIRICHLET:
            if formulation == "cfie":
                S = assemble_slp(self.curve, self.wavenumber, self.num_points)
                D, _ = assemble_dlp(self.curve, self.wavenumber, self.num_points)
                A = 0.5 * I + D - 1j * self.wavenumber * S

            elif formulation == "slp":
                S = assemble_slp(self.curve, self.wavenumber, self.num_points)
                A = S

            elif formulation == "dlp":
                D, _ = assemble_dlp(self.curve, self.wavenumber, self.num_points)
                A = 0.5 * I + D

            else:
                raise ValueError(
                    "Dirichlet formulation must be 'auto', 'cfie', 'slp', or 'dlp'."
                )

        elif self.bc is BoundaryCondition.NEUMANN:
            if formulation == "cfie":
                A = assemble_hyp(self.curve, self.wavenumber, self.num_points)

            elif formulation == "slp":
                _, D_prime = assemble_dlp(self.curve, self.wavenumber, self.num_points)
                A = -0.5 * I + D_prime

            else:
                raise ValueError(
                    "Neumann formulation must be 'auto', 'cfie', or 'slp'."
                )

        elif self.bc is BoundaryCondition.PENETRABLE:
            if formulation != "slp":
                raise ValueError(
                    "Penetrable formulation must be 'auto' or 'slp'."
                )

            n = self.obstacle.refractive_index
            if np.isnan(n):
                raise ValueError("Penetrable obstacle must have a valid refractive_index.")

            k_ext = self.wavenumber
            k_int = self.wavenumber * np.sqrt(n)

            S_ext = assemble_slp(self.curve, k_ext, self.num_points)
            S_int = assemble_slp(self.curve, k_int, self.num_points)

            _, D_ext_prime = assemble_dlp(self.curve, k_ext, self.num_points)
            _, D_int_prime = assemble_dlp(self.curve, k_int, self.num_points)

            A = np.block([
                [S_ext, -S_int],
                [D_ext_prime - 0.5 * I, -(D_int_prime + 0.5 * I)],
            ])

        else:
            raise RuntimeError("Unknown boundary condition.")

        self._operator = A
        return A

    def assemble_rhs(self):
        """
        Assemble the right-hand side.

        Returns
        -------
        ndarray
            Right-hand side vector or block vector.
        """
        if self.bc is BoundaryCondition.DIRICHLET:
            rhs = assemble_rhs_dirichlet(
                self.curve,
                self.wavenumber,
                self.num_points,
                self.incident,
            )

        elif self.bc is BoundaryCondition.NEUMANN:
            formulation = self._resolve_formulation()

            if formulation == "cfie":
                rhs = assemble_rhs_neumann_hyp(
                    self.curve,
                    self.wavenumber,
                    self.num_points,
                    self.incident,
                )

            elif formulation == "slp":
                rhs = assemble_rhs_neumann(
                    self.curve,
                    self.wavenumber,
                    self.num_points,
                    self.incident,
                )

        elif self.bc is BoundaryCondition.PENETRABLE:
            u_inc = -assemble_rhs_dirichlet(
                self.curve,
                self.wavenumber,
                self.num_points,
                self.incident,
            )
            dudn_inc = -assemble_rhs_neumann(
                self.curve,
                self.wavenumber,
                self.num_points,
                self.incident,
            )
            rhs = np.vstack([-u_inc, -dudn_inc])

        else:
            raise RuntimeError("Unknown boundary condition.")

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
            Scattered near field.
        """
        if z is None:
            z = self.nfp_grid

        formulation = self._resolve_formulation()

        inside = self.curve.inside(z)[:, None]
        if boundary_buffer > 0.0:
            close = self.curve.near_boundary(z, boundary_buffer)[:, None]
            mask = inside | close
        else:
            mask = inside

        if self.bc is BoundaryCondition.DIRICHLET:
            if formulation == "cfie":
                S = assemble_slp_near(self.curve, self.wavenumber, self.num_points, z)
                D = assemble_dlp_near(self.curve, self.wavenumber, self.num_points, z)
                A = D - 1j * self.wavenumber * S

            elif formulation == "slp":
                A = assemble_slp_near(self.curve, self.wavenumber, self.num_points, z)

            elif formulation == "dlp":
                A = assemble_dlp_near(self.curve, self.wavenumber, self.num_points, z)

            else:
                raise ValueError("Unknown Dirichlet formulation.")

            return np.where(mask, 0.0, A @ phi)

        if self.bc is BoundaryCondition.NEUMANN:
            if formulation == "cfie":
                S = assemble_slp_near(self.curve, self.wavenumber, self.num_points, z)
                D = assemble_dlp_near(self.curve, self.wavenumber, self.num_points, z)
                A = D - 1j * self.wavenumber * S

            elif formulation == "slp":
                A = assemble_slp_near(self.curve, self.wavenumber, self.num_points, z)

            else:
                raise ValueError("Unknown Neumann formulation.")

            return np.where(mask, 0.0, A @ phi)

        if self.bc is BoundaryCondition.PENETRABLE:
            phi_ext = phi[:self.num_points]
            S_ext = assemble_slp_near(self.curve, self.wavenumber, self.num_points, z)
            return np.where(mask, 0.0, S_ext @ phi_ext)

        raise RuntimeError("Unknown boundary condition.")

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
            Total field.
        """
        if z is None:
            z = self.tfp_grid

        u_inc = self.incident.evaluate(z)

        inside = self.curve.inside(z)[:, None]
        if boundary_buffer > 0.0:
            close = self.curve.near_boundary(z, boundary_buffer)[:, None]
        else:
            close = np.zeros_like(inside, dtype=bool)

        if self.bc in (BoundaryCondition.DIRICHLET, BoundaryCondition.NEUMANN):
            u_scat = self.near_field(phi, z=z, boundary_buffer=boundary_buffer)
            mask = inside | close
            u_tot = np.where(mask, 0.0, u_scat + u_inc)

        elif self.bc is BoundaryCondition.PENETRABLE:
            phi_ext = phi[:self.num_points]
            phi_int = phi[self.num_points:]

            S_ext = assemble_slp_near(self.curve, self.wavenumber, self.num_points, z)
            u_ext = S_ext @ phi_ext

            k_int = self.wavenumber * np.sqrt(self.obstacle.refractive_index)
            S_int = assemble_slp_near(self.curve, k_int, self.num_points, z)
            u_int = S_int @ phi_int

            u_tot = np.where(
                close,
                0.0,
                np.where(inside, u_int, u_ext + u_inc),
            )

        else:
            raise RuntimeError("Unknown boundary condition.")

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
            Far-field pattern.
        """
        if theta is None:
            theta = self.ffp_grid

        formulation = self._resolve_formulation()

        if self.bc is BoundaryCondition.DIRICHLET:
            if formulation == "cfie":
                S = assemble_slp_far(self.curve, self.wavenumber, self.num_points, theta)
                D = assemble_dlp_far(self.curve, self.wavenumber, self.num_points, theta)
                A = D - 1j * self.wavenumber * S

            elif formulation == "slp":
                A = assemble_slp_far(self.curve, self.wavenumber, self.num_points, theta)

            elif formulation == "dlp":
                A = assemble_dlp_far(self.curve, self.wavenumber, self.num_points, theta)

            else:
                raise ValueError("Unknown Dirichlet formulation.")

            return A @ phi

        if self.bc is BoundaryCondition.NEUMANN:
            if formulation == "cfie":
                S = assemble_slp_far(self.curve, self.wavenumber, self.num_points, theta)
                D = assemble_dlp_far(self.curve, self.wavenumber, self.num_points, theta)
                A = D - 1j * self.wavenumber * S

            elif formulation == "slp":
                A = assemble_slp_far(self.curve, self.wavenumber, self.num_points, theta)

            else:
                raise ValueError("Unknown Neumann formulation.")

            return A @ phi

        if self.bc is BoundaryCondition.PENETRABLE:
            phi_ext = phi[:self.num_points]
            S_ext = assemble_slp_far(self.curve, self.wavenumber, self.num_points, theta)

            return S_ext @ phi_ext

        raise RuntimeError("Unknown boundary condition.")

    def plot(
        self,
        u,
        title: str = "",
        data_type: str = "abs",
        colorbar: bool = True,
    ):
        """
        Plot a field on the total-field grid and save it to ``images/<title>.pdf``.

        Parameters
        ----------
        u : ndarray
            Field values on the plotting grid.
        title : str
            Figure title.
        data_type : {"real", "imag", "abs"}
            Quantity to display.
        colorbar : bool
            Whether to display a colorbar.
        """
        Z = self.tfp_grid
        X = Z.real
        Y = Z.imag
        curve = self.curve

        m = int(np.sqrt(u.size))
        u = u.reshape(m, m)

        if data_type == "real":
            u_plot = np.real(u)
        elif data_type == "imag":
            u_plot = np.imag(u)
        elif data_type == "abs":
            u_plot = np.abs(u)
        else:
            raise ValueError(f"Unknown data_type: {data_type}")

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
