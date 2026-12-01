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
    assemble_rhs_dirichlet,
    assemble_rhs_neumann,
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
    assemble_dlp_multi,
    assemble_dlp_far_multi,
    assemble_dlp_near_multi,
    assemble_hypersingular,
    assemble_hypersingular_multi,
)
from .incident_field import PlaneWave
from .single_layer import (
    assemble_slp,
    assemble_slp_far,
    assemble_slp_near,
    assemble_slp_multi,
    assemble_slp_far_multi,
    assemble_slp_near_multi,
)


# -------------------------
# Forward Helmholtz
# -------------------------
# Neumann obstacles use the regularized combined field representation (Bruno, Elling & Turc)
#     u^s = S_k φ + iη D_k S_{iκ} φ,   equation  (K'_k − ½ I + iη T_k S_{iκ}) φ = −∂_ν u^i,
# a second-kind equation uniquely solvable for every k > 0 (the plain single layer u^s = S_k φ fails
# when k² is an interior Dirichlet eigenvalue). T_k is the hypersingular operator (Maue's formula).
# The regularizer S_{iκ} only needs κ > 0; κ = min(k, NEUMANN_KAPPA_DIAM / diam) avoids the
# cancellation in Kress' splitting for imaginary wavenumbers (J_0(iκr) = I_0(κr) grows like e^{κr}).
#
# Impedance obstacles (∂_ν u + iλ u = 0) use the same representation, with the equation
#     (K'_k − ½ I + iη T_k S_{iκ}) φ + iλ (S_k + iη (D_k + ½ I) S_{iκ}) φ = −(∂_ν u^i + iλ u^i),
# a compact perturbation of the Neumann one (λ = 0).
#
# Penetrable obstacles use Müller's direct formulation (Kress & Roach) in the Cauchy data
# f = u|Γ, g = ∂_ν u|Γ of the total field:
#     [I − (D_e − D_i)] f + (S_e − S_i) g = u^i,     −(T_e − T_i) f + [I + (K'_e − K'_i)] g = ∂_ν u^i,
# a second-kind system uniquely solvable for every k > 0 (the indirect single-layer formulation fails
# when k² is an interior Dirichlet eigenvalue). Then u^s = D_e f − S_e g outside, u = S_i g − D_i f inside.
NEUMANN_ETA = 1.0
NEUMANN_KAPPA_DIAM = 8.0


def _neumann_kappa(curves, k):
    diam = 0.0
    for curve in curves:
        z = curve.parametrization(np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False))
        diam = max(diam, np.max(np.abs(z[:, None] - z[None, :])))
    return min(k, NEUMANN_KAPPA_DIAM / diam)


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
        """
        if obstacle is None:
            obstacle = Obstacle(Circle(), bc="dirichlet")

        if incident is None:
            incident = PlaneWave(wavenumber=wavenumber, angle=0.0)

        if ffp_grid is None:
            n_theta = 128
            ffp_grid = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)

        if nfp_grid is None:
            n_theta = 128
            r = 4.0
            wavelength = 2.0 * np.pi / wavenumber
            theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
            nfp_grid = r * wavelength * np.exp(1j * theta)

        if tfp_grid is None:
            n_x = 128
            r = 4.0
            wavelength = 2.0 * np.pi / wavenumber
            x = np.linspace(-r * wavelength, r * wavelength, n_x)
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

        if num_points is None:
            L = self.curve.perimeter()
            points_per_wavelength = 8
            wavelength = 2.0 * np.pi / self.wavenumber
            if obstacle.is_penetrable:
                wavelength /= max(1.0, abs(np.sqrt(obstacle.refractive_index)))
            N = int(np.ceil(points_per_wavelength * L / wavelength))
            if N % 2 == 1:
                N += 1
            self.num_points = N
        else:
            self.num_points = num_points

        self._operator = None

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

        I = np.eye(self.num_points)

        if self.bc is BoundaryCondition.DIRICHLET:
            S = assemble_slp(self.curve, self.wavenumber, self.num_points)
            D, _ = assemble_dlp(self.curve, self.wavenumber, self.num_points)
            A = 0.5 * I + D - 1j * self.wavenumber * S

        elif self.bc is BoundaryCondition.NEUMANN:
            _, D_prime = assemble_dlp(self.curve, self.wavenumber, self.num_points)
            T = assemble_hypersingular(self.curve, self.wavenumber, self.num_points)
            A = D_prime - 0.5 * I + 1j * NEUMANN_ETA * T @ self._neumann_regularizer()

        elif self.bc is BoundaryCondition.IMPEDANCE:
            S = assemble_slp(self.curve, self.wavenumber, self.num_points)
            D, D_prime = assemble_dlp(self.curve, self.wavenumber, self.num_points)
            T = assemble_hypersingular(self.curve, self.wavenumber, self.num_points)
            S_reg = self._neumann_regularizer()
            trace = S + 1j * NEUMANN_ETA * (D + 0.5 * I) @ S_reg                 # exterior trace of u^s
            A = D_prime - 0.5 * I + 1j * NEUMANN_ETA * T @ S_reg + 1j * self.obstacle.impedance * trace

        elif self.bc is BoundaryCondition.PENETRABLE:
            n = self.obstacle.refractive_index
            if np.isnan(n):
                raise ValueError("Penetrable obstacle must have a valid refractive_index.")

            k_ext = self.wavenumber
            k_int = self.wavenumber * np.sqrt(n)

            N = self.num_points
            S_e = assemble_slp(self.curve, k_ext, N)
            S_i = assemble_slp(self.curve, k_int, N)
            D_e, Kp_e = assemble_dlp(self.curve, k_ext, N)
            D_i, Kp_i = assemble_dlp(self.curve, k_int, N)
            T_e = assemble_hypersingular(self.curve, k_ext, N)
            T_i = assemble_hypersingular(self.curve, k_int, N)

            A = np.block([
                [I - (D_e - D_i), S_e - S_i],
                [-(T_e - T_i), I + (Kp_e - Kp_i)],
            ])

        else:
            raise RuntimeError("Unknown boundary condition.")

        self._operator = A
        return A

    def _neumann_regularizer(self):
        """Single layer S_{iκ} (imaginary wavenumber) of the Neumann representation."""
        if getattr(self, "_S_reg", None) is None:
            kappa = _neumann_kappa([self.curve], self.wavenumber)
            self._S_reg = assemble_slp(self.curve, 1j * kappa, self.num_points)
        return self._S_reg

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
            rhs = assemble_rhs_neumann(
                self.curve,
                self.wavenumber,
                self.num_points,
                self.incident,
            )

        elif self.bc is BoundaryCondition.IMPEDANCE:
            rhs = (assemble_rhs_neumann(self.curve, self.wavenumber, self.num_points, self.incident)
                   + 1j * self.obstacle.impedance
                   * assemble_rhs_dirichlet(self.curve, self.wavenumber, self.num_points, self.incident))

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
            rhs = np.concatenate([u_inc, dudn_inc], axis=0)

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

    def near_field(self, phi, z=None):
        """
        Evaluate the scattered near field.

        Parameters
        ----------
        phi : ndarray
            Boundary density.
        z : ndarray, optional
            Evaluation points.

        Returns
        -------
        ndarray
            Scattered near field.
        """
        if z is None:
            z = self.nfp_grid

        inside = self.curve.inside(z)[:, None]

        if self.bc is BoundaryCondition.DIRICHLET:
            S = assemble_slp_near(self.curve, self.wavenumber, self.num_points, z)
            D = assemble_dlp_near(self.curve, self.wavenumber, self.num_points, z)
            A = D - 1j * self.wavenumber * S
            return np.where(inside, 0.0, A @ phi)

        if self.bc in (BoundaryCondition.NEUMANN, BoundaryCondition.IMPEDANCE):
            S = assemble_slp_near(self.curve, self.wavenumber, self.num_points, z)
            D = assemble_dlp_near(self.curve, self.wavenumber, self.num_points, z)
            u = S @ phi + 1j * NEUMANN_ETA * D @ (self._neumann_regularizer() @ phi)
            return np.where(inside, 0.0, u)

        if self.bc is BoundaryCondition.PENETRABLE:
            f, g = phi[:self.num_points], phi[self.num_points:]
            S = assemble_slp_near(self.curve, self.wavenumber, self.num_points, z)
            D = assemble_dlp_near(self.curve, self.wavenumber, self.num_points, z)
            return np.where(inside, 0.0, D @ f - S @ g)

        raise RuntimeError("Unknown boundary condition.")

    def total_field(self, phi, z=None):
        """
        Evaluate the total field.

        Parameters
        ----------
        phi : ndarray
            Boundary density.
        z : ndarray, optional
            Evaluation points.

        Returns
        -------
        ndarray
            Total field.
        """
        if z is None:
            z = self.tfp_grid

        u_inc = self.incident.evaluate(z)
        inside = self.curve.inside(z)[:, None]

        if self.bc in (BoundaryCondition.DIRICHLET, BoundaryCondition.NEUMANN, BoundaryCondition.IMPEDANCE):
            u_scat = self.near_field(phi, z=z)
            u_tot = np.where(inside, 0.0, u_scat + u_inc)

        elif self.bc is BoundaryCondition.PENETRABLE:
            f, g = phi[:self.num_points], phi[self.num_points:]
            u_ext = self.near_field(phi, z=z)

            k_int = self.wavenumber * np.sqrt(self.obstacle.refractive_index)
            S_int = assemble_slp_near(self.curve, k_int, self.num_points, z)
            D_int = assemble_dlp_near(self.curve, k_int, self.num_points, z)
            u_int = S_int @ g - D_int @ f

            u_tot = np.where(inside, u_int, u_ext + u_inc)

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

        if self.bc is BoundaryCondition.DIRICHLET:
            S = assemble_slp_far(self.curve, self.wavenumber, self.num_points, theta)
            D = assemble_dlp_far(self.curve, self.wavenumber, self.num_points, theta)
            A = D - 1j * self.wavenumber * S
            return A @ phi

        if self.bc in (BoundaryCondition.NEUMANN, BoundaryCondition.IMPEDANCE):
            S = assemble_slp_far(self.curve, self.wavenumber, self.num_points, theta)
            D = assemble_dlp_far(self.curve, self.wavenumber, self.num_points, theta)
            return S @ phi + 1j * NEUMANN_ETA * D @ (self._neumann_regularizer() @ phi)

        if self.bc is BoundaryCondition.PENETRABLE:
            f, g = phi[:self.num_points], phi[self.num_points:]
            S = assemble_slp_far(self.curve, self.wavenumber, self.num_points, theta)
            D = assemble_dlp_far(self.curve, self.wavenumber, self.num_points, theta)
            return D @ f - S @ g

        raise RuntimeError("Unknown boundary condition.")
        
    
    
    def born_far_field(self, theta=None, points_per_unit=50):
        """
        Computes the Born far-field using a volumetric interior grid.
        
        Args:
            points_per_unit: Resolution factor. Higher values mean more 
                             grid points per unit length of the obstacle.
        """
        if theta is None:
            theta = self.ffp_grid
        theta = np.asarray(theta).flatten()
        
        k_ext = self.wavenumber
        k_int = k_ext * np.sqrt(self.obstacle.refractive_index)
        contrast = k_ext**2 - k_int**2
        
        # 1. Setup Directions
        inc_angles = np.asarray(self.incident.angle).flatten()
        d = np.stack([np.cos(inc_angles), np.sin(inc_angles)], axis=1) # (M, 2)
        x_hat = np.stack([np.cos(theta), np.sin(theta)], axis=1)       # (N, 2)
        
        # 2. Get Bounding Box and scale resolution
        t_all = np.linspace(0, 2*np.pi, 1000)
        pts_all = self.curve.parametrization(t_all)
        x_min, x_max = pts_all.real.min(), pts_all.real.max()
        y_min, y_max = pts_all.imag.min(), pts_all.imag.max()
        
        width = x_max - x_min
        height = y_max - y_min
        
        # Scale number of points based on physical dimensions
        nx = int(np.ceil(width * points_per_unit))
        ny = int(np.ceil(height * points_per_unit))
        
        # Ensure at least a minimum grid size to avoid empty grids
        nx, ny = max(nx, 10), max(ny, 10)
        
        # 3. Create grid
        x_lin = np.linspace(x_min, x_max, nx)
        y_lin = np.linspace(y_min, y_max, ny)
        X, Y = np.meshgrid(x_lin, y_lin)
        pts_grid = np.stack([X.ravel(), Y.ravel()], axis=1)
        
        # 4. Filter Interior points
        is_inside = self.curve.inside(pts_grid)
        interior_pts = pts_grid[is_inside]
        
        # Area element
        weight = (width / (nx - 1)) * (height / (ny - 1))
        
        # 5. Volumetric Integral
        q = k_ext * (d[:, np.newaxis, :] - x_hat[np.newaxis, :, :])
        q_dot_r = np.dot(q, interior_pts.T) 
        
        results = contrast * weight * np.sum(np.exp(1j * q_dot_r), axis=2)
        
        # Normalization
        beta = -(1 + 1j) / (4 * np.sqrt(np.pi * k_ext))
        
        return (results * beta).T
    
   

    def plot(
        self,
        u,
        title: str = "",
        data_type: str = "real",
        colorbar: bool = True,
    ):
        """
        Plot a field on the total-field grid.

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
        
        


class ForwardHelmholtzMulti:
    """
    Forward 2D Helmholtz scattering for multiple obstacles.
    Each obstacle has its own boundary condition (Dirichlet, Neumann, impedance or penetrable); obstacles
    of different natures are coupled.
    """

    def __init__(
        self,
        obstacle: list,
        wavenumber: float = 2 * np.pi,
        num_points_list: list[int] | None = None,
        incident=None,
        nfp_grid=None,
        tfp_grid=None,
        ffp_grid=None,
    ):
        
        if obstacle is None:
            obstacle = Obstacle(Circle(), bc="dirichlet")

        if incident is None:
            incident = PlaneWave(wavenumber=wavenumber, angle=0.0)

        if ffp_grid is None:
            n_theta = 128
            ffp_grid = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)

        if nfp_grid is None:
            n_theta = 128
            r = 4.0
            wavelength = 2.0 * np.pi / wavenumber
            theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
            nfp_grid = r * wavelength * np.exp(1j * theta)

        if tfp_grid is None:
            n_x = 128
            r = 4.0
            wavelength = 2.0 * np.pi / wavenumber
            x = np.linspace(-r * wavelength, r * wavelength, n_x)
            X, Y = np.meshgrid(x, x)
            tfp_grid = (X + 1j * Y).ravel()
        self.wavenumber = wavenumber
        self.obstacle = obstacle
        self.curve = [obs.curve for obs in obstacle]
        # obstacles may have different natures (Dirichlet, Neumann, penetrable); self.bc is the
        # common boundary condition when there is one, None otherwise
        bcs = {obs.bc for obs in obstacle}
        self.bc = obstacle[0].bc if len(bcs) == 1 else None
        self.incident = incident
        self.nfp_grid = nfp_grid
        self.tfp_grid = tfp_grid
        self.ffp_grid = ffp_grid

        # Discretization Logic: Calculate num_points_list immediately
        if num_points_list is None:
            self.num_points_list = []
            points_per_wavelength = 10
            wavelength = 2.0 * np.pi / self.wavenumber
            for obs, curve in zip(self.obstacle, self.curve):
                L = curve.perimeter()
                wavelength_obs = wavelength
                if obs.is_penetrable:
                    wavelength_obs /= max(1.0, abs(np.sqrt(obs.refractive_index)))
                N = int(np.ceil(points_per_wavelength * L / wavelength_obs))
                if N % 2 == 1: 
                    N += 1
                self.num_points_list.append(N)
        else:
            self.num_points_list = num_points_list

        self._operator = None

    # ------------------------------------------------------------------
    # Layout. Unknowns of obstacle j: φ_j (Dirichlet, Neumann, impedance) or the Cauchy data [f_j, g_j]
    # (penetrable). Every obstacle radiates through layer potentials with the exterior wavenumber,
    #     u^s = Σ_j (D_j a_j − S_j b_j),     a = P_a x,  b = P_b x,
    #   Dirichlet  : a_j = φ_j,          b_j = ik φ_j          (u^s = (D − ikS) φ)
    #   Neumann, impedance : a_j = iη (S_{iκ} φ)_j, b_j = −φ_j  (u^s = S φ + iη D S_{iκ} φ)
    #   penetrable : a_j = f_j,          b_j = g_j             (u^s = D f − S g)
    # Each obstacle imposes its own condition on the total exterior field, so obstacles of
    # different natures are coupled through the global (multi-obstacle) operators.
    # ------------------------------------------------------------------
    def _layout(self):
        npl = self.num_points_list
        pt_off = np.concatenate([[0], np.cumsum(npl)]).astype(int)
        sizes = [2 * N if obs.bc is BoundaryCondition.PENETRABLE else N
                 for obs, N in zip(self.obstacle, npl)]
        x_off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        return pt_off, x_off

    def _neumann_obstacles(self):
        return [j for j, obs in enumerate(self.obstacle) if obs.bc in (BoundaryCondition.NEUMANN, BoundaryCondition.IMPEDANCE)]

    def _neumann_regularizer(self):
        """Single layer S_{iκ} (imaginary wavenumber) on the union of the Neumann and impedance boundaries."""
        if getattr(self, "_S_reg", None) is None:
            idx = self._neumann_obstacles()
            curves = [self.curve[j] for j in idx]
            kappa = _neumann_kappa(curves, self.wavenumber)
            self._S_reg = assemble_slp_multi(curves, 1j * kappa, [self.num_points_list[j] for j in idx])
        return self._S_reg

    def _layer_densities(self):
        """Sparse matrices P_a, P_b with a = P_a x, b = P_b x (see above)."""
        from scipy.sparse import lil_matrix

        if getattr(self, "_P", None) is not None:
            return self._P
        pt_off, x_off = self._layout()
        Pa = lil_matrix((pt_off[-1], x_off[-1]), dtype=complex)
        Pb = lil_matrix((pt_off[-1], x_off[-1]), dtype=complex)
        k = self.wavenumber
        neu = self._neumann_obstacles()
        if neu:
            S_reg = self._neumann_regularizer()
            neu_rows = np.concatenate([np.arange(pt_off[j], pt_off[j + 1]) for j in neu])
            neu_off = np.concatenate([[0], np.cumsum([self.num_points_list[j] for j in neu])])
        for j, (obs, N) in enumerate(zip(self.obstacle, self.num_points_list)):
            r = np.arange(pt_off[j], pt_off[j + 1])
            c = np.arange(x_off[j], x_off[j] + N)
            if obs.bc is BoundaryCondition.DIRICHLET:
                Pa[r, c] = 1.0
                Pb[r, c] = 1j * k
            elif obs.bc in (BoundaryCondition.NEUMANN, BoundaryCondition.IMPEDANCE):
                Pb[r, c] = -1.0
                m = neu.index(j)
                Pa[np.ix_(neu_rows, c)] = 1j * NEUMANN_ETA * S_reg[:, neu_off[m]:neu_off[m + 1]]
            elif obs.bc is BoundaryCondition.PENETRABLE:
                Pa[r, c] = 1.0
                Pb[r, c + N] = 1.0
            else:
                raise ValueError(f"Unsupported BC: {obs.bc}")
        self._P = (Pa.tocsr(), Pb.tocsr())
        return self._P

    @staticmethod
    def _apply(M, P):
        """Dense M @ sparse P."""
        return np.asarray((P.T @ M.T).T)

    def assemble_operator(self):
        if self._operator is not None:
            return self._operator

        k = self.wavenumber
        npl = self.num_points_list
        pt_off, x_off = self._layout()
        Pa, Pb = self._layer_densities()

        S = assemble_slp_multi(self.curve, k, npl)
        D, Kp = assemble_dlp_multi(self.curve, k, npl)
        W = self._apply(D, Pa) - self._apply(S, Pb)          # principal values of the traces of u^s
        if all(obs.bc is BoundaryCondition.DIRICHLET for obs in self.obstacle):
            Z = None
        else:
            T = assemble_hypersingular_multi(self.curve, k, npl)
            Z = self._apply(T, Pa) - self._apply(Kp, Pb)      # ... and of its normal derivatives
        Pa_d, Pb_d = Pa.toarray(), Pb.toarray()

        A = np.zeros((x_off[-1], x_off[-1]), dtype=complex)
        for i, (obs, curve, N) in enumerate(zip(self.obstacle, self.curve, npl)):
            r = slice(pt_off[i], pt_off[i + 1])
            c0 = x_off[i]
            if obs.bc is BoundaryCondition.DIRICHLET:
                # exterior trace of u^s:  [D a − S b] + ½ a
                A[c0:c0 + N] = W[r] + 0.5 * Pa_d[r]
            elif obs.bc is BoundaryCondition.NEUMANN:
                # exterior normal derivative of u^s:  [T a − K' b] + ½ b
                A[c0:c0 + N] = Z[r] + 0.5 * Pb_d[r]
            elif obs.bc is BoundaryCondition.IMPEDANCE:
                # ∂_ν u^s + iλ u^s on the exterior side
                A[c0:c0 + N] = Z[r] + 0.5 * Pb_d[r] + 1j * obs.impedance * (W[r] + 0.5 * Pa_d[r])
            else:
                # Müller: f − [D a − S b] + D_i f − S_i g = u^i,  g − [T a − K' b] + T_i f − K'_i g = ∂_ν u^i
                k_int = k * np.sqrt(obs.refractive_index)
                S_i = assemble_slp(curve, k_int, N)
                D_i, Kp_i = assemble_dlp(curve, k_int, N)
                T_i = assemble_hypersingular(curve, k_int, N)
                f, g = slice(c0, c0 + N), slice(c0 + N, c0 + 2 * N)
                I = np.eye(N)
                A[f] = -W[r]
                A[g] = -Z[r]
                A[f, f] += I + D_i
                A[f, g] -= S_i
                A[g, f] += T_i
                A[g, g] += I - Kp_i

        self._operator = A
        return A

    def assemble_rhs(self):
        rhs_list = []
        for obs, curve, N in zip(self.obstacle, self.curve, self.num_points_list):
            if obs.bc is BoundaryCondition.DIRICHLET:
                rhs_list.append(assemble_rhs_dirichlet(curve, self.wavenumber, N, self.incident))
            elif obs.bc is BoundaryCondition.NEUMANN:
                rhs_list.append(assemble_rhs_neumann(curve, self.wavenumber, N, self.incident))
            elif obs.bc is BoundaryCondition.IMPEDANCE:
                rhs_list.append(assemble_rhs_neumann(curve, self.wavenumber, N, self.incident)
                                + 1j * obs.impedance * assemble_rhs_dirichlet(curve, self.wavenumber, N, self.incident))
            else:
                # Müller RHS: Cauchy data (u^i, ∂_ν u^i) (the assemble_rhs_* helpers return their negatives)
                rhs_list.append(-np.concatenate([
                    assemble_rhs_dirichlet(curve, self.wavenumber, N, self.incident),
                    assemble_rhs_neumann(curve, self.wavenumber, N, self.incident),
                ]))
        return np.concatenate(rhs_list)

    def solve(self):
        A = self.assemble_operator()
        rhs = self.assemble_rhs()
        phi = np.linalg.solve(A, rhs)
        return self.far_field(phi), self.near_field(phi), self.total_field(phi)

    def _densities(self, phi):
        if phi.ndim == 1:
            phi = phi[:, np.newaxis]
        Pa, Pb = self._layer_densities()
        return Pa @ phi, Pb @ phi

    def near_field(self, phi, z=None):
        if z is None:
            z = self.nfp_grid
        a, b = self._densities(phi)
        D = assemble_dlp_near_multi(self.curve, self.wavenumber, self.num_points_list, z)
        S = assemble_slp_near_multi(self.curve, self.wavenumber, self.num_points_list, z)
        u_scat = D @ a - S @ b

        is_inside_any = np.zeros(z.size, dtype=bool)
        for curve in self.curve:
            is_inside_any |= curve.inside(z)
        return np.where(is_inside_any[:, np.newaxis], 0.0, u_scat)

    def total_field(self, phi, z=None):
        """
        Evaluate total field. For Dirichlet/Neumann/impedance, the field is zero inside.
        For Penetrable, the field is the interior solution.
        """
        if z is None:
            z = self.tfp_grid
        if phi.ndim == 1:
            phi = phi[:, np.newaxis]

        u_tot = self.incident.evaluate(z) + self.near_field(phi, z=z)

        _, x_off = self._layout()
        for i, (obs, curve, N) in enumerate(zip(self.obstacle, self.curve, self.num_points_list)):
            inside = curve.inside(z)[:, np.newaxis]
            if obs.bc is BoundaryCondition.PENETRABLE:
                f = phi[x_off[i]:x_off[i] + N, :]
                g = phi[x_off[i] + N:x_off[i] + 2 * N, :]
                k_int = self.wavenumber * np.sqrt(obs.refractive_index)
                S_int = assemble_slp_near(curve, k_int, N, z)
                D_int = assemble_dlp_near(curve, k_int, N, z)
                u_tot = np.where(inside, S_int @ g - D_int @ f, u_tot)
            else:
                u_tot = np.where(inside, 0.0 + 0.0j, u_tot)

        return u_tot

    def far_field(self, phi, theta=None):
        if theta is None:
            theta = self.ffp_grid
        a, b = self._densities(phi)
        D_f = assemble_dlp_far_multi(self.curve, self.wavenumber, self.num_points_list, theta)
        S_f = assemble_slp_far_multi(self.curve, self.wavenumber, self.num_points_list, theta)
        return D_f @ a - S_f @ b

    def born_far_field(self, theta=None, points_per_unit=50):
      """
      Computes the Born far-field using a volumetric interior grid for multiple obstacles,
      returning the sum of the Born far fields from all obstacles.
      
      Args:
          points_per_unit: Resolution factor. Higher values mean more 
                             grid points per unit length of the obstacle.
      """
      if theta is None:
          theta = self.ffp_grid
      theta = np.asarray(theta).flatten()
      
      k_ext = self.wavenumber
      
      # 1. Setup Directions
      inc_angles = np.asarray(self.incident.angle).flatten()
      d = np.stack([np.cos(inc_angles), np.sin(inc_angles)], axis=1) # (M_inc, 2)
      x_hat = np.stack([np.cos(theta), np.sin(theta)], axis=1)       # (N_theta, 2)
      
      # Normalization constant for the far-field
      beta = -(1 + 1j) / (4 * np.sqrt(np.pi * k_ext))
      
      # Precompute q vectors: shape (M_inc, N_theta, 2)
      q = k_ext * (d[:, np.newaxis, :] - x_hat[np.newaxis, :, :])
      
      total_results = 0.0
      
      # Loop over each obstacle and curve pair in the lists
      for obs, curve in zip(self.obstacle, self.curve):
          if not obs.is_penetrable:
              continue
          k_int = k_ext * np.sqrt(obs.refractive_index)
          contrast = k_ext**2 - k_int**2
          
          # 2. Get Bounding Box for the current obstacle
          t_all = np.linspace(0, 2*np.pi, 1000)
          pts_all = curve.parametrization(t_all)
          x_min, x_max = pts_all.real.min(), pts_all.real.max()
          y_min, y_max = pts_all.imag.min(), pts_all.imag.max()
          
          width = x_max - x_min
          height = y_max - y_min
          
          # Scale number of points based on physical dimensions
          nx = int(np.ceil(width * points_per_unit))
          ny = int(np.ceil(height * points_per_unit))
          
          # Ensure at least a minimum grid size to avoid empty grids
          nx, ny = max(nx, 10), max(ny, 10)
          
          # 3. Create grid for this obstacle
          x_lin = np.linspace(x_min, x_max, nx)
          y_lin = np.linspace(y_min, y_max, ny)
          X, Y = np.meshgrid(x_lin, y_lin)
          pts_grid = np.stack([X.ravel(), Y.ravel()], axis=1)
          
          # 4. Filter Interior points
          is_inside = curve.inside(pts_grid)
          interior_pts = pts_grid[is_inside]
          
          if interior_pts.size == 0:
              continue
              
          # Area element for this grid
          weight = (width / (nx - 1)) * (height / (ny - 1))
          
          # 5. Volumetric Integral for this obstacle
          # q_dot_r shape: (M_inc, N_theta, N_interior_pts)
          q_dot_r = np.dot(q, interior_pts.T) 
          
          obstacle_result = contrast * weight * np.sum(np.exp(1j * q_dot_r), axis=2)
          
          # Accumulate the result
          total_results += obstacle_result
          
      return (total_results * beta).T

    def plot(
        self,
        u,
        title: str = "Acoustic Scattering",
        data_type: str = "real",
        colorbar: bool = True,
        save_path: str = None
    ):
        """
        Plots the field (Total, Near, or Far) on a 2D Cartesian grid.
        
        Parameters:
        -----------
        u : np.ndarray
            The field values (complex).
        title : str
            Title of the plot.
        data_type : str
            "real", "imag", or "abs".
        colorbar : bool
            Whether to display the color scale.
        save_path : str
            Optional file path to save the PDF/PNG.
        """
        # 1. Coordinate Recovery
        # Assumes tfp_grid was created via meshgrid and flattened
        z = self.tfp_grid
        x_coords = z.real
        y_coords = z.imag
        
        # Determine grid resolution (assumes square grid)
        n_grid = int(np.sqrt(len(u)))
        u_reshaped = u.reshape(n_grid, n_grid)

        # 2. Extract specific field component
        if data_type == "real":
            u_plot = np.real(u_reshaped)
            cmap = "seismic"
        elif data_type == "imag":
            u_plot = np.imag(u_reshaped)
            cmap = "seismic"
        elif data_type == "abs":
            u_plot = np.abs(u_reshaped)
            cmap = "viridis"
        else:
            raise ValueError("data_type must be 'real', 'imag', or 'abs'")

        # 3. Setup Figure
        fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
        ax.set_aspect("equal")
        
        # Determine limits for symmetric colorbar in wave physics
        vlimit = np.max(np.abs(u_plot))
        vmin = -vlimit if data_type != "abs" else 0
        vmax = vlimit

        # 4. Render Field
        extent = [x_coords.min(), x_coords.max(), y_coords.min(), y_coords.max()]
        im = ax.imshow(
            u_plot,
            extent=extent,
            cmap=cmap,
            origin="lower",
            vmin=vmin,
            vmax=vmax,
            interpolation="bilinear"
        )

        # 5. Overlay Obstacle Boundaries
        # We plot the boundary of every obstacle in the simulation
        t_vals = np.linspace(0, 2 * np.pi, 200)
        for curve in self.curve:
            z_boundary = curve.parametrization(t_vals)
            ax.plot(z_boundary.real, z_boundary.imag, color="black", linewidth=2.0)

        # 6. Formatting and Labels
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(r"$x$", fontsize=12)
        ax.set_ylabel(r"$y$", fontsize=12)
        
        if colorbar:
            from mpl_toolkits.axes_grid1 import make_axes_locatable
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.1)
            plt.colorbar(im, cax=cax)

        plt.tight_layout()

        # 7. Persistence
        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
        
        plt.show()