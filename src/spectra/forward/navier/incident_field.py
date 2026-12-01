#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Incident fields for Navier scattering problems.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np


# -------------------------
# Base incident field
# -------------------------
class IncidentField:
    """
    Abstract base class for incident elastic fields.
    """

    def evaluate(self, points):
        """
        Evaluate the incident field.

        Parameters
        ----------
        points : ndarray
            Evaluation points in complex form.

        Returns
        -------
        ndarray
            Incident field values.
        """
        raise NotImplementedError

    def near_field(self, z):
        """
        Evaluate the incident near field.

        Parameters
        ----------
        z : ndarray
            Evaluation points in complex form.

        Returns
        -------
        ndarray
            Field values of shape [N, 2] or [N, 2, M].
        """
        z = np.atleast_1d(z).astype(complex)
        u = self.evaluate(z)

        return u


# -------------------------
# Plane wave
# -------------------------
class NavierPlaneWave(IncidentField):
    """
    Navier plane-wave incident field.

    Supports compressional ("p") and shear ("s") plane waves.
    """

    def __init__(
        self,
        omega: float = 2 * np.pi,
        lam: float = 2.0,
        mu: float = 1.0,
        angle=0.0,
        wave_type: str = "p",
    ):
        """
        Parameters
        ----------
        omega : float
            Angular frequency.
        lam : float
            First Lamé parameter.
        mu : float
            Second Lamé parameter.
        angle : float or ndarray
            Propagation angle.
        wave_type : {"p", "s"}
            Incident wave type.
        """
        self.omega = omega
        self.lam = lam
        self.mu = mu
        self.angle = np.asarray(angle)
        self.wave_type = wave_type.lower()

        if self.wave_type == "p":
            self.wavenumber = omega / np.sqrt(lam + 2.0 * mu)
        elif self.wave_type == "s":
            self.wavenumber = omega / np.sqrt(mu)
        else:
            raise ValueError("wave_type must be 'p' or 's'.")

        self.direction = np.column_stack((
            np.cos(np.atleast_1d(self.angle)),
            np.sin(np.atleast_1d(self.angle)),
        ))

        self.polarization = self._polarization()

    def _polarization(self):
        """
        Return the polarization vectors.

        Returns
        -------
        ndarray
            Polarization vectors of shape [M, 2]: the propagation direction for
            P waves, its 90-degree rotation for S waves.
        """
        angle = np.atleast_1d(self.angle)

        if self.wave_type == "p":
            return np.column_stack((np.cos(angle), np.sin(angle)))

        if self.wave_type == "s":
            return np.column_stack((-np.sin(angle), np.cos(angle)))

        raise ValueError("wave_type must be 'p' or 's'.")

    def evaluate(self, points):
        """
        Evaluate the Navier plane wave.

        Parameters
        ----------
        points : ndarray
            Evaluation points in complex form.

        Returns
        -------
        ndarray
            Field values of shape [N, 2] or [N, 2, M].
        """
        points = np.atleast_1d(points).astype(complex)
        x = np.column_stack((points.real, points.imag))

        phase = np.exp(1j * self.wavenumber * (x @ self.direction.T))

        u = phase[:, None, :] * self.polarization.T[None, :, :]

        if u.shape[2] == 1:
            return u[:, :, 0]

        return u


# -------------------------
# Point force
# -------------------------
class NavierPointForce(IncidentField):
    """
    Navier point-force incident field.

    The incident field is

        u(x) = Gamma(x, y) p,

    where Gamma is the Navier Green tensor, y is the source location,
    and p is the force/polarization vector.
    """

    def __init__(
        self,
        omega: float = 2 * np.pi,
        lam: float = 2.0,
        mu: float = 1.0,
        location=0.0 + 0.0j,
        polarization=None,
    ):
        """
        Parameters
        ----------
        omega : float
            Angular frequency.
        lam : float
            First Lamé parameter.
        mu : float
            Second Lamé parameter.
        location : complex or ndarray
            Source location(s).
        polarization : float or ndarray, optional
            Force direction. If a scalar is given, it is interpreted as an angle.
            Default is the horizontal direction.
        """
        self.omega = omega
        self.lam = lam
        self.mu = mu
        self.location = np.atleast_1d(location).astype(complex)

        if polarization is None:
            polarization = np.array([1.0, 0.0], dtype=complex)

        elif np.ndim(polarization) == 0:
            alpha = float(polarization)
            polarization = np.array([np.cos(alpha), np.sin(alpha)], dtype=complex)

        self.polarization = np.asarray(polarization, dtype=complex)

        if self.polarization.shape != (2,):
            raise ValueError("polarization must be a scalar angle or a vector of shape [2].")

    def evaluate(self, points):
        """
        Evaluate the Navier point-force field.

        Parameters
        ----------
        points : ndarray
            Evaluation points in complex form.

        Returns
        -------
        ndarray
            Field values of shape [N, 2] or [N, 2, M].
        """
        from .kernels import slp_kernel

        points = np.atleast_1d(points).astype(complex)

        K = slp_kernel(
            self.omega,
            self.lam,
            self.mu,
            points,
            self.location,
        )

        u = np.einsum("nmij,j->nmi", K, self.polarization)

        if u.shape[1] == 1:
            return u[:, 0, :]

        return np.moveaxis(u, 1, 2)
