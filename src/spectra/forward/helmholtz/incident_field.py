#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Incident fields for Helmholtz scattering problems.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
from scipy.special import hankel1


# -------------------------
# Base incident field
# -------------------------
class IncidentField:
    """
    Abstract base class for incident fields.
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
            Near-field values.
        """
        z = np.atleast_1d(z).astype(complex)
        u = self.evaluate(z)
        return u


# -------------------------
# Plane wave
# -------------------------
class PlaneWave(IncidentField):
    """
    Plane-wave incident field.
    """

    def __init__(self, wavenumber: float = 2 * np.pi, angle=0.0):
        """
        Parameters
        ----------
        wavenumber : float
            Wavenumber.
        angle : float or ndarray
            Propagation angle.
        """
        self.wavenumber = wavenumber
        self.angle = angle

        # Directions of shape [2, M]; a scalar angle gives M = 1, so that
        # field values always have shape [N, M] (as for PointSource).
        angles = np.atleast_1d(angle)
        self.direction = np.array([np.cos(angles), np.sin(angles)])

    def evaluate(self, points):
        """
        Evaluate the plane wave.

        Parameters
        ----------
        points : ndarray
            Evaluation points in complex form.

        Returns
        -------
        ndarray
            Field values of shape [N, M].
        """
        points = np.atleast_1d(points)
        x = np.column_stack((points.real, points.imag))
        return np.exp(1j * self.wavenumber * (x @ self.direction))

    def normal_derivative(self, z, n):
        """
        Evaluate the normal derivative of the plane wave.

        Parameters
        ----------
        z : ndarray
            Boundary points in complex form.
        n : ndarray
            Unit normals in complex form.

        Returns
        -------
        ndarray
            Normal derivative values of shape [N, M].
        """
        z = np.atleast_1d(z)
        n = np.atleast_1d(n)
        x = np.column_stack((z.real, z.imag))
        n_vec = np.column_stack((n.real, n.imag))

        phase = np.exp(1j * self.wavenumber * (x @ self.direction))
        dudn = 1j * self.wavenumber * (n_vec @ self.direction) * phase

        return dudn


# -------------------------
# Point source
# -------------------------
class PointSource(IncidentField):
    """
    Point-source incident field.
    """

    def __init__(self, wavenumber: float = 2 * np.pi, location=0.0 + 0.0j):
        """
        Parameters
        ----------
        wavenumber : float
            Wavenumber.
        location : complex or ndarray
            Source location(s).
        """
        self.wavenumber = wavenumber
        self.location = np.atleast_1d(location).astype(complex)

    def evaluate(self, z):
        """
        Evaluate the point-source field.

        Parameters
        ----------
        z : ndarray
            Evaluation points in complex form.

        Returns
        -------
        ndarray
            Field values of shape [N, M].
        """
        z = np.atleast_1d(z).astype(complex)

        diff = z[:, None] - self.location[None, :]
        r = np.abs(diff)

        return 0.25j * hankel1(0, self.wavenumber * r)

    def normal_derivative(self, z, n):
        """
        Evaluate the normal derivative of the point-source field.

        Parameters
        ----------
        z : ndarray
            Boundary points in complex form.
        n : ndarray
            Unit normals in complex form.

        Returns
        -------
        ndarray
            Normal derivative values of shape [N, M].
        """
        k = self.wavenumber

        z = np.atleast_1d(z).astype(complex)
        n = np.atleast_1d(n).astype(complex)

        diff = z[:, None] - self.location[None, :]
        r = np.abs(diff)

        dot = (
            diff.real * n.real[:, None]
            + diff.imag * n.imag[:, None]
        )

        dudn = -(1j * k / 4.0) * hankel1(1, k * r) * (dot / r)

        return dudn
