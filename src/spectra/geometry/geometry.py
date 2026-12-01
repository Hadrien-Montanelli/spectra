#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Geometric curves for 2D scattering problems.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np


# -------------------------
# Base curve
# -------------------------
class Curve:
    """
    Abstract base class for planar curves.
    """

    def parametrization(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the curve parametrization.

        Parameters
        ----------
        t : ndarray
            Parameter values.

        Returns
        -------
        ndarray
            Curve points in complex form.
        """
        raise NotImplementedError

    def derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the first derivative of the parametrization.

        Parameters
        ----------
        t : ndarray
            Parameter values.

        Returns
        -------
        ndarray
            Derivative values in complex form.
        """
        raise NotImplementedError

    def normals(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate outward unit normals.

        Parameters
        ----------
        t : ndarray
            Parameter values.

        Returns
        -------
        ndarray
            Unit normals in complex form.
        """
        dz = self.derivative(t)
        return -1j * dz / np.abs(dz)

    def inside(self, x, num_test_points: int = 400):
        """
        Test whether points lie inside the curve.

        Parameters
        ----------
        x : ndarray
            Query points, either as complex values or real 2D coordinates.
        num_test_points : int
            Number of boundary points used for the winding-number test.

        Returns
        -------
        ndarray
            Boolean array indicating whether each point is inside.
        """
        if x.ndim == 2:
            z = x[:, 0] + 1j * x[:, 1]
        else:
            z = x

        t = np.linspace(0, 2 * np.pi, num_test_points, endpoint=False)
        gamma = self.parametrization(t)
        gamma_next = np.roll(gamma, -1)

        inside = np.zeros(len(z), dtype=bool)

        for i, zi in enumerate(z):
            v1 = gamma - zi
            v2 = gamma_next - zi
            angles = np.angle(v2 / v1)
            winding = np.sum(angles) / (2 * np.pi)
            inside[i] = np.abs(winding) > 0.5

        return inside

    @property
    def rotation(self) -> complex:
        """
        Return the rotation factor exp(i * angle) about the curve center.
        """
        return np.exp(1j * getattr(self, "angle", 0.0))

    def perimeter(self, n: int = 2000) -> float:
        """
        Approximate the curve perimeter.

        Parameters
        ----------
        n : int
            Number of quadrature points.

        Returns
        -------
        float
            Approximate perimeter.
        """
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        dz = self.derivative(t)
        return np.trapz(np.abs(dz), t)


# -------------------------
# Circle
# -------------------------
class Circle(Curve):
    """
    Circle in the complex plane.
    """

    def __init__(self, radius: float = 1.0, center=0j, angle: float = 0.0):
        """
        Parameters
        ----------
        radius : float
            Circle radius.
        center : complex
            Circle center.
        angle : float
            Counterclockwise rotation angle (radians) about the center.
            Only shifts the starting point of the parametrization.
        """
        self.radius = radius
        self.center = center
        self.angle = angle

    def parametrization(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the circle parametrization.
        """
        return self.center + self.rotation * self.radius * np.exp(1j * t)

    def derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the first derivative.
        """
        return self.rotation * 1j * self.radius * np.exp(1j * t)

    def second_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the second derivative.
        """
        return -self.rotation * self.radius * np.exp(1j * t)


# -------------------------
# Ellipse
# -------------------------
class Ellipse(Curve):
    """
    Ellipse in the complex plane.
    """

    def __init__(
        self,
        a: float = 1.5,
        b: float = 1.0,
        center=0j,
        scale: float = 1.0,
        angle: float = 0.0,
    ):
        """
        Parameters
        ----------
        a : float
            Semi-axis in the x-direction (before rotation).
        b : float
            Semi-axis in the y-direction (before rotation).
        center : complex
            Ellipse center.
        scale : float
            Global scaling factor.
        angle : float
            Counterclockwise rotation angle (radians) about the center.
        """
        self.scale = scale
        self.a = a
        self.b = b
        self.center = center
        self.angle = angle

    def parametrization(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the ellipse parametrization.
        """
        z = self.a * np.cos(t) + 1j * self.b * np.sin(t)
        return self.center + self.rotation * self.scale * z

    def derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the first derivative.
        """
        dz = -self.a * np.sin(t) + 1j * self.b * np.cos(t)
        return self.rotation * self.scale * dz

    def second_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the second derivative.
        """
        ddz = -self.a * np.cos(t) - 1j * self.b * np.sin(t)
        return self.rotation * self.scale * ddz


# -------------------------
# Kite
# -------------------------
class Kite(Curve):
    """
    Kite-shaped curve in the complex plane.
    """

    def __init__(self, scale: float = 1.0, center=0j, angle: float = 0.0):
        """
        Parameters
        ----------
        scale : float
            Global scaling factor.
        center : complex
            Curve center.
        angle : float
            Counterclockwise rotation angle (radians) about the center.
        """
        self.scale = scale
        self.center = center
        self.angle = angle

    def parametrization(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the kite parametrization.
        """
        x = np.cos(t) + 0.65 * np.cos(2 * t) - 0.65
        y = 1.5 * np.sin(t)
        return self.center + self.rotation * self.scale * (x + 1j * y)

    def derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the first derivative.
        """
        dx = -np.sin(t) - 1.3 * np.sin(2 * t)
        dy = 1.5 * np.cos(t)
        return self.rotation * self.scale * (dx + 1j * dy)

    def second_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the second derivative.
        """
        ddx = -np.cos(t) - 2.6 * np.cos(2 * t)
        ddy = -1.5 * np.sin(t)
        return self.rotation * self.scale * (ddx + 1j * ddy)


# -------------------------
# Star-shaped curve (radial Fourier series)
# -------------------------
class StarShape(Curve):
    """
    Star-shaped curve z(t) = center + e^{i angle} r(t) e^{it}, with a radial Fourier series
    r(t) = scale (1 + Σ_j a_j cos(j t) + b_j sin(j t)), j = 1..len(a).
    """

    def __init__(self, a=(0.0,), b=(0.0,), scale: float = 1.0, center=0j, angle: float = 0.0):
        """
        Parameters
        ----------
        a, b : sequence of float
            Cosine and sine coefficients of the radial perturbation (orders 1, 2, ...).
        scale : float
            Mean radius.
        center : complex
            Curve center.
        angle : float
            Counterclockwise rotation angle (radians) about the center.
        """
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        if len(self.a) != len(self.b):
            raise ValueError("a and b must have the same length.")
        self.j = np.arange(1, len(self.a) + 1)
        self.scale = scale
        self.center = center
        self.angle = angle

    @classmethod
    def random(cls, rng, scale: float = 1.0, center=0j, n_modes: int = 4, amplitude: float = 0.3,
               decay: float = 1.0):
        """
        Random smooth star shape: coefficients of order j drawn with standard deviation ∝ j^(-decay),
        rescaled so that Σ_j |a_j| + |b_j| <= amplitude (< 1 keeps r(t) > 0).
        """
        j = np.arange(1, n_modes + 1)
        a, b = rng.standard_normal(n_modes) * j**-decay, rng.standard_normal(n_modes) * j**-decay
        total = np.sum(np.abs(a) + np.abs(b))
        if total > 0:
            a, b = a * amplitude / total, b * amplitude / total
        return cls(a, b, scale=scale, center=center, angle=rng.uniform(0, 2 * np.pi))

    def _radius(self, t):
        jt = np.multiply.outer(t, self.j)
        r = 1 + np.cos(jt) @ self.a + np.sin(jt) @ self.b
        dr = -np.sin(jt) @ (self.j * self.a) + np.cos(jt) @ (self.j * self.b)
        ddr = -np.cos(jt) @ (self.j**2 * self.a) - np.sin(jt) @ (self.j**2 * self.b)
        return self.scale * r, self.scale * dr, self.scale * ddr

    def parametrization(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the star-shape parametrization.
        """
        r, _, _ = self._radius(t)
        return self.center + self.rotation * r * np.exp(1j * t)

    def derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the first derivative.
        """
        r, dr, _ = self._radius(t)
        return self.rotation * (dr + 1j * r) * np.exp(1j * t)

    def second_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the second derivative.
        """
        r, dr, ddr = self._radius(t)
        return self.rotation * (ddr + 2j * dr - r) * np.exp(1j * t)
