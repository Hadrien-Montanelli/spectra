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

    def second_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the second derivative of the parametrization.

        Required by the double-layer and hypersingular operators.

        Parameters
        ----------
        t : ndarray
            Parameter values.

        Returns
        -------
        ndarray
            Second-derivative values in complex form.
        """
        raise NotImplementedError

    def third_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the third derivative of the parametrization.

        Required by the hypersingular operator.

        Parameters
        ----------
        t : ndarray
            Parameter values.

        Returns
        -------
        ndarray
            Third-derivative values in complex form.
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

    def near_boundary(self, x, distance: float, num_test_points: int = 400):
        """
        Test whether points lie close to the curve.

        Parameters
        ----------
        x : ndarray
            Query points, either as complex values or real 2D coordinates.
        distance : float
            Distance threshold from the curve.
        num_test_points : int
            Number of boundary points used for the distance test.

        Returns
        -------
        ndarray
            Boolean array indicating whether each point is close to the curve.
        """
        if x.ndim == 2:
            z = x[:, 0] + 1j * x[:, 1]
        else:
            z = x

        t = np.linspace(0, 2 * np.pi, num_test_points, endpoint=False)
        gamma = self.parametrization(t)

        close = np.zeros(len(z), dtype=bool)

        for i, zi in enumerate(z):
            dist = np.min(np.abs(gamma - zi))
            close[i] = dist < distance

        return close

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
        # Periodic trapezoidal rule (spectrally accurate for smooth closed curves).
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        h = 2 * np.pi / n
        dz = self.derivative(t)
        return h * np.sum(np.abs(dz))


# -------------------------
# Circle
# -------------------------
class Circle(Curve):
    """
    Circle in the complex plane.
    """

    def __init__(self, radius: float = 1.0, center: complex = 0j):
        """
        Parameters
        ----------
        radius : float
            Circle radius.
        center : complex
            Circle center.
        """
        self.radius = radius
        self.center = center

    def parametrization(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the parametrization z(t) of the circle.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        return self.center + self.radius * np.exp(1j * t)

    def derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the first derivative z'(t) of the circle.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        return 1j * self.radius * np.exp(1j * t)

    def second_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the second derivative z''(t) of the circle.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        return -self.radius * np.exp(1j * t)

    def third_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the third derivative z'''(t) of the circle.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        return -1j * self.radius * np.exp(1j * t)


# -------------------------
# Ellipse
# -------------------------
class Ellipse(Curve):
    """
    Ellipse in the complex plane.
    """

    def __init__(self, a: float = 1.5, b: float = 1.0, center: complex = 0j, scale: float = 1.0):
        """
        Parameters
        ----------
        a : float
            Semi-axis in the x-direction.
        b : float
            Semi-axis in the y-direction.
        center : complex
            Ellipse center.
        scale : float
            Global scaling factor.
        """
        self.scale = scale
        self.a = a
        self.b = b
        self.center = center

    def parametrization(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the parametrization z(t) of the ellipse.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        return self.center + self.scale * (self.a * np.cos(t) + 1j * self.b * np.sin(t))

    def derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the first derivative z'(t) of the ellipse.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        return self.scale * (-self.a * np.sin(t) + 1j * self.b * np.cos(t))

    def second_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the second derivative z''(t) of the ellipse.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        return self.scale * (-self.a * np.cos(t) - 1j * self.b * np.sin(t))

    def third_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the third derivative z'''(t) of the ellipse.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        return self.scale * (self.a * np.sin(t) - 1j * self.b * np.cos(t))


# -------------------------
# Kite
# -------------------------
class Kite(Curve):
    """
    Kite-shaped curve in the complex plane.
    """

    def __init__(self, scale: float = 1.0, center: complex = 0j):
        """
        Parameters
        ----------
        scale : float
            Global scaling factor.
        center : complex
            Curve center.
        """
        self.scale = scale
        self.center = center

    def parametrization(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the parametrization z(t) of the kite.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        x = np.cos(t) + 0.65 * np.cos(2 * t) - 0.65
        y = 1.5 * np.sin(t)
        return self.center + self.scale * (x + 1j * y)

    def derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the first derivative z'(t) of the kite.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        dx = -np.sin(t) - 1.3 * np.sin(2 * t)
        dy = 1.5 * np.cos(t)
        return self.scale * (dx + 1j * dy)

    def second_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the second derivative z''(t) of the kite.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        ddx = -np.cos(t) - 2.6 * np.cos(2 * t)
        ddy = -1.5 * np.sin(t)
        return self.scale * (ddx + 1j * ddy)

    def third_derivative(self, t: np.ndarray) -> np.ndarray:
        """
        Evaluate the third derivative z'''(t) of the kite.

        Parameters
        ----------
        t : ndarray
            Parameter values in [0, 2 pi).

        Returns
        -------
        ndarray
            Values in complex form, with the shape of t.
        """
        dddx = np.sin(t) + 5.2 * np.sin(2 * t)
        dddy = -1.5 * np.cos(t)
        return self.scale * (dddx + 1j * dddy)
