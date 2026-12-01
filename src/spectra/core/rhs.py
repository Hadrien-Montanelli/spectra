#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Right-hand side assembly for boundary integral formulations.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np

# -------------------------
# Local imports
# -------------------------
from .quadrature import (
    uniform_trapezoid,
    weighted_trapezoid,
)


# -------------------------
# Single obstacle
# -------------------------
def assemble_rhs_dirichlet(curve, k: float, N: int, incident):
    """
    Assemble the Dirichlet right-hand side for one obstacle.

    Parameters
    ----------
    curve : Curve
        Boundary curve.
    k : float
        Wavenumber.
    N : int
        Number of quadrature points.
    incident : object
        Incident field with an ``evaluate`` method.

    Returns
    -------
    ndarray
        Dirichlet right-hand side.
    """
    pts, _ = weighted_trapezoid(curve, N)
    rhs = -incident.evaluate(pts)

    return rhs


def assemble_rhs_neumann(curve, k: float, N: int, incident):
    """
    Assemble the Neumann right-hand side for one obstacle (single-layer).

    Parameters
    ----------
    curve : Curve
        Boundary curve.
    k : float
        Wavenumber.
    N : int
        Number of quadrature points.
    incident : object
        Incident field with a ``normal_derivative`` method.

    Returns
    -------
    ndarray
        Neumann right-hand side.
    """
    t, _ = uniform_trapezoid(N)
    pts, _ = weighted_trapezoid(curve, N)
    normals = curve.normals(t)

    rhs = -incident.normal_derivative(pts, normals)

    return rhs


def assemble_rhs_neumann_hyp(curve, k: float, N: int, incident):
    """
    Assemble the Neumann right-hand side for one obstacle (hypersingular).

    Parameters
    ----------
    curve : Curve
        Boundary curve.
    k : float
        Wavenumber.
    N : int
        Number of quadrature points.
    incident : object
        Incident field with a ``normal_derivative`` method.

    Returns
    -------
    ndarray
        Neumann right-hand side.
    """
    t, _ = uniform_trapezoid(N)
    pts, _ = weighted_trapezoid(curve, N)
    normals = curve.normals(t)

    abs_dz = np.abs(curve.derivative(t))
    dudn = incident.normal_derivative(pts, normals)

    # Broadcast the speed |z'(t)| along the boundary-point axis; dudn has
    # shape [N] (single incidence) or [N, M] (multiple incidences).
    if dudn.ndim == 2:
        abs_dz = abs_dz[:, None]

    rhs = -2 * abs_dz * dudn

    return rhs


# -------------------------
# Multiple obstacles
# -------------------------
def assemble_rhs_dirichlet_multi(curves, N_list, incident):
    """
    Assemble the Dirichlet right-hand side for multiple obstacles.

    Parameters
    ----------
    curves : sequence
        Boundary curves.
    N_list : sequence of int
        Numbers of quadrature points for each curve.
    incident : object
        Incident field with an ``evaluate`` method.

    Returns
    -------
    ndarray
        Block right-hand side assembled by stacking obstacle contributions.
    """
    rhs_blocks = []

    for curve, N in zip(curves, N_list):
        rhs_blocks.append(assemble_rhs_dirichlet(curve, 0.0, N, incident))

    rhs = np.vstack(rhs_blocks)

    return rhs
