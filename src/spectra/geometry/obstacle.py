#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Obstacle and boundary-condition definitions.
"""

# -------------------------
# Standard library imports
# -------------------------
from enum import Enum

# -------------------------
# Third-party imports
# -------------------------
import numpy as np


# -------------------------
# Boundary condition
# -------------------------
class BoundaryCondition(Enum):
    """
    Boundary conditions for scattering problems.
    """

    DIRICHLET = "dirichlet"
    NEUMANN = "neumann"
    PENETRABLE = "penetrable"

    @classmethod
    def from_any(cls, bc):
        """
        Convert a string or enum value into a boundary condition.

        Parameters
        ----------
        bc : str or BoundaryCondition
            Boundary condition specification.

        Returns
        -------
        BoundaryCondition
            Parsed boundary condition.
        """
        if isinstance(bc, cls):
            return bc

        if isinstance(bc, str):
            try:
                return cls(bc.lower())
            except ValueError:
                pass

        raise ValueError(f"Unknown boundary condition: {bc}")


# -------------------------
# Obstacle
# -------------------------
class Obstacle:
    """
    Obstacle defined by a curve, a boundary condition, and a refractive index.
    """

    def __init__(self, curve, bc="dirichlet", refractive_index: float = 1.0):
        """
        Parameters
        ----------
        curve : Curve
            Obstacle geometry.
        bc : str or BoundaryCondition
            Boundary condition.
        refractive_index : float
            Refractive index for penetrable obstacles.
        """
        self.curve = curve
        self.bc = BoundaryCondition.from_any(bc)
        self.refractive_index = refractive_index if self.is_penetrable else np.nan

    @property
    def is_penetrable(self) -> bool:
        """
        Return whether the obstacle is penetrable.

        Returns
        -------
        bool
            True for a penetrable (transmission) obstacle.
        """
        return self.bc is BoundaryCondition.PENETRABLE

    def __repr__(self) -> str:
        """
        Return a string representation of the obstacle.

        Returns
        -------
        str
            Boundary condition, penetrability and refractive index.
        """
        return (
            f"<Obstacle bc={self.bc.value}, "
            f"penetrable={self.is_penetrable}, "
            f"refractive_index={self.refractive_index}>"
        )
