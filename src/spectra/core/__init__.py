#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Core numerical tools for boundary integral methods.
"""

from .quadrature import (
    uniform_trapezoid,
    weighted_trapezoid,
)

from .constants import (
    DEEPONET_NUM_ANGLES,
    DEFAULT_GRID_SIZE,
    DEFAULT_NUM_ANGLES,
    DEFAULT_WINDOW,
    DELTA_MIN,
    EULER_GAMMA,
    POINTS_PER_WAVELENGTH,
    SERIES_EXTRA_TERMS,
)

from .rhs import (
    assemble_rhs_dirichlet,
    assemble_rhs_neumann,
    assemble_rhs_neumann_hyp,
)
