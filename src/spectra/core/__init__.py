#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Core numerical tools for boundary integral methods.
"""

from .quadrature import (
    kress_log_weights,
    uniform_trapezoid,
    weighted_trapezoid,
)

from .rhs import (
    assemble_rhs_dirichlet,
    assemble_rhs_neumann,
)