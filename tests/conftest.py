#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Shared pytest configuration.
"""

# -------------------------
# Standard library imports
# -------------------------
import warnings

# -------------------------
# Third-party imports
# -------------------------
import matplotlib

matplotlib.use("Agg")

# Kress assembly evaluates Hankel functions at r = 0 on the diagonal before
# overwriting it; silence the resulting RuntimeWarnings in the test output.
warnings.filterwarnings("ignore", category=RuntimeWarning)
