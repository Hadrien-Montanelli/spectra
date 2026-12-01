#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Radial basis functions (RBFs) for SciML components.
"""

# -------------------------
# Third-party imports
# -------------------------
import torch
import torch.nn as nn


# -------------------------
# Base RBF
# -------------------------
class RBF(nn.Module):
    """
    Abstract base class for radial basis functions φ(r).
    """

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the RBF at distances r.

        Parameters
        ----------
        r : torch.Tensor
            Pairwise distances.

        Returns
        -------
        torch.Tensor
            RBF values φ(r).
        """
        raise NotImplementedError


# -------------------------
# Gaussian RBF
# -------------------------
class GaussianRBF(RBF):
    """
    Gaussian RBF:
        φ(r) = exp(-r² / (2σ²))
    """

    def __init__(self, sigma: float):
        """
        Parameters
        ----------
        sigma : float
            Width parameter.
        """
        super().__init__()
        self.sigma = sigma

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """
        Evaluate Gaussian RBF.

        Parameters
        ----------
        r : torch.Tensor
            Pairwise distances.

        Returns
        -------
        torch.Tensor
            φ(r).
        """
        return torch.exp(-r**2 / (2 * self.sigma**2))


# -------------------------
# Wendland C2 RBF
# -------------------------
class WendlandC2RBF(RBF):
    """
    Wendland C² compactly supported RBF:
        φ(r) = (1 - ρ)^4 (4ρ + 1),  ρ = r / R
    """

    def __init__(self, radius: float):
        """
        Parameters
        ----------
        radius : float
            Support radius.
        """
        super().__init__()
        self.radius = radius

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """
        Evaluate Wendland C² RBF.

        Parameters
        ----------
        r : torch.Tensor
            Pairwise distances.

        Returns
        -------
        torch.Tensor
            φ(r).
        """
        rho = r / self.radius
        t = (1 - rho).clamp(min=0.0)
        return t**4 * (4 * rho + 1)


# -------------------------
# Factory
# -------------------------
def make_rbf(kind: str, radius: float) -> RBF:
    """
    Create an RBF instance.

    Parameters
    ----------
    kind : {"gaussian", "wendland"}
        Type of RBF.
    radius : float
        Width (Gaussian) or support radius (Wendland).

    Returns
    -------
    RBF
        Instantiated RBF object.
    """
    kind = kind.lower()

    if kind == "gaussian":
        return GaussianRBF(radius)

    if kind == "wendland":
        return WendlandC2RBF(radius)

    raise ValueError(f"Unknown RBF kind: {kind}")
