#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Neural network models.
"""

# -------------------------
# Third-party imports
# -------------------------
import torch
import torch.nn as nn

# -------------------------
# Local imports
# -------------------------
from .rbf import RBF


# -------------------------
# Utilities
# -------------------------
def _get_activation(name: str) -> nn.Module:
    """
    Return activation function by name.

    Parameters
    ----------
    name : str
        Activation name.

    Returns
    -------
    nn.Module
        Activation module.

    Raises
    ------
    ValueError
        If the activation name is not supported.
    """
    name = name.lower()

    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "leakyrelu":
        return nn.LeakyReLU(0.1)
    if name == "softplus":
        return nn.Softplus()

    raise ValueError(f"Unsupported activation: {name}")


# -------------------------
# DeepONet
# -------------------------
class DeepONet(nn.Module):
    """
    Deep Operator Network.

    Combines a branch network (input function) and a trunk
    network (evaluation locations).
    """

    def __init__(self, branch: nn.Module, trunk: nn.Module, branch_type: str = "mlp"):
        """
        Parameters
        ----------
        branch : torch.nn.Module
            Branch network (input: far-field data).
        trunk : torch.nn.Module
            Trunk network (input: evaluation locations).
        branch_type : {"mlp", "cnn"}
            Branch architecture; "cnn" outputs are reshaped to [B, 1, p].
        """
        super().__init__()
        self.branch = branch
        self.trunk = trunk
        self.branch_type = branch_type.lower()

    def forward(self, F, z, return_features: bool = False):
        """
        Forward pass.

        Parameters
        ----------
        F : torch.Tensor
            Branch input.
        z : torch.Tensor
            Trunk input.
        return_features : bool
            Return trunk features.

        Returns
        -------
        torch.Tensor or tuple
            Output of shape [B, m, 1]; with return_features, also the trunk
            features of shape [B, m, p].
        """
        branch_out = self.branch(F)

        if self.branch_type == "cnn":
            branch_out = branch_out.unsqueeze(1)

        trunk_out = self.trunk(z)
        out = torch.einsum("bip,bnp->bn", branch_out, trunk_out).unsqueeze(-1)

        if return_features:
            return out, trunk_out

        return out


# -------------------------
# MLP
# -------------------------
class MLP(nn.Module):
    """
    Multi-layer perceptron.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: int,
        num_hidden_layers: int,
        enforce_positive: bool = True,
        activation: str = "tanh",
    ):
        """
        Parameters
        ----------
        in_features : int
            Input dimension.
        out_features : int
            Output dimension.
        hidden_features : int
            Width of the hidden layers.
        num_hidden_layers : int
            Number of hidden layers.
        enforce_positive : bool
            Square the output to make it nonnegative.
        activation : {"tanh", "relu", "leakyrelu", "softplus"}
            Activation function.
        """
        super().__init__()

        act = _get_activation(activation)

        layers = []
        for i in range(num_hidden_layers):
            in_f = in_features if i == 0 else hidden_features
            layers += [nn.Linear(in_f, hidden_features), act]

        layers += [nn.Linear(hidden_features, out_features)]

        self.net = nn.Sequential(*layers)
        self.enforce_positive = enforce_positive

    def forward(self, x):
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape [..., in_features].

        Returns
        -------
        torch.Tensor
            Output of shape [..., out_features].
        """
        y = self.net(x)
        return torch.square(y) if self.enforce_positive else y


# -------------------------
# CNN
# -------------------------
class CNN(nn.Module):
    """
    Convolutional neural network.
    """

    def __init__(
        self,
        in_channels: int,
        out_features: int,
        hidden_channels: int = 32,
        num_conv_layers: int = 4,
        enforce_positive: bool = True,
        activation: str = "tanh",
    ):
        """
        Parameters
        ----------
        in_channels : int
            Number of input channels (2 for real/imaginary parts).
        out_features : int
            Output dimension.
        hidden_channels : int
            Number of channels of the convolutional layers.
        num_conv_layers : int
            Number of 5x5 convolutional layers.
        enforce_positive : bool
            Square the output to make it nonnegative.
        activation : {"tanh", "relu", "leakyrelu", "softplus"}
            Activation function.
        """
        super().__init__()

        act = _get_activation(activation)

        layers = []
        channels = in_channels

        for _ in range(num_conv_layers):
            layers += [
                nn.Conv2d(channels, hidden_channels, kernel_size=5, padding=1),
                act,
            ]
            channels = hidden_channels

        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.linear = nn.Linear(hidden_channels, out_features)
        self.enforce_positive = enforce_positive

    def forward(self, x):
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape [B, in_channels, H, W].

        Returns
        -------
        torch.Tensor
            Output of shape [B, out_features].
        """
        h = self.conv(x)
        h = self.pool(h)
        h = h.view(h.size(0), -1)
        y = self.linear(h)

        return torch.square(y) if self.enforce_positive else y


# -------------------------
# RBF Trunk
# -------------------------
class RBFTrunk(nn.Module):
    """
    Trunk network using fixed radial basis functions.
    """

    def __init__(self, centers: torch.Tensor, rbf: RBF):
        """
        Parameters
        ----------
        centers : torch.Tensor
            RBF centers of shape [p, d].
        rbf : RBF
            Radial basis function.
        """
        super().__init__()
        self.register_buffer("centers", centers)
        self.rbf = rbf

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Evaluate RBF features at locations z.

        Parameters
        ----------
        z : torch.Tensor
            Input locations of shape [B, m, d].

        Returns
        -------
        torch.Tensor
            RBF feature matrix of shape [B, m, p].
        """
        z_exp = z.unsqueeze(2)                          # [B, m, 1, d]
        c_exp = self.centers.unsqueeze(0).unsqueeze(0)  # [1, 1, p, d]

        r = torch.norm(z_exp - c_exp, dim=-1)           # [B, m, p]

        return self.rbf(r)
