#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Neural network models.
"""

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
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
# Output functions of the DeepONet, applied to Σ_k c_k φ_k(z) + b: "identity" (no output function) or a saturating map
# onto (0, 1) (signed branch coefficients and a learned bias b: the network learns a negative margin around the
# obstacles; heavy tails, "arctan" / "softsign", give the deepest one)
OUTPUT_FUNCTIONS = {
    "identity": lambda r: r,
    "sigmoid": torch.sigmoid,
    "arctan": lambda r: 0.5 + torch.atan(r) / np.pi,
    "softsign": lambda r: 0.5 * (1 + r / (1 + torch.abs(r))),
}


class DeepONet(nn.Module):
    """
    Deep Operator Network.

    Combines a branch network (input function) and a trunk
    network (evaluation locations); optional output function f and learned bias b: f(Σ_k c_k φ_k(z) + b).
    """

    def __init__(self, branch: nn.Module, trunk: nn.Module, branch_type: str = "mlp", output: str = "identity",
                 bias: float | None = None):
        super().__init__()
        self.branch = branch
        self.trunk = trunk
        self.branch_type = branch_type.lower()
        if output not in OUTPUT_FUNCTIONS:
            raise ValueError(f"Unknown output '{output}': choose among {list(OUTPUT_FUNCTIONS)}.")
        self.output = output
        self.bias = None if bias is None else nn.Parameter(torch.tensor(float(bias)))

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
        """
        branch_out = self.branch(F)

        if self.branch_type == "cnn":
            branch_out = branch_out.unsqueeze(1)

        trunk_out = self.trunk(z)
        out = torch.einsum("bip,bnp->bn", branch_out, trunk_out).unsqueeze(-1)
        bias = getattr(self, "bias", None)                      # models saved before the option: no bias, identity
        if bias is not None:
            out = out + bias
        out = OUTPUT_FUNCTIONS[getattr(self, "output", "identity")](out)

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
        activation: str = "relu",
    ):
        super().__init__()

        act = _get_activation(activation)

        layers = []
        for i in range(num_hidden_layers):
            in_f = in_features if i == 0 else hidden_features
            layers += [nn.Linear(in_f, hidden_features), act]
            #layers += [nn.Linear(in_f, hidden_features)]

        layers += [nn.Linear(hidden_features, out_features)]

        self.net = nn.Sequential(*layers)
        self.enforce_positive = enforce_positive

    def forward(self, x):
        """
        Forward pass.
        """
        y = self.net(x)
        return torch.square(y) if self.enforce_positive else y
        #return torch.sigmoid(y) if self.enforce_positive else y
        #return torch.nn.functional.softplus(y) if self.enforce_positive else y


# -------------------------
# RBF Trunk
# -------------------------
class RBFTrunk(nn.Module):
    """
    Trunk network using fixed radial basis functions.
    """

    def __init__(self, centers: torch.Tensor, rbf: RBF):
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
    
    




# -------------------------
# Networks of the article: MLP and CNN on the far-field matrix
# -------------------------
TAU = 0.1


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)


ACTS = {"relu": nn.ReLU, "leaky": lambda: nn.LeakyReLU(0.1), "gelu": nn.GELU, "sine": Sine, "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh}


class MatrixCNN(nn.Module):
    """
    CNN on the far-field matrix: a 50 x 50 matrix with 2 channels (Re, Im), periodic in both angles (circular padding),
    3x3 convolutions with GELU (32, 64, 128, 128, 128 channels, stride 2 after the first one), a linear layer to the
    41 x 41 grid of [-4, 4]², output function (out="sigmoid": sigmoid, out="square": square), bilinear interpolation of
    the output values elsewhere. Base class of the networks below (same interface as the DeepONet).
      "F": the far-field matrix F_δ (θ_i: observation, μ_p: incidence), as measured;
      "P": the regularized projector onto its dominant singular vectors, P = U diag(w) U*, w_j = σ_j² / (σ_j² + (τσ₁)²).
    """

    def __init__(self, kind, n_dir=50, ch=(32, 64, 128, 128, 128), n_grid=41, half=4.0, out="sigmoid"):
        super().__init__()
        self.kind, self.n_dir, self.n_grid, self.half, self.out = kind, n_dir, n_grid, half, out
        self.aperture, self.branch_type = 1.0, "mlp"
        layers, c_in = [], 2
        for k, c in enumerate(ch):
            layers += [nn.Conv2d(c_in, c, 3, stride=1 if k == 0 else 2, padding=1, padding_mode="circular"), nn.GELU()]
            c_in = c
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            m = self.conv(torch.zeros(1, 2, n_dir, n_dir)).numel()
        self.head = nn.Linear(m, n_grid ** 2)

    def matrix(self, F):
        """F: complex128 [B, N, N] -> float32 [B, 2, N, N] (CPU): F itself or the projector P."""
        if self.kind == "P":
            U, s, _ = torch.linalg.svd(F)
            w = s ** 2 / (s ** 2 + (TAU * s[:, :1]) ** 2)
            F = (U * w[:, None, :]) @ U.conj().transpose(1, 2)
        return torch.stack([F.real, F.imag], 1).float()

    def logit_map(self, X):
        return self.head(self.conv(X).flatten(1)).reshape(-1, self.n_grid, self.n_grid)   # rows = y (as the targets)

    def value_map(self, X):
        """Indicator at the 41 x 41 nodes: sigmoid or square of the linear output."""
        L = self.logit_map(X)
        return torch.square(L) if getattr(self, "out", "sigmoid") == "square" else torch.sigmoid(L)

    def forward(self, F, z, return_features=False):
        """DeepONet interface: F [B, 1, 2N²] (Re, Im), z [B, m, 2] -> χ [B, m, 1]."""
        dev, n2 = z.device, self.n_dir ** 2
        b = F.reshape(F.shape[0], -1).cpu().double()
        Fc = torch.complex(b[:, :n2], b[:, n2:]).reshape(-1, self.n_dir, self.n_dir)
        X = self.matrix(Fc).to(dev)
        g = (z / self.half)[:, :, None, :]
        out = nn.functional.grid_sample(self.value_map(X)[:, None], g, mode="bilinear", align_corners=True)
        out = out[:, 0, :, 0]
        return (out[..., None], None) if return_features else out[..., None]


class MatrixMLP(MatrixCNN):
    """MLP counterpart of MatrixCNN (same inputs and outputs): the matrix (Re, Im) flattened, one hidden layer (tanh),
    a linear layer to the 41 x 41 grid."""

    def __init__(self, kind, n_dir=50, hidden=573, n_grid=41, half=4.0, out="sigmoid"):
        nn.Module.__init__(self)
        self.kind, self.n_dir, self.n_grid, self.half, self.out = kind, n_dir, n_grid, half, out
        self.aperture, self.branch_type = 1.0, "mlp"
        self.net = nn.Sequential(nn.Linear(2 * n_dir ** 2, hidden), nn.Tanh(), nn.Linear(hidden, n_grid ** 2))

    def logit_map(self, X):
        return self.net(X.flatten(1)).reshape(-1, self.n_grid, self.n_grid)


class DeepMLP(MatrixMLP):
    """MLP of the article: 2 N² → h → ... → h (depth hidden layers, activation act) → 41 x 41 grid, output function.
    act: "tanh" | "relu" | "gelu" | "leaky" (LeakyReLU 0.1)."""

    def __init__(self, kind, n_dir=50, hidden=256, depth=2, n_grid=41, half=4.0, out="square", act="tanh"):
        super().__init__(kind, n_dir=n_dir, hidden=hidden, n_grid=n_grid, half=half, out=out)
        layers, m = [], 2 * n_dir ** 2
        for _ in range(depth):
            layers += [nn.Linear(m, hidden), ACTS[act]()]
            m = hidden
        self.net = nn.Sequential(*layers, nn.Linear(m, n_grid ** 2))
        self.depth, self.act = depth, act


class MonkCNN(MatrixCNN):
    """CNN of the article, after Desai, Ma, Lähivaara & Monk (SIIMS 2026): input F_δ (Re, Im) as a 2-channel N x N
    image, 3x3 convolutions each followed by the activation and 2x2 max pooling, then fully connected layers with the
    activation and a linear layer to the 41 x 41 grid, output function (out = "square" | "sigmoid")."""

    def __init__(self, kind="F", n_dir=50, ch=(296, 211, 152, 61), fc=(537, 465, 419), act="gelu", n_grid=41, half=4.0,
                 out="square"):
        nn.Module.__init__(self)
        self.kind, self.n_dir, self.n_grid, self.half, self.out = kind, n_dir, n_grid, half, out
        self.aperture, self.branch_type = 1.0, "mlp"
        self.cfg = dict(ch=tuple(ch), fc=tuple(fc), act=act)
        layers, c_in = [], 2
        for c in ch:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), ACTS[act](), nn.MaxPool2d(2)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            m = self.conv(torch.zeros(1, 2, n_dir, n_dir)).numel()
        fcl = []
        for u in fc:
            fcl += [nn.Linear(m, u), ACTS[act]()]
            m = u
        self.head = nn.Sequential(*fcl, nn.Linear(m, n_grid ** 2))
