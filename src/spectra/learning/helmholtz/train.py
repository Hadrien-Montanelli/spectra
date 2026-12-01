#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Training utilities for Helmholtz DeepONet models.
"""

# -------------------------
# Standard library imports
# -------------------------
from pathlib import Path
import time

# -------------------------
# Third-party imports
# -------------------------
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from scipy.linalg import svd
from scipy.linalg import norm
import torch.nn as nn
import torch.optim as optim
import random

# -------------------------
# Local imports
# -------------------------
from spectra.forward.helmholtz import far_field_exact_dirichlet, far_field_exact_penetrable, far_field_exact_neumann


from .rbf import GaussianRBF, WendlandC2RBF
from .models import (
    DeepONet,
    MLP,
    RBFTrunk,
)


# -------------------------
# Device
# -------------------------
def get_device() -> torch.device:
    """
    Return the best available device.
    """
    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )


# -------------------------
# Dataset
# -------------------------
class DeepONetDataset(Dataset):
    """
    Dataset for DeepONet training.
    """

    def __init__(self, branch_inputs, trunk_inputs, outputs):
        """
        Parameters
        ----------
        branch_inputs : torch.Tensor
            Branch inputs.
        trunk_inputs : torch.Tensor
            Trunk inputs.
        outputs : torch.Tensor
            Target outputs.
        """
        self.branch_inputs = branch_inputs
        self.trunk_inputs = trunk_inputs
        self.outputs = outputs

    def __len__(self) -> int:
        """
        Return dataset size.
        """
        return len(self.outputs)

    def __getitem__(self, idx):
        """
        Return one sample.
        """
        return (
            self.branch_inputs[idx],
            self.trunk_inputs[idx],
            self.outputs[idx],
        )


# -------------------------
# Tensor / loader helpers
# -------------------------
def make_deeponet_tensors(
    array_branch,
    array_trunk,
    array_out,
    branch_type: str,
    n_sources: int,
    n_receivers: int,
):
    """
    Convert NumPy arrays into DeepONet tensors.

    Parameters
    ----------
    array_branch : ndarray
        Branch input array.
    array_trunk : ndarray
        Trunk input array.
    array_out : ndarray
        Output array.
    branch_type : str
        Branch type ("MLP" or "CNN").
    n_sources : int
        Number of sources.
    n_receivers : int
        Number of receivers.

    Returns
    -------
    tuple
        Branch, trunk, and output tensors.
    """
    if branch_type == "MLP":
        n_samples = array_branch.shape[0]
        branch = torch.tensor(array_branch, dtype=torch.float32).unsqueeze(1)
        trunk = torch.tensor(array_trunk, dtype=torch.float32).unsqueeze(0).repeat(n_samples, 1, 1)

    elif branch_type == "CNN":
        n_samples = array_branch.shape[0]
        branch = array_branch.reshape(n_samples, 2, n_sources, n_receivers)
        branch = torch.tensor(branch, dtype=torch.float32)
        trunk = torch.tensor(array_trunk, dtype=torch.float32).unsqueeze(0).repeat(n_samples, 1, 1)

    else:
        raise ValueError(f"Unknown branch_type: {branch_type}")

    output = torch.tensor(array_out, dtype=torch.float32).unsqueeze(2)

    return branch, trunk, output


def make_deeponet_loader(
    array_branch,
    array_trunk,
    array_out,
    branch_type: str,
    n_sources: int,
    n_receivers: int,
    batch_size: int,
    shuffle: bool,
    pin_memory: bool = True,
):
    """
    Create a DeepONet dataset and data loader.

    Parameters
    ----------
    array_branch : ndarray
        Branch input array.
    array_trunk : ndarray
        Trunk input array.
    array_out : ndarray
        Output array.
    branch_type : str
        Branch type ("MLP" or "CNN").
    n_sources : int
        Number of sources.
    n_receivers : int
        Number of receivers.
    batch_size : int
        Batch size.
    shuffle : bool
        Whether to shuffle the dataset.
    pin_memory : bool
        Whether to pin memory.

    Returns
    -------
    tuple
        Dataset and dataloader.
    """
    branch, trunk, output = make_deeponet_tensors(
        array_branch=array_branch,
        array_trunk=array_trunk,
        array_out=array_out,
        branch_type=branch_type,
        n_sources=n_sources,
        n_receivers=n_receivers,
    )

    dataset = DeepONetDataset(branch, trunk, output)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_memory,
    )

    return dataset, loader


# -------------------------
# Core training loop
# -------------------------
def train_deeponet(
    model,
    train_loader,
    test_loader=None,
    epochs: int = 100,
    optimiser=None,
    scheduler=None,
    device=None,
    test_every: int = 25,
    verbose: bool = True,
):
    """
    Train a DeepONet model using L2 loss.

    Parameters
    ----------
    model : torch.nn.Module
        DeepONet model.
    train_loader : DataLoader
        Training data loader.
    test_loader : DataLoader, optional
        Test data loader.
    epochs : int
        Number of training epochs.
    optimiser : torch.optim.Optimizer, optional
        Optimizer. If None, Adam is used.
    scheduler : torch.optim.lr_scheduler._LRScheduler, optional
        Learning rate scheduler.
    device : torch.device, optional
        Training device.
    test_every : int
        Frequency of test evaluation.
    verbose : bool
        Print training progress.

    Returns
    -------
    dict
        Training history with train and test losses.
    """
    if device is None:
        device = get_device()

    model = model.to(device)

    if optimiser is None:
        optimiser = Adam(
            model.parameters(),
            lr=1e-3,
            weight_decay=1e-5,
        )

    history = {
        "train_losses": [],
        "test_losses": [],
    }

    for epoch in range(epochs + 1):
        model.train()
        running_loss = 0.0

        for branch, trunk, output in train_loader:
            branch = branch.to(device)
            trunk = trunk.to(device)
            output = output.to(device)

            optimiser.zero_grad()
            pred, _ = model(branch, trunk, return_features=True)
            loss = torch.mean((pred - output) ** 2)
            
            loss.backward()
            optimiser.step()

            running_loss += loss.item() * branch.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        history["train_losses"].append(train_loss)

        do_test = (test_loader is not None) and (epoch % test_every == 0 or epoch == epochs)
        if do_test:
            model.eval()
            test_loss = 0.0

            with torch.no_grad():
                for branch, trunk, output in test_loader:
                    branch = branch.to(device)
                    trunk = trunk.to(device)
                    output = output.to(device)

                    pred, _ = model(branch, trunk, return_features=True)
                    loss = torch.mean((pred - output) ** 2)
                    test_loss += loss.item() * branch.size(0)

            test_loss /= len(test_loader.dataset)
            history["test_losses"].append(test_loss)

            if verbose:
                print(
                    f"Epoch {epoch:4d} | "
                    f"Train Loss: {train_loss:.3e} | "
                    f"Test Loss: {test_loss:.3e}"
                )

        elif verbose and (epoch % test_every == 0 or epoch == epochs):
            print(f"Epoch {epoch:4d} | Train Loss: {train_loss:.3e}")

        if scheduler is not None:
            scheduler.step()

    return history






def train_mlp(
    model,
    train_loader,
    test_loader=None,
    epochs: int = 300,
    optimiser=None,
    scheduler=None,
    device=None,
    test_every: int = 50,
    verbose: bool = True,
):
    """
    Train an MLP (NoiseNet) model using MSE loss.
    Follows the structure of train_deeponet.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)

    if optimiser is None:
        # Default parameters from your original NoiseNet logic
        optimiser = Adam(
            model.parameters(),
            lr=5e-3,
            weight_decay=1e-4,
        )

    criterion = nn.MSELoss()
    
    history = {
        "train_losses": [],
        "test_losses": [],
    }

    for epoch in range(epochs + 1):
        model.train()
        running_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimiser.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimiser.step()

            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        history["train_losses"].append(train_loss)

        # Evaluation phase
        do_test = (test_loader is not None) and (epoch % test_every == 0 or epoch == epochs)
        if do_test:
            model.eval()
            test_loss = 0.0
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    pred = model(xb)
                    loss = criterion(pred, yb)
                    test_loss += loss.item() * xb.size(0)

            test_loss /= len(test_loader.dataset)
            history["test_losses"].append(test_loss)

            if verbose:
                print(f"NoiseNet Epoch {epoch:4d} | Train Loss: {train_loss:.6e} | Test Loss: {test_loss:.6e}")
        
        elif verbose and (epoch % test_every == 0 or epoch == epochs):
            print(f"NoiseNet Epoch {epoch:4d} | Train Loss: {train_loss:.6e}")

        if scheduler is not None:
            scheduler.step()

    return history
# -------------------------
# Save / load
# -------------------------
def save_model(model, path: str | Path):
    """
    Save a DeepONet model.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)


def load_model(path: str | Path, device=None):
    """
    Load a DeepONet model.
    """
    if device is None:
        device = get_device()

    model = torch.load(path, map_location=device, weights_only=False)
    model.eval()

    return model

def aperture_grids(aperture: float = 1.0, n: int = 30):
    """
    Observation (theta) and incidence (mu) directions used to train the DeepONet and the NoiseNet.

    aperture >= 1 : full aperture, theta = mu = 2πp/n, p = 0..n−1 (historical grid of the trained models).
    aperture < 1  : partial aperture of half-width aperture·π,
                    theta ∈ [−aperture·π, aperture·π) (n points), mu = theta + π (backscattering configuration).

    Returns
    -------
    tuple
        theta, mu.
    """
    if aperture >= 1:
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return theta, theta.copy()
    theta = np.linspace(-aperture * np.pi, aperture * np.pi, n, endpoint=False)
    return theta, theta + np.pi


def _aperture_tag(aperture: float) -> str:
    return "" if aperture >= 1 else f"_ap_{aperture:g}"


def deeponet_path(k: float, folder: str = "data", bc: str | None = None, aperture: float = 1.0) -> Path:
    """
    Return the standard save path for a DeepONet model at wavenumber k.
    If bc is given, it is included in the file name (e.g. deeponet_penetrable_k_...);
    a partial aperture adds _ap_<aperture> (e.g. deeponet_penetrable_k_6.283185_ap_0.5.pth).
    """
    tag = f"_{bc}" if bc else ""
    return Path(folder) / f"deeponet{tag}_k_{k:.6f}{_aperture_tag(aperture)}.pth"


def noisenet_path(k: float, folder: str = "data", aperture: float = 1.0) -> Path:
    """
    Return the standard save path for noise prediction net.
    """
    return Path(folder) / f"noisenet_k_{k:.6f}{_aperture_tag(aperture)}.pth"



# -------------------------
# High-level Helmholtz training
# -------------------------
def train_deeponet_helmholtz(
    *,
    k: float = 2 * np.pi,
    bc: str = "dirichlet",
    n_range: tuple = (1.5, 4.0),
    branch_type: str = "MLP",
    rbf_basis: str = "Gaussian",
    ref_indicator: str = "smooth_chi",
    epochs: int = 200,
    aperture: float = 1.0,
    n_dir: int = 30,
    data: tuple | None = None,
    batch_size: int = 32,
    lr: float | None = None,
    points: np.ndarray | None = None,
    save_path: str | None = None,
):
    """
    Train a DeepONet model for Helmholtz inverse scattering.

    Parameters
    ----------
    bc : str
        Boundary condition of the training obstacles
        ("dirichlet", "neumann" or "penetrable").
    n_range : tuple
        Range of refractive indices, drawn uniformly (penetrable only).
    branch_type : str
        Branch architecture ("MLP").
    rbf_basis : str
        RBF basis type ("Gaussian" or "Wendland").
    ref_indicator : str
        Reference indicator ("chi" or "smooth_chi").
    epochs : int
        Number of training epochs.
    aperture : float
        Half-width of the measurement aperture, as a fraction of π (see aperture_grids):
        1 = full aperture; < 1 : theta ∈ [−aperture·π, aperture·π), mu = theta + π.
        Stored in the model (model.aperture) so that the inversion uses the same grids.
    n_dir : int
        Number of directions of observation (= of incidence) of the training far fields, n_dir x n_dir matrices.
        Stored in the model (model.n_dir): the inversion interpolates the data onto this grid.
    batch_size : int
        Batch size (training and test).
    lr : float, optional
        Initial learning rate, cosine annealing to lr / 100. Default: 1e-3.
    points : np.ndarray, optional
        [P, 2] points where the loss compares the output with the target. Default: the RBF centres
        (meshgrid of linspace(-3λ, 3λ, 13), flattened).
    data : tuple, optional
        ((B_train, Y_train), (B_test, Y_test)) in place of the disks: B = [Re F.flatten(), Im F.flatten()]
        (n_dir x n_dir far fields), Y = targets at the loss points (see points).
    save_path : str
        Output model path.

    Returns
    -------
    tuple
        Trained model and training history.
    """
    device = get_device()
    print(f"Using device: {device}  |  training obstacles: {bc}"
          + (f", n in {n_range}" if bc == "penetrable" else "")
          + ("" if aperture >= 1 else f"  |  aperture ±{aperture:g}π"))

    # Parameters
    lam = 2 * np.pi / k

    M = n_dir
    N = M
    theta, mu = aperture_grids(aperture, N)


    L = 3 * lam
    h = lam / 2.0
    n = int(2 * L / h) + 1
    p = n**2

    n_quad = n
    n_train = 4 * n
    n_test = n

    r_min = lam / 2
    r_max = 1.5 * lam

    batch_size_train = batch_size
    batch_size_test = batch_size

    # Build branch network
    if branch_type == "MLP":
        branch_net = MLP(
            2 * M * N,
            p,
            3 * p,
            1,
            activation="tanh",
            enforce_positive= True
        )
    else:
        raise ValueError(f"Unknown branch_type: {branch_type}")

    # Build trunk network
    centers = torch.linspace(-L, L, n)
    cx, cy = torch.meshgrid(centers, centers, indexing="ij")
    centers = torch.stack([cx.flatten(), cy.flatten()], dim=-1)

    if rbf_basis == "Gaussian":
        s = 0.15
        sigma = h / np.sqrt(-2 * np.log(s))
        rbf = GaussianRBF(sigma)
    elif rbf_basis == "Wendland":
        rbf = WendlandC2RBF(3 * h)
    else:
        raise ValueError(f"Unknown rbf_basis: {rbf_basis}")

    trunk_net = RBFTrunk(centers, rbf)

    # Build model
    model = DeepONet(
        branch=branch_net,
        trunk=trunk_net,
        branch_type=branch_type,
    ).to(device)
    model.n_dir = N
    model.aperture = float(aperture)                # measurement grids: aperture_grids(model.aperture, model.n_dir)

    if lr is None:
        lr = 1e-3
    optimiser = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimiser, T_max=epochs, eta_min=lr / 100)

    # Loss points (default: quadrature grid = RBF centres)
    if points is None:
        x = np.linspace(-L, L, n_quad)
        X, Y = np.meshgrid(x, x)
        points = np.column_stack([X.flatten(), Y.flatten()])
    trunk_data = np.asarray(points, dtype=float)
    XX, YY = trunk_data[:, 0], trunk_data[:, 1]

    # Data generation
    def generate(px_vals):
        branch_data = []
        output_data = []

        for px in px_vals:
            for py in px_vals:
                r_rand = np.random.uniform(r_min, r_max)
                tau = px + 1j * py

                if bc == "dirichlet":
                    F = far_field_exact_dirichlet(tau, r_rand, k, theta, mu)
                elif bc == "neumann":
                    F = far_field_exact_neumann(tau, r_rand, k, theta, mu)
                elif bc == "penetrable":
                    n_ref = np.random.uniform(*n_range)
                    F = far_field_exact_penetrable(tau, r_rand, k, n_ref, theta, mu)
                else:
                    raise ValueError(f"Unknown boundary condition: {bc}")
                

                if branch_type == "CNN":
                    branch_data.append(np.stack([F.real, F.imag], axis=0))
                else:
                    flat = F.flatten()
                    branch_data.append(np.concatenate([flat.real, flat.imag]))

                dist = np.sqrt((XX - px) ** 2 + (YY - py) ** 2)

                if ref_indicator == "smooth_chi":
                    eps = h / 4
                    alpha = 1.0 / (1.0 + np.exp((dist - r_rand) / eps))
                else:
                    alpha = (dist <= r_rand).astype(float)

                output_data.append(alpha)

        return np.array(branch_data), np.array(output_data)

    if data is not None:
        if branch_type == "CNN":
            raise ValueError("data: flattened far fields, MLP branch only.")
        (B_train, Y_train), (B_test, Y_test) = data
        if B_train.shape[1] != 2 * M * N or Y_train.shape[1] != len(trunk_data):
            raise ValueError(f"data: expected B of width {2 * M * N} and Y of width {len(trunk_data)}.")
    else:
        # Training data
        tic = time.time()
        B_train, Y_train = generate(np.linspace(-L, L, n_train))
        print(f"Train data: {time.time() - tic:.2f}s")

        # Test data
        tic = time.time()
        B_test, Y_test = generate(np.linspace(-L, L, n_test))
        print(f"Test data:  {time.time() - tic:.2f}s")

    # Loaders
    _, train_loader = make_deeponet_loader(
        array_branch=B_train,
        array_trunk=trunk_data,
        array_out=Y_train,
        branch_type=branch_type,
        n_sources=M,
        n_receivers=N,
        batch_size=batch_size_train,
        shuffle=True,
    )

    _, test_loader = make_deeponet_loader(
        array_branch=B_test,
        array_trunk=trunk_data,
        array_out=Y_test,
        branch_type=branch_type,
        n_sources=M,
        n_receivers=N,
        batch_size=batch_size_test,
        shuffle=False,
    )

    # Train
    history = train_deeponet(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=epochs,
        optimiser=optimiser,
        scheduler=scheduler,
        device=device,
    )

    # Save
    if save_path is None:
        save_path = deeponet_path(k, aperture=aperture)
        
    save_model(model, save_path)
    print(f"Saved model → {save_path}")

    return model, history



def deeponet_contrast_path(k: float, folder: str = "data") -> Path:
    """
    Return the standard save path for a contrast DeepONet model at wavenumber k.
    """
    return Path(folder) / f"deeponet_contrast_k_{k:.6f}.pth"


def train_deeponet_contrast(
    *,
    k: float = 2 * np.pi,
    n_range: tuple = (0.2, 2.8),
    c_range: tuple = (-2.0, 2.0),
    r_range: tuple | None = None,
    n_samples: int = 4000,
    eta: float = 0.1,
    trunk_spacing: float | None = None,
    hidden_layers: int = 1,
    epochs: int = 200,
    batch_size: int = 32,
    seed: int = 0,
    save_path: str | None = None,
):
    """
    Train a DeepONet that maps the far field of a penetrable disk to its contrast m = n − 1.

    Same architecture as train_deeponet_helmholtz (MLP branch on the 30 x 30 far field, Gaussian RBF trunk),
    but the target is the signed contrast m(z) = (n − 1) χ(z) (smoothed indicator of the disk) instead of the
    indicator alone: the branch output is not constrained to be positive, and the RBF trunk is finer.

    Parameters
    ----------
    k : float
        Wavenumber.
    n_range : tuple
        Range of refractive indices, drawn uniformly (n < 1 gives a negative contrast).
    c_range : tuple
        Range of the disk center coordinates (x and y).
    r_range : tuple, optional
        Range of the disk radius; default (λ/5, 4λ/5).
    n_samples : int
        Number of training samples (a fifth of it is used for testing).
    eta : float
        Relative multiplicative noise added to the far-field inputs.
    trunk_spacing : float, optional
        Spacing of the RBF centers; default λ/4.
    hidden_layers : int
        Number of hidden layers of the MLP branch.
    epochs : int
        Number of training epochs.
    batch_size : int
        Batch size.
    seed : int
        Random seed.
    save_path : str, optional
        Output model path (default: deeponet_contrast_path(k)).

    Returns
    -------
    tuple
        Trained model and training history.
    """
    device = get_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    lam = 2 * np.pi / k
    if r_range is None:
        r_range = (lam / 5, 4 * lam / 5)
    print(f"Using device: {device}  |  contrast of penetrable disks, n in {n_range}, r in {r_range}")

    # Measurements (same as train_deeponet_helmholtz)
    M = N = 30
    theta = np.linspace(0, 2 * np.pi, N, endpoint=False)
    mu = np.linspace(0, 2 * np.pi, M, endpoint=False)

    # Trunk: Gaussian RBF centers on a grid of [−L, L]²
    L = 3 * lam
    h = lam / 4 if trunk_spacing is None else trunk_spacing
    n_c = int(round(2 * L / h)) + 1
    p = n_c**2
    centers = torch.linspace(-L, L, n_c)
    cx, cy = torch.meshgrid(centers, centers, indexing="ij")
    centers = torch.stack([cx.flatten(), cy.flatten()], dim=-1)
    s = 0.15
    trunk_net = RBFTrunk(centers, GaussianRBF(h / np.sqrt(-2 * np.log(s))))

    # Branch: MLP, signed output
    branch_net = MLP(2 * M * N, p, 3 * p, hidden_layers, activation="tanh", enforce_positive=False)
    model = DeepONet(branch=branch_net, trunk=trunk_net, branch_type="MLP").to(device)
    optimiser = Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimiser, T_max=epochs, eta_min=1e-5)

    # Evaluation grid of the contrast (trunk inputs)
    x = np.linspace(-L, L, n_c)
    X, Y = np.meshgrid(x, x)
    XX, YY = X.flatten(), Y.flatten()
    trunk_data = np.column_stack([XX, YY])

    def generate(n):
        branch_data, output_data = [], []
        for _ in range(n):
            c = rng.uniform(*c_range) + 1j * rng.uniform(*c_range)
            r, n_ref = rng.uniform(*r_range), rng.uniform(*n_range)
            F = far_field_exact_penetrable(c, r, k, n_ref, theta, mu)
            F = F * (1 + eta * (rng.standard_normal(F.shape) + 1j * rng.standard_normal(F.shape)))
            flat = F.flatten()
            branch_data.append(np.concatenate([flat.real, flat.imag]))
            dist = np.hypot(XX - c.real, YY - c.imag)
            chi = 1.0 / (1.0 + np.exp((dist - r) / (h / 4)))
            output_data.append((n_ref - 1) * chi)
        return np.array(branch_data), np.array(output_data)

    tic = time.time()
    B_train, Y_train = generate(n_samples)
    B_test, Y_test = generate(n_samples // 5)
    print(f"Data: {time.time() - tic:.2f}s  ({n_samples} train, {n_samples // 5} test, {p} RBF centers)")

    _, train_loader = make_deeponet_loader(B_train, trunk_data, Y_train, "MLP", M, N, batch_size=batch_size,
                                           shuffle=True)
    _, test_loader = make_deeponet_loader(B_test, trunk_data, Y_test, "MLP", M, N, batch_size=batch_size,
                                          shuffle=False)

    history = train_deeponet(model=model, train_loader=train_loader, test_loader=test_loader, epochs=epochs,
                             optimiser=optimiser, scheduler=scheduler, device=device)

    if save_path is None:
        save_path = deeponet_contrast_path(k)
    save_model(model, save_path)
    print(f"Saved model → {save_path}")

    return model, history


def train_noisenet(
    *,
    k: float = 2 * np.pi,
    n_train: int = 400,
    epochs: int = 300,
    aperture: float = 1.0,
    save_path: str | None = None,
    verbose: bool = True,
):
    """
    Train a NoiseNet (MLP) to predict noise levels.
    Refactored to utilize the standardized train_mlp function.
    aperture : same measurement grids as the DeepONet (see aperture_grids); stored in model.aperture.
    """
    device = get_device()
    lam = 2 * np.pi / k
    
    # --- Training Grid Parameters ---
    M_train = N_train = 30
    theta_train, mu_train = aperture_grids(aperture, N_train)
    
    # --- Domain Parameters ---
    r_train_min, r_train_max = 0.5 * lam, 1.5 * lam
    list_eta_train = np.logspace(np.log10(5e-3), np.log10(3e-1), n_train)

    def extract_features_and_label(A, A_eta):
        m, n = A_eta.shape
        # Crucial normalization for delta
        delta = norm(A - A_eta, 2) / (np.sqrt(m) + np.sqrt(n))
        
        # SVD of the noisy matrix
        _, Svals, _ = svd(A_eta, full_matrices=False)
        return np.log(Svals), np.log(delta)

    # --- Data Generation Loop ---
    training_data, train_label = [], []
    
    if verbose:
        print(f"Generating {n_train} samples for NoiseNet...")
        
    for eta in list_eta_train:
        r = np.random.uniform(r_train_min, r_train_max)
        A = far_field_exact_dirichlet(0.0, r, k, theta_train, mu_train)
        
        # Multiplicative noise model: A * (1 + eta * complex_noise)
        noise = 1 + eta * (np.random.randn(*A.shape) + 1j * np.random.randn(*A.shape))
        A_eta = A * noise

        f, l = extract_features_and_label(A, A_eta)
        training_data.append(f)
        train_label.append(l)

    # Convert to Tensors
    trainX = torch.tensor(np.array(training_data), dtype=torch.float32)
    trainy = torch.tensor(np.array(train_label), dtype=torch.float32).view(-1, 1)

    # --- Model Initialization ---
    model = MLP(
        in_features=trainX.shape[1], 
        out_features=1, 
        hidden_features=100, 
        num_hidden_layers=1,
        activation='relu', 
        enforce_positive=False
    ).to(device)
    model.aperture = float(aperture)

    # --- DataLoader ---
    train_loader = DataLoader(
        TensorDataset(trainX, trainy), 
        batch_size=32, 
        shuffle=True
    )

    # --- Standardized Training Call ---
    # We pass the default optimizer settings from your original script
    train_mlp(
        model=model,
        train_loader=train_loader,
        epochs=epochs,
        device=device,
        optimiser=optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4),
        test_every=50,
        verbose=verbose
    )

    # --- Save ---
    if save_path is None:
        save_path = noisenet_path(k, aperture=aperture)
        
    save_model(model, save_path)
    
    if verbose:
        print(f"Saved NoiseNet model → {save_path}")
        
        
from scipy.special import hankel1       
def get_circle_source(X, Y, c, radius=0.3):
    dist = np.sqrt((X - c.real)**2 + (Y - c.imag)**2)
    return (dist <= radius).astype(float) 

def get_B(p_res, sensors, k, L):
    x = np.linspace(-L, L, p_res)
    X, Y = np.meshgrid(x, x, indexing='ij')
    dx = x[1] - x[0]
    p_grid = np.column_stack((X.ravel(), Y.ravel()))
    dist = np.linalg.norm(sensors[:, np.newaxis, :] - p_grid[np.newaxis, :, :], axis=2)
    #B = k**2*(1j / 4.0) * hankel1(0, k * np.maximum(dist, 1e-6)) * (dx**2)
    B = ( 100j / 4.0) * hankel1(0, k * np.maximum(dist, 1e-6)) * (dx**2)
    
    return B


def get_data(L,p,sensors,k_list,c,r):
    Xf, Yf = np.meshgrid(np.linspace(-L, L, p), np.linspace(-L, L, p), indexing='ij')
    f_true = get_circle_source(Xf, Yf, c, r)
    u_list = []
    for i in range(len(k_list)):
    
        ki=k_list[i]
        B_ki = get_B(p, sensors, ki, L)
        u_ki = B_ki @ f_true.ravel()
        u_list.append(u_ki)
        
    return np.vstack(u_list)
    


import itertools


def train_deeponet_helmholtz_source(
    *,
    k_min: float = 0.5 * 2 * np.pi,
    k_max: float = 1.5 * 2 * np.pi,
    N_k: int =8,
    L=  3  ,
    branch_type: str = "MLP",
    rbf_basis: str = "Gaussian",
    ref_indicator: str = "chi",
    epochs: int = 200,
    save_path: str | None = None,
):
    device = get_device()
    print(f"Using device: {device}")

    # 1. Setup Parameters
    k = k_max
    lam = 2 * np.pi / k
    m, p_inf = 30, 30
    k_list = np.linspace(k_min, k_max, N_k)
    #L = 3 * lam
    
    print(L)
    r_min=L/9
    r_max=L/3
    h = 2*L / 12
    n_grid = int(2 * L / h) + 1
    p_out = n_grid**2
    batch_size_train = 32
    batch_size_test = 32
    s=0.3

    # 2. Define Quadrature/Trunk Grid
    x_quad = np.linspace(-L, L, n_grid)
    x_c = np.linspace(-L, L, n_grid)
    X_q, Y_q = np.meshgrid(x_quad, x_quad, indexing="ij")
    X_c, Y_c = np.meshgrid(x_quad, x_c, indexing="ij")
    trunk_data = np.column_stack([X_c.ravel(), Y_c.ravel()])
    
    #X_q, Y_q = np.meshgrid(x_quad, x_quad, indexing="ij")
    
    # 3. Precompute B matrices for speed
    theta = np.linspace(0, 2 * np.pi, m, endpoint=False)
    sensors = np.column_stack((  L * np.cos(theta),  L * np.sin(theta)))
    B_list = [get_B(p_inf, sensors, ki, L) for ki in k_list]
    B_stacked = np.vstack(B_list) # Shape: (N_k * m, p_inf**2)

    # 4. Initialize Networks
    branch_net = MLP(2 * m * N_k, p_out, 3 * p_out, 1, activation="relu", enforce_positive= True)
    
    centers = torch.tensor(trunk_data, dtype=torch.float32)
    rbf = GaussianRBF(h / np.sqrt(-2 * np.log(s))) if rbf_basis == "Gaussian" else WendlandC2RBF(3 * h)
    trunk_net = RBFTrunk(centers, rbf)
    
    model = DeepONet(branch=branch_net, trunk=trunk_net, branch_type=branch_type).to(device)
    optimiser = Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimiser, T_max=epochs, eta_min=1e-5)

    # 5. Data Generation (Optimized)
    def generate(n_axis):
        px_vals = np.linspace(-L, L, n_axis)
        num_samples = len(px_vals)**2
        
        branch_data = np.zeros((num_samples, 2 * B_stacked.shape[0]))
        output_data = np.zeros((num_samples, p_out))
        
        # Grid for source generation
        x_f = np.linspace(-L, L, p_inf)
        Xf, Yf = np.meshgrid(x_f, x_f, indexing='ij')
        Xf_flat, Yf_flat = Xf.ravel(), Yf.ravel()

        for i, (px, py) in enumerate(itertools.product(px_vals, px_vals)):
            r_rand = np.random.uniform(r_min, r_max)
            #px=0
            #py=0
            # Mask
            mask = ((Xf_flat - px)**2 + (Yf_flat - py)**2) <= r_rand**2
            f_flat = mask.astype(float)
            mask2 = ((Xf_flat + px)**2 + (Yf_flat + py)**2) <= r_rand**2
            
            f_flat2 = mask2.astype(float)
            
            
            
            # Branch Data
            u_flat = B_stacked @ f_flat
            #u_flat += B_stacked @ f_flat2
            branch_data[i] = np.concatenate([u_flat.real, u_flat.imag])
            
            # Output Data
            dist_sq = (X_q.flatten() - px)**2 + (Y_q.flatten() - py)**2
            dist_sq2 = (X_q.flatten() + px)**2 + (Y_q.flatten() + py)**2
            if ref_indicator == "smooth_chi":
                output_data[i] = 1.0 / (1.0 + np.exp((np.sqrt(dist_sq) - r_rand) / (h / 4)))
            else:
                output_data[i] = 1*(dist_sq <= r_rand**2).astype(float)
                #output_data[i] += (dist_sq2 <= r_rand**2).astype(float)
        
        return branch_data, output_data
    
            
        return branch_data, output_data
    def generate_rdm(n_samples):
        # branch_data: [n_samples, 2 * N_k * m]
        # output_data: [n_samples, p_out]
        branch_data = np.zeros((n_samples, 2 * len(k_list) * m)) # Updated size
        output_data = np.zeros((n_samples, p_out))
        
        x_f = np.linspace(-L, L, p_inf)
        Xf, Yf = np.meshgrid(x_f, x_f, indexing='ij')
        Xf_flat, Yf_flat = Xf.ravel(), Yf.ravel()
        Xq_flat, Yq_flat = X_q.ravel(), Y_q.ravel()

        for i in range(n_samples):
            # 1. Randomize obstacles
            num_circles = np.random.randint(1, 3)
            full_mask_b = np.zeros(p_inf**2, dtype=float) # Use float for amplitude
            full_alpha = np.zeros(p_out, dtype=float)
            
            for _ in range(num_circles):
                cx, cy = np.random.uniform(-L, L), np.random.uniform(-L, L)
                r_rand = np.random.uniform(r_min, r_max)
                
                # Apply random amplitude per sample
               
                
                # Update source mask with amplitude
                full_mask_b +=  (((Xf_flat - cx)**2 + (Yf_flat - cy)**2) <= r_rand**2)
                
                # Update output target (assuming DeepONet learns the binary/smooth mask)
                dist_sq = (Xq_flat - cx)**2 + (Yq_flat - cy)**2
                full_alpha = np.maximum(full_alpha, (dist_sq <= r_rand**2).astype(float))
            
            # 2. Compute Branch Input for EACH frequency independently
            u_all_freqs = []
            for j, B_ki in enumerate(B_list):
                # Frequency-dependent modulation (e.g., amplitude scales with frequency)
                random_amp = np.random.uniform(1, 1)
                u_ki = B_ki @ (full_mask_b * random_amp)
                u_all_freqs.append(u_ki)
            
            u_stacked = np.concatenate(u_all_freqs)
            branch_data[i] = np.concatenate([u_stacked.real, u_stacked.imag])
            output_data[i] = full_alpha
            
        return branch_data, output_data
    
    
    
    # 6. Execute Training
    B_train, Y_train = generate(6 * n_grid)
    B_test, Y_test = generate(n_grid)
    #B_train, Y_train = generate_rdm(8000)
    #B_test, Y_test = generate_rdm(60)
    # Loaders
    _, train_loader = make_deeponet_loader(
        array_branch=B_train,
        array_trunk=trunk_data,
        array_out=Y_train,
        branch_type=branch_type,
        n_sources=m,
        n_receivers=N_k,
        batch_size=batch_size_train,
        shuffle=True,
    )

    _, test_loader = make_deeponet_loader(
        array_branch=B_test,
        array_trunk=trunk_data,
        array_out=Y_test,
        branch_type=branch_type,
        n_sources=m,
        n_receivers=N_k,
        batch_size=batch_size_test,
        shuffle=False,
    )

    # Train
    history = train_deeponet(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=epochs,
        optimiser=optimiser,
        scheduler=scheduler,
        device=device,
    )

    # Save
    if save_path is None:
        save_path = deeponet_path(k)
        
    save_model(model, save_path)
    print(f"Saved model → {save_path}")
    # ... [Use make_deeponet_loader and train_deeponet as before] ...
    
    save_model(model, save_path or deeponet_path(k))
    return model, history




def train_noisenet_sources(
    *,
    k: float = 2 * np.pi,
    n_train: int = 400,
    epochs: int = 300,
    save_path: str | None = None,
    verbose: bool = True,
):
    """
    Train a NoiseNet (MLP) to predict noise levels.
    Refactored to utilize the standardized train_mlp function.
    """
    device = get_device()
    lam = 2 * np.pi / k
    
    # --- Training Grid Parameters ---
    M_train = N_train = 30
    mu_train = np.linspace(0, 2*np.pi, M_train, endpoint=False)
    theta_train = np.linspace(0, 2*np.pi, N_train, endpoint=False)
    
    # --- Domain Parameters ---
    r_train_min, r_train_max = 0.5 * lam, 1.5 * lam
    list_eta_train = np.logspace(np.log10(5e-3), np.log10(3e-1), n_train)

    def extract_features_and_label(A, A_eta):
        m, n = A_eta.shape
        # Crucial normalization for delta
        delta = norm(A - A_eta, 2) / (np.sqrt(m) + np.sqrt(n))
        
        # SVD of the noisy matrix
        _, Svals, _ = svd(A_eta, full_matrices=False)
        return np.log(Svals), np.log(delta)

    # --- Data Generation Loop ---
    training_data, train_label = [], []
    
    if verbose:
        print(f"Generating {n_train} samples for NoiseNet...")
        
    for eta in list_eta_train:
        r = np.random.uniform(r_train_min, r_train_max)
        A = far_field_exact_dirichlet(0.0, r, k, theta_train, mu_train)
        
        # Multiplicative noise model: A * (1 + eta * complex_noise)
        noise = 1 + eta * (np.random.randn(*A.shape) + 1j * np.random.randn(*A.shape))
        A_eta = A * noise

        f, l = extract_features_and_label(A, A_eta)
        training_data.append(f)
        train_label.append(l)

    # Convert to Tensors
    trainX = torch.tensor(np.array(training_data), dtype=torch.float32)
    trainy = torch.tensor(np.array(train_label), dtype=torch.float32).view(-1, 1)

    # --- Model Initialization ---
    model = MLP(
        in_features=trainX.shape[1], 
        out_features=1, 
        hidden_features=100, 
        num_hidden_layers=1,
        activation='relu', 
        enforce_positive=False
    ).to(device)

    # --- DataLoader ---
    train_loader = DataLoader(
        TensorDataset(trainX, trainy), 
        batch_size=32, 
        shuffle=True
    )

    # --- Standardized Training Call ---
    # We pass the default optimizer settings from your original script
    train_mlp(
        model=model,
        train_loader=train_loader,
        epochs=epochs,
        device=device,
        optimiser=optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4),
        test_every=50,
        verbose=verbose
    )

    # --- Save ---
    if save_path is None:
        save_path = noisenet_path(k)
        
    save_model(model, save_path)
    
    if verbose:
        print(f"Saved NoiseNet model → {save_path}")


