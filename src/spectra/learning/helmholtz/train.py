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

# -------------------------
# Local imports
# -------------------------
from ...core import DEEPONET_NUM_ANGLES
from ...forward.helmholtz import far_field_exact_dirichlet
from .rbf import GaussianRBF, WendlandC2RBF
from .models import (
    DeepONet,
    MLP,
    CNN,
    RBFTrunk,
)


# -------------------------
# Device
# -------------------------
def get_device() -> torch.device:
    """
    Return the best available PyTorch device.

    Returns
    -------
    torch.device
        CUDA if available, else Apple MPS if available, else CPU.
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
        Return the dataset size.

        Returns
        -------
        int
            Number of samples.
        """
        return len(self.outputs)

    def __getitem__(self, idx: int):
        """
        Return one sample.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        tuple
            Branch input, trunk input and target output of sample idx.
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
# Core training loops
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
    Train an MLP (NoiseNet) model with an MSE loss.

    Follows the structure of ``train_deeponet``.

    Parameters
    ----------
    model : torch.nn.Module
        Model to train.
    train_loader : DataLoader
        Training data loader yielding (inputs, targets).
    test_loader : DataLoader, optional
        Test data loader.
    epochs : int
        Number of training epochs.
    optimiser : torch.optim.Optimizer, optional
        Optimizer (default: Adam with lr=5e-3, weight_decay=1e-4).
    scheduler : optional
        Learning-rate scheduler, stepped once per epoch.
    device : torch.device, optional
        Device (default: ``get_device()``).
    test_every : int
        Evaluate and print every test_every epochs.
    verbose : bool
        Whether to print progress.

    Returns
    -------
    dict
        Training history with keys "train_losses" and "test_losses".
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)

    if optimiser is None:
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
                print(
                    f"NoiseNet Epoch {epoch:4d} | "
                    f"Train Loss: {train_loss:.6e} | "
                    f"Test Loss: {test_loss:.6e}"
                )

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
    Save a neural network model (whole pickled module).

    Parameters
    ----------
    model : torch.nn.Module
        Model to save.
    path : str or Path
        Output file; parent folders are created if needed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)


def load_model(path: str | Path, device=None):
    """
    Load a neural network model saved with ``save_model``.

    Only load files you trust: the model is unpickled (weights_only=False).

    Parameters
    ----------
    path : str or Path
        Model file.
    device : torch.device, optional
        Device to map the model to (default: ``get_device()``).

    Returns
    -------
    torch.nn.Module
        Loaded model, in evaluation mode.
    """
    if device is None:
        device = get_device()

    model = torch.load(path, map_location=device, weights_only=False)
    model.eval()

    return model


def deeponet_path(k: float, folder: str = "data") -> Path:
    """
    Return the standard save path for a DeepONet model.

    Parameters
    ----------
    k : float
        Wavenumber the model was trained for.
    folder : str
        Folder containing the models.

    Returns
    -------
    Path
        ``<folder>/deeponet_k_<k>.pth``.
    """
    return Path(folder) / f"deeponet_k_{k:.6f}.pth"


def noisenet_path(k: float, folder: str = "data") -> Path:
    """
    Return the standard save path for a NoiseNet model.

    Parameters
    ----------
    k : float
        Wavenumber the model was trained for.
    folder : str
        Folder containing the models.

    Returns
    -------
    Path
        ``<folder>/noisenet_k_<k>.pth``.
    """
    return Path(folder) / f"noisenet_k_{k:.6f}.pth"


# -------------------------
# High-level Helmholtz training
# -------------------------
def train_deeponet_helmholtz(
    *,
    k: float = 2 * np.pi,
    branch_type: str = "MLP",
    rbf_basis: str = "Gaussian",
    ref_indicator: str = "chi",
    epochs: int = 200,
    save_path: str | None = None,
):
    """
    Train a DeepONet model for Helmholtz inverse scattering.

    The branch input is the far-field matrix of a sound-soft disk with random
    center and radius; the target is (a smoothed) indicator of the disk on a
    grid, used as a spatially varying LSM regularization field.

    Parameters
    ----------
    k : float
        Wavenumber.
    branch_type : {"MLP", "CNN"}
        Branch architecture.
    rbf_basis : {"Gaussian", "Wendland"}
        Radial basis of the trunk.
    ref_indicator : {"chi", "smooth_chi"}
        Target indicator.
    epochs : int
        Number of training epochs.
    save_path : str, optional
        Output model path (default: ``deeponet_path(k)``).

    Returns
    -------
    model : DeepONet
        Trained model.
    history : dict
        Training history with keys "train_losses" and "test_losses".
    """
    device = get_device()
    print(f"Using device: {device}")

    # Parameters
    wavelength = 2 * np.pi / k

    M = DEEPONET_NUM_ANGLES
    N = M

    mu = np.linspace(0, 2 * np.pi, M, endpoint=False)
    theta = np.linspace(0, 2 * np.pi, N, endpoint=False)

    L = 4 * wavelength
    h = wavelength / 2
    n = int(2 * L / h) + 1
    p = n**2

    n_quad = n
    n_train = 4 * n
    n_test = n

    r_min = wavelength / 2
    r_max = 1.5 * wavelength

    batch_size_train = 32
    batch_size_test = 32

    # Build branch network
    if branch_type == "MLP":
        branch_net = MLP(
            2 * M * N,
            p,
            3 * p,
            1,
            activation="relu",
        )
    elif branch_type == "CNN":
        branch_net = CNN(2, p)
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

    optimiser = Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimiser, T_max=epochs, eta_min=1e-5)

    # Quadrature grid
    x = np.linspace(-L, L, n_quad)
    X, Y = np.meshgrid(x, x)
    XX, YY = X.flatten(), Y.flatten()
    trunk_data = np.column_stack([XX, YY])

    # Data generation
    def generate(px_vals):
        """
        Generate DeepONet training pairs for disks centered on a grid.

        Parameters
        ----------
        px_vals : ndarray
            Center coordinates; one sample is generated for each (px, py) pair.

        Returns
        -------
        branch_data : ndarray
            Far-field inputs (flattened real/imag for MLP, 2 channels for CNN).
        output_data : ndarray
            Target indicators on the trunk grid.
        """
        branch_data = []
        output_data = []

        for px in px_vals:
            for py in px_vals:
                r_rand = np.random.uniform(r_min, r_max)
                tau = px + 1j * py

                F = far_field_exact_dirichlet(tau, r_rand, k, theta, mu)

                if branch_type == "CNN":
                    branch_data.append(np.stack([F.real, F.imag], axis=0))
                else:
                    flat = F.flatten()
                    branch_data.append(np.concatenate([flat.real, flat.imag]))

                dist = np.sqrt((XX - px) ** 2 + (YY - py) ** 2)

                if ref_indicator == "smooth_chi":
                    eps = h / 4
                    alpha = 1.0 / (1.0 + np.exp((dist - r_rand) / eps))
                elif ref_indicator == "chi":
                    alpha = (dist <= r_rand).astype(float)

                output_data.append(alpha)

        return np.array(branch_data), np.array(output_data)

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
        save_path = deeponet_path(k)

    save_model(model, save_path)
    print(f"Saved model → {save_path}")

    return model, history


def train_noisenet(
    *,
    k: float = 2 * np.pi,
    n_train: int = 400,
    epochs: int = 300,
    save_path: str | None = None,
    verbose: bool = True,
):
    """
    Train a NoiseNet (MLP) that predicts the noise level from singular values.

    Training samples are far-field matrices of centered sound-soft disks with
    random radii, perturbed by multiplicative complex Gaussian noise. The input
    is log(singular values) and the label is
    log(||A - A_eta||_2 / (sqrt(m) + sqrt(n))).

    Parameters
    ----------
    k : float
        Wavenumber.
    n_train : int
        Number of training samples (noise levels log-spaced in [5e-3, 3e-1]).
    epochs : int
        Number of training epochs.
    save_path : str, optional
        Output model path (default: ``noisenet_path(k)``).
    verbose : bool
        Whether to print progress.

    Returns
    -------
    MLP
        Trained model.
    """
    device = get_device()
    wavelength = 2 * np.pi / k

    # Training grid parameters
    M_train = N_train = DEEPONET_NUM_ANGLES
    mu_train = np.linspace(0, 2 * np.pi, M_train, endpoint=False)
    theta_train = np.linspace(0, 2 * np.pi, N_train, endpoint=False)

    # Domain parameters
    r_train_min, r_train_max = 0.5 * wavelength, 1.5 * wavelength
    list_eta_train = np.logspace(np.log10(5e-3), np.log10(3e-1), n_train)

    def extract_features_and_label(A, A_eta):
        """
        Compute the NoiseNet input features and label for one sample.

        Parameters
        ----------
        A : ndarray
            Noise-free far-field matrix of shape [m, n].
        A_eta : ndarray
            Noisy far-field matrix of shape [m, n].

        Returns
        -------
        features : ndarray
            log of the singular values of A_eta.
        label : float
            log(||A - A_eta||_2 / (sqrt(m) + sqrt(n))).
        """
        m, n = A_eta.shape
        # Crucial normalization for delta
        delta = norm(A - A_eta, 2) / (np.sqrt(m) + np.sqrt(n))

        # SVD of the noisy matrix
        _, Svals, _ = svd(A_eta, full_matrices=False)
        return np.log(Svals), np.log(delta)

    # Data generation loop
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

    # Convert to tensors
    train_x = torch.tensor(np.array(training_data), dtype=torch.float32)
    train_y = torch.tensor(np.array(train_label), dtype=torch.float32).view(-1, 1)

    # Model initialization
    model = MLP(
        in_features=train_x.shape[1],
        out_features=1,
        hidden_features=100,
        num_hidden_layers=1,
        activation='relu',
        enforce_positive=False
    ).to(device)

    # Data loader
    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=32,
        shuffle=True
    )

    # Training
    train_mlp(
        model=model,
        train_loader=train_loader,
        epochs=epochs,
        device=device,
        optimiser=optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4),
        test_every=50,
        verbose=verbose
    )

    # Save
    if save_path is None:
        save_path = noisenet_path(k)

    save_model(model, save_path)

    if verbose:
        print(f"Saved NoiseNet model → {save_path}")

    return model
