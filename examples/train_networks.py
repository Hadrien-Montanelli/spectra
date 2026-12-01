#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Training of the networks of the article (section "Architectures"), on the data of generate_training_data.py:

  MLP: [Re F_δ, Im F_δ] (5 000) → 1 hidden layer of 256 neurons, GELU → 41 x 41 grid;
  CNN: (Re F_δ, Im F_δ) as a 2 x 50 x 50 image → two 3x3 convolutions (58 and 62 channels), each followed by GELU and
       2x2 max pooling → fully connected layers of 76 and 881 neurons, GELU → 41 x 41 grid;
  both with the square output χ_θ = N_θ².

Noise added on the fly (a new realization each time a sample is used): F_δ = F + η F ⊙ (X + iY), X, Y ~ N(0, 1),
η log-uniform in [5 %, 20 %]. Loss: mean squared error between χ_θ and the target at the 41 x 41 grid nodes.
Adam (learning rate 1e-3, weight decay 1e-5), cosine decay of the learning rate to 1e-5, batches of 128, 40 epochs.

Usage (from any folder, after generate_training_data.py), with the names of the networks to train:
    python train_networks.py                    → the four networks MLP-S, MLP-M, CNN-S, CNN-M (about 3 min)
    python train_networks.py MLP-M              → MLP-M only
    python train_networks.py MLP-S CNN-S        → MLP-S and CNN-S
(S: trained on single disks, data/training_S_n50.npz; M: trained on multiple disks, data/training_M_n50.npz.)
Output: data/{mlp,cnn}_F_dirichlet_{circle,circles}_square_k_6.283185_n50.pth, the files read by example_LSM.py
(network = "mlp" | "cnn", training = "circle" (regime S) | "circles" (regime M)). The installed files are overwritten;
set the environment variable TAG (e.g. TAG=_new) to write data/..._n50<TAG>.pth instead.
Training times on a laptop GPU (Apple silicon): MLP 16 s (S) / 62 s (M), CNN 22 s (S) / 89 s (M).
"""

import os
import sys
import warnings
from pathlib import Path
from time import time

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
from spectra.learning.helmholtz import DeepMLP, MonkCNN

NETWORKS = ("MLP-S", "MLP-M", "CNN-S", "CNN-M")
EPOCHS, BATCH = 40, 128
ETA_MIN, ETA_MAX = 0.05, 0.2
LR, WEIGHT_DECAY, LR_MIN = 1e-3, 1e-5, 1e-5
TAG = os.environ.get("TAG", "")
K = 2 * np.pi
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def train(network):
    """Trains the network "MLP-S" | "MLP-M" | "CNN-S" | "CNN-M" and saves it in data/."""
    arch, regime = network.lower().split("-")[0], network[-1]
    torch.manual_seed(0)
    d = np.load(HERE / "data" / f"training_{regime}_n50.npz")
    B, T = torch.tensor(d["B"]), torch.tensor(d["T"])
    n = int(round(np.sqrt(B.shape[1] / 2)))                               # number of directions (50)
    N_TR = int(d["n_train"])
    F = torch.complex(B[:, :n * n].double(), B[:, n * n:].double()).reshape(-1, n, n)
    if arch == "mlp":
        model = DeepMLP("F", n_dir=n, hidden=256, depth=1, act="gelu", out="square")
    else:
        model = MonkCNN("F", n_dir=n, ch=(58, 62), fc=(76, 881), act="gelu", out="square")
    model = model.to(dev)

    def batch(idx, g):
        """Noisy far fields F_δ = F + η F ⊙ (X + iY) of the samples idx, as network inputs."""
        Fb = F[idx]
        E = torch.complex(torch.randn(Fb.shape, generator=g, dtype=torch.float64),
                          torch.randn(Fb.shape, generator=g, dtype=torch.float64))
        eta = 10 ** (torch.rand(len(idx), generator=g, dtype=torch.float64) * np.log10(ETA_MAX / ETA_MIN)
                     + np.log10(ETA_MIN))
        return model.matrix(Fb + E * eta[:, None, None] * Fb).to(dev)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_MIN)
    g, gt = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
    te = torch.arange(N_TR, len(B))                                       # test samples (fixed noise realization)
    Xte = [batch(te[k:k + 250], gt) for k in range(0, len(te), 250)]
    tic = time()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(N_TR, generator=g)
        for j in range(0, N_TR, BATCH):
            idx = perm[j:j + BATCH]
            opt.zero_grad()
            loss = torch.mean((model.value_map(batch(idx, g)).flatten(1) - T[idx].to(dev)) ** 2)
            loss.backward()
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                mse = np.mean([torch.mean((model.value_map(x).flatten(1) - T[te[k * 250:(k + 1) * 250]].to(dev)) ** 2).item()
                               for k, x in enumerate(Xte)])
            print(f"{network} epoch {ep + 1}/{EPOCHS} | train MSE {loss.item():.3e} | test MSE {mse:.3e} | "
                  f"{time() - tic:.0f}s", flush=True)
    name = f"{arch}_F_dirichlet_{'circle' if regime == 'S' else 'circles'}_square_k_{K:.6f}_n{n}{TAG}.pth"
    torch.save(model.cpu().eval(), HERE / "data" / name)
    print(f"{network} saved in data/{name}")


if __name__ == "__main__":
    chosen = [a.upper() for a in sys.argv[1:]] or list(NETWORKS)
    unknown = [c for c in chosen if c not in NETWORKS]
    if unknown:
        sys.exit(f"Unknown network(s) {unknown}: choose among {', '.join(NETWORKS)}.")
    for network in chosen:
        train(network)
