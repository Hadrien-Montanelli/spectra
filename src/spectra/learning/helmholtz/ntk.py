#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Neural tangent kernel (NTK) utilities for DeepONet models.
"""

# -------------------------
# Third-party imports
# -------------------------
import torch


# -------------------------
# NTK computation
# -------------------------
def compute_ntk(net, branch_inputs: torch.Tensor, trunk_inputs: torch.Tensor):
    """
    Compute the DeepONet neural tangent kernel.

    Parameters
    ----------
    net : torch.nn.Module
        DeepONet model.
    branch_inputs : torch.Tensor
        Branch inputs of shape [N, 1, input_dim] or compatible shape.
    trunk_inputs : torch.Tensor
        Trunk inputs of shape [N, M, input_dim_trunk].

    Returns
    -------
    K : torch.Tensor
        Full DeepONet NTK of shape [N*M, N*M].
    G : torch.Tensor
        Branch NTK block of shape [N*p, N*p].
    P : torch.Tensor
        Trunk feature matrix of shape [p, M].
    U : torch.Tensor
        Branch Jacobian matrix of shape [N*p, n_params].
    """
    net.eval()
    device = next(net.parameters()).device

    branch_inputs = branch_inputs.to(device)
    trunk_inputs = trunk_inputs.to(device)

    # Dimensions
    N, M, _ = trunk_inputs.shape

    with torch.no_grad():
        Phi = net.trunk(trunk_inputs[:1])  # [1, M, p]

    _, _, p = Phi.shape

    # Trunk feature matrix
    P = Phi.squeeze(0).transpose(0, 1).contiguous()  # [p, M]

    # Branch Jacobian
    branch_params = [q for q in net.branch.parameters() if q.requires_grad]

    u = net.branch(branch_inputs.squeeze(1))  # [N, p]
    u_flat = u.reshape(N * p)

    eye = torch.eye(N * p, device=device)
    rows = []

    for k in range(N * p):
        grads = torch.autograd.grad(
            u_flat,
            branch_params,
            grad_outputs=eye[k],
            retain_graph=True,
            allow_unused=True,
        )

        grad_vec = torch.cat([
            g.reshape(-1) if g is not None else torch.zeros(q.numel(), device=device)
            for g, q in zip(grads, branch_params)
        ])

        rows.append(grad_vec)

    U = torch.stack(rows, dim=0)  # [N*p, n_params]

    # Branch NTK block
    G = U @ U.T  # [N*p, N*p]

    # Full DeepONet NTK
    I_N = torch.eye(N, device=device)
    kron_left = torch.kron(I_N, P.T.contiguous())  # [N*M, N*p]
    kron_right = torch.kron(I_N, P.contiguous())    # [N*p, N*M]
    K = kron_left @ G @ kron_right

    return K, G, P, U
