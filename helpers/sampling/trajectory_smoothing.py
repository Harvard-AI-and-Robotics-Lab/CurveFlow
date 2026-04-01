"""
Training-free latent trajectory smoothing (Look-Ahead / Look-Back).

Reference: Yan Luo et al., "Look-Ahead and Look-Back Flows: Training-Free Image
Generation with Trajectory Smoothing", arXiv:2602.09449.

These are pure tensor ops intended to be called from a custom denoising loop or
from a diffusers callback that exposes latents between steps.
"""

from __future__ import annotations

import torch


def curvature_kappa(
    z_k: torch.Tensor,
    z_tilde: torch.Tensor,
    v_k: torch.Tensor,
    v_tilde: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    κ = ||ṽ - v_k|| / (||z̃ - z_k|| + ε)  (per-batch scalar if broadcasted).
    Returns a tensor broadcastable with (z_tilde - z_k) for gating.
    """
    num = (v_tilde - v_k).flatten(1).norm(dim=1)
    den = (z_tilde - z_k).flatten(1).norm(dim=1).clamp_min(eps)
    kappa = num / den
    # reshape to B,1,1,1 for latent tensors
    while kappa.dim() < z_k.dim():
        kappa = kappa.unsqueeze(-1)
    return kappa


def look_ahead_blend(
    z_k: torch.Tensor,
    z_tilde: torch.Tensor,
    kappa: torch.Tensor,
    tau_curv: float,
    gamma: float,
) -> torch.Tensor:
    """
    If κ <= τ: return z_tilde (full step). Else: z_k + γ (z_tilde - z_k).
    """
    # kappa may be per-batch scalars expanded to latent shape
    if kappa.shape != z_k.shape:
        kappa = kappa.view(z_k.shape[0], *[1] * (z_k.dim() - 1))
    gate = (kappa <= tau_curv).to(z_k.dtype)
    full = z_tilde
    interp = z_k + gamma * (z_tilde - z_k)
    return gate * full + (1.0 - gate) * interp


def look_back_ema_update(
    z_bar_prev: torch.Tensor | None,
    z_k: torch.Tensor,
    gamma_t: float | torch.Tensor,
) -> torch.Tensor:
    """bar_z_k = γ bar_z_{k-1} + (1-γ) z_k"""
    if z_bar_prev is None:
        return z_k.clone()
    if not isinstance(gamma_t, torch.Tensor):
        g = torch.tensor(gamma_t, device=z_k.device, dtype=z_k.dtype)
    else:
        g = gamma_t.to(device=z_k.device, dtype=z_k.dtype)
    while g.dim() < z_k.dim():
        g = g.view(*g.shape, *([1] * (z_k.dim() - g.dim())))
    return g * z_bar_prev + (1.0 - g) * z_k


def look_back_peek_latents(
    z_k: torch.Tensor,
    z_bar_prev: torch.Tensor | None,
    lam: float,
) -> torch.Tensor:
    """z_peek = (1-λ) z_k + λ bar_z_{k-1}; if no history, return z_k."""
    if z_bar_prev is None:
        return z_k
    return (1.0 - lam) * z_k + lam * z_bar_prev
