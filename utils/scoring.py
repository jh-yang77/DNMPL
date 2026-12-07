"""DNMPL four-interaction OOD score."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def _check_batch(name: str, value: torch.Tensor, batch_size: int) -> None:
    if value.ndim != 2 or value.shape[0] != batch_size:
        raise ValueError(
            f"{name} must have shape [batch, classes/features], got {tuple(value.shape)}"
        )


@torch.inference_mode()
def dnmpl_score(
    logits_pp: torch.Tensor,
    logits_np: torch.Tensor,
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    negative_text_features: torch.Tensor,
    logit_scale: torch.Tensor | float,
    response_temperature: float = 100.0,
    return_components: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute the paper's four-interaction score.

    ``logits_pp`` and ``logits_np`` are the CLIP-scaled responses of the
    positive and negative visual states to the learned ID text prototypes.
    ``negative_text_features`` contains the normalized CGNS prototypes. The
    numerator uses the maximum positive-visual/ID response, exactly as defined
    in the paper.
    Larger returned scores (closer to zero) indicate stronger OOD evidence.
    """
    if response_temperature <= 0:
        raise ValueError("response_temperature must be positive")
    if logits_pp.ndim != 2:
        raise ValueError(f"logits_pp must be two-dimensional, got {logits_pp.ndim}")

    batch_size = logits_pp.shape[0]
    _check_batch("logits_np", logits_np, batch_size)
    _check_batch("z_pos", z_pos, batch_size)
    _check_batch("z_neg", z_neg, batch_size)
    if logits_pp.shape != logits_np.shape:
        raise ValueError("positive and negative ID logits must have identical shapes")
    if negative_text_features.ndim != 2:
        raise ValueError("negative_text_features must have shape [M, feature_dim]")
    if z_pos.shape != z_neg.shape:
        raise ValueError("positive and negative visual features must have identical shapes")
    if z_pos.shape[1] != negative_text_features.shape[1]:
        raise ValueError("visual and negative-text feature dimensions do not match")

    dtype = torch.float32
    pp = logits_pp.to(dtype) / float(response_temperature)
    np_logits = logits_np.to(dtype) / float(response_temperature)
    z_pos = F.normalize(z_pos.to(dtype), dim=-1)
    z_neg = F.normalize(z_neg.to(dtype), dim=-1)
    negative_text_features = F.normalize(negative_text_features.to(dtype), dim=-1)

    scale = torch.as_tensor(logit_scale, dtype=dtype, device=pp.device)
    semantic_scale = scale / float(response_temperature)
    pn = semantic_scale * (z_pos @ negative_text_features.T)
    nn = semantic_scale * (z_neg @ negative_text_features.T)

    log_z_pp = torch.logsumexp(pp, dim=1)
    log_z_np = torch.logsumexp(np_logits, dim=1)
    log_z_pn = torch.logsumexp(pn, dim=1)
    log_z_nn = torch.logsumexp(nn, dim=1)
    log_denom = torch.logsumexp(
        torch.stack([log_z_pp, log_z_np, log_z_pn, log_z_nn], dim=1),
        dim=1,
    )
    log_numerator = pp.max(dim=1).values
    score = -torch.exp(log_numerator - log_denom)

    if not torch.isfinite(score).all():
        raise RuntimeError("non-finite DNMPL score encountered")
    if not return_components:
        return score
    return score, {
        "log_Z_pp": log_z_pp,
        "log_Z_np": log_z_np,
        "log_Z_pn": log_z_pn,
        "log_Z_nn": log_z_nn,
        "log_numerator": log_numerator,
    }
