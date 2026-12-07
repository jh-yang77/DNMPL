#!/usr/bin/env python3
"""Synthetic arithmetic tests for the DNMPL score (not experiment data)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.scoring import dnmpl_score  # noqa: E402


def naive_score(logits_pp, logits_np, z_pos, z_neg, bank, scale, temperature):
    pp = torch.exp(logits_pp.float() / temperature)
    np_response = torch.exp(logits_np.float() / temperature)
    z_pos = F.normalize(z_pos.float(), dim=-1)
    z_neg = F.normalize(z_neg.float(), dim=-1)
    bank = F.normalize(bank.float(), dim=-1)
    pn = torch.exp((scale / temperature) * (z_pos @ bank.T))
    nn = torch.exp((scale / temperature) * (z_neg @ bank.T))
    denominator = (
        pp.sum(dim=1) + np_response.sum(dim=1) + pn.sum(dim=1) + nn.sum(dim=1)
    )
    return -pp.max(dim=1).values / denominator


def main() -> None:
    torch.manual_seed(7)
    logits_pp = torch.randn(5, 11) * 6.0
    logits_np = torch.randn(5, 11) * 6.0
    z_pos = torch.randn(5, 16)
    z_neg = torch.randn(5, 16)
    bank = torch.randn(13, 16)
    scale = torch.tensor(100.0)
    temperature = 100.0

    stable = dnmpl_score(
        logits_pp, logits_np, z_pos, z_neg, bank, scale, temperature
    )
    naive = naive_score(
        logits_pp, logits_np, z_pos, z_neg, bank, scale, temperature
    )
    torch.testing.assert_close(stable, naive, rtol=2e-6, atol=1e-8)

    # Duplicating the negative bank increases the semantic response mass while
    # leaving the numerator unchanged, so S(x) must move toward zero.
    duplicated = dnmpl_score(
        logits_pp,
        logits_np,
        z_pos,
        z_neg,
        torch.cat([bank, bank], dim=0),
        scale,
        temperature,
    )
    if not torch.all(duplicated > stable):
        raise AssertionError("additional negative response mass should move S toward zero")
    if not torch.isfinite(stable).all():
        raise AssertionError("score contains a non-finite value")
    print("DNMPL scoring smoke test passed")


if __name__ == "__main__":
    main()
