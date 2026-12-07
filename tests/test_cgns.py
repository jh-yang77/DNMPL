#!/usr/bin/env python3
"""Synthetic selection test for CGNS (not experiment data)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.cgns import (  # noqa: E402
    DEFAULT_NEGATIVE_TEMPLATES,
    instantiate_negative_prompts,
    select_cgns_concepts,
)


def main() -> None:
    confusion = torch.tensor(
        [
            [100.0, 0.9, 0.8, 0.0],
            [0.0, 100.0, 0.7, 0.1],
            [0.0, 0.6, 100.0, 0.2],
            [0.0, 0.1, 0.9, 100.0],
        ]
    )
    selected = select_cgns_concepts(
        confusion,
        ["class zero", "class one", "class two", "class three"],
        per_class_topk=1,
        num_concepts=2,
    )
    indices = [record["class_index"] for record in selected]
    if indices != [2, 1]:
        raise AssertionError(f"unexpected frequency/mass ranking: {indices}")
    prompts = instantiate_negative_prompts(selected)
    if len(prompts) != len(selected) * len(DEFAULT_NEGATIVE_TEMPLATES):
        raise AssertionError("CGNS must instantiate four prompts per concept")
    if prompts[:4] != [
        template.format("class two") for template in DEFAULT_NEGATIVE_TEMPLATES
    ]:
        raise AssertionError("unexpected CGNS template order")
    print("CGNS selection smoke test passed")


if __name__ == "__main__":
    main()
