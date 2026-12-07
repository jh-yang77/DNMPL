"""Confusion-Guided Negative Semantics (CGNS)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

from clip import clip


DEFAULT_NEGATIVE_TEMPLATES = (
    "a photo that is not a {}.",
    "a photo of something other than a {}.",
    "an image without any {}.",
    "an unfamiliar object, not a {}.",
)


def instantiate_negative_prompts(
    records: Sequence[dict],
    templates: Sequence[str] = DEFAULT_NEGATIVE_TEMPLATES,
) -> list[str]:
    """Instantiate every fixed template for every selected concept."""
    templates = tuple(templates)
    if not templates or any("{}" not in template for template in templates):
        raise ValueError("each negative template must contain a {} placeholder")
    return [
        template.format(item["concept"])
        for item in records
        for template in templates
    ]


def _unpack_batch(batch, device):
    if isinstance(batch, dict):
        image = batch.get("img", batch.get("img1"))
        label = batch["label"]
    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
        image, label = batch[0], batch[1]
    else:
        raise TypeError(f"unsupported batch type: {type(batch)}")
    return image.to(device), label.to(device)


@torch.inference_mode()
def accumulate_soft_confusion(
    model,
    data_loader: Iterable,
    num_classes: int,
    device: torch.device,
    logit_temperature: float = 100.0,
    max_batches: int = 0,
) -> torch.Tensor:
    """Accumulate the soft class-confusion matrix on labeled ID samples."""
    if logit_temperature <= 0:
        raise ValueError("logit_temperature must be positive")
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.float64)

    for batch_index, batch in enumerate(tqdm(data_loader, desc="CGNS", leave=False)):
        if max_batches > 0 and batch_index >= max_batches:
            break
        images, labels = _unpack_batch(batch, device)
        logits_pp, _, _, _, _ = model(
            images, return_features=True, grl_alpha=0.0
        )
        probabilities = torch.softmax(
            logits_pp.float() / float(logit_temperature), dim=1
        ).cpu().double()
        labels = labels.cpu().long()
        confusion.index_add_(0, labels, probabilities)

    confusion.fill_diagonal_(0.0)
    return confusion


def select_cgns_concepts(
    confusion: torch.Tensor,
    classnames: Sequence[str],
    per_class_topk: int = 3,
    num_concepts: int = 128,
) -> list[dict]:
    """Select CGNS concepts by frequency, confusion mass, then class index."""
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("confusion must be a square matrix")
    if confusion.shape[0] != len(classnames):
        raise ValueError("confusion size and class-name count differ")
    if per_class_topk <= 0 or num_concepts <= 0:
        raise ValueError("per_class_topk and num_concepts must be positive")

    matrix = confusion.detach().cpu().double().clone()
    matrix.fill_diagonal_(0.0)
    k = min(per_class_topk, max(1, matrix.shape[1] - 1))
    frequency: Counter[int] = Counter()
    accumulated_mass: defaultdict[int, float] = defaultdict(float)

    for row_index in range(matrix.shape[0]):
        row = matrix[row_index].clone()
        row[row_index] = -torch.inf
        selected = torch.topk(row, k=k, largest=True).indices.tolist()
        for candidate in selected:
            if candidate == row_index:
                continue
            frequency[candidate] += 1
            accumulated_mass[candidate] += float(matrix[row_index, candidate].item())

    ranking = sorted(
        range(len(classnames)),
        key=lambda index: (
            -frequency[index],
            -accumulated_mass[index],
            index,
        ),
    )[: min(num_concepts, len(classnames))]

    records = []
    for rank, class_index in enumerate(ranking, start=1):
        records.append(
            {
                "rank": rank,
                "class_index": int(class_index),
                "concept": classnames[class_index].replace("_", " "),
                "frequency": int(frequency[class_index]),
                "confusion_mass": float(accumulated_mass[class_index]),
            }
        )
    return records


@torch.inference_mode()
def encode_cgns_prototypes(
    records: Sequence[dict],
    text_model,
    device: torch.device,
    templates: Sequence[str] = DEFAULT_NEGATIVE_TEMPLATES,
    batch_size: int = 512,
) -> tuple[torch.Tensor, list[str]]:
    """Encode the fixed negative templates for every selected CGNS concept."""
    prompts = instantiate_negative_prompts(records, templates)
    if not prompts:
        raise ValueError("CGNS concept list is empty")
    features = []
    for start in range(0, len(prompts), batch_size):
        tokens = torch.cat(
            [clip.tokenize(prompt) for prompt in prompts[start : start + batch_size]]
        ).to(device)
        encoded = text_model.encode_text(tokens).float()
        features.append(F.normalize(encoded, dim=-1))
    return torch.cat(features, dim=0), prompts
