#!/usr/bin/env python3
"""Evaluate one DNMPL checkpoint with the paper's four-interaction score.

The wrapper intentionally evaluates one checkpoint and one seed at a time.
Use ``scripts/aggregate_3seeds.py`` after all three runs have completed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from dassl.engine import build_trainer
from dassl.utils import load_checkpoint, set_random_seed, setup_logger
from tqdm import tqdm

import datasets.imagenet  # noqa: F401
import trainers.dnmpl  # noqa: F401
from clip.clip import _transform
from train import ROOT, setup_cfg
from utils.cgns import (
    DEFAULT_NEGATIVE_TEMPLATES,
    accumulate_soft_confusion,
    encode_cgns_prototypes,
    select_cgns_concepts,
)
from utils.detection_util import get_measures
from utils.scoring import dnmpl_score
from utils.train_eval_util import set_ood_loader_ImageNet, set_val_loader


DEFAULT_DATASETS = [
    "SSB-Hard",
    "NINCO",
    "iNaturalist",
    "SUN",
    "Places",
    "Textures",
    "OpenImage-O",
]

GROUPS = OrderedDict(
    [
        ("Standard", ["iNaturalist", "SUN", "Places", "Textures"]),
        ("Near-OOD", ["SSB-Hard", "NINCO"]),
        ("Far-OOD", ["iNaturalist", "Textures", "OpenImage-O"]),
        (
            "OODV1.5 Overall",
            ["SSB-Hard", "NINCO", "iNaturalist", "Textures", "OpenImage-O"],
        ),
    ]
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(items: list[str]) -> str:
    payload = "\n".join(items).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_json(value) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_checkpoint(value: str) -> Path:
    """Resolve a direct checkpoint file or a directory containing one."""
    path = Path(value).expanduser().resolve()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")

    direct = path / "DNMPL" / "checkpoint_selected"
    if direct.is_file():
        return direct
    matches = sorted(path.rglob("checkpoint_selected"))
    matches = [candidate for candidate in matches if candidate.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one selected checkpoint under {path}, found {len(matches)}"
        )
    return matches[0]


def load_checkpoint_strict(model, checkpoint_path: Path) -> int:
    """Load a legacy checkpoint while regenerating class-dependent buffers."""
    checkpoint = load_checkpoint(str(checkpoint_path))
    if "state_dict" not in checkpoint:
        raise KeyError("checkpoint has no state_dict")
    state_dict = dict(checkpoint["state_dict"])
    regenerated = {
        "prompt_learner.token_prefix",
        "prompt_learner.token_suffix",
    }
    for key in regenerated:
        state_dict.pop(key, None)

    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = set(incompatible.missing_keys)
    unexpected = set(incompatible.unexpected_keys)
    if missing != regenerated or unexpected:
        raise RuntimeError(
            "checkpoint/model mismatch: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    return int(checkpoint.get("epoch", -1))


def unpack_images(batch, device: torch.device) -> torch.Tensor:
    if isinstance(batch, dict):
        images = batch.get("img", batch.get("img1"))
        if images is None:
            raise KeyError("batch dictionary has no img or img1 entry")
    elif isinstance(batch, (tuple, list)) and batch:
        images = batch[0]
    else:
        raise TypeError(f"unsupported batch type: {type(batch)}")
    return images.to(device, non_blocking=True)


@torch.inference_mode()
def score_loader(
    model,
    loader,
    negative_text_features: torch.Tensor,
    response_temperature: float,
    device: torch.device,
    max_batches: int = 0,
) -> np.ndarray:
    chunks = []
    model.eval()
    logit_scale = model.logit_scale.exp().detach()
    for batch_index, batch in enumerate(tqdm(loader, desc="score", leave=False)):
        if max_batches > 0 and batch_index >= max_batches:
            break
        images = unpack_images(batch, device)
        logits_pp, logits_np, z_pos, z_neg, _ = model(
            images, return_features=True, grl_alpha=0.0
        )
        scores = dnmpl_score(
            logits_pp,
            logits_np,
            z_pos,
            z_neg,
            negative_text_features,
            logit_scale=logit_scale,
            response_temperature=response_temperature,
        )
        chunks.append(scores.cpu().numpy())
    if not chunks:
        raise RuntimeError("data loader produced no samples")
    return np.concatenate(chunks, axis=0)


def metrics_from_scores(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict:
    # DNMPL S(x) moves toward zero for OOD. get_measures treats its first
    # argument as the positive (ID) class, hence the sign reversal here.
    auroc, aupr, fpr95 = get_measures(-id_scores, -ood_scores)
    return {
        "FPR95": 100.0 * float(fpr95),
        "AUROC": 100.0 * float(auroc),
        "AUPR_ID": 100.0 * float(aupr),
        "num_id": int(id_scores.size),
        "num_ood": int(ood_scores.size),
    }


def aggregate_groups(per_dataset: dict[str, dict]) -> dict[str, dict]:
    output = OrderedDict()
    for group_name, dataset_names in GROUPS.items():
        present = [name for name in dataset_names if name in per_dataset]
        if not present:
            continue
        output[group_name] = {
            metric: float(np.mean([per_dataset[name][metric] for name in present]))
            for metric in ("FPR95", "AUROC", "AUPR_ID")
        }
        output[group_name]["datasets"] = present
    return output


def load_or_build_cgns(args, trainer, id_loader, output_dir: Path):
    classnames = [name.replace("_", " ") for name in trainer.classnames]
    classnames_hash = sha256_text(classnames)
    manifest_path = Path(args.cgns_manifest).expanduser() if args.cgns_manifest else None
    if manifest_path is not None:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = payload["records"] if isinstance(payload, dict) else payload
        if len(records) != args.num_concepts:
            raise ValueError(
                f"CGNS manifest contains {len(records)} concepts, expected {args.num_concepts}"
            )
        if isinstance(payload, dict) and payload.get("classnames_sha256") not in (
            None,
            classnames_hash,
        ):
            raise ValueError("CGNS manifest was built with a different class-name order")
        if isinstance(payload, dict) and payload.get("templates") not in (
            None,
            args.negative_templates,
        ):
            raise ValueError("CGNS manifest uses different negative templates")
        if isinstance(payload, dict) and int(
            payload.get("per_class_topk", args.per_class_topk)
        ) != int(args.per_class_topk):
            raise ValueError("CGNS manifest uses a different per-class top-k")
        for record in records:
            class_index = int(record["class_index"])
            if not 0 <= class_index < len(classnames):
                raise ValueError(f"invalid CGNS class index: {class_index}")
            if record["concept"] != classnames[class_index]:
                raise ValueError(
                    f"CGNS concept does not match class index {class_index}: "
                    f"{record['concept']!r} != {classnames[class_index]!r}"
                )
        source = "manifest"
    else:
        confusion = accumulate_soft_confusion(
            trainer.model,
            id_loader,
            num_classes=len(trainer.classnames),
            device=trainer.device,
            logit_temperature=args.response_temperature,
            max_batches=args.cgns_max_batches,
        )
        records = select_cgns_concepts(
            confusion,
            trainer.classnames,
            per_class_topk=args.per_class_topk,
            num_concepts=args.num_concepts,
        )
        source = "rebuilt"

    features, prompts = encode_cgns_prototypes(
        records,
        trainer.clean_clip_model,
        trainer.device,
        templates=args.negative_templates,
        batch_size=args.text_batch_size,
    )
    payload = {
        "construction": "per-class soft-confusion top-k; global frequency then mass",
        "source": source,
        "num_concepts": len(records),
        "num_prompts": len(prompts),
        "per_class_topk": args.per_class_topk,
        "max_batches": args.cgns_max_batches,
        "templates": args.negative_templates,
        "classnames_sha256": classnames_hash,
        "records": records,
    }
    (output_dir / "cgns_selection.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return features, payload


def write_metric_tables(output_dir: Path, per_dataset: dict, groups: dict) -> None:
    with (output_dir / "dataset_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "FPR95", "AUROC", "AUPR_ID", "num_id", "num_ood"])
        for dataset, metrics in per_dataset.items():
            writer.writerow(
                [dataset]
                + [metrics[key] for key in ("FPR95", "AUROC", "AUPR_ID", "num_id", "num_ood")]
            )

    with (output_dir / "group_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "FPR95", "AUROC", "AUPR_ID", "datasets"])
        for group, metrics in groups.items():
            writer.writerow(
                [group]
                + [metrics[key] for key in ("FPR95", "AUROC", "AUPR_ID")]
                + [";".join(metrics["datasets"])]
            )


def main(args: argparse.Namespace) -> None:
    if len(args.datasets) != len(DEFAULT_DATASETS) or set(args.datasets) != set(
        DEFAULT_DATASETS
    ):
        raise ValueError(
            "Main evaluation requires all seven Standard/OODV1.5 datasets exactly once"
        )
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = resolve_checkpoint(args.checkpoint)

    # setup_cfg also performs the standard Dassl dataset/trainer YAML merge.
    args.root = args.data_root
    args.config = args.trainer_config
    args.no_train = True
    args.opts = []
    cfg = setup_cfg(args)

    set_random_seed(args.seed)
    setup_logger(str(output_dir))
    trainer = build_trainer(cfg)
    expected_setting = {
        "backbone": "ViT-B/16",
        "num_shots": 16,
        "prompt_depth": 10,
        "context_tokens": 2,
    }
    actual_setting = {
        "backbone": cfg.MODEL.BACKBONE.NAME,
        "num_shots": int(cfg.DATASET.NUM_SHOTS),
        "prompt_depth": int(cfg.TRAINER.DNMPL.PROMPT_DEPTH),
        "context_tokens": int(cfg.TRAINER.DNMPL.N_CTX),
    }
    if actual_setting != expected_setting:
        raise RuntimeError(
            f"paper evaluator requires {expected_setting}, received {actual_setting}"
        )
    if len(trainer.classnames) != 1000:
        raise RuntimeError(f"expected 1,000 ImageNet classes, found {len(trainer.classnames)}")
    epoch = load_checkpoint_strict(trainer.model, checkpoint_path)
    trainer.model.eval()

    preprocess = _transform(cfg.INPUT.SIZE[0])
    loader_args = SimpleNamespace(
        root=args.data_root,
        ood_root=args.ood_root,
        in_dataset="imagenet",
        batch_size=args.batch_size,
        num_workers=args.workers,
    )
    id_loader = set_val_loader(loader_args, preprocess)
    negative_features, cgns_payload = load_or_build_cgns(
        args, trainer, id_loader, output_dir
    )

    scores_dir = output_dir / "scores"
    scores_dir.mkdir(exist_ok=True)
    id_scores = score_loader(
        trainer.model,
        id_loader,
        negative_features,
        args.response_temperature,
        trainer.device,
        args.max_batches,
    )
    np.savez_compressed(scores_dir / "ImageNet_ID.npz", score=id_scores)

    per_dataset = OrderedDict()
    for dataset in args.datasets:
        loader = set_ood_loader_ImageNet(
            loader_args, dataset, preprocess, batch_size=args.batch_size
        )
        ood_scores = score_loader(
            trainer.model,
            loader,
            negative_features,
            args.response_temperature,
            trainer.device,
            args.max_batches,
        )
        np.savez_compressed(scores_dir / f"{dataset}.npz", score=ood_scores)
        per_dataset[dataset] = metrics_from_scores(id_scores, ood_scores)
        print(
            f"{dataset}: FPR95={per_dataset[dataset]['FPR95']:.2f}, "
            f"AUROC={per_dataset[dataset]['AUROC']:.2f}"
        )

    groups = aggregate_groups(per_dataset)
    write_metric_tables(output_dir, per_dataset, groups)
    metadata = {
        "method": "DNMPL",
        "seed": args.seed,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_epoch": epoch,
        "backbone": cfg.MODEL.BACKBONE.NAME,
        "num_shots": cfg.DATASET.NUM_SHOTS,
        "prompt_depth": cfg.TRAINER.DNMPL.PROMPT_DEPTH,
        "context_tokens": cfg.TRAINER.DNMPL.N_CTX,
        "response_temperature": args.response_temperature,
        "score": "four-interaction response mass with maximum positive response",
        "score_direction": "larger (closer to zero) indicates OOD",
        "num_cgns_concepts": cgns_payload["num_concepts"],
        "num_cgns_prompts": cgns_payload["num_prompts"],
        "cgns_per_class_topk": cgns_payload["per_class_topk"],
        "cgns_templates": cgns_payload["templates"],
        "cgns_max_batches": cgns_payload["max_batches"],
        "cgns_selection_sha256": sha256_json(
            {
                "records": cgns_payload["records"],
                "templates": cgns_payload["templates"],
            }
        ),
        "classnames_sha256": sha256_text(
            [name.replace("_", " ") for name in trainer.classnames]
        ),
        "implementation_sha256": {
            "scoring": sha256_file(ROOT / "utils/scoring.py"),
            "cgns": sha256_file(ROOT / "utils/cgns.py"),
            "trainer_config": sha256_file(Path(args.trainer_config).resolve()),
            "dataset_config": sha256_file(Path(args.dataset_config).resolve()),
        },
        "datasets": list(per_dataset),
        "per_dataset": per_dataset,
        "groups": groups,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate one DNMPL main-experiment checkpoint"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--data-root",
        default=os.environ.get("DNMPL_DATA_ROOT", "./data"),
        help="Root containing imagenet/{train,val,classnames.txt,split_fewshot}",
    )
    parser.add_argument(
        "--ood-root",
        default=os.environ.get("DNMPL_OOD_ROOT", "./ood_data"),
    )
    parser.add_argument("--output-dir", default="./outputs/eval_seed1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--dataset-config", default=str(ROOT / "configs/datasets/imagenet.yaml")
    )
    parser.add_argument(
        "--trainer-config",
        default=str(ROOT / "configs/trainers/DNMPL/vit_b16_16shot.yaml"),
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--cgns-max-batches", type=int, default=0)
    parser.add_argument("--cgns-manifest", default="")
    parser.add_argument("--num-concepts", type=int, default=128)
    parser.add_argument("--per-class-topk", type=int, default=3)
    parser.add_argument("--response-temperature", type=float, default=100.0)
    parser.add_argument(
        "--negative-templates", nargs="+", default=list(DEFAULT_NEGATIVE_TEMPLATES)
    )
    parser.add_argument("--text-batch-size", type=int, default=512)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
