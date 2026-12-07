#!/usr/bin/env python3
"""Aggregate independently generated DNMPL metrics.json files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


METRICS = ("FPR95", "AUROC", "AUPR_ID")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_metrics(path_string: str) -> Path:
    path = Path(path_string).expanduser().resolve()
    if path.is_dir():
        path = path / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def mean_and_sample_sd(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sample_sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
    }


def validate(runs: list[dict]) -> None:
    if len(runs) != 3:
        raise ValueError(f"exactly three runs are required, received {len(runs)}")
    seeds = [int(run["seed"]) for run in runs]
    if len(set(seeds)) != 3:
        raise ValueError(f"seed identifiers must be distinct, received {seeds}")

    reference = runs[0]
    invariant_keys = (
        "method",
        "backbone",
        "num_shots",
        "prompt_depth",
        "context_tokens",
        "response_temperature",
        "score",
        "num_cgns_concepts",
        "num_cgns_prompts",
        "cgns_per_class_topk",
        "cgns_templates",
        "cgns_max_batches",
        "classnames_sha256",
        "implementation_sha256",
        "datasets",
    )
    for run in runs[1:]:
        for key in invariant_keys:
            if run.get(key) != reference.get(key):
                raise ValueError(f"runs disagree on {key}")
        if set(run["per_dataset"]) != set(reference["per_dataset"]):
            raise ValueError("runs have different per-dataset result sets")
        if set(run["groups"]) != set(reference["groups"]):
            raise ValueError("runs have different aggregate groups")


def aggregate_records(runs: list[dict], key: str) -> dict:
    names = list(runs[0][key])
    output = {}
    for name in names:
        output[name] = {
            metric: mean_and_sample_sd([run[key][name][metric] for run in runs])
            for metric in METRICS
        }
        if key == "groups":
            output[name]["datasets"] = runs[0][key][name]["datasets"]
    return output


def write_csv(path: Path, records: dict, name_header: str) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [name_header]
            + [field for metric in METRICS for field in (f"{metric}_mean", f"{metric}_sample_sd")]
        )
        for name, result in records.items():
            row = [name]
            for metric in METRICS:
                row.extend([result[metric]["mean"], result[metric]["sample_sd"]])
            writer.writerow(row)


def main(args: argparse.Namespace) -> None:
    paths = [resolve_metrics(item) for item in args.inputs]
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    validate(runs)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    per_dataset = aggregate_records(runs, "per_dataset")
    groups = aggregate_records(runs, "groups")
    payload = {
        "method": runs[0]["method"],
        "seeds": sorted(int(run["seed"]) for run in runs),
        "estimator": "arithmetic mean and sample standard deviation (ddof=1)",
        "input_sha256_by_seed": {
            str(run["seed"]): sha256_file(path) for run, path in zip(runs, paths)
        },
        "cgns_selection_sha256_by_seed": {
            str(run["seed"]): run.get("cgns_selection_sha256") for run in runs
        },
        "per_dataset": per_dataset,
        "groups": groups,
    }
    (output_dir / "metrics_3seed.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(output_dir / "dataset_metrics_3seed.csv", per_dataset, "dataset")
    write_csv(output_dir / "group_metrics_3seed.csv", groups, "group")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate three DNMPL runs")
    parser.add_argument(
        "inputs", nargs="+", help="Three metrics.json files or their parent directories"
    )
    parser.add_argument("--output-dir", default="./outputs/aggregate_3seeds")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
