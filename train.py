#!/usr/bin/env python3
"""Train the DNMPL ImageNet-1K 16-shot main experiment."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from dassl.config import get_cfg_default
from dassl.engine import build_trainer
from dassl.utils import collect_env_info, set_random_seed, setup_logger
from yacs.config import CfgNode as CN

import datasets.imagenet  # noqa: F401  Register the ImageNet dataset.
import trainers.dnmpl  # noqa: F401  Register the DNMPL trainer.


ROOT = Path(__file__).resolve().parent


def extend_cfg(cfg):
    """Register DNMPL options before loading the YAML configuration."""
    cfg.TRAINER.DNMPL = CN()
    method = cfg.TRAINER.DNMPL
    method.N_CTX = 2
    method.CTX_INIT = "a photo of a"
    method.PREC = "amp"
    method.PROMPT_DEPTH = 10
    method.POS_EPOCHS = 30
    method.POS_LR_SCHED_EPOCHS = 30
    method.ALPHA = 1.0
    method.NEG_ALPHA_WARMUP_EPOCHS = 0
    method.NEG_FREEZE_SHALLOW = True
    method.NEG_LR_START = 5e-6
    method.NEG_LR_PEAK = 5e-5
    method.NEG_LR_END = 1e-5
    method.NEG_LR_WARMUP_EPOCHS = 1
    method.DEVIATION_THRESHOLD = 0.09

    cfg.DATASET.SUBSAMPLE_CLASSES = "all"
    cfg.TRAIN.CHECKPOINT_FREQ = 0


def setup_cfg(args):
    cfg = get_cfg_default()
    extend_cfg(cfg)
    cfg.merge_from_file(args.dataset_config)
    cfg.merge_from_file(args.config)
    cfg.DATASET.ROOT = args.root
    cfg.OUTPUT_DIR = args.output_dir
    cfg.RESUME = ""
    cfg.SEED = args.seed
    cfg.TRAINER.NAME = "DNMPL"
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def main(args):
    cfg = setup_cfg(args)
    if cfg.SEED >= 0:
        set_random_seed(cfg.SEED)
    setup_logger(cfg.OUTPUT_DIR)
    if torch.cuda.is_available() and cfg.USE_CUDA:
        torch.backends.cudnn.benchmark = True

    print(f"Configuration:\n{cfg}")
    print(f"Environment:\n{collect_env_info()}")
    trainer = build_trainer(cfg)
    if not args.no_train:
        trainer.train()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=os.environ.get("DNMPL_DATA_ROOT", "./data"),
        help="Dataset root containing imagenet/",
    )
    parser.add_argument("--output-dir", default="./outputs/imagenet_16shot_seed1")
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs/trainers/DNMPL/vit_b16_16shot.yaml"),
    )
    parser.add_argument(
        "--dataset-config",
        default=str(ROOT / "configs/datasets/imagenet.yaml"),
    )
    parser.add_argument("--no-train", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
