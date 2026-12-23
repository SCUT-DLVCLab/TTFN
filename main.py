"""Train or evaluate the TIFS 2026 TTFN model."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from dataset.config import DATASETS, DOC_SPLITS, SUBSETS, default_config
from inference.runner import run_inference
from utils.log import get_logger
from train.engine import train


def add_arguments(parser, action, dataset=None):
    if dataset is None:
        parser.add_argument("--dataset", choices=DATASETS, required=True)
    else:
        parser.set_defaults(dataset=dataset)
    parser.add_argument("--data-root", help="Root of the selected dataset")
    if dataset in (None, "rwtamper"):
        parser.add_argument("--subset", choices=SUBSETS, help="RWTamper subset (default osns)")
    if dataset in (None, "doctamper"):
        parser.add_argument(
            "--doc-split", choices=DOC_SPLITS, help="DocTamper evaluation split (default testing)"
        )
    parser.add_argument("--ocr-dir", help="OCR mask directory relative to the split root")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--local-rank", "--local_rank", type=int, default=int(os.getenv("LOCAL_RANK", 0))
    )
    if action == "train":
        parser.add_argument("--output-dir", type=Path, help="Directory for logs and checkpoints")
        parser.add_argument("--resume", type=Path, help="Resume from an epoch checkpoint")
        parser.add_argument("--batch-size", type=int, help="Global batch size across all devices")
        parser.add_argument("--grad-accu", type=int, help="Mini-batches per optimizer step")
        parser.add_argument("--epochs", type=int, help="Total training epochs")
        parser.add_argument("--no-pretrained", action="store_true")
        parser.add_argument("--no-amp", action="store_true")
    else:
        parser.add_argument(
            "--checkpoint", type=Path, required=True, help="TTFN checkpoint containing model_state"
        )
        parser.add_argument("--save-dir", type=Path, help="Save probability PNGs here")
        parser.add_argument("--limit", type=int, help="Evaluate only the first N samples")


def parse_args(config=None, action=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if action is None:
        commands = parser.add_subparsers(dest="action", required=True)
        for name, help_text in (("train", "Train TTFN"), ("eval", "Evaluate a TTFN checkpoint")):
            add_arguments(commands.add_parser(name, help=help_text), name)
    else:
        parser.set_defaults(action=action)
        add_arguments(parser, action, config.dataset if config is not None else None)

    opts = parser.parse_args()
    args = config if config is not None else default_config(opts.dataset)
    if getattr(opts, "subset", None):
        if opts.dataset != "rwtamper":
            parser.error("--subset requires --dataset rwtamper")
        args.osn = SUBSETS[opts.subset]
    if getattr(opts, "doc_split", None):
        if opts.dataset != "doctamper":
            parser.error("--doc-split requires --dataset doctamper")
        args.val_dataset = "DocTamperV1-" + DOC_SPLITS[opts.doc_split]
    for option, key in (
        ("data_root", "path"),
        ("ocr_dir", "ocr_dir"),
        ("workers", "workers"),
        ("threshold", "threshold"),
        ("batch_size", "train_bs"),
        ("grad_accu", "grad_accu"),
        ("epochs", "num_epochs"),
    ):
        value = getattr(opts, option, None)
        if value is not None:
            args[key] = value
    if args.workers < 0 or not 0 <= args.threshold <= 1:
        parser.error("Expected nonnegative --workers and --threshold in [0, 1]")

    if opts.action == "train":
        if min(args.train_bs, args.grad_accu, args.num_epochs) < 1:
            parser.error("Batch size, accumulation steps and epoch count must be positive")
        if opts.no_pretrained:
            args.pretrained = False
        if opts.no_amp:
            args.amp = False
        if not opts.output_dir:
            directory = Path("outputs/ttfn") / args.dataset
            if args.dataset == "rwtamper":
                directory /= args.osn
            opts.output_dir = opts.resume.parent if opts.resume else directory / "rgb"
        path = opts.resume
    else:
        if opts.limit is not None and opts.limit < 1:
            parser.error("--limit must be positive")
        path = opts.checkpoint
    if path and not path.is_file():
        parser.error(f"Checkpoint not found: {path}")
    return args, opts


def main(config=None, action=None):
    args, opts = parse_args(config, action)
    world = int(os.getenv("WORLD_SIZE", 1))
    rank = int(os.getenv("RANK", 0))
    device = torch.device("cpu")
    if opts.device == "cuda":
        device = torch.device("cuda", opts.local_rank)
        torch.cuda.set_device(device)
    if world > 1:
        if device.type != "cuda":
            raise ValueError("Use a single process for CPU runs")
        dist.init_process_group("nccl")
    try:
        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)
        if opts.action == "train":
            folder = opts.output_dir
            folder.mkdir(parents=True, exist_ok=True)
            if not opts.resume and any(
                (folder / name).exists() for name in ("best.pth", "latest.pth")
            ):
                raise FileExistsError(
                    f"Existing experiment in {folder}. Choose --output-dir or --resume"
                )
            logger = get_logger(folder / "train.log", distributed_rank=rank)
            train(
                args,
                device,
                rank,
                world,
                folder,
                opts.resume,
                logger,
                ocr_dir=opts.ocr_dir,
            )
        else:
            run_inference(args, opts, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
