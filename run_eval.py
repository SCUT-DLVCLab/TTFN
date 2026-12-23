"""Evaluate saved TTFN probability PNGs without loading a model."""

import argparse
import io
import json
from pathlib import Path

import lmdb
import numpy as np
import torch
from PIL import Image

from dataset.config import DATASETS, DOC_SPLITS, SUBSETS, default_config, rwtamper_directory
from inference.evaluate import MaskMetrics


def read_truth(source, threshold):
    with Image.open(source) as mask:
        return torch.from_numpy(np.asarray(mask.convert("L")) > threshold)


def ground_truths(args, names):
    root = args.data_root or Path(default_config(args.dataset).path)
    if args.dataset == "doctamper" and not args.gt_dir:
        split = root / ("DocTamperV1-" + DOC_SPLITS[args.doc_split or "testing"])
        with lmdb.open(str(split), readonly=True, lock=False, readahead=False) as env:
            with env.begin() as txn:
                for name in names:
                    if not name.stem.isdecimal():
                        raise ValueError(f"Expected a numeric DocTamper prediction name: {name}")
                    key = f"label-{int(name.stem):09d}"
                    data = txn.get(key.encode())
                    if data is None:
                        raise ValueError(f"{name}: missing {key} in {split}")
                    yield name, read_truth(io.BytesIO(data), 0)
        return

    directory = args.gt_dir
    if directory is None:
        if args.dataset == "rwtamper":
            directory = rwtamper_directory(root, SUBSETS[args.subset or "osns"]) / "masks"
        else:
            directory = root / "SegmentationClass"
    cutoff = 127 if args.dataset == "rwtamper" else 0
    for name in names:
        yield name, read_truth(directory / name, cutoff)


def read_prediction(path, shape, threshold):
    with Image.open(path) as image:
        if image.mode not in ("1", "L"):
            raise ValueError(f"{path}: expected a grayscale PNG, got mode {image.mode}")
        height, width = shape
        # Older predictions retained the right/bottom padding of 8-aligned inputs.
        padded = ((width + 7) // 8 * 8, (height + 7) // 8 * 8)
        if image.size not in ((width, height), padded):
            raise ValueError(f"{path}: prediction size {image.size}, label size {(width, height)}")
        pixels = np.asarray(image.convert("L"))[:height, :width]
        return torch.from_numpy(pixels > threshold * 255)


def evaluate_saved(args):
    names = sorted(
        path.relative_to(args.pred_dir) for path in args.pred_dir.rglob("*.png") if path.is_file()
    )
    if not names:
        raise ValueError(f"No prediction PNGs in {args.pred_dir}")
    metrics = MaskMetrics(args.dataset)
    for name, truth in ground_truths(args, names):
        pred = read_prediction(args.pred_dir / name, truth.shape, args.threshold)
        metrics.update(pred, truth)
    return {"samples": len(names), **metrics.compute()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument(
        "--pred-dir", "--pred_dir", type=Path, required=True,
        help="Evaluate all saved PNGs under this directory",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-root", type=Path, help="Root of the selected dataset")
    source.add_argument("--gt-dir", "--gt_dir", type=Path, help="Directory of matching label PNGs")
    parser.add_argument("--subset", choices=SUBSETS, help="RWTamper subset (default osns)")
    parser.add_argument("--doc-split", choices=DOC_SPLITS, help="DocTamper split (default testing)")
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Probability cutoff (default 0.5)"
    )
    args = parser.parse_args()
    if args.subset and args.dataset != "rwtamper":
        parser.error("--subset requires --dataset rwtamper")
    if args.doc_split and args.dataset != "doctamper":
        parser.error("--doc-split requires --dataset doctamper")
    if args.gt_dir and (args.subset or args.doc_split):
        parser.error("--gt-dir selects labels directly. Omit --subset and --doc-split.")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    torch.set_num_threads(1)
    try:
        scores = evaluate_saved(args)
    except (OSError, ValueError, lmdb.Error) as error:
        parser.error(str(error))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
