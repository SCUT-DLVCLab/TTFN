"""Load a TTFN checkpoint and evaluate its predictions."""

import json

from train.engine import load_model, make_loader

from .evaluate import evaluate


def run_inference(args, opts, device, rank, world):
    model, state = load_model(device, opts.checkpoint)
    if not opts.ocr_dir:
        args.ocr_dir = state.get("ocr_dir", args.ocr_dir)
    del state
    loader = make_loader(args, False, rank, world, device, opts.limit)
    if rank == 0:
        print(
            f"{args.dataset} on {device}, PCA=rgb, OCR={args.ocr_dir}, "
            f"samples={min(opts.limit or len(loader.dataset), len(loader.dataset))}",
            flush=True,
        )
    scores = evaluate(model, loader, device, args.dataset, args.threshold, opts.save_dir)
    if rank == 0:
        print(json.dumps(scores, indent=2))
