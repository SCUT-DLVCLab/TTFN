"""TTFN training, checkpointing and dataset construction."""

import math
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from dataset.RTM import RTMDataset
from dataset.RWTamper import RWTamperDataset
from inference.evaluate import evaluate, model_inputs
from loss.ugo import UGOLoss
from utils.lr_sched import adjust_learning_rate
from model.TTFN import TTFN


def make_loader(args, train, rank, world_size, device, limit=None):
    if args.dataset == "doctamper":
        from dataset.Doctamper import DocDataset, DocValDataset

        dataset = DocDataset(args) if train else DocValDataset(args, name=args.val_dataset)
    else:
        cls = RWTamperDataset if args.dataset == "rwtamper" else RTMDataset
        dataset = cls(args, "train" if train else "val")
    if train:
        if args.train_bs % world_size:
            raise ValueError("Global batch size must be divisible by world size")
        sampler = DistributedSampler(dataset, world_size, rank, shuffle=True, seed=args.seed)
        batch_size = args.train_bs // world_size
    else:
        # Uneven shards avoid the duplicate tail samples in DistributedSampler.
        stop = len(dataset) if limit is None else min(len(dataset), limit)
        sampler = range(rank, stop, world_size)
        batch_size = args.val_bs
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=train,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )


def load_model(device, checkpoint=None, pretrained=False):
    model = TTFN(pretrained=pretrained and not checkpoint)
    state = {}
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state.pop("model_state"), strict=True)
    return model.to(device), state


def train_epoch(model, loader, optimizer, scaler, criterion, device, epoch, args, logger):
    model.train()
    loader.sampler.set_epoch(epoch)
    steps = math.ceil(len(loader) / args.grad_accu)
    running = 0.0
    for i, batch in enumerate(loader):
        offset = i % args.grad_accu
        if offset == 0:
            optimizer.zero_grad(set_to_none=True)
            group_size = min(args.grad_accu, len(loader) - i)
            step = epoch * steps + i // args.grad_accu
            lr = adjust_learning_rate(optimizer, step, steps, args)
        update = offset + 1 == group_size
        distributed = isinstance(model, DistributedDataParallel)
        with model.no_sync() if distributed and not update else nullcontext():
            with autocast(enabled=scaler.is_enabled()):
                logits = model(*model_inputs(batch, device))
                loss = criterion(logits, batch["mask"].to(device))
            scaler.scale(loss / group_size).backward()
        running += loss.detach().item()
        if update:
            scaler.step(optimizer)
            scaler.update()
        if (i + 1) % args.print_step == 0 or i + 1 == len(loader):
            logger.info(
                "Epoch %d, batch %d/%d, lr %.6g, mean loss %.5f",
                epoch + 1,
                i + 1,
                len(loader),
                lr,
                running / (i + 1),
            )


def train(args, device, rank, world_size, output, resume, logger, *, ocr_dir=None):
    model, state = load_model(device, resume, args.pretrained)
    if resume:
        args.ocr_dir = ocr_dir or state.get("ocr_dir", args.ocr_dir)
    logger.info("Device %s, world size %d\n%s", device, world_size, args)
    train_loader = make_loader(args, True, rank, world_size, device)
    val_loader = make_loader(args, False, rank, world_size, device)
    if not len(train_loader):
        raise ValueError("Training set smaller than one batch")
    logger.info(
        "Training on %d samples, evaluating %d", len(train_loader.dataset), len(val_loader.dataset)
    )
    if world_size > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=5e-4, betas=(0.9, 0.999)
    )
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")
    criterion = UGOLoss(uncertainty=args.weight)
    start, best = 0, -1.0
    if resume:
        optimizer.load_state_dict(state["optimizer_state"])
        if "scaler_state" in state and state["scaler_state"] and scaler.is_enabled():
            scaler.load_state_dict(state["scaler_state"])
        start = state["epoch_state"] + 1
        previous = state["best_score"]
        # Some old DocTamper latest.pth files contain a dictionary of metrics.
        if isinstance(previous, dict):
            previous = previous.get("F score", previous.get("F1", -1.0))
        best = float(previous)
        if start >= args.num_epochs:
            raise ValueError(f"Checkpoint already completed {start} epochs. Set a higher --epochs")
    del state
    bare = model.module if world_size > 1 else model
    for epoch in range(start, args.num_epochs):
        train_epoch(model, train_loader, optimizer, scaler, criterion, device, epoch, args, logger)
        improved = False
        if (epoch + 1) % args.val_epoch == 0 or epoch + 1 == args.num_epochs:
            scores = evaluate(bare, val_loader, device, args.dataset, args.threshold)
            logger.info("Validation %s", scores)
            improved = scores["F1"] > best
            best = max(best, scores["F1"])
        if rank == 0:
            checkpoint = dict(
                model_state=bare.state_dict(),
                optimizer_state=optimizer.state_dict(),
                epoch_state=epoch,
                best_score=best,
                scaler_state=scaler.state_dict(),
                ocr_dir=args.ocr_dir,
            )
            for filename in ["latest.pth", "best.pth"] if improved else ["latest.pth"]:
                path = Path(output) / filename
                temporary = path.with_suffix(".tmp")
                torch.save(checkpoint, temporary)
                temporary.replace(path)
        if world_size > 1:
            dist.barrier()
