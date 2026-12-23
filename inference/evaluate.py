"""Shared full-image and sliding-window evaluation for TTFN."""

from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image


def model_inputs(batch, device):
    image, pca, dct, qt, char, line = (
        batch[key].to(device, non_blocking=True)
        for key in ("img", "pca", "dct", "qt", "char_mask", "line_mask")
    )
    return image, pca, dct, qt.float().unsqueeze(1), char, line


def _starts(length, window, stride):
    last = max(0, length - window)
    yield from range(0, last, stride)
    yield last


@torch.no_grad()
def sliding_window(model, image, pca, dct, qt, char, line, window=512, stride=512):
    """Average logits in overlapping edge tiles. QT is shared across tiles."""
    if not 0 < stride <= window or stride % 8 or window % 8:
        raise ValueError("Expected 8-aligned 0 < stride <= window")
    b, _, height, width = image.shape
    logits = image.new_zeros((b, 1, height, width))
    counts = image.new_zeros((1, 1, height, width))
    for top in _starts(height, window, stride):
        for left in _starts(width, window, stride):
            tile = (..., slice(top, top + window), slice(left, left + window))
            logits[tile] += model(image[tile], pca[tile], dct[tile], qt, char[tile], line[tile])
            counts[tile] += 1
    return logits / counts


def _counts(pred, truth):
    return torch.stack(((pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()))


def calculate_metrics(tp, fp, fn):
    """Compute precision, recall, F1 and IoU from pooled counts."""
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    iou = tp / (tp + fp + fn + 1e-9)
    return precision, recall, f1, iou


def _doc_image_stats(counts):
    """Sum precision, recall and sample count only for nonempty ground truth."""
    tp, fp, fn = counts.double().unbind()
    valid = (tp + fn > 0).double()
    return torch.stack((tp / (tp + fp).clamp_min(1), tp / (tp + fn).clamp_min(1), valid))


class MaskMetrics:
    """Accumulate one pair of binary masks at a time, online or from PNGs."""

    def __init__(self, dataset, device="cpu"):
        self.dataset = dataset
        self.counts = torch.zeros(6, dtype=torch.long, device=device)
        if dataset == "doctamper":
            self.doc_stats = torch.zeros(3, dtype=torch.float64, device=device)

    def update(self, pred, truth):
        pixel_counts = _counts(pred, truth)
        self.counts[:3] += pixel_counts
        if self.dataset == "doctamper":
            self.doc_stats += _doc_image_stats(pixel_counts)
        elif self.dataset == "rtm":
            self.counts[3:] += _counts(pred.any(), truth.any())

    def compute(self):
        counts = self.counts.clone()
        if dist.is_initialized():
            dist.all_reduce(counts)
        values = counts.tolist()
        precision, recall, f1, iou = calculate_metrics(*values[:3])
        if self.dataset == "doctamper":
            # Average per-image P and R across uneven shards. IoU uses all pixels.
            stats = self.doc_stats.clone()
            if dist.is_initialized():
                dist.all_reduce(stats)
            sum_p, sum_r, n = stats.tolist()
            if not n:
                raise ValueError("DocTamper evaluation has no nonempty ground-truth masks")
            precision, recall = sum_p / n, sum_r / n
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
        result = {"Precision": precision, "Recall": recall, "F1": f1, "IoU": iou}
        if self.dataset == "rtm":
            result["I-F1"] = calculate_metrics(*values[3:])[2]
        return result


def save_probability(directory, name, probability):
    path = Path(directory) / Path(name).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = (probability * 255).to(torch.uint8).cpu().numpy()
    Image.fromarray(pixels).save(path)


@torch.no_grad()
def evaluate(model, loader, device, dataset, threshold=0.5, save_dir=None):
    model.eval()
    metrics = MaskMetrics(dataset, device)
    for batch in loader:
        inputs = model_inputs(batch, device)
        logits = sliding_window(model, *inputs) if dataset == "rwtamper" else model(*inputs)
        sizes = zip(*batch["original_size"])
        for i, (name, size) in enumerate(zip(batch["name"], sizes)):
            h, w = map(int, size)
            prob = logits[i, 0, :h, :w].sigmoid()
            truth = batch["mask"][i, 0, :h, :w].to(device).bool()
            metrics.update(prob > threshold, truth)
            if save_dir:
                save_probability(save_dir, name, prob)
    return metrics.compute()
