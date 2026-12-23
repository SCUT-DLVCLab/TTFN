import math


def adjust_learning_rate(optimizer, iter, iter_epoch, args):
    """Linear warmup and half-cycle cosine decay, indexed by optimizer step."""
    warmup = args["warmup_iter"]
    peak, minimum = args["lr"], args["lr_min"]
    if iter < warmup:
        lr = peak * (iter + 1) / warmup
    else:
        remaining = max(1, args["num_epochs"] * iter_epoch - warmup - 1)
        progress = min(1.0, (iter - warmup) / remaining)
        lr = minimum + (peak - minimum) * 0.5 * (1 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)
    return lr
