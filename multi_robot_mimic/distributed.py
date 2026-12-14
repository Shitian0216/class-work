"""One learner replica per torchrun process, with shared training statistics."""
from contextlib import contextmanager
import os

import torch
import torch.distributed as dist

from .distributed_ops import is_distributed, world_size


@contextmanager
def training_device(requested):
    device = torch.device(requested)
    if device.type == "cuda":
        index = int(os.environ.get("LOCAL_RANK", device.index or 0))
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {index} is unavailable; check CUDA_VISIBLE_DEVICES")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        if device.type == "cuda":
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
    try:
        yield device
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@torch.no_grad()
def merge_moments(mean, variance, count):
    """Combine batch moments, including between-replica variance and masks."""
    if not is_distributed():
        return mean, variance, count
    packed = torch.stack((count.expand_as(mean), mean, variance))
    batches = [torch.empty_like(packed) for _ in range(world_size())]
    dist.all_gather(batches, packed)
    counts, means, variances = torch.stack(batches, dim=1)
    total = counts.sum(dim=0)
    weights = counts / total.clamp_min(1e-8)
    mean = (weights * means).sum(dim=0)
    variance = (weights * (variances + (means - mean).square())).sum(dim=0)
    return mean, variance, total if count.ndim else total.flatten()[0]
