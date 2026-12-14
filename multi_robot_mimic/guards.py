"""PartyMimic's loss-spike guards with one decision across all learner ranks."""

import math

import torch
import torch.distributed as dist

from .distributed_ops import is_distributed


class LossGuard:
    def __init__(self, factor):
        self.factor = factor
        self.loss_ema = 0.0
        self.skipped = 0

    def accepts(self, loss, grad_norm):
        avg = torch.where(torch.isfinite(grad_norm), loss.detach().float(), float("nan"))
        if is_distributed():
            dist.all_reduce(avg)
            avg /= dist.get_world_size()
        value = float(avg)
        if not math.isfinite(value) or (self.loss_ema > 0 and value >= self.factor * self.loss_ema):
            self.skipped += 1
            return False
        self.loss_ema = 0.99 * self.loss_ema + 0.01 * value if self.loss_ema > 0 else value
        return True

    def state_dict(self):
        return {"loss_ema": self.loss_ema, "skipped": self.skipped}

    def load_state_dict(self, state):
        self.loss_ema, self.skipped = state["loss_ema"], state["skipped"]
