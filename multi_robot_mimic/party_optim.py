"""Optimizer: Muon (hidden matrices) + Adam.

- ``MuonAdam``: Muon (Jordan et al. 2024; torch.optim.Muon) on the hidden weight matrices of the given MLPs, Adam on
  their first and last Linear and on all vectors. Muon's step is rescaled to the update RMS of Adam
  (adjust_lr_fn='match_rms_adamw', Liu et al. 2025), so the Adam learning rate is reused unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _linears(m: nn.Module) -> list[nn.Linear]:
    return [x for x in m.modules() if isinstance(x, nn.Linear)]


class FlatAdam:
    """Adam (torch.optim.Adam's arithmetic, capturable: the learning rate is a 0-dim device tensor) on parameters that
    become views of one flat buffer, their gradients views of another, so a step is a few elementwise kernels over
    all elements. The fused multi-tensor Adam runs one thread block per 65536 elements: a handful of blocks for the
    critic, 0.27 ms per step on an RTX 4090 against ~0.03 ms here."""

    def __init__(self, params, lr: float, betas=(0.9, 0.999), eps: float = 1e-8):
        params = [p for p in params if p.requires_grad]
        dev = params[0].device
        n = sum(p.numel() for p in params)
        self.flat = torch.empty(n, device=dev)
        self.gflat = torch.zeros(n, device=dev)
        o = 0
        for p in params:
            k = p.numel()
            self.flat[o : o + k].copy_(p.detach().flatten())
            p.data = self.flat[o : o + k].view_as(p)
            p.grad = self.gflat[o : o + k].view_as(p)
            o += k
        self.m, self.v = torch.zeros_like(self.flat), torch.zeros_like(self.flat)
        self.n_step = torch.zeros((), device=dev)
        self.betas, self.eps = betas, eps
        self.param_groups = [{"params": params, "lr": torch.tensor(float(lr), device=dev)}]

    def zero_grad(self, set_to_none: bool = True):
        self.gflat.zero_()  # the gradients stay views of gflat

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None):
        """``ok``: optional 0-dim bool device tensor; where it is false the step is skipped (parameters, moments and
        the step count unchanged) without a host read."""
        b1, b2 = self.betas
        if ok is None:
            self.n_step.add_(1)
            self.m.lerp_(self.gflat, 1 - b1)
            self.v.mul_(b2).addcmul_(self.gflat, self.gflat, value=1 - b2)
        else:
            self.n_step.add_(ok.float())
            self.m.copy_(torch.where(ok, self.m.lerp(self.gflat, 1 - b1), self.m))
            self.v.copy_(torch.where(ok, self.v * b2 + (1 - b2) * self.gflat * self.gflat, self.v))
        bc1 = 1 - torch.pow(b1, self.n_step.clamp(min=1))
        bc2 = 1 - torch.pow(b2, self.n_step.clamp(min=1))
        denom = (self.v.sqrt() / bc2.sqrt()).add_(self.eps)
        d = self.m / denom * (self.param_groups[0]["lr"] / bc1)
        self.flat.sub_(d if ok is None else torch.where(ok, d, 0.0))

    def state_dict(self):
        return {"flat_adam": True, "m": self.m, "v": self.v, "step": self.n_step}

    def load_state_dict(self, sd: dict):
        assert sd.get("flat_adam"), "optimizer state of another Adam implementation"
        self.m.copy_(sd["m"]), self.v.copy_(sd["v"]), self.n_step.copy_(sd["step"])


class MuonAdam:
    """Muon on hidden matrices of ``mlps`` (all Linear layers except each MLP's first and last), Adam elsewhere.

    ``capturable`` (--cuda_graph): the learning rate is a 0-dim device tensor (set it with ``fill_``), Adam is the
    capturable fused kernel, and the Muon step is done here with the same arithmetic as torch.optim.Muon but with the
    tensor learning rate (torch.optim.Muon reads a tensor lr on the host, so a captured step would freeze it)."""

    def __init__(self, model: nn.Module, mlps: list[nn.Module], lr: float, betas=(0.9, 0.95), fused: bool = True,
                 capturable: bool = False, io: bool = False, flat_adam: bool = False, weight_decay: float = 0.0):  # fmt: skip
        """``io``: the first and last Linear of each MLP on Muon too (Adam only on the vectors). ``flat_adam``: the Adam
        part as FlatAdam (capturable; no gated step). ``weight_decay``: decoupled decay on the Muon group
        (torch.optim.Muon default is 0.1)."""
        hidden = {id(l.weight) for m in mlps for l in (_linears(m) if io else _linears(m)[1:-1])}
        muon = [p for p in model.parameters() if id(p) in hidden]
        adam = [p for p in model.parameters() if id(p) not in hidden and p.requires_grad]
        self.capturable = capturable
        if capturable:
            dev = muon[0].device
            self.muon = torch.optim.Muon(muon, lr=torch.tensor(float(lr), device=dev), weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw")
            if flat_adam:
                self.adam = FlatAdam(adam, lr, betas=betas)
            else:
                self.adam = torch.optim.Adam(adam, lr=torch.tensor(float(lr), device=dev), betas=betas, fused=True, capturable=True)
        else:
            self.muon = torch.optim.Muon(muon, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw")
            self.adam = torch.optim.Adam(adam, lr=lr, betas=betas, fused=fused)

    @property
    def param_groups(self):
        # a property: Optimizer.load_state_dict replaces the group dicts, so a list built in __init__ goes stale on --resume
        return self.muon.param_groups + self.adam.param_groups

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none), self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _muon_step_tensor_lr(self, ok: torch.Tensor | None = None):
        from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

        for g in self.muon.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.muon.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                buf = st["momentum_buffer"]
                if ok is None:
                    buf.lerp_(p.grad, 1 - g["momentum"])
                else:
                    buf.copy_(torch.where(ok, buf.lerp(p.grad, 1 - g["momentum"]), buf))
                update = p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
                update = _zeropower_via_newtonschulz(update, g["ns_coefficients"], g["ns_steps"], g["eps"])
                ratio = _adjust_lr(1.0, g["adjust_lr_fn"], p.shape)
                d = update.to(p.dtype) * (g["lr"] * -ratio)  # fp32 product (a bf16 update x 0-dim tensor stays bf16)
                if g["weight_decay"] != 0.0:  # decoupled decay as torch.optim.Muon: p *= 1 - lr * wd, then the update
                    shrink = 1 - g["lr"] * g["weight_decay"]
                    p.mul_(shrink if ok is None else torch.where(ok, shrink, 1.0))
                p.add_(d if ok is None else torch.where(ok, d, 0.0))

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None):
        """``ok``: optional 0-dim bool device tensor; where it is false the whole step is skipped without a host read
        (parameters, momenta, Adam moments and step counts unchanged). The gradients must be finite (zero them first)."""
        if ok is not None:
            if self.capturable:
                self._muon_step_tensor_lr(ok)
            else:  # torch.optim.Muon's own step (unchanged arithmetic), undone where ok is false
                ps = [p for g in self.muon.param_groups for p in g["params"] if p.grad is not None]
                bufs = lambda: [self.muon.state[p]["momentum_buffer"] for p in ps]  # noqa: E731
                for p in ps:
                    self.muon.state[p].setdefault("momentum_buffer", torch.zeros_like(p.grad, memory_format=torch.preserve_format))
                keep = [t.clone() for t in ps + bufs()]
                self.muon.step()
                for t, k in zip(ps + bufs(), keep):
                    t.copy_(torch.where(ok, t, k))
            if isinstance(self.adam, FlatAdam):
                self.adam.step(ok=ok)
                return
            assert self.adam.defaults["fused"], "a gated step needs the fused Adam (--fused_adam)"
            self.adam.found_inf = (~ok).float()  # the fused kernel skips the step and undoes the step count
            try:
                self.adam.step()
            finally:
                self.adam.found_inf = None
            return
        if self.capturable:
            self._muon_step_tensor_lr()
        else:
            self.muon.step()
        self.adam.step()

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adam": self.adam.state_dict()}

    def load_state_dict(self, sd: dict):
        lrs = [g["lr"] for g in self.param_groups]
        self.muon.load_state_dict(sd["muon"]), self.adam.load_state_dict(sd["adam"])
        if self.capturable:  # keep the device learning-rate tensors (the training loop fills them)
            for g, lr in zip(self.param_groups, lrs):
                lr.fill_(float(g["lr"]))
                g["lr"] = lr
