"""Uni-SuperMimic's time-major replay with separate termination boundaries."""
import torch

from .replay_buffer import ReplayBuffer


class Replay(ReplayBuffer):
    def __init__(self, steps, num_envs, device, joints, context_dim=None, *, unstable_fraction=0.0,
                 getup=False):
        super().__init__(steps, num_envs, device, num_joints=joints, context_dim=context_dim or joints + 4)
        self.fields["terminated"] = self.fields["truncated"] = self.fields.pop("done")
        self.data["terminated"] = self.data.pop("done")
        self.data["truncated"] = torch.zeros_like(self.data["terminated"])
        self.unstable_fraction = unstable_fraction
        self.unstable_cdf = None
        self.getup_starts = None
        if getup:
            for field in ("immune", "cut", "invalid"):
                self.fields[field] = self.fields["terminated"]
                self.data[field] = torch.zeros_like(self.data["terminated"])
        if unstable_fraction:
            self.fields["unstable"] = self.fields["terminated"]
            self.data["unstable"] = torch.zeros_like(self.data["terminated"])

    @property
    def storage_bytes(self):
        return sum(v.numel() * v.element_size() for v in self.data.values())

    def clear(self):
        self.ptr = self.size = 0
        self.unstable_cdf = None
        self.getup_starts = None

    def add(self, transition):
        super().add(transition)
        self.unstable_cdf = None
        self.getup_starts = None

    def mark_boundary_before(self, mask):
        """Keep physical episodes intact while breaking W windows at external impulses."""
        if self.size:
            self.data["truncated"][(self.ptr - 1) % self.T] |= mask

    def _at(self, age, env, keys=None):
        return {k: self.data[k][self._row(age), env] for k in (keys or self.fields)}

    def _sample_flat(self, batch, age_count):
        limit = age_count * self.N
        uniform = torch.randint(limit, (batch,), device=self.device)
        reserved = int(batch * self.unstable_fraction)
        if not reserved:
            return uniform
        if self.unstable_cdf is None:
            ages = self._row(torch.arange(self.size, device=self.device))
            self.unstable_cdf = self.data["unstable"][ages].flatten().cumsum(0, dtype=torch.int32)
        cdf = self.unstable_cdf[:limit]
        indices = torch.arange(reserved, device=self.device)
        count = cdf[-1]
        draw = (torch.rand(reserved, device=self.device) * count).int().minimum(count - 1)
        priority = torch.searchsorted(cdf, draw, right=True).long()
        # If only a few unstable transitions exist, leave most of the batch uniform.
        uniform[:reserved] = torch.where(indices < count, priority, uniform[:reserved])
        return uniform

    def sample_window(self, batch, k=8, *, push_lookback=0):
        if self.size < k:
            raise ValueError("Replay is shorter than the W window")
        if "cut" in self.data:
            if self.getup_starts is None or self.getup_starts[0] != k:
                times = self._row(torch.arange(self.size, device=self.device))
                bad = self.data["cut"][times] | self.data["invalid"][times]
                continuing = ~(bad | self.data["terminated"][times] | self.data["truncated"][times])
                legal = ~bad[k - 1:]
                for offset in range(k - 1):
                    legal &= continuing[offset:offset + len(legal)]
                self.getup_starts = k, legal.flatten().nonzero().flatten()
            candidates = self.getup_starts[1]
            if not len(candidates):
                raise ValueError("No complete Get-up dynamics window without a reset, push, or invalid transition")
            flat = candidates[torch.randint(len(candidates), (batch, 1), device=self.device)]
            age, env = flat // self.N, flat % self.N
        elif self.unstable_fraction:
            flat = self._sample_flat(batch, self.size - k + 1)[:, None]
            age, env = flat // self.N, flat % self.N
        else:
            age = torch.randint(self.size - k + 1, (batch, 1), device=self.device)
            env = torch.randint(self.N, (batch, 1), device=self.device)
        rows = self._at(age + torch.arange(k, device=self.device), env)
        done = rows["terminated"] | rows["truncated"]
        rows["mask"] = torch.cat((torch.ones_like(done[:, :1]), ~done[:, :-1]), -1).cumprod(-1).bool()
        if push_lookback:
            offsets = torch.arange(1, push_lookback + 1, device=self.device)
            previous = age - offsets
            cut = self._at(previous.clamp_min(0), env, ("cut",))["cut"]
            same_episode = offsets <= rows["ep_step"][:, :1]
            rows["after_push"] = (cut & same_episode & (previous >= 0)).any(dim=1)
        return rows

    def eligible(self, clip_end, horizon=1):
        times = self._row(torch.arange(self.size, device=self.device))
        f = self.data["f"][times]
        valid = f + horizon <= clip_end[f]
        if "invalid" in self.data:
            valid &= ~self.data["invalid"][times]
        return valid.flatten()

    def sample_start(self, batch, hist=10, eligible=None, start_weight=None):
        if not self.size:
            raise ValueError("Empty replay")
        candidates = 4 * batch if start_weight is not None else batch
        if eligible is None:
            flat = self._sample_flat(candidates, self.size)
        else:
            # A fixed-size draw with replacement from all legal starts.
            cdf = eligible.int().cumsum(0, dtype=torch.int32)
            draw = torch.floor(torch.rand(candidates, device=self.device) * cdf[-1]).int().minimum(cdf[-1] - 1)
            flat = torch.searchsorted(cdf, draw, right=True).long()
        age, env = flat // self.N, flat % self.N
        if start_weight is not None:
            f = self._at(age, env, ("f",))["f"]
            gum = -torch.log(-torch.log(torch.rand(f.shape, device=f.device).clamp(1e-20, 1 - 1e-7)))
            keep = (start_weight(f).log() + gum).topk(batch).indices
            age, env = age[keep], env[keep]
        start = self._at(age, env)
        start["age"], start["env"] = age, env
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = back.minimum(start["ep_step"].long()[:, None]).minimum(age[:, None])
        history = self._at(age[:, None] - back, env[:, None], ("s", "a_prev", "xi", "f"))
        nxt = self._at((age + 1).clamp(max=self.size - 1), env, ("a", "ep_step"))
        valid_next = ((age + 1 < self.size) & ~start["terminated"] & ~start["truncated"]
                      & (nxt["ep_step"] == start["ep_step"] + 1))
        start["a1_valid"] = valid_next
        start["a1"] = nxt["a"] * valid_next[:, None]
        return start, history

    def forward_from(self, start, horizon):
        age = start["age"][None] + torch.arange(horizon, device=self.device)[:, None]
        keys = ("s1", "a", "a_prev", "f", "terminated", "truncated")
        rows = self._at(age.clamp_max(self.size - 1), start["env"][None], keys)
        return rows, age[-1] < self.size

    def sample_transition(self, batch, mdp, hist=10):
        """Public native layout and reconstructed history, newest last."""
        from .geometry import unflatten_state
        start, h = self.sample_start(batch, hist)
        o = mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        return start["s"], start["a"], start["s1"], start["a1"], o[:, -1], o, start["a1_valid"]
