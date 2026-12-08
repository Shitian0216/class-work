"""UFO BCE and GP, with the specification's cross-robot phase pairing."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .training_kernels import gradient_penalty_wgan
from .geometry import unflatten_state

from .seed import PHASES


def condition(morph, phase):
    return torch.cat((morph.expand(*phase.shape, -1), F.one_hot(phase.long(), len(PHASES)).float()), -1)


class ExpertPairs:
    def __init__(self, bodies, device):
        grouped = defaultdict(list)
        for index, b in enumerate(bodies):
            starts = b.motion.clip_start.tolist()
            lengths = b.motion.clip_len.tolist()
            for i, key in enumerate(b.motion.keys):
                grouped[key].append((index, starts[i], lengths[i], b.motion.source_t0[i]))
        data = defaultdict(list)
        for views in grouped.values():
            for i, (a, sa, na, ta) in enumerate(views):
                for b, sb, nb, tb in views[i+1:]:
                    lo, hi = max(ta, tb), min(ta + na - 1, tb + nb - 1)
                    if hi > lo:
                        data[a,b].append((sa + lo - ta, sb + lo - tb, hi - lo))
        self.pairs = {}
        self.bodies = bodies
        self.device = device
        for (a, b), parts in data.items():
            starts = torch.as_tensor(np.array(parts), device=device)
            self.pairs[a,b] = (starts, starts[:, 2].cumsum(0), sum(p[2] for p in parts))

    def loss(self, disc, batch, margin):
        terms = []
        for pair, (data, cdf, total) in self.pairs.items():
            a, b = pair
            draw = torch.randint(total, (batch,), device=self.device)
            row = torch.searchsorted(cdf, draw, right=True)
            d = data[row]
            offset = draw - cdf[row] + d[:, 2]
            f1, f2 = (d[:, i] + offset for i in (0, 1))
            la, lb = self.bodies[a], self.bodies[b]
            p = lb.motion.phase[f2]
            # Draw a few candidates, then mask samples with no different phase.
            candidates = torch.randint(lb.motion.num_frames, (batch, 16), device=self.device)
            valid = ((lb.motion.phase[candidates] != p[:, None]) &
                     (candidates < lb.motion.clip_end[lb.motion.clip_id[candidates]]))
            f3 = candidates.gather(1, valid.int().argmax(1, keepdim=True)).flatten()
            f3 = torch.minimum(f3, lb.motion.clip_end[lb.motion.clip_id[f3]] - 1)
            ok = (la.motion.phase[f1] == p) & valid.any(dim=1)
            with torch.no_grad():
                inputs = [r.mdp.expert_style(f, f+1) for r, f in ((la, f1), (lb, f2), (lb, f3))]
            h1, h2, h3 = disc.features(disc.norm(torch.cat(inputs))).chunk(3)
            losses = F.relu(margin - F.cosine_similarity(h1, h2) + F.cosine_similarity(h1, h3))
            terms.append((losses * ok).sum() / ok.sum().clamp_min(1))
        return torch.stack(terms).mean() if terms else torch.zeros((), device=self.device)


def discriminator_loss(disc, bodies, sizes, pairs, cfg):
    prepared = []
    for b, n in zip(bodies, sizes, strict=True):
        step = b.replay.sample_window(n, 1)
        f = step["f"].flatten()
        next_f = torch.minimum(f+1, b.motion.clip_end[b.motion.clip_id[f]])
        with torch.no_grad():
            expert = b.mdp.expert_style(f, next_f)
            policy = b.mdp.style_features(unflatten_state(step["s"][:, 0]), unflatten_state(step["s1"][:, 0]))
        prepared.append((expert, policy, condition(b.morph, b.motion.phase[f])))
    disc.norm.update(torch.cat([x for p in prepared for x in p[:2]]))
    cls, penalties = [], []
    for expert, policy, z in prepared:
        ex, po = disc.norm(expert), disc.norm(policy)
        logits_ex = disc.compute_logits(ex, z).float()
        logits_po = disc.compute_logits(po, z).float()
        cls.append((F.softplus(-logits_ex) + F.softplus(logits_po)).mean())
        # Interpolate only FK observations; morphology and phase stay fixed.
        adapter = SimpleNamespace(compute_logits=lambda obs, _unused: disc.compute_logits(obs, z))
        penalties.append(gradient_penalty_wgan(adapter, ex, z, po, z))
    bce, gp = torch.stack(cls).mean(), torch.stack(penalties).mean()
    pair = pairs.loss(disc, max(1, sum(sizes) // max(1, len(pairs.pairs))), cfg["pair_margin"])
    return bce + cfg["grad_penalty"]*gp + cfg["pair_weight"]*pair, (bce, gp, pair)
