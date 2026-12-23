"""One supervised correction on fresh rollout comparisons after an ordinary PPO update."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .bank import BankConfig, BankReport, Preference
from .encode import collate
from .network import PolicyValueNet, to_tensors
from .rollout import Rollout, minibatch


def preference_loss(logits: torch.Tensor, favourite: torch.Tensor, preferred: torch.Tensor) -> torch.Tensor:
    """Per-pair cross entropy over just the two compared actions. Stable even for very rare moves."""
    scores = logits.gather(1, torch.stack((favourite, preferred), dim=1))
    return F.softplus(scores[:, 0] - scores[:, 1])


def _select(pairs: Sequence[Preference], current: list[int], limit: int, rng: np.random.Generator) -> list[int]:
    """Draw without replacement, skipping changed favourites and taking at most one pair per game."""
    selected, games = [], set()
    for i in rng.permutation(len(pairs)):
        pair = pairs[i]
        if pair.seed not in games and current[i] == pair.favourite:
            selected.append(int(i))
            games.add(pair.seed)
            if len(selected) == limit:
                break
    return selected


@torch.no_grad()
def _try_step(net, loss, probe, lr: float, budget: float) -> tuple[bool, float]:
    """Stateless SGD in fp32. Check the full action KL on ordinary decisions after the step.

    PPO's Adam moments and scaler are untouched. A KL penalty against the post-PPO policy
    would have zero gradient at the start of this single step, so enforce a hard budget instead.
    """
    before = F.log_softmax(net(probe).logits, dim=-1)
    params = [p for p in net.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, allow_unused=True)  # value head has no target
    changes = [(p, p.clone(), g) for p, g in zip(params, grads) if g is not None]
    for param, _, grad in changes:
        param.add_(grad, alpha=-lr)
    after = F.log_softmax(net(probe).logits, dim=-1)
    kl = (before.exp() * (before - after).masked_fill(~probe["option_mask"], 0)).sum(-1).mean().item()
    if not math.isfinite(kl) or kl > budget:
        for param, original, _ in changes:
            param.copy_(original)
        return False, kl
    return True, max(0.0, kl)


def update_preferences(
    net: PolicyValueNet,
    rollout: Rollout,
    reports: Sequence[BankReport | None],
    config: BankConfig,
    device: torch.device | str,
    rng: np.random.Generator,
) -> dict:
    """Consume only this collection's reports. No replay or additional PPO epochs."""
    ready = [report for report in reports if report is not None]
    pairs = [pair for report in ready for pair in report.preferences]
    stats = {
        "preference_candidates": sum(report.candidates for report in ready),
        "preference_confirmed": len(pairs),
        "preference_stale": 0,
        "preference_pairs": 0,
        "preference_applied": 0,
        "preference_rejected": 0,
        "preference_verify_seconds": round(max((report.seconds for report in ready), default=0.0), 2),
    }
    if not pairs:
        return stats

    # Workers may have measured these under the preceding iteration's policy. Check the
    # favourite again after PPO, including legal actions that the workers didn't simulate.
    net.eval()
    logits = net(to_tensors(collate([p.encoded for p in pairs]), device)).logits
    current = logits.detach().argmax(dim=-1).tolist()
    stats["preference_stale"] = sum(p.favourite != action for p, action in zip(pairs, current))
    selected = _select(pairs, current, config.preference_pairs, rng)
    if not selected:
        return stats

    favourite = torch.tensor([pairs[i].favourite for i in selected], device=device)
    preferred = torch.tensor([pairs[i].preferred for i in selected], device=device)
    losses = preference_loss(logits[selected], favourite, preferred)
    # A single pair always carries 1/K of the budget, even in a nearly empty batch.
    loss = losses.sum() / config.preference_pairs
    indices = rng.choice(len(rollout), size=min(len(rollout), config.preference_probe), replace=False)
    probe, _ = minibatch(rollout, indices, device)
    applied, kl = _try_step(net, loss, probe, config.preference_lr, config.preference_kl)
    stats.update(
        preference_pairs=len(selected),
        preference_gain=float(np.mean([pairs[i].gain for i in selected])),
        preference_loss=losses.detach().mean().item(),
        preference_applied=int(applied),
        preference_rejected=int(not applied),
        preference_kl=kl if math.isfinite(kl) else None,
    )
    return stats
