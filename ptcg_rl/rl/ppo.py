"""The PPO update: several epochs of clipped policy loss, value loss and entropy bonus over a rollout.

docs/ppo.html explains each term; the defaults are its "starting values" (section 8).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from .network import PolicyValueNet
from .rollout import Rollout, minibatch


@dataclass
class PPOConfig:
    gamma: float = 0.999
    lam: float = 0.95
    clip: float = 0.2  # ε
    epochs: int = 4
    minibatch: int = 4096
    learning_rate: float = 3e-4
    value_weight: float = 0.5
    entropy_weight: float = 0.01
    max_grad_norm: float = 0.5
    draw_reward: float = -0.1
    # Stop the epochs of an update early when the policy moved this far from the one that played (KL).
    target_kl: float | None = 0.05
    # Half precision (fp16) for the network's forward and backward on a GPU, with a GradScaler: 1.36 times
    # faster on an M5, more on tensor cores, and half the activation memory. The losses stay in fp32;
    # the log-probabilities move by about 0.001 on average.
    amp: bool = True


# Branch rows: the loss of a row with a negative advantage stops growing at this ratio (dual clip).
DUAL_CLIP = 3.0


def amp_enabled(config: PPOConfig, device) -> bool:
    return config.amp and torch.device(device).type in ("cuda", "mps")


def make_scaler(config: PPOConfig, device) -> torch.amp.GradScaler:
    """Scales the fp16 loss so that small gradients don't round to 0; a no-op when amp is off."""
    # 2**10 rather than the default 2**16: fewer skipped steps while the scale finds its level.
    return torch.amp.GradScaler(torch.device(device).type, init_scale=2.0**10, enabled=amp_enabled(config, device))


def update(
    net: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    config: PPOConfig,
    device,
    *,
    seed: int = 0,
    anchor: PolicyValueNet | None = None,
    anchor_weight: float = 0.0,
    scaler: torch.amp.GradScaler | None = None,
    branch: Rollout | None = None,
    branch_weight: float = 0.0,
    branch_value_weight: float = 0.0,
) -> dict:
    """Train `net` on `rollout`; returns averages of the quantities to watch (docs/ppo.html, section 8).

    With an `anchor` (the cloned network of a warm start), the loss also pays `anchor_weight` times
    KL(anchor || net): how far the policy drifted from the anchor's, averaged over the steps.
    `scaler` (from `make_scaler`) carries the fp16 loss scale from one update to the next.

    With `branch` (extra rows at chosen states, one per measured option: bank.Bank.rows), each minibatch
    also takes a share of them, so each row is seen once per epoch. A row pays `branch_weight` times what a
    self-play row of the minibatch pays: its clipped loss is summed and divided by the minibatch's self-play
    rows, like theirs (a mean over the few branch rows gave each one the pull of 64 self-play rows, and the
    policy collapsed). `branch_value_weight` weighs their value loss, a mean. Their advantages are scaled by
    their standard deviation over the whole update, not centred: they already sum to 0 under the policy at
    each state. Their ratios compare with `net` before the first step, whatever `branch.log_probs` says:
    their options were not sampled, each has its own measured outcome, so the ratio has no sampling to
    correct and only keeps each update a small step. (With the measuring policy as the reference, a good
    option the policy gave 0.0004 could never pass 0.0005.) The early stop also watches them: the epochs
    stop when the exact KL from the policy at the start of the update, averaged over the branch rows,
    passes `target_kl`.
    Without branch rows, the update is the plain PPO one, step for step."""
    amp = amp_enabled(config, device)
    scaler = scaler if scaler is not None else make_scaler(config, device)
    # The anchor is frozen: its probabilities are computed once for the whole rollout, not once per epoch.
    anchor_log_probs = _all_log_probs(anchor, rollout, config, device, amp) if anchor is not None else None
    branch_start = None  # the branch rows' log-probabilities over all their options when the update starts
    if branch is not None and len(branch) > 0 and (branch_weight > 0 or branch_value_weight > 0):
        branch = _scaled_branch(branch)
        branch_start = _all_log_probs(net, branch, config, device, amp)
        chosen = branch_start.gather(1, torch.from_numpy(branch.actions).to(device).unsqueeze(1)).squeeze(1)
        branch.log_probs = chosen.cpu().numpy().astype(np.float32)  # ratios start at 1
    else:
        branch = None
    branch_rng = np.random.default_rng([seed, 1])  # its own generator: the main minibatches don't change
    net.train()
    rng = np.random.default_rng(seed)
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    stopped_early = stopped_by_branch = False
    for _ in range(config.epochs):
        # Minibatches of equal sizes: a leftover of a few steps would normalize its advantages with a
        # meaningless standard deviation (NaN for a single step).
        chunks = np.array_split(rng.permutation(len(rollout)), max(1, round(len(rollout) / config.minibatch)))
        branch_chunks = np.array_split(branch_rng.permutation(len(branch)), len(chunks)) if branch is not None else [None] * len(chunks)
        epoch_kl, epoch_branch_kl = [], []
        for chunk, branch_chunk in zip(chunks, branch_chunks):
            index = np.sort(chunk)  # sorted: faster gathers
            inputs, data = minibatch(rollout, index, device)
            if anchor_log_probs is not None:
                data["anchor_log_probs"] = anchor_log_probs[torch.from_numpy(index).to(device), : inputs["option_mask"].shape[1]]
            branch_batch = None
            if branch_chunk is not None and len(branch_chunk) > 0:
                branch_index = np.sort(branch_chunk)
                branch_inputs, branch_data = minibatch(branch, branch_index, device)
                branch_data["start_log_probs"] = branch_start[torch.from_numpy(branch_index).to(device), : branch_inputs["option_mask"].shape[1]]
                branch_batch = (branch_inputs, branch_data, branch_weight, branch_value_weight)
            metrics = _step(net, optimizer, scaler, inputs, data, config, anchor_weight, amp, branch_batch)
            epoch_kl.append(metrics["approx_kl"])
            if "branch_kl" in metrics:
                epoch_branch_kl.append(metrics["branch_kl"])
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
                counts[name] = counts.get(name, 0) + 1
        if config.target_kl is not None:
            stopped_by_branch = bool(epoch_branch_kl) and np.mean(epoch_branch_kl) > config.target_kl
            if np.mean(epoch_kl) > config.target_kl or stopped_by_branch:
                stopped_early = True
                break
    steps = counts.get("approx_kl", 0)
    result = {name: value / counts[name] for name, value in totals.items()}
    result["explained_variance"] = _explained_variance(rollout.values, rollout.targets)
    result["gradient_steps"] = steps
    result["stopped_early"] = float(stopped_early)
    if branch is not None:
        result["stopped_by_branch"] = float(stopped_by_branch)
    net.eval()
    return result


@torch.no_grad()
def _all_log_probs(network: PolicyValueNet, rollout: Rollout, config: PPOConfig, device, amp: bool) -> torch.Tensor:
    """(N, options) log-probabilities of `network` over every option of every step of the rollout, on `device`."""
    network.eval()
    result = torch.zeros(len(rollout), rollout.batch.option_mask.shape[1], device=device)
    for start in range(0, len(rollout), config.minibatch):
        index = np.arange(start, min(start + config.minibatch, len(rollout)))
        inputs, _ = minibatch(rollout, index, device)
        with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=amp):
            logits = network(inputs).logits
        result[start : start + len(index), : logits.shape[1]] = torch.log_softmax(logits.float(), dim=-1)
    return result


def _scaled_branch(branch: Rollout) -> Rollout:
    """A copy of the branch rows with their advantages divided by their standard deviation (if not 0)."""
    scale = float(np.std(branch.advantages))
    if len(branch) < 2 or scale < 1e-6:
        return replace(branch)
    return replace(branch, advantages=(branch.advantages / scale).astype(np.float32))


def _step(
    net, optimizer, scaler, inputs: dict, data: dict, config: PPOConfig, anchor_weight: float = 0.0, amp: bool = False, branch=None
) -> dict[str, float]:
    with torch.autocast(torch.device(data["actions"].device).type, dtype=torch.float16, enabled=amp):
        output = net(inputs)
    # The losses in fp32, whatever precision the network ran in.
    log_probs = torch.log_softmax(output.logits.float(), dim=-1)  # -inf on illegal options
    value = output.value.float()
    new_log_prob = log_probs.gather(1, data["actions"].unsqueeze(1)).squeeze(1)
    log_ratio = new_log_prob - data["log_probs"]
    ratio = log_ratio.exp()

    advantages = data["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    policy_loss = -torch.min(ratio * advantages, ratio.clamp(1 - config.clip, 1 + config.clip) * advantages).mean()
    value_loss = (value - data["targets"]).pow(2).mean()
    legal = inputs["option_mask"]
    entropy = -(log_probs.exp() * log_probs.masked_fill(~legal, 0.0)).sum(-1).mean()
    loss = policy_loss + config.value_weight * value_loss - config.entropy_weight * entropy
    extra = {}
    if "anchor_log_probs" in data:
        anchor_log_probs = data["anchor_log_probs"]
        # Σ over legal options of p_anchor × (log p_anchor − log p_net); illegal options count 0.
        anchor_kl = (anchor_log_probs.exp() * (anchor_log_probs - log_probs).masked_fill(~legal, 0.0)).sum(-1).mean()
        loss = loss + anchor_weight * anchor_kl
        extra["anchor_kl"] = anchor_kl.item()
    if branch is not None:
        # Branch rows: the same clipped surrogate, with the group-relative advantage of each evaluated
        # option and the log-probability of the network the update started from.
        branch_inputs, branch_data, weight, value_weight = branch
        with torch.autocast(torch.device(branch_data["actions"].device).type, dtype=torch.float16, enabled=amp):
            branch_output = net(branch_inputs)
        branch_log_probs = torch.log_softmax(branch_output.logits.float(), dim=-1)
        branch_log_ratio = branch_log_probs.gather(1, branch_data["actions"].unsqueeze(1)).squeeze(1) - branch_data["log_probs"]
        branch_ratio = branch_log_ratio.exp()
        branch_advantages = branch_data["advantages"]
        surrogate = torch.min(branch_ratio * branch_advantages, branch_ratio.clamp(1 - config.clip, 1 + config.clip) * branch_advantages)
        # Dual clip (Ye et al., 2020): branch rows include options the policy gives 1e-8, whose ratio can
        # reach 1000 within one update; with a negative advantage, r·A would then take over the
        # minibatch's gradient. Bounded at DUAL_CLIP·A, such a row stops pushing.
        surrogate = torch.where(branch_advantages < 0, torch.max(surrogate, DUAL_CLIP * branch_advantages), surrogate)
        # Summed and divided by the self-play rows, as their own mean is: each branch row pulls `weight`
        # times as hard as one self-play row.
        branch_policy_loss = -surrogate.sum() / len(advantages)
        branch_value_loss = (branch_output.value.float() - branch_data["targets"]).pow(2).mean()
        loss = loss + weight * branch_policy_loss + value_weight * branch_value_loss
        with torch.no_grad():
            extra["branch_policy_loss"] = -surrogate.mean().item()  # per row, to compare with policy_loss
            extra["branch_value_loss"] = branch_value_loss.item()
            # Exact KL(start of the update || now) over all the options: the rows' options aren't sampled
            # by the policy, so the sampled estimator of approx_kl would be wrong here.
            start_log_probs, branch_legal = branch_data["start_log_probs"], branch_inputs["option_mask"]
            extra["branch_kl"] = (start_log_probs.exp() * (start_log_probs - branch_log_probs).masked_fill(~branch_legal, 0.0)).sum(-1).mean().item()
            extra["branch_clip_fraction"] = ((branch_ratio - 1).abs() > config.clip).float().mean().item()

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)  # the true gradients, to clip them
    grad_norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), config.max_grad_norm))
    scaler.step(optimizer)  # skipped if fp16 overflowed (grad_norm is then inf); the scale goes down
    scaler.update()
    skipped = not math.isfinite(grad_norm)

    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean()  # an estimate of KL(old, new) that is never negative
        clip_fraction = ((ratio - 1).abs() > config.clip).float().mean()
    return {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "approx_kl": approx_kl.item(),
        "clip_fraction": clip_fraction.item(),
        "grad_norm": 0.0 if skipped else grad_norm,
        "skipped_steps": float(skipped),
        **extra,
    }


def _explained_variance(predictions: np.ndarray, targets: np.ndarray) -> float:
    """1 - Var(targets - predictions) / Var(targets): 0 is no better than the mean, 1 is perfect."""
    variance = float(np.var(targets))
    return float("nan") if variance == 0 else 1.0 - float(np.var(targets - predictions)) / variance
