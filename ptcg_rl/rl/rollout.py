"""Training data from finished games: advantages (GAE) and compact padded arrays.

Each player's steps in a game form one trajectory; its last step gets the game's result as reward
(docs/ppo.html, section 5). The encoded observations are stored padded and in small number types
(int16, float16) so that workers can send them cheaply; `minibatch` turns a slice back into tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np
import torch

from .encode import Batch, collate
from .env import Episode

# Batch fields padded along axis 1, by the axis they share.
_TOKEN_FIELDS = ("token_ints", "token_floats", "token_energy", "token_mask")
_OPTION_FIELDS = ("option_ints", "option_floats", "option_mask")


@dataclass
class Rollout:
    batch: Batch  # compact types: integers int16, numbers float16, masks bool
    actions: np.ndarray  # (N,) int64
    log_probs: np.ndarray  # (N,) float32, under the policy that played
    values: np.ndarray  # (N,) float32, the value when the step was played
    advantages: np.ndarray  # (N,) float32
    targets: np.ndarray  # (N,) float32, what the value should have said

    mirrors: np.ndarray | None = None  # per decision, for optional mirror-only anchoring in PPO

    def __len__(self) -> int:
        return len(self.actions)


def gae(values: Sequence[float], result: float, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """(advantages, value targets) of one trajectory whose last step ends the game with `result`."""
    count = len(values)
    advantages = np.zeros(count, dtype=np.float32)
    running = 0.0
    for t in reversed(range(count)):
        if t == count - 1:
            td = result - values[t]  # no value after the game ends
        else:
            td = gamma * values[t + 1] - values[t]
        running = td + gamma * lam * running
        advantages[t] = running
    return advantages, advantages + np.asarray(values, dtype=np.float32)


def rollout_from_episodes(episodes: Sequence[Episode], *, gamma: float, lam: float, draw_reward: float) -> Rollout | None:
    """Every recorded trajectory of `episodes`, with its advantages. None if nothing was recorded."""
    encoded, actions, log_probs, values, advantages, targets = [], [], [], [], [], []
    mirrors = []
    for episode in episodes:
        for player, steps in episode.steps.items():
            trajectory_values = [step.extras["value"] for step in steps]
            advantage, target = gae(trajectory_values, episode.outcome(player, draw_reward), gamma, lam)
            encoded += [step.encoded for step in steps]
            actions += [step.action for step in steps]
            log_probs += [step.extras["log_prob"] for step in steps]
            values += trajectory_values
            advantages.append(advantage)
            targets.append(target)
            mirrors.append(np.full(len(steps), episode.mirror, dtype=bool))
    if not encoded:
        return None
    return Rollout(
        batch=compact(collate(encoded)),
        actions=np.asarray(actions, dtype=np.int64),
        log_probs=np.asarray(log_probs, dtype=np.float32),
        values=np.asarray(values, dtype=np.float32),
        advantages=np.concatenate(advantages),
        targets=np.concatenate(targets),
        mirrors=np.concatenate(mirrors),
    )


def compact(batch: Batch) -> Batch:
    def small(array: np.ndarray) -> np.ndarray:
        if array.dtype == np.int64:
            return array.astype(np.int16)
        if array.dtype == np.float32:
            return array.astype(np.float16)
        return array

    return Batch(**{field.name: small(getattr(batch, field.name)) for field in fields(Batch)})


def _pad_axis1(array: np.ndarray, size: int) -> np.ndarray:
    if array.shape[1] == size:
        return array
    padding = [(0, 0)] * array.ndim
    padding[1] = (0, size - array.shape[1])
    return np.pad(array, padding)


def concat(rollouts: Sequence[Rollout]) -> Rollout:
    """One rollout from several, padded to the largest numbers of tokens and options."""
    tokens = max(rollout.batch.token_ints.shape[1] for rollout in rollouts)
    options = max(rollout.batch.option_ints.shape[1] for rollout in rollouts)
    arrays = {}
    for field in fields(Batch):
        parts = [getattr(rollout.batch, field.name) for rollout in rollouts]
        if field.name in _TOKEN_FIELDS:
            parts = [_pad_axis1(part, tokens) for part in parts]
        elif field.name in _OPTION_FIELDS:
            parts = [_pad_axis1(part, options) for part in parts]
        arrays[field.name] = np.concatenate(parts)
    return Rollout(
        batch=Batch(**arrays),
        mirrors=np.concatenate([r.mirrors for r in rollouts]) if rollouts[0].mirrors is not None else None,
        **{name: np.concatenate([getattr(rollout, name) for rollout in rollouts]) for name in ("actions", "log_probs", "values", "advantages", "targets")},
    )


def minibatch(rollout: Rollout, index: np.ndarray, device: torch.device | str) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """(network input, training targets) for the steps at `index`, as tensors on `device`.

    The padding is trimmed to the largest number of tokens and options in the minibatch."""
    batch = rollout.batch
    token_mask, option_mask = batch.token_mask[index], batch.option_mask[index]
    tokens = max(1, int(token_mask.sum(1).max()))
    options = int(option_mask.sum(1).max())

    def tensor(array: np.ndarray) -> torch.Tensor:
        if array.dtype == np.int16:
            array = array.astype(np.int64)
        elif array.dtype == np.float16:
            array = array.astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(array)).to(device, non_blocking=True)

    inputs = {}
    for field in fields(Batch):
        array = getattr(batch, field.name)[index]
        if field.name in _TOKEN_FIELDS:
            array = array[:, :tokens]
        elif field.name in _OPTION_FIELDS:
            array = array[:, :options]
        inputs[field.name] = tensor(array)
    targets = {name: tensor(getattr(rollout, name)[index]) for name in ("actions", "log_probs", "values", "advantages", "targets")}
    return inputs, targets
