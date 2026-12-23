"""A bank of hard positions, found in self-play and checked by full games (prioritized level replay).

A network's value head and its policy can disagree about a decision: by its own one-step lookahead, the
policy gives something up (`Scored.lookahead_regret`). That only finds candidates: offline, among the
100 decisions of highest lookahead regret, the best option by full-game rollouts was the policy's
favourite in 46 and the value head's in 29. So each candidate is played out to the end of the game.

1. Mining, in the workers: decisions of the self-play games that just ended are scored by lookahead
   regret (two options or more, `can_redeal`), and the top `verify` are verified. Never from a puzzle
   seed (data/puzzles, so the puzzles stay a held-out test) nor from a game that restarted from the bank.
2. Verification, in the workers, while the main process updates: the policy's top `options` options
   and the value head's favourite are played to the end of the game, with common random numbers, 16
   rollouts at a time, up to `rollouts`. The gain of a position is how much the best option beats the
   policy's expected Q (`gains`). It is accepted when its held-out gain (best option chosen on the even
   rollouts, measured on the odd ones) exceeds `threshold` by more than `z` standard errors, and dropped
   as soon as the full-sample gain is below `threshold` by more than `z` standard errors (`verdict`).
3. Use, in the main process (`Bank`): each update draws entries by priority and adds one row per measured
   option, with the advantage of the option against the current policy (as in branch.group_advantages);
   and a share of the workers' new games start from a bank position, its hidden cards dealt again.
4. Priority is the current regret, Q_best - Σ π̃ Q with π̃ the current policy over the measured options,
   plus a small bonus for entries not drawn for a while. An entry retires once the policy puts
   `solved_mass` on its accepted options (within puzzles.TOLERANCE of the best Q) `solved_streak`
   iterations in a row, or when its Q is older than `max_age` iterations.

The bank is saved to <run>/bank.jsonl after every iteration and read back on --resume.

Alternatively, --bank-preferences shares the mining step, then verifies fresh pairs for a single
supervised step after PPO (preferences.py). This mode has no persistent bank or game restarts.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .branch import (
    Position,
    Scored,
    add_lookahead,
    branch_options,
    branchable_plies,
    game_at,
    many_option_outcomes,
    redeal,
    score,
)
from ptcg_rl.engine import observe

from .encode import Encoded, collate, encode
from .network import PolicyValueNet
from .policy import forward
from .rollout import Rollout, compact


@dataclass
class BankConfig:
    enabled: bool = False  # persistent replay bank (--bank)
    capacity: int = 2000
    # Mining and verification, per worker and per iteration.
    mine: int = 64  # decisions scored by lookahead regret
    verify: int = 1  # of which the top ones are played out (2 took 11 to 17 s a worker on an M5)
    options: int = 3  # the policy's top options, plus the value head's favourite
    rollouts: int = 64  # at most, per option, to the end of the game
    check_every: int = 16
    z: float = 2.0
    threshold: float = 0.15  # held-out gain over expected Q (replay) or the favourite (preferences)
    min_regret: float = 1e-3  # lookahead regret below this is not a candidate
    # Use.
    restart: float = 0.1  # share of the workers' new games that start from a bank position, with a full bank
    restart_full: int = 200  # bank size from which `restart` applies; below, the share shrinks with the bank
    rows: int = 128  # entries drawn per update, each giving one row per measured option
    weight: float = 1.0  # pull of a bank row's policy loss, in self-play rows (ppo.update, branch_weight)
    # Priority and retirement.
    staleness: float = 0.02  # bonus to the priority of an entry not drawn for 100 iterations or more
    max_age: int = 200  # iterations
    solved_mass: float = 0.8
    solved_streak: int = 10  # 3 retired positions as soon as they were memorized
    # One-shot preferences instead of replay. Experimental defaults, see README.
    preferences: bool = False
    preference_pairs: int = 8
    preference_lr: float = 1e-4
    preference_kl: float = 0.001
    preference_probe: int = 512

    def __post_init__(self) -> None:
        if self.preferences:
            if self.enabled:
                raise ValueError("choose either bank replay or supervised preferences")
            if self.rollouts < 4 or min(self.options, self.mine, self.verify) < 1:
                raise ValueError("preferences require at least 4 rollouts and positive option, mining and verification counts")
            if self.preference_pairs < 1 or self.preference_probe < 1:
                raise ValueError("preference pair and KL sample counts must be positive")
            if not (0 < self.preference_lr < math.inf and 0 <= self.preference_kl < math.inf):
                raise ValueError("preferences require a positive finite learning rate and a nonnegative finite KL budget")
            if not (0 <= self.threshold < math.inf and 0 <= self.z < math.inf):
                raise ValueError("preferences require a nonnegative finite gain threshold and SE multiplier")


# ------------------------------------------------------------------------------------------ puzzles


@lru_cache(maxsize=1)
def puzzle_seeds() -> frozenset[int]:
    """Seeds of every puzzle in data/puzzles: games never mined, so the puzzles stay held out."""
    from . import puzzles

    if not puzzles.PUZZLES.is_dir():
        return frozenset()
    return frozenset(puzzle.seed for path in sorted(puzzles.PUZZLES.glob("*.json")) for puzzle in puzzles.load(path.stem))


# ------------------------------------------------------------------------------------------- mining


def mine(
    net: PolicyValueNet,
    games: Sequence[tuple[int, Sequence[int]]],
    config: BankConfig,
    *,
    seed: int,
    skip: set | None = None,
    device: torch.device | str = "cpu",
) -> list[Scored]:
    """Up to `config.verify` decisions of `games` (seed, answers), the highest by lookahead regret among
    `config.mine` drawn at random. Games with a puzzle seed are skipped, and so are the positions in
    `skip` ((seed, answers) keys, e.g. already verified)."""
    excluded, skip = puzzle_seeds(), skip or set()
    rng = random.Random(seed)
    pool = [
        (seed_, history, ply)
        for seed_, history in games
        if seed_ not in excluded
        for ply in branchable_plies(seed_, history)
        if (seed_, tuple(history[:ply])) not in skip
    ]
    drawn = rng.sample(pool, min(config.mine, len(pool)))
    scored = score(net, [Position(seed_, tuple(history[:ply])) for seed_, history, ply in drawn], device=device)
    add_lookahead(net, scored, seed=seed, device=device)
    ranked = sorted((item for item in scored if item.lookahead_regret >= config.min_regret), key=lambda item: item.lookahead_regret, reverse=True)
    return ranked[: config.verify]


# ------------------------------------------------------------------------------------- verification


def _weights(probabilities: np.ndarray) -> np.ndarray:
    total = float(np.sum(probabilities))
    return np.asarray(probabilities, dtype=np.float64) / total if total > 0 else np.full(len(probabilities), 1.0 / len(probabilities))


def _mean_se(values: np.ndarray) -> tuple[float, float]:
    if len(values) < 2:
        return float(np.mean(values)) if len(values) else 0.0, float("inf")
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def gains(outcomes: np.ndarray, probabilities: np.ndarray) -> tuple[float, float, float, float]:
    """(gain, its SE, held-out gain, its SE) of the best option over the policy's expected outcome.

    `outcomes` is (options, rollouts), rollout j with the same random numbers for every option, so each
    rollout gives one paired difference x[best, j] - Σ_a π̃(a) x[a, j]. The gain picks the best option on
    all rollouts (optimistic: the winner's curse); the held-out gain picks it on the even rollouts and
    measures it on the odd ones."""
    weights = _weights(probabilities)
    expected = weights @ outcomes
    best = int(np.argmax(outcomes.mean(axis=1)))
    gain, gain_se = _mean_se(outcomes[best] - expected)
    even, odd = outcomes[:, 0::2], outcomes[:, 1::2]
    chosen = int(np.argmax(even.mean(axis=1)))
    held_out, held_out_se = _mean_se(odd[chosen] - expected[1::2])
    return gain, gain_se, held_out, held_out_se


def verdict(outcomes: np.ndarray, probabilities: np.ndarray, config: BankConfig) -> str | None:
    """"accept", "reject", or None to play more rollouts.

    Accept: the held-out gain exceeds the threshold by more than z SE (from 32 rollouts on). Reject: the
    full-sample gain, which can only flatter the position, is below it by more than z SE. After
    `config.rollouts` rollouts, whatever is not accepted is rejected."""
    gain, gain_se, held_out, held_out_se = gains(outcomes, probabilities)
    rollouts = outcomes.shape[1]
    if rollouts >= 32 and held_out - config.threshold > config.z * held_out_se:
        return "accept"
    if gain - config.threshold < -config.z * gain_se:
        return "reject"
    return "reject" if rollouts >= config.rollouts else None


@dataclass
class Verified:
    """A candidate played out: what the rollouts said, and whether it goes to the bank."""

    position: Position
    player: int
    options: list[int]  # measured options; options[0] is the policy's favourite
    labels: list[str]  # of the measured options
    q: np.ndarray  # mean outcome of each measured option, for the player to move
    se: np.ndarray
    rollouts: int
    gain: float
    gain_se: float
    held_out: float
    held_out_se: float
    probabilities: np.ndarray  # π over the measured options when mined
    value: float  # V(s) when mined
    lookahead_regret: float
    accepted: bool
    policy_right: bool  # the best option by the rollouts is the policy's favourite
    value_right: bool  # ... is the value head's favourite (by the one-step lookahead)
    encoded: Encoded | None = None


def verify(
    net: PolicyValueNet,
    candidates: Sequence[Scored],
    config: BankConfig,
    *,
    seed: int,
    device: torch.device | str = "cpu",
) -> list[Verified]:
    """Play every candidate out to the end of the game, `config.check_every` rollouts at a time for all of
    them together, until each one is accepted or rejected (`verdict`)."""
    options = [branch_options(item, config.options) for item in candidates]
    seeds = [seed * 1000 + number for number in range(len(candidates))]
    outcomes: list[np.ndarray] = [np.zeros((len(chosen), 0)) for chosen in options]
    decided: dict[int, str] = {}
    first = 0
    while len(decided) < len(candidates):
        active = [number for number in range(len(candidates)) if number not in decided]
        more = many_option_outcomes(
            net, [candidates[n].position for n in active], [options[n] for n in active], config.check_every,
            [seeds[n] for n in active], horizon=None, device=device, first=first,
        )
        first += config.check_every
        for number, result in zip(active, more):
            outcomes[number] = np.concatenate([outcomes[number], result], axis=1)
            outcome = verdict(outcomes[number], candidates[number].probabilities[options[number]], config)
            if outcome is not None:
                decided[number] = outcome
    verified = []
    for number, item in enumerate(candidates):
        chosen, x = options[number], outcomes[number]
        q = x.mean(axis=1)
        best = chosen[int(np.argmax(q))]
        gain, gain_se, held_out, held_out_se = gains(x, item.probabilities[chosen])
        accepted = decided[number] == "accept"
        verified.append(
            Verified(
                position=item.position,
                player=item.player,
                options=chosen,
                labels=[item.labels[option] for option in chosen],
                q=q,
                se=x.std(axis=1, ddof=1) / np.sqrt(x.shape[1]),
                rollouts=x.shape[1],
                gain=gain,
                gain_se=gain_se,
                held_out=held_out,
                held_out_se=held_out_se,
                probabilities=item.probabilities[chosen],
                value=item.value,
                lookahead_regret=item.lookahead_regret,
                accepted=accepted,
                policy_right=best == chosen[0],
                value_right=item.lookahead is not None and best == int(np.argmax(item.lookahead)),
                encoded=encode_position(item.position) if accepted else None,
            )
        )
    return verified


def encode_position(position: Position) -> Encoded:
    game = game_at(position)
    return encode(observe(game, game.pending.player))


@dataclass
class Preference:
    seed: int  # source game, to avoid taking several positions from it in a single step
    encoded: Encoded
    favourite: int
    preferred: int
    gain: float  # on independent paired rollouts, for logging only


def verify_preferences(
    net: PolicyValueNet, candidates: Sequence[Scored], config: BankConfig, *, seed: int
) -> list[Preference]:
    """Choose one challenger per position, then compare only that pair on fresh deals.

    The first option is the policy favourite. It wins ties in the selection round. The second
    round cannot change the challenger, even if another option would win on pooled outcomes.
    """
    if not candidates:
        return []
    split = config.rollouts // 2
    positions = [item.position for item in candidates]
    options = [branch_options(item, config.options) for item in candidates]
    seeds = [seed * 1000 + i for i in range(len(candidates))]
    trials = many_option_outcomes(net, positions, options, split, seeds)
    pairs, selected, pair_seeds = [], [], []
    for pos, choices, outcomes, trial_seed in zip(positions, options, trials, seeds):
        winner = int(outcomes.mean(axis=1).argmax())
        if winner != 0:
            pairs.append([choices[0], choices[winner]])
            selected.append(pos)
            pair_seeds.append(trial_seed)
    if not pairs:
        return []
    confirmations = many_option_outcomes(net, selected, pairs, config.rollouts - split, pair_seeds, first=split)
    accepted = []
    for pos, (favourite, preferred), outcomes in zip(selected, pairs, confirmations):
        gain, se = _mean_se(outcomes[1] - outcomes[0])
        if gain - config.z * se > config.threshold:
            accepted.append(Preference(pos.seed, encode_position(pos), favourite, preferred, gain))
    return accepted


@dataclass
class BankReport:
    """What a worker's bank work gave in one iteration (sent to the main process)."""

    verified: list[Verified] = field(default_factory=list)
    seconds: float = 0.0
    games_started: int = 0  # new games in the collection
    restarts: int = 0  # of which started from a bank position
    candidates: int = 0
    preferences: list[Preference] = field(default_factory=list)


def restart_game(position: Position, rng: random.Random):
    """A game at `position` with the hidden cards of the player to move dealt again: not replayable from
    its seed and answers any more."""
    game = game_at(position)
    redeal(game, game.pending.player, random.Random(rng.getrandbits(64)))
    return game


# --------------------------------------------------------------------------------------------- bank


@dataclass
class Entry:
    position: Position
    player: int
    options: list[int]
    labels: list[str]
    q: list[float]
    se: list[float]
    rollouts: int
    held_out: float
    held_out_se: float
    mined_probabilities: list[float]  # π over the measured options when mined
    iteration: int  # when Q was measured
    streak: int = 0  # iterations in a row with the accepted options' mass >= solved_mass
    last_used: int = 0  # last iteration whose update drew it
    # From the last refresh, with the current network.
    regret: float = 0.0
    mass: float = 0.0
    log_probs: np.ndarray | None = None  # over the measured options
    encoded: Encoded | None = None

    @property
    def key(self) -> tuple[int, tuple[int, ...]]:
        return self.position.seed, self.position.history

    @property
    def accepted(self) -> list[int]:
        """Positions in `options` of the options within puzzles.TOLERANCE of the best Q."""
        from .puzzles import TOLERANCE

        best = max(self.q)
        return [number for number, q in enumerate(self.q) if q >= best - TOLERANCE]

    def priority(self, iteration: int, config: BankConfig) -> float:
        return max(self.regret, 0.0) + config.staleness * min(1.0, (iteration - self.last_used) / 100)

    def to_json(self) -> dict:
        record = {name: value for name, value in asdict(self).items() if name not in ("log_probs", "encoded", "position")}
        return {"seed": self.position.seed, "history": list(self.position.history)} | record

    @classmethod
    def from_json(cls, raw: dict) -> "Entry":
        raw = dict(raw)
        position = Position(raw.pop("seed"), tuple(raw.pop("history")))
        names = {name for name in cls.__dataclass_fields__} - {"position", "log_probs", "encoded"}
        return cls(position=position, **{name: value for name, value in raw.items() if name in names})

    @classmethod
    def from_verified(cls, verified: Verified, iteration: int) -> "Entry":
        return cls(
            position=verified.position,
            player=verified.player,
            options=list(verified.options),
            labels=list(verified.labels),
            q=[float(value) for value in verified.q],
            se=[float(value) for value in verified.se],
            rollouts=verified.rollouts,
            held_out=verified.held_out,
            held_out_se=verified.held_out_se,
            mined_probabilities=[float(value) for value in verified.probabilities],
            iteration=iteration,
            last_used=iteration,
            encoded=verified.encoded,
        )


class Bank:
    def __init__(self, config: BankConfig):
        self.config = config
        self.entries: dict[tuple, Entry] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, verified: Sequence[Verified], iteration: int) -> int:
        """Add the accepted positions not already in the bank; returns how many."""
        added = 0
        for item in verified:
            if not item.accepted or item.position.seed in puzzle_seeds():
                continue
            entry = Entry.from_verified(item, iteration)
            if entry.key in self.entries:
                continue
            if entry.encoded is None:
                entry.encoded = encode_position(entry.position)
            self.entries[entry.key] = entry
            added += 1
        return added

    def refresh(self, net: PolicyValueNet, iteration: int, device: torch.device | str = "cpu", batch_size: int = 512) -> dict:
        """Score every entry with `net` (regret, mass on the accepted options), retire the solved and the
        aged ones, and evict the lowest priorities beyond capacity. Returns counts."""
        config = self.config
        entries = list(self.entries.values())
        was_training = net.training
        net.eval()
        for start in range(0, len(entries), batch_size):
            chunk = entries[start : start + batch_size]
            log_probs, _ = forward(net, collate([entry.encoded for entry in chunk]), device)
            for entry, row in zip(chunk, log_probs.numpy()):
                entry.log_probs = row[entry.options].astype(np.float32)
                probabilities = np.exp(row[: entry.encoded.options].astype(np.float64))
                measured = probabilities[entry.options]
                q = np.asarray(entry.q)
                entry.regret = float(q.max() - _weights(measured) @ q)
                entry.mass = float(sum(measured[number] for number in entry.accepted))
                entry.streak = entry.streak + 1 if entry.mass >= config.solved_mass else 0
        net.train(was_training)
        solved = [key for key, entry in self.entries.items() if entry.streak >= config.solved_streak]
        aged = [key for key, entry in self.entries.items() if key not in solved and iteration - entry.iteration > config.max_age]
        for key in solved + aged:
            del self.entries[key]
        evicted = 0
        if len(self.entries) > config.capacity:
            ranked = sorted(self.entries.values(), key=lambda entry: entry.priority(iteration, config))
            for entry in ranked[: len(self.entries) - config.capacity]:
                del self.entries[entry.key]
                evicted += 1
        regrets = [entry.regret for entry in self.entries.values()]
        return {
            "retired_solved": len(solved),
            "retired_aged": len(aged),
            "evicted": evicted,
            "regret": float(np.mean(regrets)) if regrets else 0.0,
            "mass": float(np.mean([entry.mass for entry in self.entries.values()])) if self.entries else 0.0,
        }

    def sample(self, count: int, iteration: int, rng: np.random.Generator, *, replace: bool = False) -> list[Entry]:
        """`count` entries drawn with probability proportional to their priority."""
        entries = list(self.entries.values())
        if not entries or count <= 0:
            return []
        weights = np.array([entry.priority(iteration, self.config) for entry in entries]) + 1e-6
        size = count if replace else min(count, len(entries))
        chosen = rng.choice(len(entries), size=size, replace=replace, p=weights / weights.sum())
        return [entries[index] for index in chosen]

    def restart_share(self) -> float:
        """The share of new games that restart from the bank. A fixed share sent 10% of the games to the
        same 3 to 6 positions, which the policy then learned by heart; scaling it by the bank's size keeps the
        number of games per position about the same however small the bank is."""
        return self.config.restart * min(1.0, len(self) / self.config.restart_full)


    def rows(self, entries: Sequence[Entry], iteration: int) -> Rollout | None:
        """One training row per measured option of each entry: the option, its log-probability under the
        network of the last refresh, and its advantage Q(a) - Σ π̃(b) Q(b) against that network's policy
        renormalized over the measured options. Value targets are 0 and must not be trained on: the
        stored Q is the outcome under an older policy."""
        encoded, actions, log_probs, advantages = [], [], [], []
        for entry in entries:
            entry.last_used = iteration
            q = np.asarray(entry.q)
            weights = _weights(np.exp(entry.log_probs.astype(np.float64)))
            for option, log_prob, advantage in zip(entry.options, entry.log_probs, q - weights @ q):
                encoded.append(entry.encoded)
                actions.append(option)
                log_probs.append(log_prob)
                advantages.append(advantage)
        if not encoded:
            return None
        zeros = np.zeros(len(actions), dtype=np.float32)
        return Rollout(
            batch=compact(collate(encoded)),
            actions=np.asarray(actions, dtype=np.int64),
            log_probs=np.asarray(log_probs, dtype=np.float32),
            values=zeros,
            advantages=np.asarray(advantages, dtype=np.float32),
            targets=zeros.copy(),
        )

    # ------------------------------------------------------------------------------- persistence

    def save(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        with open(temporary, "w") as file:
            for entry in self.entries.values():
                file.write(json.dumps(entry.to_json()) + "\n")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, config: BankConfig) -> "Bank":
        """The bank saved at `path`; each position is replayed to encode it again, and dropped if its
        options no longer have the same labels (the engine changed)."""
        bank = cls(config)
        if not path.exists():
            return bank
        for line in path.read_text().splitlines():
            entry = Entry.from_json(json.loads(line))
            game = game_at(entry.position)
            labels = [option.label for option in game.pending.options]
            if any(option >= len(labels) or labels[option] != label for option, label in zip(entry.options, entry.labels)):
                continue
            entry.encoded = encode(observe(game, game.pending.player))
            bank.entries[entry.key] = entry
        return bank

