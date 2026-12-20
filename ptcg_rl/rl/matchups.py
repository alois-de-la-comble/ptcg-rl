"""The same list of games follows a recording through cloning, PPO and resume."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path

from ptcg_rl.agents import agent_plays, make_agent
from ptcg_rl.engine.decks import MIRROR, parse_matchup

from .hub import Manifest

DEFAULT_EVAL_OPPONENTS = ("greedy:plan_depth=0",)


def _weight(value: float) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _check_agent(spec: str, deck: str, against: str) -> None:
    if not isinstance(spec, str) or not agent_plays(spec, deck, against):
        raise ValueError(f"{spec} cannot play {deck} against {against}")
    if not spec.startswith("policy:"):
        make_agent(spec)
        return
    # Published policies declare the sides they play. A local checkpoint has no such manifest.
    parameters = dict(item.split("=", 1) for item in spec.partition(":")[2].split(","))
    if len({"model", "checkpoint"} & parameters.keys()) != 1:
        raise ValueError("policy needs exactly one of model or checkpoint")
    if "model" in parameters and not Manifest.read().get(parameters["model"]).can_play(deck, against):
        raise ValueError(f"{spec} cannot play {deck} against {against}")


@dataclass
class OpponentMix:
    """Relative weights of PPO opponents. With no snapshot yet, its share goes to self-play."""

    self_play: float = 0.75
    snapshots: float = 0.2
    # On an M5, a 5% share of greedy slowed collection by a factor of 1.7, a 15% share by 3.6.
    agents: dict[str, float] = field(default_factory=lambda: {"greedy:plan_depth=0": 0.05})

    def check(self, deck: str, against: str) -> None:
        if not isinstance(self.agents, dict):
            raise ValueError("mix.agents must map agent specs to weights")
        weights = [self.self_play, self.snapshots, *self.agents.values()]
        if not all(map(_weight, weights)) or not 0 < sum(weights) < math.inf:
            raise ValueError("opponent weights must be finite and nonnegative with a positive total")
        for spec in self.agents:
            _check_agent(spec, against, deck)


@dataclass
class Matchup:
    """The teacher or PPO learner plays the first deck. 'opponent' is for recording only."""

    matchup: str = ":".join(MIRROR)
    weight: float = 1.0
    teacher: str = "greedy"
    opponent: str | None = None
    mix: OpponentMix | None = None
    eval_opponents: tuple[str, ...] | None = None

    @cached_property
    def decks(self) -> tuple[str, str]:
        return parse_matchup(self.matchup)

    def __post_init__(self):
        if not isinstance(self.matchup, str):
            raise ValueError("matchup must be a deck:against string")
        if not _weight(self.weight) or self.weight == 0:
            raise ValueError("matchup weight must be finite and positive")
        deck, against = self.decks
        if self.opponent is None:
            self.opponent = self.teacher
        _check_agent(self.teacher, deck, against)
        _check_agent(self.opponent, against, deck)
        if self.mix is not None:
            self.mix.check(deck, against)
        if self.eval_opponents is not None:
            if not isinstance(self.eval_opponents, (list, tuple)):
                raise ValueError("eval_opponents must be a list of agent specs")
            self.eval_opponents = tuple(self.eval_opponents)
            for spec in self.eval_opponents:
                _check_agent(spec, against, deck)


def check_matchups(rows: tuple[Matchup, ...]) -> None:
    if not rows:
        raise ValueError("expected at least one matchup")
    if len({row.matchup for row in rows}) != len(rows):
        raise ValueError("duplicate matchup: give each ordered matchup one teacher and one PPO mix")
    if not math.isfinite(sum(row.weight for row in rows)):
        raise ValueError("total matchup weight must be finite")


def parse_matchups(rows: list | tuple) -> tuple[Matchup, ...]:
    if not isinstance(rows, (tuple, list)) or not rows:
        raise ValueError("expected a non-empty list of matchups")
    result = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or "matchup" not in row:
            raise ValueError(f"entry {index} needs a matchup")
        try:
            if row.get("mix") is not None:
                weights = {"self_play": 0, "snapshots": 0, "agents": {}} | row["mix"]
                row = row | {"mix": OpponentMix(**weights)}
            result.append(Matchup(**row))
        except (TypeError, ValueError) as error:
            raise ValueError(f"entry {index}: {error}") from error
    matchups = tuple(result)
    check_matchups(matchups)
    return matchups


def load_matchups(path: str | Path) -> tuple[Matchup, ...]:
    return parse_matchups(json.loads(Path(path).read_text()))


def matchups_argument(path: str) -> tuple[Matchup, ...]:
    import argparse

    try:
        return load_matchups(path)
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{path}: {error}") from None


def save_matchups(directory: Path, matchups: tuple[Matchup, ...]) -> None:
    rows = [asdict(row) for row in matchups]
    (directory / "matchups.json").write_text(json.dumps(rows, indent=2) + "\n")


def draw_matchup(matchups: tuple[Matchup, ...], rng: random.Random) -> Matchup:
    if len(matchups) == 1:  # no extra RNG call for existing runs
        return matchups[0]
    return rng.choices(matchups, weights=[row.weight for row in matchups])[0]


def evaluations(matchups: tuple[Matchup, ...], defaults: tuple[str, ...]) -> list[tuple[tuple[str, str], str]]:
    """One evaluation per distinct ordered pair of decks and opponent."""
    pairs = {}
    for row in matchups:
        for spec in defaults if row.eval_opponents is None else row.eval_opponents:
            _check_agent(spec, *row.decks[::-1])
            pairs[row.decks, spec] = None
    return list(pairs)
