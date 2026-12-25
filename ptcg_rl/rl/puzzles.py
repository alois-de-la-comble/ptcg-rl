"""Positions whose best move is known, to see whether a network finds it.

A puzzle is a mid-game decision of a self-play game, given as the seed and the answers that lead to it. For a few of
its options it stores Q, the outcome of playing that option and then letting the network play both sides, averaged
over many rollouts that reshuffle the cards the player cannot see (see ``branch.py``). The options whose Q is close
to the best one are accepted answers: a network solves the puzzle when its favourite option is one of them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ptcg_rl.engine import Game
from ptcg_rl.rl.branch import evaluate
from ptcg_rl.rl.network import PolicyValueNet

ROOT = Path(__file__).resolve().parents[2]
PUZZLES = ROOT / "data" / "puzzles"
TOLERANCE = 0.15  # an option within this of the best Q is accepted too


@dataclass(frozen=True)
class Option:
    index: int
    label: str
    q: float


@dataclass(frozen=True)
class Puzzle:
    name: str
    theme: str
    note: str
    seed: int
    history: tuple[int, ...]
    options: tuple[Option, ...]

    @property
    def best(self) -> float:
        return max(option.q for option in self.options)

    @property
    def accepted(self) -> frozenset[int]:
        return frozenset(option.index for option in self.options if option.q >= self.best - TOLERANCE)

    def game(self) -> Game:
        game = Game(seed=self.seed)
        for answer in self.history:
            game.step(answer)
        labels = [option.label for option in game.pending.options]
        for option in self.options:
            if labels[option.index] != option.label:
                raise ValueError(f"{self.name}: option {option.index} is now {labels[option.index]!r}, not {option.label!r}")
        return game


def load(name: str = "absolutions") -> list[Puzzle]:
    data = json.loads((PUZZLES / f"{name}.json").read_text())
    return [
        Puzzle(
            name=entry["name"],
            theme=entry["theme"],
            note=entry["note"],
            seed=entry["seed"],
            history=tuple(entry["history"]),
            options=tuple(Option(option["index"], option["label"], option["q"]) for option in entry["options"]),
        )
        for entry in data["puzzles"]
    ]


@dataclass(frozen=True)
class Result:
    puzzle: Puzzle
    probabilities: np.ndarray  # over every legal option

    @property
    def favourite(self) -> int:
        return int(self.probabilities.argmax())

    @property
    def solved(self) -> bool:
        return self.favourite in self.puzzle.accepted

    @property
    def accepted_mass(self) -> float:
        return float(sum(self.probabilities[index] for index in self.puzzle.accepted))

    @property
    def regret(self) -> float:
        """Best Q minus the Q the network gets in expectation, over the measured options only."""
        mass = np.array([self.probabilities[option.index] for option in self.puzzle.options])
        q = np.array([option.q for option in self.puzzle.options])
        expected = float(mass @ q / mass.sum()) if mass.sum() > 0 else float(q.min())
        return self.puzzle.best - expected


@torch.no_grad()
def solve(net: PolicyValueNet, puzzles: list[Puzzle], device: torch.device | str = "cpu") -> list[Result]:
    probabilities, _ = evaluate(net.eval(), [puzzle.game() for puzzle in puzzles], device)
    return [Result(puzzle, row) for puzzle, row in zip(puzzles, probabilities)]


def summary(results: list[Result]) -> dict:
    return {
        "solved": sum(result.solved for result in results),
        "total": len(results),
        "accepted_mass": float(np.mean([result.accepted_mass for result in results])),
        "regret": float(np.mean([result.regret for result in results])),
    }
