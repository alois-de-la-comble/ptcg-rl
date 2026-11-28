"""The baseline: picks uniformly among the legal options."""

from __future__ import annotations

import random

from .base import Agent


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def start_game(self, player: int, seed: int) -> None:
        # Reseeded from the game's seed and the seat, so a game replays identically.
        self.rng = random.Random(seed * 2 + player)

    def choose(self, observation: dict) -> int:
        return self.rng.randrange(len(observation["decision"]["options"]))
