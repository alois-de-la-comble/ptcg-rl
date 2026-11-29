"""The interface every player implements: random, heuristic, neural network or human."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Agent(ABC):
    """Answers the engine's questions from what its player is allowed to see.

    An agent only receives `observe(game, player)`: it never sees the opponent's hand,
    the order of the decks or the prizes. The pending question is in
    `observation["decision"]`; `choose` returns the index of one of its options.
    """

    name = "agent"

    @classmethod
    def with_parameters(cls, parameters: dict[str, str]) -> "Agent":
        """The agent built from "name:key=value,..." (see make_agent)."""
        raise ValueError(f"agent {cls.name!r} takes no parameters")

    def start_game(self, player: int, seed: int) -> None:
        """Called before each game with the seat (0 or 1) and the game's seed."""

    @abstractmethod
    def choose(self, observation: dict) -> int:
        """Index of the chosen option in `observation["decision"]["options"]`."""
