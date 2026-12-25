"""Deck strategy. Profiles are shared, including across copies of a position, so keep them stateless."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, ClassVar

from ..engine.carddb import card_db

if TYPE_CHECKING:
    from ..heuristic.position import Pokemon, Position, Side


class DeckProfile:
    card_values: ClassVar[dict[str, float]]
    settings: ClassVar[dict[str, str]] = {}
    weights: ClassVar[dict[str, float]] = {}

    def against(self, opponent_deck: str) -> DeckProfile:
        """A matchup may substitute a subclass with different values, settings or hooks."""
        return self

    def card_value(self, name: str, side: Side, position: Position) -> float:
        return self.card_values[name]

    def evolution_pairs(self, side: Side) -> Counter[str] | None:
        """Copies receiving the pair bonus per hand card. None uses the direct evolution rule."""
        return None

    def in_play_value(self, pokemon: Pokemon, side: Side, position: Position) -> float:
        return 0.0

    def board_bonus(self, side: Side, position: Position) -> float:
        return sum(self.in_play_value(pokemon, side, position) for pokemon in side.pokemon)

    def setup_active_score(self, name: str) -> float:
        return card_db()[name].hp

    def setup_bench_score(self, option: dict, options: list[dict], position: Position) -> float:
        return -1.0 if option["kind"] == "skip" else 1.0

    def discard_candidates(self, source: str, position: Position, side: Side) -> tuple[str, ...]:
        """Restrict the discard search for this matchup. Empty leaves all choices open."""
        return ()

    def strict_trainers(self, position: Position) -> frozenset[str]:
        return frozenset()

    def hold_bench_powers(self, position: Position) -> bool:
        return False

    def decline_power(self, power: str, side: Side, position: Position) -> bool:
        return False
