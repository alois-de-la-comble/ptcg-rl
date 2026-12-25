"""Absolutions strategy and hand values (docs/heuristic.md, section 2.2)."""

from __future__ import annotations

from typing import ClassVar

from ..engine.carddb import card_db
from ..engine.energy import POKEMON_AS_ENERGY
from ..heuristic.evaluation import (
    _in_play,
    evolutions_of,
    expected_copies_in_hand,
    has_basic,
    incoming_damage,
    is_supporter,
    opponent_hand_holds_no_supporter,
    planned_attacker,
)
from ..heuristic.position import Pokemon, Position, Side
from .base import DeckProfile

ELM = "Professor Elm's Training Method"
HELD_AT_SETUP = {"Absol ex"}  # No damage counters to move during setup.
PLAY_ONLY_IF_STRICTLY_BETTER = frozenset({"Giant Stump"})


class Absolutions(DeckProfile):
    settings: ClassVar[dict[str, str]] = {
        "mentor_discard": "after_search",  # Holon Mentor's discard is judged after its best search ("before_search")
        "swirl_rule": "0",  # 1: decline Evolutionary Swirl against an opponent who played no Supporter last turn
        "setup_absol": "0",  # 1: bench Absol ex at setup like any other Basic
        "stump_rule": "1",  # Giant Stump is played only if it strictly improves the end of turn
        "hold_powers": "1",  # Absol ex and Jolteon ★ stay in hand until benching them is worth their power
        "cursed_eyes_reserve": "0",  # points per unused Absol ex in hand
    }
    card_values: ClassVar[dict[str, float]] = {
        "Absol ex": 7,
        "Rayquaza ex δ": 7,
        "Eevee": 7,
        "Jirachi ex": 2,
        "Jolteon ★": 5,
        "Lickitung δ": 3,
        "Mew ex": 3,
        "Jolteon ex": 5,
        "Vaporeon ex": 5,
        "Espeon ex": 5,
        ELM: 5,
        "Mary's Request": 5,
        "Holon Mentor": 6,
        "Holon Scientist": 5,
        "Holon Adventurer": 5,
        "Scott": 5,
        "Holon Transceiver": 7,
        "Super Scoop Up": 6,
        "Windstorm": 3,
        "Giant Stump": 3,
        "Holon's Castform": 10,
        "Holon's Voltorb": 4,
        "Multi Energy": 8,
        "Darkness Energy": 6,
        "Lightning Energy": 5,
        "Psychic Energy": 4,
    }

    def against(self, opponent_deck: str) -> DeckProfile:
        return AbsolutionsPriority() if opponent_deck in ("absolutions", "flygon_ex") else self

    def card_value(self, name: str, side: Side, position: Position) -> float:
        """Value of one card in `side`'s hand, given the board (docs/heuristic.md, table of 2.2)."""
        opponent = position.other(side)
        if is_redundant_basic(name, side, position):
            return REDUNDANT_BASIC_VALUE
        if name == "Rayquaza ex δ":
            return 9 if _losing_at_prizes(side, position) else 7
        if name == ELM:
            needs_evolution = any(pokemon.name in evolutions_of() for pokemon in side.pokemon) and not any(
                card_db()[card].is_evolution for card in side.known_hand
            )
            return 7 if needs_evolution else 5
        if name == "Holon Mentor":
            if not any(is_supporter(card) for card in side.discard + side.supporter_zone):
                return 7
            return 4 if _in_play(side, "Eevee") and _in_play(side, "Absol ex") else 6
        if name == "Holon Scientist":
            draws = opponent.hand_count - (side.hand_count - 2)
            return -1 + 2 * max(0, draws)
        if name == "Super Scoop Up":  # scooping a damaged ex up clears the way for the next attacker
            attacker = planned_attacker(side, position)
            scoopable = [pokemon for pokemon in side.pokemon if pokemon.definition.is_ex and pokemon is not attacker]
            return 6 + 3 * max((_damage_fraction(pokemon) for pokemon in scoopable), default=0.0)
        if name == "Windstorm":
            stump_blocks_us = position.stadium == "Giant Stump" and len(side.bench) >= 3 and has_basic(side.known_hand)
            return 6 if stump_blocks_us else 3
        if name == "Giant Stump":
            value = 6 if any(len(each.pokemon) >= 4 for each in (side, opponent)) else 3
            if side.bench:  # (proposal) the same damage-based form as Super Scoop Up
                value = max(value, 6 + 3 * max(_damage_fraction(pokemon) for pokemon in side.bench))
            return value
        return self.card_values[name]

    def _setting(self, position: Position, name: str) -> str:
        return position.settings.get(name, self.settings[name])

    def board_bonus(self, side: Side, position: Position) -> float:
        points = float(position.settings_for(side).get("cursed_eyes_reserve", self.settings["cursed_eyes_reserve"]))
        return super().board_bonus(side, position) + (points * expected_copies_in_hand(side, "Absol ex") if points else 0.0)

    def setup_active_score(self, name: str) -> float:
        """Prefer high HP and low value in hand."""
        return card_db()[name].hp - 10 * self.card_values[name]

    def setup_bench_score(self, option: dict, options: list[dict], position: Position) -> float:
        if option["kind"] == "skip":
            return -1.0
        card = option["card"]
        if card in POKEMON_AS_ENERGY:
            return -2.0
        if self._setting(position, "setup_absol") == "0" and card in HELD_AT_SETUP:
            others = any(each["kind"] != "skip" and each["card"] not in POKEMON_AS_ENERGY | HELD_AT_SETUP for each in options)
            return 1.0 if not position.me.bench and not others else -1.5
        return 1.0

    def strict_trainers(self, position: Position) -> frozenset[str]:
        return PLAY_ONLY_IF_STRICTLY_BETTER if self._setting(position, "stump_rule") == "1" else frozenset()

    def hold_bench_powers(self, position: Position) -> bool:
        return self._setting(position, "hold_powers") == "1"

    def decline_power(self, power: str, side: Side, position: Position) -> bool:
        # A player who passed without a Supporter probably has none. Don't refresh their hand.
        return (
            power == "Evolutionary Swirl" and side.is_viewer and self._setting(position, "swirl_rule") == "1"
            and opponent_hand_holds_no_supporter(position.other(side), position)
        )


class AbsolutionsPriority(Absolutions):
    def discard_candidates(self, source: str, position: Position, side: Side) -> tuple[str, ...]:
        if source == "Holon Mentor":
            if "Windstorm" in side.known_hand and position.stadium != "Giant Stump":
                return ("Windstorm",)
            if "Espeon ex" in side.known_hand:
                return ("Espeon ex",)
        return ()


def _losing_at_prizes(side: Side, position: Position) -> bool:
    """More prizes left than the opponent, or as many while their ready attacker can KO our Active."""
    opponent = position.other(side)
    if side.prizes_left > opponent.prizes_left:
        return True
    active = side.active
    return (
        side.prizes_left == opponent.prizes_left
        and active is not None
        and incoming_damage(active, side, position, energy_budget=0) >= active.hp_left
    )


def _damage_fraction(pokemon: Pokemon) -> float:
    return min(1.0, pokemon.damage / pokemon.definition.hp)


REDUNDANT_BASIC_VALUE = 1
REDUNDANT_IN_PLAY = 2  # copies of a Basic already in play beyond which another one in hand is redundant


def is_redundant_basic(name: str, side: Side, position: Position) -> bool:
    """A Basic in hand that can't be benched (full Bench) or that we already have twice in play."""
    if not card_db()[name].is_basic_pokemon or name in POKEMON_AS_ENERGY:
        return False
    in_play = sum(1 for pokemon in side.pokemon if pokemon.stack and pokemon.stack[0] == name)
    return len(side.bench) >= position.bench_limit or in_play >= REDUNDANT_IN_PLAY
