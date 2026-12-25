"""Flygon EX strategy. Prioritize a working search engine and an attacker."""

from collections import Counter
from typing import ClassVar

from ..engine.carddb import card_db
from ..heuristic.evaluation import THREAT_DISCOUNT, THREAT_HORIZON, incoming_damage
from .base import DeckProfile


class FlygonEX(DeckProfile):
    # A temporary attachment can be worth saving until it enables an attack.
    settings: ClassVar[dict[str, str]] = {
        "always_attach": "0", "low_deck": "14", "energy_left": "4", "emerge_charge_bonus": "4",
    }
    card_values: ClassVar[dict[str, float]] = {
        "Holon's Castform": 8, "Flygon ex": 8, "Vibrava δ": 5, "Trapinch δ": 8,
        "Nidoqueen δ": 7, "Nidoran ♀ δ": 6, "Magcargo": 6, "Slugma": 6, "Holon's Magnemite": 4,
        "TV Reporter": 7, "Holon Mentor": 8, "Holon Scientist": 5, "Holon Adventurer": 6,
        "Holon Farmer": 2, "Holon Researcher": 6, "Holon Transceiver": 8, "Rare Candy": 9,
        "Windstorm": 2, "PlusPower": 4, "Warp Point": 4, "Switch": 5, "Giant Stump": 2,
        "Lightning Energy": 7, "Boost Energy": 6, "Rainbow Energy": 9, "React Energy": 6,
    }

    def against(self, opponent_deck: str) -> DeckProfile:
        return FlygonPriority() if opponent_deck in ("absolutions", "flygon_ex") else self

    def setup_active_score(self, name):
        return {"Holon's Castform": 10, "Trapinch δ": 5, "Slugma": 7, "Nidoran ♀ δ": 5}.get(name, 1)

    def setup_bench_score(self, option, options, position):
        if option["kind"] == "skip":
            return 0
        name = option["card"]
        if name in ("Holon's Castform", "Holon's Magnemite") and len(position.me.pokemon) >= 2:
            return -1
        return self.card_values[name]

    def card_value(self, name, side, position):
        value = self.card_values[name]
        if name in ("Rare Candy", "Flygon ex", "Nidoqueen δ", "Boost Energy", "React Energy"):
            board = {p.name for p in side.pokemon}
            if name == "Rare Candy" and board.intersection(("Trapinch δ", "Nidoran ♀ δ")):
                return value + 5
            if name in ("Flygon ex", "Nidoqueen δ") and "Rare Candy" in side.known_hand:
                if ("Trapinch δ" if name == "Flygon ex" else "Nidoran ♀ δ") in board:
                    return value + 7
            if name == "Boost Energy" and board.intersection(("Nidoqueen δ", "Flygon ex")):
                return value + 5
            if name == "React Energy" and "Flygon ex" in board:
                return value + 3
        return value

    def evolution_pairs(self, side):
        """Allocate direct pairs first, then spend each remaining Candy at most once."""
        hand = Counter(side.known_hand)
        pairs = Counter()
        board = Counter(p.name for p in side.pokemon)
        for basic, evolution in (("Slugma", "Magcargo"), ("Trapinch δ", "Vibrava δ")):
            pairs[basic] = min(hand[basic], hand[evolution])
            pairs[evolution] = min(board[basic], hand[evolution] - pairs[basic])

        # An ordinary second evolution is a separate step, with no Candy cost.
        pairs["Flygon ex"] = min(hand["Flygon ex"], board["Vibrava δ"] + hand["Vibrava δ"])
        candidates = []
        for basic, evolution in (("Trapinch δ", "Flygon ex"), ("Nidoran ♀ δ", "Nidoqueen δ")):
            count = min(hand[basic] - pairs[basic], hand[evolution] - pairs[evolution])
            candidates.extend((pairs[basic] + i, basic) for i in range(count))
        # Prefer first copies before discounted duplicates, independent of hand order.
        for _, name in sorted(candidates)[:hand["Rare Candy"]]:
            pairs[name] += 1
        return pairs

    def in_play_value(self, pokemon, side, position):
        search = {"Nidoqueen δ": 10, "Magcargo": 8}.get(pokemon.name)
        if not search or side.deck_count == 0:
            return 0
        blocked = pokemon.power_used or side.powers_locked or pokemon.condition or pokemon.poisoned_or_burned
        active = position.other(side).active
        if active and active.name == "Jirachi ex":
            # Strategic assumption only. A currently usable power still works before Shield Beam.
            return search if position.is_current(side) and not blocked else 0
        damage = incoming_damage(pokemon, side, position)
        horizon = int(position.settings_for(side).get("horizon", THREAT_HORIZON))
        discount = float(position.settings_for(side).get("gamma", THREAT_DISCOUNT))
        hit_first = pokemon.is_active and not position.is_current(side)
        turns = min(horizon, (pokemon.hp_left - 1) // damage + int(not hit_first)) if damage else horizon
        return search * sum(discount ** turn for turn in range(turns) if turn or not blocked)

    def discard_energy_value(self, side, position):
        """Emerge Charge can recover actual Energy cards. Rainbow and Lightning share a cap."""
        discard = Counter(side.discard)
        recoverable = (
            min(1, discard["Boost Energy"])
            + min(3, discard["React Energy"])
            + min(2, discard["Rainbow Energy"] + discard["Lightning Energy"])
        )
        if not recoverable:
            return 0
        settings = position.settings_for(side)
        # Cancel energy_left for recoverable copies. Pay the additional premium only if the
        # manual attachment was used or the remaining known hand can still supply one.
        points = float(settings.get("energy_left", self.settings["energy_left"]))
        if side.energy_attached or any(side.legal_attachments()):
            points += float(settings.get("emerge_charge_bonus", self.settings["emerge_charge_bonus"]))
        return points * recoverable

    def board_bonus(self, side, position):
        points = super().board_bonus(side, position) + self.discard_energy_value(side, position)
        # Delta Draw counts only the current top card of each stack.
        if side.active and side.active.name == "Holon's Castform":
            points += 2 * sum(p.definition.is_delta for p in side.pokemon)
            points -= 8 * max(0, len(side.active.energies) - 1)
        # Running out of draws is a loss even with a full hand and a strong board.
        if side.deck_count <= 6:
            points -= 5 * (6 - side.deck_count)
        if side.deck_top:
            points += 0.3 * self.card_value(side.deck_top[0], side, position)
        return points


class FlygonPriority(FlygonEX):
    def discard_candidates(self, source, position, side) -> tuple[str, ...]:
        if source != "Holon Mentor":
            return ()
        # Emerge Charge only recovers actual Energy cards. Never rely on a future
        # search, evolution or hidden draw to replace the last legal attachment.
        protected = side.last_attachment()
        candidates = tuple(name for name in dict.fromkeys(side.known_hand) if name != protected)
        energies = [name for name in candidates if card_db()[name].is_energy]
        if energies:
            return (min(energies, key=lambda name: self.card_value(name, side, position)),)
        if "Windstorm" in candidates:
            return ("Windstorm",)
        # With no priority card, search all remaining discards except the protected
        # attachment. If it is the only possible discard, the engine must use it.
        return candidates if protected else ()
