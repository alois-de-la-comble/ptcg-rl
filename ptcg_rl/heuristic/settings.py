"""The settings of the heuristic agent (docs/heuristic.md): variants compared in sweeps, given as
text, e.g. "greedy:plan_depth=0,reply=1". Component weights (prizes, hand, board) are separate."""

from __future__ import annotations

# Settings read as text, with their default.
TEXT_SETTINGS = {
    "plan_depth": "1",  # actions the turn plan looks ahead (section 3); 0 gives the fast agent
    "reply": "0",  # 1: score each ending after the opponent's strongest reply (reply.py)
    "end_of_turn": "1",  # 0: compare options by Φ right after them, not by the best ending of the turn
    "progress": "damage",  # "attacks": damage counts as prize progress only by the attacks it saves
    "attack_value": "marginal",  # "printed": 20 per prize taken plus 4 per damage counter (the owner's first table)
    "power_progress": "attacks",  # Cursed Eyes and Yellow Ray only count when they save an attack ("damage": always)
    "free_retreat_promote": "1",  # promote a Pokémon that retreats for free into the planned attacker
    "evolve_before_ending": "1",  # prefer an evolution before a non-winning attack or pass if damage is preserved
    "always_attach": "all",  # the turn doesn't end while an energy can be attached, Castform and Voltorb included ("1": energy cards only, "0": off)
    "fast_mentor_discard": "0",  # choose one discard by immediate value before searching for Basics
    "priority_discards": "0",  # use the matchup profile's discard shortcut when available
    "always_supporter": "0",  # 1: the turn doesn't end while a Supporter can be played
}

# Numeric parameters of the evaluation, read with evaluation.setting (default: the module's constant).
NUMERIC_SETTINGS = {
    "need_floor", "points_floor", "horizon", "gamma", "switch_cost", "energy_left", "attached_energy",
    "evolution_base", "copy_discount", "need_penalty", "evolution_pair", "low_deck",
    "last_pokemon",
}


def text_setting(settings: dict, name: str) -> str:
    """`settings[name]` when an agent sets it, its default otherwise."""
    return settings.get(name, TEXT_SETTINGS[name])
