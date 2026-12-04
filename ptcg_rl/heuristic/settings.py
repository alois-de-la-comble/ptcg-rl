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
    "mentor_discard": "after_search",  # Holon Mentor's discard is judged after its best search ("before_search")
    "swirl_rule": "0",  # 1: decline Evolutionary Swirl against an opponent who played no Supporter last turn
    "setup_absol": "0",  # 1: bench Absol ex at setup like any other Basic
    "free_retreat_promote": "1",  # promote a Pokémon that retreats for free into the planned attacker
    "stump_rule": "1",  # Giant Stump is played only if it strictly improves the end of turn
    "always_attach": "all",  # the turn doesn't end while an energy can be attached, Castform and Voltorb included ("1": energy cards only, "0": off)
    "always_supporter": "0",  # 1: the turn doesn't end while a Supporter can be played
    "hold_powers": "1",  # Absol ex and Jolteon ★ stay in hand until benching them is worth their power
}

# Numeric parameters of the evaluation, read with evaluation.setting (default: the module's constant).
NUMERIC_SETTINGS = {
    "need_floor", "points_floor", "horizon", "gamma", "switch_cost", "energy_left", "attached_energy",
    "evolution_base", "cursed_eyes_reserve", "copy_discount", "need_penalty", "evolution_pair", "low_deck",
    "last_pokemon",
}


def text_setting(settings: dict, name: str) -> str:
    """`settings[name]` when an agent sets it, its default otherwise."""
    return settings.get(name, TEXT_SETTINGS[name])
