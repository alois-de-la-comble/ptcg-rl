"""Every card of every deck in data/decks/ is handled: this is what makes "the deck is done" checkable.

For each card of each deck:
- an attack with text has an effect registered, or is in NO_CODE_NEEDED;
- every Poké-Power and Poké-Body is handled by a hook;
- every Trainer, every Special Energy and every Pokémon that can be attached as Energy is registered;
- each deck profile values all its cards and the heuristic models their effects;
- the network's vocabulary knows its names.
"""

import ast
import json
from functools import cache
from pathlib import Path

import pytest

from ptcg_rl.decks import PROFILES
from ptcg_rl.engine import card_db, deck_names, load_deck, registry
from ptcg_rl.engine.carddb import DATA_DIR
from ptcg_rl.engine.energy import can_attach_as_energy
from ptcg_rl.heuristic import registry as models
from ptcg_rl.rl import vocab

# (Pokémon, attack) whose text needs no code: say why next to each.
NO_CODE_NEEDED: set[tuple[str, str]] = set()
ENGINE = Path(__file__).resolve().parents[1] / "ptcg_rl" / "engine"
# The engine's core: every card rule is a hook registered in cards/.
CORE_FILES = ("game.py", "energy.py", "rules.py", "state.py", "observe.py", "invariants.py", "decisions.py")


def _problems(deck_name: str) -> list[str]:
    definitions = card_db()
    problems = []
    profile = PROFILES.get(deck_name)
    if profile is None:
        problems.append(f"{deck_name}: no heuristic profile")
    for name in sorted(set(load_deck(deck_name).cards)):
        card = definitions[name]
        if profile is not None and name not in profile.card_values:
            problems.append(f"{name}: no value in the {deck_name} profile")
        if card.is_trainer and name not in models.TRAINERS:
            problems.append(f"{name}: no Trainer model")
        if card.power and card.power not in models.POWERS:
            problems.append(f"{name}: no model for Poké-Power {card.power}")
        if name in registry.ON_ATTACH_FROM_HAND and name not in models.ATTACHMENTS:
            problems.append(f"{name}: no attachment model")
        if name not in vocab.CARDS:
            problems.append(f"{name}: not in the vocabulary (uv run python -m ptcg_rl.rl.vocab)")
        if name in registry.ATTACHED_TRAINERS and name not in vocab.ATTACHED_CARDS:
            problems.append(f"{name}: not in the attached-card vocabulary")
        if can_attach_as_energy(card) and name not in vocab.ENERGY_CARDS:
            problems.append(f"{name}: not in the vocabulary of cards attached as Energy")
        if card.is_pokemon:
            for attack in card.attacks:
                if attack.name not in vocab.ATTACKS:
                    problems.append(f"{name}: attack {attack.name} not in the vocabulary")
                key = (name, attack.name)
                if attack.text and not any(key in table for table in (models.HITS, models.DAMAGE, models.EFFECTS, models.PRINTED_DAMAGE_ONLY)):
                    problems.append(f"{name}: no heuristic model for attack {attack.name}")
                if attack.text and key not in registry.ATTACKS and key not in NO_CODE_NEEDED:
                    problems.append(f"{name}: attack {attack.name} has text but no effect (@attack)")
            if card.power is not None and not any(name in hook for hook in registry.POWER_HOOKS):
                problems.append(f"{name}: Poké-Power {card.power} is not handled (@power, @on_bench_from_hand, @on_evolve_from_hand)")
            if card.body is not None and not any(card.body in hook for hook in registry.BODY_HOOKS):
                problems.append(f"{name}: Poké-Body {card.body} is not handled (@cost_modifier, @attack_sources)")
            for ability in (card.power, card.body):
                if ability is not None and ability not in vocab.SOURCES:
                    problems.append(f"{name}: {ability} not in the vocabulary of effect sources")
            if _attached_as_energy(name) and name not in registry.POKEMON_AS_ENERGY:
                problems.append(f"{name}: can be attached as Energy, but has no @energy_units(..., pokemon=True)")
        elif card.is_trainer and name not in registry.TRAINERS:
            problems.append(f"{name}: Trainer without an effect (@trainer)")
        elif card.is_energy and not card.is_basic_energy and name not in registry.ENERGY_UNITS:
            problems.append(f"{name}: Special Energy without @energy_units")
    return problems


@cache
def _rules_text() -> dict[str, list[str]]:
    """Each card's rules text, as data/cards.json gives it (carddb keeps only what the engine reads)."""
    return {card["name"]: card.get("rules", []) for card in json.loads((DATA_DIR / "cards.json").read_text()).values()}


def _attached_as_energy(name: str) -> bool:
    """Whether the card's rules say it can be attached as an Energy card (Holon's Castform, Holon's Voltorb)."""
    return any("as an Energy card" in rule for rule in _rules_text()[name])


@pytest.mark.parametrize("deck_name", deck_names())
def test_every_card_of_the_deck_is_handled(deck_name):
    problems = _problems(deck_name)
    assert not problems, f"{len(problems)} card(s) of {deck_name} are not done:\n" + "\n".join(problems)


@pytest.mark.parametrize("file_name", CORE_FILES)
def test_the_engine_core_names_no_card(file_name):
    """A card name in quotes in the core is a card rule: it belongs in a hook, in the card's set file."""
    source = (ENGINE / file_name).read_text()
    named = [name for name in card_db() if f'"{name}"' in source or f"'{name}'" in source]
    assert not named, f"{file_name} names {named}: move the rule to a hook (registry.py) in the card's set file"


HEURISTIC = ENGINE.parent / "heuristic"


@pytest.mark.parametrize("path", [*sorted(HEURISTIC.glob("*.py")), ENGINE.parent / "agents" / "greedy.py"], ids=lambda p: p.name)
def test_heuristic_core_names_no_card_or_effect(path):
    names = set(card_db())
    for card in card_db().values():
        names.update(attack.name for attack in card.attacks)
        if card.power:
            names.add(card.power)
    literals = {node.value for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.Constant)}
    assert not names & literals, f"{path.name}: move {names & literals} to a card model or deck profile"
