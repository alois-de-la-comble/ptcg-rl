"""The fixed vocabularies the network embeds: cards, attacks, effect sources, decision and option kinds.

Index 0 always means "none" (and pads batches). An unknown name raises: a silent fallback would hide
an engine change from the encoder.

The card vocabularies (cards, attacks, effect sources, cards that can be attached as Energy) are kept in
data/vocab.json, in a fixed order, and only ever grow at the end. So a card keeps its index when cards
are added, and a checkpoint saves the names of its rows (`VOCABULARIES`): loaded with a larger
vocabulary, its rows are moved to their names and the new names start from fresh weights
(network.adapt_state). After adding cards to data/cards.json, append the new names with

    uv run python -m ptcg_rl.rl.vocab

The other vocabularies are rules, not cards, and live here. Add to them at the end only.
"""

from __future__ import annotations

import json

from ptcg_rl.engine import card_db
from ptcg_rl.engine.carddb import DATA_DIR
from ptcg_rl.engine.energy import can_attach_as_energy
from ptcg_rl.engine.registry import ATTACHED_TRAINERS

VOCAB_FILE = DATA_DIR / "vocab.json"
CARD_VOCABULARIES = ("cards", "attacks", "sources", "energy_cards")


def _index(names) -> dict[str, int]:
    """{name: index}, numbered from 1 in the given order (0 is "none")."""
    return {name: index for index, name in enumerate(names, start=1)}


def _can_be_attached(card) -> bool:
    return can_attach_as_energy(card) or card.name in ATTACHED_TRAINERS


def card_pool_names() -> dict[str, list[str]]:
    """The names each card vocabulary needs for the cards of data/cards.json, sorted."""
    cards = list(card_db().values())
    attacks = sorted({attack.name for card in cards for attack in card.attacks})
    # What can ask a question: a Trainer or a card played as Energy (by card name), an attack, a Poké-Power.
    # Decision.source is None for the game's own questions (main action, setup, promotion, mulligan draws,
    # paying a retreat cost).
    powers = {name for card in cards for name in (card.power, card.body) if name}
    return {
        "cards": sorted(card.name for card in cards),
        "attacks": attacks,
        "sources": sorted({*(card.name for card in cards), *attacks, *powers}),
        "energy_cards": sorted(card.name for card in cards if _can_be_attached(card)),
    }


def _load(check: bool) -> dict[str, list[str]]:
    saved = json.loads(VOCAB_FILE.read_text())
    missing = {name: sorted(set(needed) - set(saved[name])) for name, needed in card_pool_names().items()}
    missing = {name: names for name, names in missing.items() if names}
    if missing and check:
        raise KeyError(f"{VOCAB_FILE} lacks {missing}; append them with `uv run python -m ptcg_rl.rl.vocab`")
    return saved


_SAVED = _load(check=__name__ != "__main__")  # run as a script, it is here to append the missing names
CARD_NAMES: tuple[str, ...] = tuple(_SAVED["cards"])
CARDS = _index(CARD_NAMES)
ATTACKS = _index(_SAVED["attacks"])
SOURCES = _index(_SAVED["sources"])
# Keep the original table name in checkpoints and the original row order.
ATTACHED_CARDS = _index(_SAVED["energy_cards"])
ENERGY_CARDS = ATTACHED_CARDS

DECISION_KINDS = _index(
    [
        "main",
        "setup_active",
        "setup_bench",
        "promote",
        "use_power",
        "search",
        "choose_card",
        "choose_target",
        "discard",
        "discard_bench",
        "discard_energy",
        "choose_count",
    ]
)
OPTION_KINDS = _index(
    [
        "play_basic", "evolve", "attach", "play_trainer", "use", "retreat", "attack", "end_turn", "card", "target", "count", "skip",
        "use_power",  # an activated Poké-Power, in the main phase
    ]
)

# Where a card is: a Pokémon in play (one token each), or a zone token (the card counts of a zone).
ZONES = _index(["active", "bench", "hand", "discard", "unseen", "prizes", "supporter", "limbo", "deck_top"])
# A card chosen from the deck or discard pile.
OPTION_ZONES = _index(["deck", "discard"])
CONDITIONS = _index(["asleep", "confused", "paralyzed"])

MAX_BENCH = 5  # positions 0 (Active) to 5 (Bench 5)

# Every vocabulary a network embeds, by name, as saved in its checkpoints.
VOCABULARIES: dict[str, dict[str, int]] = {
    "cards": CARDS,
    "attacks": ATTACKS,
    "sources": SOURCES,
    "energy_cards": ENERGY_CARDS,
    "decision_kinds": DECISION_KINDS,
    "option_kinds": OPTION_KINDS,
    "zones": ZONES,
    "option_zones": OPTION_ZONES,
}


def names(vocabulary: dict[str, int]) -> list[str]:
    """The names of a vocabulary in index order (index 1 first)."""
    return list(vocabulary)


def lookup(vocabulary: dict[str, int], name: str | None) -> int:
    """Index of `name`, 0 for None. Raises on a name the vocabulary doesn't know."""
    if name is None:
        return 0
    try:
        return vocabulary[name]
    except KeyError:
        raise KeyError(f"{name!r} is not in the vocabulary; did the card pool or the engine change?") from None


def update_file() -> dict[str, list[str]]:
    """Append to data/vocab.json the names the card pool needs and the file lacks. Returns what was added."""
    saved = json.loads(VOCAB_FILE.read_text()) if VOCAB_FILE.exists() else {name: [] for name in CARD_VOCABULARIES}
    added = {}
    for name, needed in card_pool_names().items():
        new = [entry for entry in needed if entry not in saved[name]]
        saved[name] += new
        if new:
            added[name] = new
    VOCAB_FILE.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    return added


if __name__ == "__main__":
    print(update_file() or "nothing to add")
