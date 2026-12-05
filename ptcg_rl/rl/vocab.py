"""The fixed vocabularies the network embeds: cards, attacks, effect sources, decision and option kinds.

Index 0 always means "none" (and pads batches). Everything comes from the deck list and the card
database, so the vocabularies change only if the deck does. An unknown name raises: a silent
fallback would hide an engine change from the encoder.
"""

from __future__ import annotations

from ptcg_rl.engine import card_db, load_deck


def _index(names) -> dict[str, int]:
    """{name: index}, numbered from 1 in the given order (0 is "none")."""
    return {name: index for index, name in enumerate(names, start=1)}


DECK = load_deck()
CARD_NAMES: tuple[str, ...] = tuple(sorted(set(DECK)))
CARDS = _index(CARD_NAMES)

_definitions = [card_db()[name] for name in CARD_NAMES]
ATTACK_NAMES: tuple[str, ...] = tuple(sorted({attack.name for card in _definitions for attack in card.attacks}))
ATTACKS = _index(ATTACK_NAMES)

# What can ask a question: a Trainer or a card played as Energy (by card name), an attack, a Poké-Power.
# Decision.source is None for the game's own questions (main action, setup, promotion, mulligan draws,
# paying a retreat cost).
_POWER_NAMES = sorted({name for card in _definitions for name in (card.power, card.body) if name})
SOURCES = _index(sorted({*CARD_NAMES, *ATTACK_NAMES, *_POWER_NAMES}))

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
    ["play_basic", "evolve", "attach", "play_trainer", "use", "retreat", "attack", "end_turn", "card", "target", "count", "skip"]
)

# Where a card is: a Pokémon in play (one token each), or a zone token (the card counts of a zone).
ZONES = _index(["active", "bench", "hand", "discard", "unseen", "prizes", "supporter", "limbo"])
# The zone of a Holon Transceiver option (the only choice that names a zone).
OPTION_ZONES = _index(["deck", "discard"])

# Cards that can be attached as Energy, counted per Pokémon.
ENERGY_CARDS = _index(sorted(name for name in CARD_NAMES if card_db()[name].is_energy or name in ("Holon's Castform", "Holon's Voltorb")))
CONDITIONS = _index(["asleep", "confused", "paralyzed"])

MAX_BENCH = 5  # positions 0 (Active) to 5 (Bench 5)


def lookup(vocabulary: dict[str, int], name: str | None) -> int:
    """Index of `name`, 0 for None. Raises on a name the vocabulary doesn't know."""
    if name is None:
        return 0
    try:
        return vocabulary[name]
    except KeyError:
        raise KeyError(f"{name!r} is not in the vocabulary; did the deck or the engine change?") from None
