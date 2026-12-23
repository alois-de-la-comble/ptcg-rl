"""Static card attributes in a fixed column order shared by all card embeddings."""

from __future__ import annotations

import torch
from torch import nn

from ptcg_rl.engine import card_db
from ptcg_rl.engine.carddb import CardDef
from ptcg_rl.engine.energy import can_attach_as_energy, energy_units_from_names

from .vocab import ATTACHED_CARDS, CARDS, SOURCES, names

# The order is part of the checkpoint format. Keep it independent of the current deck lists.
_TYPES = ("C", "D", "F", "G", "L", "M", "P", "R", "W")
# Keep attack slots last. More attacks in a future card pool only append new columns.
_ATTACK_SLOTS = max(len(card.attacks) for card in card_db().values())
_ATTACK_FIELDS = ("present", "damage", "plus", *(f"cost_{code}" for code in _TYPES))
ATTRIBUTES = (
    "pokemon", "trainer", "energy", "basic", "stage_1", "stage_2",
    "hp", "ex", "delta", "power", "body", "prizes",
    *(f"type_{code}" for code in _TYPES),
    "units", *(f"provides_{code}" for code in _TYPES),
    *(f"weakness_{code}" for code in _TYPES),
    *(f"resistance_{code}" for code in _TYPES),
    "retreat", "supporter", "stadium", "item", "basic_energy", "special_energy",
    *(f"attack_{slot}_{field}" for slot in range(1, _ATTACK_SLOTS + 1) for field in _ATTACK_FIELDS),
)


def card_attributes(card: CardDef) -> list[float]:
    """Energy when attached alone. A Rainbow unit pays several types but only counts once in units."""
    units = energy_units_from_names([card.name]) if can_attach_as_energy(card) else []
    resistances = dict(card.extra_resistances)
    if card.resistance is not None:
        resistances[card.resistance] = card.resistance_value
    row = [
        card.is_pokemon, card.is_trainer, card.is_energy,
        card.is_basic_pokemon, card.stage == 1, card.stage == 2,
        card.hp / 100, card.is_ex, card.is_delta, card.power is not None, card.body is not None,
        card.prize_value / 2 if card.is_pokemon else 0,
        *(card.type == code for code in _TYPES),
        len(units), *(sum(code in unit for unit in units) for code in _TYPES),
        *(card.weakness == code for code in _TYPES),
        *(resistances.get(code, 0) / 100 for code in _TYPES),
        card.retreat, card.is_supporter, card.is_stadium, card.is_item,
        card.is_basic_energy, card.is_energy and not card.is_basic_energy,
    ]
    for attack in card.attacks:
        row.extend([1, attack.damage / 100, attack.damage_plus, *(attack.cost.count(code) for code in _TYPES)])
    # Presence distinguishes a missing slot from a free attack with no printed damage.
    row.extend([0.0] * ((_ATTACK_SLOTS - len(card.attacks)) * len(_ATTACK_FIELDS)))
    return row


class CardAttributes(nn.Module):
    """One learned offset per attribute, shared across roles. Row zero always stays zero."""

    def __init__(self, width: int):
        super().__init__()
        cards = card_db()
        rows = [[0.0] * len(ATTRIBUTES)] + [card_attributes(cards[name]) for name in names(CARDS)]
        self.register_buffer("rows", torch.tensor(rows, dtype=torch.float32), persistent=False)
        attached = [0] + [CARDS[name] for name in names(ATTACHED_CARDS)]
        # Attack and power names that are not cards have no card attributes.
        sources = [0] + [CARDS.get(name, 0) for name in names(SOURCES)]
        self.register_buffer("attached", torch.tensor(attached), persistent=False)
        self.register_buffer("sources", torch.tensor(sources), persistent=False)
        # No random draw, so enabling this leaves both initial outputs and the RNG stream intact.
        self.weight = nn.Parameter(torch.zeros(len(ATTRIBUTES), width))

    def forward(self) -> torch.Tensor:
        return self.rows @ self.weight
