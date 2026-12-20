"""EX Holon Phantoms (ex13): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..carddb import ALL_TYPES
from ..registry import BASIC_STAGE, attack, can_attach, energy_units, on_attach_from_hand, trainer
from ..rules import NO_RETREAT
from .common import has_another_card

# ---------------------------------------------------------------- Holon's Castform


@attack("Holon's Castform", "Delta Draw")
def delta_draw(attack_context):
    game, player = attack_context.game, attack_context.player
    maximum = min(sum(pokemon.definition.is_delta for pokemon in player.in_play()), len(player.deck))
    count = yield from game.choose_count(player.index, maximum, "Delta Draw: draw how many cards?", source="Delta Draw")
    game.draw(player, count)


@energy_units("Holon's Castform", pokemon=True)
def holon_castform_energy(others):
    return [ALL_TYPES, ALL_TYPES]


@can_attach("Holon's Castform")
def holon_castform_attachable(slot):
    return bool(slot.energies)  # it must return an Energy card already attached


@on_attach_from_hand("Holon's Castform")
def holon_castform_attach(game, player, card, slot):
    """Attaching it returns an Energy card from that Pokémon to the hand."""
    returned = yield from game.choose_card(
        player.index,
        list(slot.energies),
        "Holon's Castform: return an Energy card to your hand",
        source="Holon's Castform",
        subject=game.position(slot),
    )
    slot.energies.remove(returned)
    game.add_to_hand(player, [returned])
    game.log_message(f"  {returned.name} returns to P{player.index}'s hand")


# ---------------------------------------------------------------- Trainers


@trainer("Holon Adventurer", playable=has_another_card)
def holon_adventurer(game, player, card):
    discarded = yield from game.discard_from_hand(player, "Holon Adventurer: discard a card", source="Holon Adventurer")
    game.draw(player, 4 if discarded.definition.is_pokemon and discarded.definition.is_delta else 3)


@attack("Trapinch δ", "Big Bite")
def big_bite(ctx):
    ctx.damage(ctx.defender, 10)
    if not ctx.game.is_protected(ctx.defender):
        ctx.game.until_next_turn(ctx.defender, NO_RETREAT)


@attack("Vibrava δ", "Knock Away")
def knock_away(ctx):
    ctx.damage(ctx.defender, 30 if ctx.game.flip("Knock Away") else 20)


def candy_matches(basic, evolution):
    if not basic.is_basic_pokemon:
        return False
    return (evolution.stage == 1 and evolution.evolves_from == basic.name) or BASIC_STAGE.get(evolution.name) == basic.name


def _targets(player):
    return [slot for slot in player.in_play() if any(candy_matches(slot.definition, c.definition) for c in player.hand)]


@trainer("Rare Candy", playable=lambda game, player, card: bool(_targets(player)))
def rare_candy(game, player, card):
    slot = yield from game.choose_slot(player.index, _targets(player), "Rare Candy: choose a Basic", source=card.name)
    choices = [c for c in player.hand if candy_matches(slot.definition, c.definition)]
    evolution = yield from game.choose_card(player.index, choices, "Rare Candy: choose an evolution", source=card.name, subject=game.position(slot))
    player.hand.remove(evolution)
    yield from game.evolve(player, evolution, slot)
