"""EX Unseen Forces (ex10): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..registry import CAN_ATTACH, attack, on_evolve_from_hand, trainer
from .common import choose_opponent_pokemon

# ---------------------------------------------------------------- Espeon ex


@attack("Espeon ex", "Snap Tail")
def snap_tail(attack_context):
    target = yield from choose_opponent_pokemon(attack_context, "Snap Tail")
    attack_context.damage(target, 30)


@attack("Espeon ex", "Psyloop")
def psyloop(attack_context):
    # Trainer cards the opponent has in play: their Stadium and their Supporter (only relevant
    # in theory: a Supporter is discarded at the end of its owner's turn). See docs/rulings.md.
    game, opponent = attack_context.game, attack_context.opponent
    trainer_count = len(opponent.supporter_zone)
    if game.stadium is not None and game.stadium.owner == opponent.index:
        trainer_count += 1
    attack_context.damage(attack_context.defender, 60 + 30 * trainer_count)


@on_evolve_from_hand("Espeon ex")
def devo_flash(game, player, slot):
    opponent = game.opponent(player)
    targets = [pokemon for pokemon in opponent.bench if pokemon.is_evolved]
    if not targets:
        return
    target = yield from game.choose_slot(
        player.index,
        targets,
        "Devo Flash: devolve 1 of your opponent's Benched Pokémon",
        allow_none=True,
        none_label="Don't use Devo Flash",
        kind="use_power",
        source="Devo Flash",
    )
    if target is None:
        return
    card = target.stack.pop()
    for energy in target.energies.copy():
        valid = CAN_ATTACH.get(energy.name)
        if valid and not valid(target):
            target.energies.remove(energy)
            opponent.discard.append(energy)
    game.add_to_hand(opponent, [card])
    game.log_message(f"  Devo Flash returns {card.name} to P{opponent.index}'s hand")


# ---------------------------------------------------------------- Trainers


@trainer("Professor Elm's Training Method")
def elms_training_method(game, player, card):
    found = yield from game.search_deck(
        player, lambda candidate: candidate.definition.is_evolution, 1, "Elm's Training Method: choose an Evolution card",
        source="Professor Elm's Training Method",
    )
    game.add_to_hand(player, found)


@trainer("Mary's Request")
def marys_request(game, player, card):
    game.draw(player, 1)
    if not any(pokemon.definition.stage == 2 for pokemon in player.in_play()):
        game.draw(player, 2)
