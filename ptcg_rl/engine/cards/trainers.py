"""Trainer cards of the Absolutions deck. `playable` is checked while the card is still in hand."""

from __future__ import annotations

from ..decisions import Option
from ..registry import trainer


def _has_another_card(game, player, card) -> bool:
    """Discard-cost Supporters need another card in hand to discard."""
    return len(player.hand) >= 2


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


@trainer("Holon Mentor", playable=_has_another_card)
def holon_mentor(game, player, card):
    yield from game.discard_from_hand(player, "Holon Mentor: discard a card", source="Holon Mentor")
    found = yield from game.search_deck(
        player,
        lambda candidate: candidate.definition.is_basic_pokemon and candidate.definition.hp <= 100,
        3,
        "Holon Mentor: choose a Basic Pokémon (100 HP or less)",
        source="Holon Mentor",
    )
    game.add_to_hand(player, found)


def _holon_scientist_playable(game, player, card) -> bool:
    # After playing it and discarding a card, you must be able to draw at least 1 (compendium, Jan 2007).
    return len(player.hand) >= 2 and len(player.hand) - 2 < len(game.opponent(player).hand) and bool(player.deck)


@trainer("Holon Scientist", playable=_holon_scientist_playable)
def holon_scientist(game, player, card):
    yield from game.discard_from_hand(player, "Holon Scientist: discard a card", source="Holon Scientist")
    game.draw(player, max(0, len(game.opponent(player).hand) - len(player.hand)))


@trainer("Holon Adventurer", playable=_has_another_card)
def holon_adventurer(game, player, card):
    discarded = yield from game.discard_from_hand(player, "Holon Adventurer: discard a card", source="Holon Adventurer")
    game.draw(player, 4 if discarded.definition.is_pokemon and discarded.definition.is_delta else 3)


@trainer("Scott")
def scott(game, player, card):
    found = yield from game.search_deck(
        player,
        lambda candidate: candidate.definition.is_supporter or candidate.definition.is_stadium,
        3,
        "Scott: choose a Supporter or Stadium card",
        source="Scott",
    )
    game.add_to_hand(player, found)


def _is_holon_supporter(card) -> bool:
    return card.definition.is_supporter and "Holon" in card.name


@trainer("Holon Transceiver")
def holon_transceiver(game, player, card):
    options, seen = [], set()
    for zone_name, zone in (("deck", player.deck), ("discard", player.discard)):
        for candidate in zone:
            if _is_holon_supporter(candidate) and (zone_name, candidate.name) not in seen:
                seen.add((zone_name, candidate.name))
                options.append(Option("card", f"{candidate.name} from {zone_name}", candidate.name, value=(zone_name, candidate.name)))
    options.append(Option("skip", "Search the deck and find nothing", value=("deck", None)))
    choice = yield from game.ask(player.index, "choose_card", options, "Holon Transceiver: choose a Holon Supporter", source="Holon Transceiver")
    zone_name, name = choice.value
    if name is not None:
        game.add_to_hand(player, [game.take_card(player.deck if zone_name == "deck" else player.discard, name)])
        game.log_message(f"  P{player.index} takes {name} from the {zone_name}")
    if zone_name == "deck":
        player.has_searched_deck = True
        game.shuffle(player)


@trainer("Super Scoop Up")
def super_scoop_up(game, player, card):
    if not game.flip("Super Scoop Up"):
        return
    # The Active can only be returned if a Benched Pokémon can replace it (see docs/rulings.md).
    choices = list(player.bench) + ([player.active] if player.bench else [])
    if not choices:
        return
    returned = yield from game.choose_slot(player.index, choices, "Super Scoop Up: return 1 of your Pokémon to your hand", source="Super Scoop Up")
    was_active = returned is player.active
    game.remove_slot(returned)
    game.add_to_hand(player, returned.all_cards())
    game.log_message(f"  {returned.name} and its attached cards return to P{player.index}'s hand")
    if was_active:
        yield from game.promote_new_active(player)


@trainer("Windstorm", playable=lambda game, player, card: game.stadium is not None)
def windstorm(game, player, card):
    # Only Stadiums can be in play in this deck, and there is at most one.
    stadium = game.stadium
    game.stadium = None
    game.players[stadium.owner].discard.append(stadium)
    game.log_message(f"  Windstorm discards {stadium.name}")


@trainer("Giant Stump")
def giant_stump(game, player, card):
    for each_player in (player, game.opponent(player)):  # the player who played it discards first
        while len(each_player.bench) > 3:
            discarded = yield from game.choose_slot(
                each_player.index, list(each_player.bench), "Giant Stump: discard a Benched Pokémon", kind="discard_bench", source="Giant Stump"
            )
            game.discard_slot(discarded)
            game.log_message(f"  P{each_player.index} discards {discarded.name} (Giant Stump)")
