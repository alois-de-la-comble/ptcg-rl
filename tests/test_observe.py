"""What each player knows: cards shown when they enter a hand, the opponent's last turn, and the
cards each player can deduce from the public decklists."""

import random
from collections import Counter

from helpers import act, active, bench, hand, names, new_game, start

from ptcg_rl.engine import Game, load_deck, observe


def _eevee_against_eevee(seed=0, heads=None):
    game = new_game(seed, heads=heads)
    active(game, 0, "Eevee")
    active(game, 1, "Eevee")
    return game


def test_a_searched_card_is_known_to_the_opponent_until_it_leaves_the_hand():
    game = _eevee_against_eevee()
    hand(game, 0, "Professor Elm's Training Method")
    start(game)
    assert observe(game, 0)["me"]["prize_cards"] is None
    act(game, kind="play_trainer", card="Professor Elm's Training Method")
    act(game, card="Espeon ex")
    assert observe(game, 1)["opponent"]["known_hand"] == ["Espeon ex"]
    assert observe(game, 1)["opponent"]["unseen_cards"]["Espeon ex"] == 0
    act(game, kind="evolve", card="Espeon ex")
    assert observe(game, 1)["opponent"]["known_hand"] == []


def test_searching_the_deck_reveals_its_contents_and_the_prizes():
    game = _eevee_against_eevee()
    hand(game, 0, "Professor Elm's Training Method")
    start(game)
    act(game, kind="play_trainer", card="Professor Elm's Training Method")
    act(game, card="Espeon ex")
    me = observe(game, 0)["me"]
    assert me["prize_cards"] == Counter(names(game.players[0].prizes))
    assert me["unseen_cards"] - me["prize_cards"] == Counter(names(game.players[0].deck))
    assert observe(game, 1)["me"]["prize_cards"] is None  # the other player has not searched


def test_cards_returned_from_play_are_shown_but_drawn_cards_are_not():
    game = new_game(heads=True)
    active(game, 0, "Mew ex", energies=["P"])
    bench(game, 0, "Eevee", energies=["L"])
    active(game, 1, "Eevee")
    hand(game, 0, "Super Scoop Up", "Mary's Request")
    start(game)
    act(game, kind="play_trainer", card="Super Scoop Up")
    act(game, target=(0, 1))
    assert sorted(observe(game, 1)["opponent"]["known_hand"]) == ["Eevee", "Lightning Energy"]
    act(game, kind="play_trainer", card="Mary's Request")  # draws 3 hidden cards
    assert sorted(observe(game, 1)["opponent"]["known_hand"]) == ["Eevee", "Lightning Energy"]
    # A shown card that goes back to the deck is hidden again once drawn.
    player = game.players[0]
    eevee = next(card for card in player.hand if card.name == "Eevee")
    player.hand.remove(eevee)
    player.deck.append(eevee)
    game.draw(player, 1)
    assert observe(game, 1)["opponent"]["known_hand"] == ["Lightning Energy"]


def test_the_opponents_flags_tell_what_they_did_last_turn():
    game = _eevee_against_eevee()
    hand(game, 0, "L")
    start(game)
    act(game, kind="attach", card="Lightning Energy")
    act(game, kind="end_turn")
    assert game.pending.player == 1
    opponent = observe(game, 1)["opponent"]
    assert opponent["energy_attached"] and not opponent["supporter_played"] and not opponent["retreated"]


def _visible_cards(side: dict, stadium: dict | None, side_index: int) -> Counter:
    visible = Counter(side["discard"] + side["supporter_zone"] + side["limbo"])
    for pokemon in [side["active"], *side["bench"]]:
        if pokemon is not None:
            visible.update(pokemon["stack"] + pokemon["energies"])
    if stadium is not None and stadium["owner"] == side_index:
        visible[stadium["name"]] += 1
    return visible


def test_unseen_cards_are_the_decklist_minus_everything_visible():
    decklist = Counter(load_deck().cards)
    for seed in range(20):
        game = Game(seed=seed)
        rng = random.Random(seed)
        while not game.done:
            if game.phase == "play":
                for viewer in (0, 1):
                    observation = observe(game, viewer)
                    me, opponent = observation["me"], observation["opponent"]
                    mine = _visible_cards(me, observation["stadium"], viewer) + Counter(me["hand"]) + me["unseen_cards"]
                    theirs = _visible_cards(opponent, observation["stadium"], 1 - viewer)
                    theirs += Counter(opponent["known_hand"]) + opponent["unseen_cards"]
                    assert mine == decklist and theirs == decklist
                    assert len(opponent["known_hand"]) <= opponent["hand_count"]
                    if me["prize_cards"] is not None:
                        assert me["prize_cards"].total() == me["prizes_count"]
                        assert not me["prize_cards"] - me["unseen_cards"]
            game.step(rng.randrange(len(game.pending.options)))


def test_agility_protection_shows_until_the_end_of_the_opponents_next_turn():
    game = new_game(heads=True)
    active(game, 0, "Jolteon ★", energies=["L", "L", "L"])
    active(game, 1, "Eevee")
    hand(game, 1, "Lightning Energy")  # so that player 1 has a decision to take
    start(game)
    act(game, kind="attack", label="Agility")
    assert game.pending.player == 1 and observe(game, 1)["opponent"]["active"]["protected"]
    act(game, kind="end_turn")
    assert game.pending.player == 0 and not observe(game, 0)["me"]["active"]["protected"]
