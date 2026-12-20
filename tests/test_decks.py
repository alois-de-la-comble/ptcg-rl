"""Decks as data (engine/decks.py): loading, matchups, the deck names in the observation, and the
agents that only play the decks they know."""

import json

import pytest

from ptcg_rl.agents import agent_plays
from ptcg_rl.arena import play_match
from ptcg_rl.engine import Deck, Game, card_db, carddb, deck_names, load_deck, observe, parse_matchup


def test_a_deck_file_gives_its_title_and_60_cards():
    deck = load_deck("absolutions")
    assert "absolutions" in deck_names()
    assert deck.name == "absolutions" and deck.title == "Absolutions" and deck.player == "Tom Roos"
    assert len(deck.cards) == 60 and deck.cards.count("Absol ex") == 4


def test_an_unknown_deck_names_the_known_ones():
    with pytest.raises(ValueError, match="known decks: absolutions"):
        load_deck("nodeck")


def test_a_matchup_is_deck_colon_against():
    assert parse_matchup("absolutions:absolutions") == ("absolutions", "absolutions")
    with pytest.raises(ValueError, match="deck:against"):
        parse_matchup("absolutions")
    with pytest.raises(ValueError, match="unknown deck 'nodeck'"):
        parse_matchup("absolutions:nodeck")


def test_each_player_sees_both_decks():
    other = Deck("other", "Other", load_deck().cards)
    game = Game(decks=(load_deck(), other), seed=3)
    seat_one = observe(game, 1)
    assert seat_one["me"]["deck"] == "other" and seat_one["opponent"]["deck"] == "absolutions"
    assert observe(game, 0)["me"]["deck"] == "absolutions"


def test_two_cards_cannot_share_a_name(tmp_path, monkeypatch):
    cards = json.loads((carddb.DATA_DIR / "cards.json").read_text())
    eevee = next(card for card in cards.values() if card["name"] == "Eevee")
    cards["ex15-99"] = {**eevee, "id": "ex15-99"}  # another printing, same name
    (tmp_path / "cards.json").write_text(json.dumps(cards))
    monkeypatch.setattr(carddb, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="two cards are named 'Eevee'"):
        card_db.__wrapped__()  # the uncached function: the cached pool stays the real one


def test_agents_only_play_the_decks_they_know():
    assert agent_plays("random", "absolutions", "anything")
    assert agent_plays("greedy:plan_depth=0", "absolutions", "absolutions")
    assert agent_plays("greedy", "absolutions", "flygon_ex")
    assert agent_plays("greedy", "flygon_ex", "absolutions")
    assert agent_plays("greedy", "flygon_ex", "flygon_ex")
    assert not agent_plays("greedy_v2", "flygon_ex", "absolutions")
    with pytest.raises(ValueError, match="greedy doesn't play absolutions against other"):
        play_match(["greedy", "random"], 1, matchup=("absolutions", "other"))


def test_a_match_says_its_matchup():
    records = play_match(["random", "random"], 2, matchup=("absolutions", "absolutions"))
    assert all(record.matchup == ("absolutions", "absolutions") for record in records)
