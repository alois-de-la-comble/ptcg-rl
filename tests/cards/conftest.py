import pytest
from helpers import active

from ptcg_rl.engine import Game, load_deck


@pytest.fixture
def game():
    deck = load_deck("flygon_ex")
    game = Game(decks=(deck, deck), seed=12, start=False)
    active(game, 1, "Trapinch δ", evolutions=["Flygon ex"])
    return game
