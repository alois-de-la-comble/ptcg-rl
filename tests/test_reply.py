"""The opponent's reply: their next turn played on the model (docs/heuristic.md, "The opponent's reply")."""

from helpers import active, bench, hand, new_game, start

from ptcg_rl.engine import observe
from ptcg_rl.heuristic import forward, reply
from ptcg_rl.heuristic.position import position_from_observation


def _their_turn(game):
    """The position seen by player 0 once they end their turn."""
    return forward.end_turn_now(position_from_observation(observe(game, 0)))[0]


def _our_pokemon_knocked_out(outcome) -> bool:
    return len(outcome.me.pokemon) == 1 and outcome.opponent.prizes_left == 5


def test_the_reply_knocks_out_what_it_can():
    game = new_game()
    active(game, 0, "Eevee")
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee", evolutions=["Jolteon ex"], energies=["L", "L", "L"])
    hand(game, 0, "Psychic Energy")  # a choice to make, so the turn doesn't pass by itself
    start(game)
    assert _our_pokemon_knocked_out(reply.best_reply(_their_turn(game), with_energy=False))  # Thunder Blast


def test_the_reply_attaches_an_energy_they_may_hold():
    game = new_game()
    active(game, 0, "Eevee")
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee", evolutions=["Jolteon ex"], energies=["L", "L"])
    hand(game, 0, "Psychic Energy")  # a choice to make, so the turn doesn't pass by itself
    start(game)
    position = _their_turn(game)
    assert not _our_pokemon_knocked_out(reply.best_reply(position, with_energy=False))  # Second Bite only
    assert _our_pokemon_knocked_out(reply.best_reply(position, with_energy=True))  # one more energy: Thunder Blast
    assert 0 < reply.probability_of_energy(position.opponent) < 1  # their hand is unknown


def test_the_reply_retreats_into_a_ready_attacker():
    game = new_game()
    active(game, 0, "Eevee")
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee", energies=["L"])
    bench(game, 1, "Eevee", evolutions=["Jolteon ex"], energies=["L", "L", "L"])
    hand(game, 0, "Psychic Energy")  # a choice to make, so the turn doesn't pass by itself
    start(game)
    outcome = reply.best_reply(_their_turn(game), with_energy=False)
    assert _our_pokemon_knocked_out(outcome) and outcome.opponent.active.name == "Jolteon ex"
