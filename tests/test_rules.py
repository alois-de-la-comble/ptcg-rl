import random

from helpers import act, active, bench, hand, new_game, slot, start, take

from ptcg_rl.engine import Game, check_invariants, observe
from ptcg_rl.engine.energy import can_pay, slot_energy_units


def test_new_game_reaches_setup_then_play():
    game = Game(seed=1)
    while game.phase == "setup":
        assert game.pending.kind in {"setup_active", "setup_bench", "choose_count"}
        game.step(0)
    assert game.pending.kind == "main"
    for player in game.players:
        assert player.active is not None
        assert len(player.prizes) == 6
    check_invariants(game)


def test_first_player_draws_and_cannot_play_trainers_or_evolve():
    game = new_game()
    active(game, 0, "Eevee", energies=["L"])
    active(game, 1, "Eevee")
    hand(game, 0, "Mary's Request", "Jolteon ex", "Lightning Energy", "Giant Stump", "Windstorm")
    game.begin(turn=1, current=0, draw=True)
    assert len(game.players[0].hand) == 6
    options = game.pending.options
    assert not any(option.kind in ("play_trainer", "evolve") for option in options)
    assert game.pending.has(kind="attach", target=(0, 0))
    assert game.pending.has(kind="attack", card="Eevee", label="Call for Family")  # the first player can attack


def test_cannot_evolve_a_pokemon_played_this_turn():
    game = new_game()
    active(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Eevee", "Jolteon ex")
    start(game)
    act(game, kind="play_basic", card="Eevee")
    assert game.pending.has(kind="evolve", target=(0, 0))
    assert not game.pending.has(kind="evolve", target=(0, 1))


def test_weakness_ex_knockout_gives_two_prizes_and_promotes():
    game = new_game()
    active(game, 0, "Jirachi ex", energies=["P", "L"])  # Star Light: Super Psy Bolt costs P+C against an ex
    active(game, 1, "Mew ex")  # 90 HP, weak to Psychic
    bench(game, 1, "Eevee")
    start(game)
    hand_before = len(game.players[0].hand)
    act(game, kind="attack", label="Super Psy Bolt")
    assert len(game.players[0].prizes) == 4
    assert len(game.players[0].hand) == hand_before + 2
    assert game.players[1].active.name == "Eevee"
    assert game.current == 1


def test_resistance():
    game = new_game()
    active(game, 0, "Jirachi ex", energies=["P", "L"])
    absol = active(game, 1, "Absol ex")  # resists Psychic -30
    start(game)
    act(game, kind="attack", label="Super Psy Bolt")
    assert absol.damage == 20


def test_retreat_discards_chosen_energy_and_switches():
    game = new_game()
    absol = active(game, 0, "Absol ex", energies=["D", "L"])
    eevee = bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    start(game)
    act(game, kind="retreat", target=(0, 1))
    assert game.pending.kind == "discard_energy"
    act(game, card="Lightning Energy")
    player = game.players[0]
    assert player.active is eevee and player.bench == [absol]
    assert [energy.name for energy in absol.energies] == ["Darkness Energy"]
    assert player.discard[-1].name == "Lightning Energy"
    assert not game.pending.has(kind="retreat")


def test_paralysis_blocks_attack_and_retreat_until_end_of_owners_turn():
    game = new_game(heads=True)
    active(game, 0, "Holon's Voltorb", energies=["L"])
    target = active(game, 1, "Eevee", energies=["L"])
    bench(game, 1, "Lickitung δ")
    start(game)
    act(game, kind="attack", label="Thundershock")
    assert target.paralyzed and target.damage == 10
    assert game.current == 1
    assert not game.pending.has(kind="attack") and not game.pending.has(kind="retreat")
    act(game, kind="end_turn")
    assert not target.paralyzed


def test_deck_out_loses():
    game = new_game()
    active(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Scott")  # otherwise "End turn" is the only option and P0's turn ends by itself
    start(game)
    second_player = game.players[1]
    second_player.discard.extend(second_player.deck)
    second_player.deck.clear()
    act(game, kind="end_turn")
    assert game.done and game.winner == 0 and game.end_reason == "deck out"


def test_taking_last_prize_wins():
    not_enough = new_game()
    active(not_enough, 0, "Jirachi ex", energies=["P", "L"])
    active(not_enough, 1, "Eevee")
    bench(not_enough, 1, "Lickitung δ")
    not_enough.players[0].prizes = [take(not_enough, 0, "Scott")]
    start(not_enough)
    act(not_enough, kind="attack", label="Shield Beam")  # 30 is not enough on Eevee (50 HP)
    assert not not_enough.done

    knock_out = new_game()
    active(knock_out, 0, "Jirachi ex", energies=["P", "P", "L"])
    active(knock_out, 1, "Eevee")
    bench(knock_out, 1, "Lickitung δ")
    knock_out.players[0].prizes = [take(knock_out, 0, "Scott")]
    start(knock_out)
    act(knock_out, kind="attack", label="Super Psy Bolt")
    assert knock_out.done and knock_out.winner == 0 and knock_out.end_reason == "all prizes taken"


def test_no_pokemon_left_loses():
    game = new_game()
    active(game, 0, "Jirachi ex", energies=["P", "P", "L"])
    active(game, 1, "Eevee")
    start(game)
    act(game, kind="attack", label="Super Psy Bolt")
    assert game.done and game.winner == 0 and game.end_reason == "no Pokémon left"


def _eevee_units(*energy_names):
    """Energy units of an Eevee with these energies attached."""
    return slot_energy_units(slot(new_game(), 0, "Eevee", energies=energy_names))


def test_energy_units():
    multi = _eevee_units("M")
    assert can_pay(multi, ["W"]) and can_pay(multi, ["D"])
    two_multi = _eevee_units("M", "M")  # each cancels the other: Colorless only
    assert can_pay(two_multi, ["C", "C"]) and not can_pay(two_multi, ["L"])
    castform = _eevee_units("L", "Holon's Castform")
    assert can_pay(castform, ["L", "W", "P"]) and not can_pay(castform, ["L", "C", "C", "C"])
    multi_castform = _eevee_units("M", "Holon's Castform")  # Multi provides Colorless next to another Special Energy
    assert can_pay(multi_castform, ["W", "P", "C"]) and not can_pay(multi_castform, ["W", "P", "D"])
    voltorb = _eevee_units("Holon's Voltorb", "L")
    assert can_pay(voltorb, ["L", "C"]) and not can_pay(voltorb, ["L", "L"])


def test_holons_castform_attach_needs_energy_and_returns_one():
    game = new_game()
    eevee = active(game, 0, "Eevee")
    mew = bench(game, 0, "Mew ex", energies=["P"])
    active(game, 1, "Eevee")
    hand(game, 0, "Holon's Castform")
    start(game)
    assert not game.pending.has(kind="attach", target=(0, 0))
    act(game, kind="attach", card="Holon's Castform", target=(0, 1))
    assert [energy.name for energy in mew.energies] == ["Holon's Castform"]
    assert [card.name for card in game.players[0].hand].count("Psychic Energy") == 1
    assert game.players[0].energy_attached
    assert not eevee.energies


def test_clone_replays_identically():
    game = Game(seed=7)
    rng = random.Random(0)
    for _ in range(80):
        if game.done:
            break
        game.step(rng.randrange(len(game.pending.options)))
    copy = game.clone()
    assert observe(copy, 0) == observe(game, 0) and observe(copy, 1) == observe(game, 1)


def test_observation_hides_opponent_hand():
    game = Game(seed=3)
    observation = observe(game, 1 - game.pending.player)
    assert "hand" not in observation["opponent"] and isinstance(observation["opponent"]["hand_count"], int)
