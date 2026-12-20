from helpers import act, active, bench, hand, start, take


def test_candy_fresh_basic_on_second_turn_and_charge(game):
    active(game, 0, "Slugma")
    hand(game, 0, "Rare Candy", "Trapinch δ", "Flygon ex")
    game.players[0].discard.append(take(game, 0, "Boost Energy"))
    start(game, turn=2)
    assert not game.pending.has(kind="play_trainer")
    act(game, kind="play_basic")
    act(game, kind="play_trainer")
    assert game.pending.source == "Emerge Charge"
    act(game, kind="skip")
    assert game.players[0].bench[0].name == "Flygon ex"


def test_candy_stage_one_consumes_evolution(game):
    active(game, 0, "Trapinch δ")
    hand(game, 0, "Rare Candy", "Vibrava δ", "Flygon ex")
    start(game)
    act(game, kind="play_trainer")
    act(game, card="Vibrava δ")
    assert not game.pending.has(kind="evolve")


def test_knock_away(game):
    active(game, 0, "Trapinch δ", energies=["Rainbow Energy", "React Energy"])
    hand(game, 0, "Vibrava δ")
    game.flip = lambda reason: True
    start(game)
    act(game, kind="evolve")
    act(game, label="Knock Away")
    assert game.players[1].active.damage == 30


def test_big_bite(game):
    active(game, 0, "Trapinch δ", energies=["Rainbow Energy"])
    bench(game, 1, "Slugma")
    game.players[1].active.energies.extend([take(game, 1, "React Energy") for _ in range(2)])
    start(game)
    act(game, label="Big Bite")
    assert not game.pending.has(kind="retreat")
