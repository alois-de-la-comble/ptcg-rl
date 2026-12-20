from helpers import act, active, bench, hand, names, start


def test_pluspower_moves_with_pokemon_and_expires(game):
    slot = active(game, 0, "Slugma")
    bench(game, 0, "Trapinch δ")
    hand(game, 0, "PlusPower", "Switch", "L")
    start(game)
    act(game, card="PlusPower")
    act(game, target=(0, 0))
    act(game, card="Switch")
    assert slot in game.players[0].bench and names(slot.attached) == ["PlusPower"]
    act(game, kind="end_turn")
    assert not slot.attached and "PlusPower" in names(game.players[0].discard)


def test_pluspower_before_weakness(game):
    active(game, 0, "Trapinch δ", evolutions=["Flygon ex"], energies=["L", "React Energy"])
    hand(game, 0, "PlusPower")
    start(game)
    act(game, card="PlusPower")
    act(game, label="Reactive Blast")
    act(game, label="0")
    assert game.players[1].active.damage == 100


def test_warp_point_only_opponent_has_bench(game):
    active(game, 0, "Slugma")
    bench(game, 1, "Slugma")
    bench(game, 1, "Trapinch δ")
    hand(game, 0, "Warp Point", "L")
    start(game)
    act(game, kind="play_trainer")
    assert game.pending.player == 1
    act(game, target=(1, 2))
    assert game.pending.player == 0 and game.players[1].active.name == "Trapinch δ"


def test_warp_point_opponent_chooses_first_and_then_owner(game):
    active(game, 0, "Trapinch δ", evolutions=["Flygon ex"], energies=["Boost Energy"])
    for player in range(2):
        bench(game, player, "Nidoran ♀ δ")
        bench(game, player, "Slugma")
    hand(game, 0, "Warp Point")
    start(game)
    act(game, card="Warp Point")
    assert game.pending.player == 1
    act(game, target=(1, 1))
    assert game.pending.player == 0
    act(game, target=(0, 2))
    assert [p.active.name for p in game.players] == ["Slugma", "Nidoran ♀ δ"]
    assert not game.players[0].retreated
