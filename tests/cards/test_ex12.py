from helpers import act, active, bench, hand, names, start, take

from ptcg_rl.engine import observe


def test_emerge_charge_recovers_energy_but_never_pokemon(game):
    slot = active(game, 0, "Trapinch δ", evolutions=["Vibrava δ"])
    hand(game, 0, "Flygon ex", "Boost Energy")
    player = game.players[0]
    player.discard.extend(take(game, 0, name) for name in ("Rainbow Energy", "React Energy", "Holon's Castform"))
    start(game)
    act(game, kind="evolve")
    assert game.pending.source == "Emerge Charge"
    assert not game.pending.has(card="Holon's Castform")
    assert observe(game, 0)["decision"]["options"][0]["zone"] == "discard"
    act(game, card="Rainbow Energy")
    act(game, card="React Energy")
    assert not slot.damage and not player.energy_attached
    act(game, kind="attach")
    assert game.pending.has(label="Dragon Claw") is False  # still missing a typed energy
    act(game, label="Reactive Blast")
    act(game, label="1")
    assert game.players[1].active.damage == 140
    assert names(slot.energies) == ["Rainbow Energy"]


def test_rainbow_from_hand(game):
    slot = active(game, 0, "Slugma")
    hand(game, 0, "Rainbow Energy")
    start(game)
    act(game, kind="attach")
    assert slot.damage == 10 and game.pending.has(label="Combustion")


def test_boost_restrictions_and_expiry(game):
    slot = active(game, 0, "Trapinch δ", evolutions=["Flygon ex"], energies=["Rainbow Energy", "L"])
    bench(game, 0, "Slugma")
    hand(game, 0, "Boost Energy")
    start(game)
    assert not game.pending.has(kind="attach", target=(0, 1))
    act(game, kind="attach")
    assert game.pending.has(label="Dragon Claw") and not game.pending.has(kind="retreat")
    act(game, kind="end_turn")
    assert "Boost Energy" not in names(slot.energies)
    assert "Boost Energy" in names(game.players[0].discard)


def test_devo_flash_discards_boost_only_if_the_new_top_is_basic():
    from ptcg_rl.engine import Game, load_deck

    for stages in (["Flygon ex"], ["Vibrava δ", "Flygon ex"]):
        game = Game(decks=(load_deck("absolutions"), load_deck("flygon_ex")), start=False)
        active(game, 0, "Eevee")
        hand(game, 0, "Espeon ex", "L")  # keep a legal action before end-of-turn expiry
        active(game, 1, "Slugma")
        target = bench(game, 1, "Trapinch δ", evolutions=stages, energies=["Boost Energy"])
        start(game)
        act(game, kind="evolve")
        act(game, target=(1, 1))
        assert ("Boost Energy" in names(target.energies)) == (len(stages) == 2)
        assert ("Boost Energy" in names(game.players[1].discard)) == (len(stages) == 1)


def test_rainbow_self_knockout(game):
    active(game, 0, "Holon's Castform", damage=40)
    hand(game, 0, "Rainbow Energy")
    start(game)
    act(game, kind="attach")
    assert game.done and game.winner == 1
