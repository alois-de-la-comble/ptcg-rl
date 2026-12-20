from helpers import act, active, bench, hand, names, start, take


def test_linear_attack_and_magnemite_as_energy(game):
    active(game, 0, "Holon's Magnemite", energies=["Rainbow Energy"])
    target = bench(game, 1, "Slugma")
    hand(game, 1, "Holon's Magnemite")
    start(game)
    act(game, label="Linear Attack")
    act(game, target=(1, 1))
    assert target.damage == 10 and game.pending.has(kind="attach", card="Holon's Magnemite")


def test_farmer_recovers_cost_and_partial_categories(game):
    active(game, 0, "Slugma")
    hand(game, 0, "Holon Farmer", "L")
    player = game.players[0]
    player.discard.extend([take(game, 0, "React Energy"), take(game, 0, "Trapinch δ")])
    start(game)
    act(game, kind="play_trainer")
    assert names(player.discard) == ["Holon Farmer", "React Energy"]
    assert "Lightning Energy" in names(player.deck) and "Trapinch δ" in names(player.deck)


def test_researcher_and_transceiver(game):
    active(game, 0, "Slugma")
    hand(game, 0, "Holon Transceiver", "Switch")
    start(game)
    act(game, kind="play_trainer", card="Holon Transceiver")
    act(game, card="Holon Researcher")
    act(game, kind="play_trainer")
    assert game.pending.has(card="Nidoqueen δ") and not game.pending.has(card="Flygon ex")
