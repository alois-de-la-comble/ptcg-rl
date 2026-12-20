from helpers import act, active, hand, start, take


def test_invitation_and_vengeance(game):
    active(game, 0, "Nidoran ♀ δ", energies=["L", "React Energy", "React Energy"])
    hand(game, 0, "Rare Candy", "Nidoqueen δ")
    player = game.players[0]
    player.discard.extend(take(game, 0, name) for name in ["Holon's Castform", "Holon's Magnemite", "Switch"])
    start(game)
    act(game, kind="play_trainer")
    act(game, kind="use_power")
    act(game, card="Flygon ex")
    assert player.hand[-1].shown and not game.pending.has(kind="use_power")
    act(game, label="Vengeance")
    assert game.players[1].active.damage == 50


def test_tail_whip(game):
    active(game, 0, "Nidoran ♀ δ", energies=["L"])
    game.players[1].active.energies.extend([take(game, 1, "Rainbow Energy"), take(game, 1, "React Energy")])
    game.flip = lambda reason: True
    start(game)
    act(game, label="Tail Whip")
    assert not game.pending.has(kind="attack")


def test_tv_reporter_draws_before_discard(game):
    active(game, 0, "Slugma")
    hand(game, 0, "TV Reporter")
    game.shuffle(game.players[0])  # make the three draws distinct
    start(game)
    act(game, kind="play_trainer")
    assert game.pending.kind == "discard" and len(game.players[0].hand) == 3
