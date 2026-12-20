from helpers import act, active, bench, hand, start

from ptcg_rl.engine import observe


def test_smooth_over_is_private_until_collect(game):
    active(game, 0, "Slugma", energies=["L"])
    bench(game, 0, "Slugma", evolutions=["Magcargo"])
    start(game)
    act(game, kind="use_power")
    act(game, card="Flygon ex")
    assert observe(game, 0)["me"]["deck_top"] == ["Flygon ex"]
    assert "deck_top" not in observe(game, 1)["opponent"]
    act(game, label="Collect")
    assert game.players[0].hand[-1].name == "Flygon ex"
    assert not observe(game, 0)["me"]["deck_top"]


def test_shuffle_forgets_top_and_knock_over_discards_stadium(game):
    active(game, 0, "Slugma", evolutions=["Magcargo"], energies=["L"])
    hand(game, 0, "Giant Stump")
    start(game)
    act(game, kind="use_power")
    act(game, card="Flygon ex")
    game.shuffle(game.players[0])
    assert not observe(game, 0)["me"]["deck_top"]
    act(game, kind="play_trainer")
    act(game, label="Knock Over")
    act(game, kind="use")
    assert game.stadium is None


def test_private_search_stays_out_of_public_replay(game):
    from ptcg_rl.web import Session

    active(game, 0, "Slugma", evolutions=["Magcargo"], energies=["L"])
    start(game)
    act(game, kind="use_power")
    decision = game.pending
    assert decision.private
    session = Session(12, 1, "random", "flygon_ex", "flygon_ex")
    session.game = game
    index = decision.find(card="Flygon ex")
    event = session._event(decision, index)
    session._answer(index)
    assert event["card"] is None and "Flygon ex" not in event["label"]
    assert session._picked(decision, index) is None
    assert session.view()["players"][0]["deck_top"] == []
    assert session.view()["trail"][-1]["label"] == "Private choice"
