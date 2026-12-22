"""The games requested at recording time reach the learner, evaluation and PPO resume."""

import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.agents import RandomAgent  # noqa: E402
from ptcg_rl.rl import clone as recording, hub  # noqa: E402
from ptcg_rl.rl.clone import CloneConfig, RecordConfig, clone, load_dataset, record_teacher_games  # noqa: E402
from ptcg_rl.rl.matchups import Matchup, OpponentMix, draw_matchup, evaluations, load_matchups, parse_matchups  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402
from ptcg_rl.rl.ppo import PPOConfig  # noqa: E402
from ptcg_rl.rl.train import TrainConfig, train  # noqa: E402
from ptcg_rl.rl.workers import CollectConfig, Collectors  # noqa: E402

SMALL = NetConfig(width=32, layers=1, heads=2)
CROSS = "flygon_ex:absolutions"
MIRROR = "flygon_ex:flygon_ex"


def test_absolutions_flygon_preset_covers_all_four_pairs_in_the_smoke_run():
    rows = load_matchups(Path(__file__).parents[1] / "configs/absolutions-flygon.json")
    decks = ("absolutions", "flygon_ex")
    expected = {(a, b) for a in decks for b in decks}
    assert {row.decks for row in rows} == expected
    assert all(row.teacher == row.opponent == "greedy:plan_depth=1" and row.weight == 1 for row in rows)
    first = RecordConfig().first_seed
    # Game zero is held out. The remaining teacher games must cover both cross-deck directions.
    trained = {draw_matchup(rows, random.Random(f"matchup:{first + i}")).decks for i in range(1, 12)}
    assert trained == expected
    assert {pair for pair, _ in evaluations(rows, CloneConfig().eval_opponents)} == expected


@pytest.mark.parametrize("rows", [
    [], [{"matchup": "typo:absolutions"}], [{"matchup": CROSS, "teacher": "greedy_v1"}],
    [{"matchup": CROSS, "opponent": "greedy_v2"}], [{"matchup": CROSS, "weight": 0}],
    [{"matchup": CROSS, "weight": float("inf")}], [{"matchup": CROSS, "mix": {"agents": {"random": -1}}}],
    [{"matchup": CROSS, "eval_opponents": "random"}], [{"matchup": CROSS, "teacherr": "random"}],
    [{"matchup": CROSS, "mix": {}}], [{"matchup": CROSS, "teacher": "greedy:unknown=1"}],
    [{"matchup": CROSS}, {"matchup": CROSS, "teacher": "random"}],
])
def test_bad_lists_are_rejected_before_starting_workers(rows):
    with pytest.raises(ValueError):
        parse_matchups(rows)


def test_published_teacher_must_know_each_side_it_plays(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "MANIFEST", tmp_path / "models.json")
    hub.Manifest((hub.ModelEntry("specialist", (hub.Side.parse(CROSS),)),)).write()
    with pytest.raises(ValueError, match="cannot play absolutions against flygon_ex"):
        Matchup(CROSS, teacher="policy:model=specialist")
    Matchup(CROSS, teacher="policy:model=specialist", opponent="greedy")


def test_local_policy_can_teach_a_matchup_in_self_play(tmp_path, monkeypatch):
    path = tmp_path / "specialist.pt"
    torch.manual_seed(0)
    torch.save(PolicyValueNet(SMALL).checkpoint(), path)
    row = Matchup(CROSS, teacher=f"policy:checkpoint={path}")
    loaded = []
    make_agent = recording.make_agent

    def load(spec):
        loaded.append(spec)
        return make_agent(spec)

    monkeypatch.setattr(recording, "make_agent", load)
    record_teacher_games(RecordConfig(data_dir=str(tmp_path), games=2, workers=0, matchups=(row,)))
    assert loaded == [row.teacher, row.teacher]
    assert set(load_dataset(str(tmp_path)).games) == {0, 1}
    assert load_matchups(tmp_path / "matchups.json") == (row,)


def test_record_only_the_teachers_actions_and_replay_the_same_draws_across_shards(tmp_path, monkeypatch):
    # Stand in for a second agent so that both seats play fast. Keep the actual specs and decks.
    specs, deals, expected = [], [], []
    play = recording.play_game

    def agent(spec):
        specs.append(spec)
        return RandomAgent()

    def trace(agents, seed, *, decks, on_decision):
        deals.append((tuple(deck.name for deck in decks), *specs[-2:]))
        steps = [[], []]

        def record(game, decision, observation, choice):
            steps[decision.player].append(choice)
            on_decision(game, decision, observation, choice)

        game = play(agents, seed, decks=decks, on_decision=record)
        expected.extend(steps[0])
        if specs[-1] == specs[-2]:
            expected.extend(steps[1])
        return game

    monkeypatch.setattr(recording, "make_agent", agent)
    monkeypatch.setattr(recording, "play_game", trace)
    rows = (Matchup(CROSS, teacher="random", opponent="greedy"), Matchup(MIRROR, teacher="greedy"))
    config = RecordConfig(data_dir=str(tmp_path / "a"), games=6, shard_games=2, workers=0, matchups=rows)
    record_teacher_games(config)
    assert set(deals) == {(rows[0].decks, "random", "greedy"), (rows[1].decks, "greedy", "greedy")}
    np.testing.assert_array_equal(load_dataset(config.data_dir).data.actions, expected)
    record_teacher_games(replace(config, data_dir=str(tmp_path / "b"), shard_games=3))
    assert deals[:6] == deals[6:]
    with pytest.raises(ValueError, match="different teacher or matchup"):
        record_teacher_games(replace(config, matchups=rows[::-1]))
    assert load_matchups(tmp_path / "a" / "matchups.json") == rows


def test_each_ppo_matchup_uses_its_own_opponents_and_keeps_decks_when_swapping():
    rows = parse_matchups([{"matchup": CROSS, "mix": {"agents": {"random": 1}}}, {"matchup": MIRROR, "mix": {"self_play": 1}}])
    assert rows[0].mix == OpponentMix(0, 0, {"random": 1})
    assert rows[1].mix == OpponentMix(1, 0, {})
    config = CollectConfig(SMALL, OpponentMix(), games_in_flight=16, matchups=rows)
    with Collectors(0, config) as collectors:
        seen = set()
        for slot in collectors.local.games.slots:
            decks = tuple(deck.name for deck in slot.game.decks)
            if "random" in slot.seats:
                seat = slot.seats.index("random")
                assert (decks[1 - seat], decks[seat]) == rows[0].decks
                seen.add(seat)
            else:
                assert decks == rows[1].decks
                seen.add("self")
        assert seen == {0, 1, "self"}
    assert evaluations(rows + rows, ("random",)) == [(row.decks, "random") for row in rows]


def test_clone_reports_held_out_agreement_by_recorded_matchup_each_epoch(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    games, run = tmp_path / "games", tmp_path / "clone"
    rows = tuple(Matchup(name, teacher="random") for name in ("absolutions:absolutions", "absolutions:flygon_ex", CROSS, MIRROR))
    config = RecordConfig(data_dir=str(games), games=6, shard_games=2, workers=0, first_seed=recording.TEACHER_SEED + 11, matchups=rows)
    record_teacher_games(config)
    clone(CloneConfig(data_dir=str(games), run_dir=str(run), net=SMALL, epochs=2, minibatch=32,
                      validation_every=2, eval_games=0, workers=0, device="cpu"))
    events = EventAccumulator(str(run)).Reload()
    logs = [json.loads(line) for line in (run / "clone.jsonl").read_text().splitlines()]
    # These three held-out games have distinct matchups. No held-out Flygon mirror.
    expected = {0: "absolutions:flygon_ex", 2: CROSS, 4: "absolutions:absolutions"}
    tags = {tag for tag in events.Tags()["scalars"] if tag.startswith("clone/accuracy/")}
    assert tags == {f"clone/accuracy/{name}" for name in expected.values()}
    dataset = load_dataset(str(games))
    checkpoint = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    net = PolicyValueNet.from_checkpoint(checkpoint)
    for number, name in expected.items():
        points = events.Scalars(f"clone/accuracy/{name}")
        assert [p.step for p in points] == [1, 2]
        assert [p.value for p in points] == pytest.approx([line[f"accuracy/{name}"] for line in logs])
        indices = np.flatnonzero(dataset.games == number)
        assert logs[-1][f"decisions/{name}"] == len(indices)
        assert logs[-1][f"accuracy/{name}"] == recording.validate(net, dataset.data, indices, "cpu", 128)["accuracy"]


def test_clone_train_and_resume_carry_the_list_without_the_original_json(tmp_path):
    games, fitted, run = tmp_path / "games", tmp_path / "clone", tmp_path / "ppo"
    source = tmp_path / "input.json"
    source.write_text(json.dumps([
        {"matchup": CROSS, "weight": 2, "teacher": "random", "eval_opponents": ["random"]},
        {"matchup": MIRROR, "teacher": "random", "eval_opponents": ["random"]},
    ]))
    rows = load_matchups(source)
    record_teacher_games(RecordConfig(data_dir=str(games), games=4, workers=0, matchups=rows))
    source.rename(tmp_path / "unused.json")
    fit = CloneConfig(data_dir=str(games), run_dir=str(fitted), net=SMALL, epochs=1, eval_games=1, workers=0, device="cpu")
    with pytest.raises(ValueError, match="recorded games"):
        clone(replace(fit, matchups=rows[::-1]))
    clone(fit)
    assert load_matchups(fitted / "matchups.json") == rows
    config = TrainConfig(
        run_dir=str(run), iterations=1, workers=0, games_in_flight=2, decisions_per_iteration=50,
        ppo=PPOConfig(epochs=1), eval_games=1, device="cpu",
    )
    mix = OpponentMix(1, 0, {})
    train(replace(config, init=str(fitted / "latest.pt"), mix=mix))
    effective = tuple(replace(row, mix=mix) for row in rows)
    assert load_matchups(run / "matchups.json") == effective
    train(replace(config, iterations=2), resume=True)
    assert load_matchups(run / "matchups.json") == effective
    assert all("deck_out_share" not in json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines())
    for directory, key in [(fitted, "clone_config"), (run, "train_config")]:
        checkpoint = torch.load(directory / "latest.pt", map_location="cpu", weights_only=False)
        assert parse_matchups(checkpoint[key]["matchups"]) == rows
        assert parse_matchups(json.loads((directory / "config.json").read_text())["matchups"]) == rows
        records = [json.loads(line) for line in (directory / "evaluations.jsonl").read_text().splitlines()]
        assert [r["matchup"] for r in records] == [CROSS, MIRROR] * (2 if directory == run else 1)


def test_resume_can_change_global_opponents_without_replacing_row_settings(tmp_path):
    fixed = Matchup(CROSS, mix=OpponentMix(1, 0, {}), eval_opponents=())
    inherited = Matchup(MIRROR)
    config = TrainConfig(
        run_dir=str(tmp_path), iterations=1, workers=0, games_in_flight=2, decisions_per_iteration=50,
        ppo=PPOConfig(epochs=1), eval_games=0, device="cpu",
    )
    train(replace(config, net=SMALL, matchups=(fixed, inherited)))
    mix = OpponentMix(0, 0, {"random": 1})
    train(replace(config, iterations=2, mix=mix, eval_opponents=("random",)), resume=True)
    assert load_matchups(tmp_path / "matchups.json") == (fixed, replace(inherited, mix=mix, eval_opponents=("random",)))
