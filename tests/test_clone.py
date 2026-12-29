"""Warm start: recording the teacher's games, cloning, and PPO kept near the clone by the anchor."""

import json
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.agents import make_agent  # noqa: E402
from ptcg_rl.rl.clone import CloneConfig, RecordConfig, clone, load_dataset, record_teacher_games  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402
from ptcg_rl.rl.policy import PolicyAgent  # noqa: E402
from ptcg_rl.rl.ppo import PPOConfig, _anchor_log_probs, update  # noqa: E402
from ptcg_rl.rl.rollout import minibatch  # noqa: E402
from ptcg_rl.rl.train import TrainConfig, train  # noqa: E402
from ptcg_rl.rl.workers import OpponentMix  # noqa: E402

SMALL = NetConfig(width=32, layers=1, heads=2)


@pytest.fixture(scope="module")
def games(tmp_path_factory):
    directory = tmp_path_factory.mktemp("games")
    record_teacher_games(RecordConfig(data_dir=str(directory), teacher="greedy:plan_depth=0", games=4, shard_games=2, workers=0))
    return directory


def test_recording_keeps_every_decision_with_the_result_of_its_player(games):
    dataset = load_dataset(str(games))
    assert sorted(path.name for path in games.glob("shard_*.npz")) == ["shard_00000.npz", "shard_00001.npz"]
    assert set(np.unique(dataset.games)) == {0, 1, 2, 3}
    assert np.all(dataset.data.actions < dataset.data.batch.option_mask.sum(1))
    for number in range(4):
        targets = dataset.data.targets[dataset.games == number]
        # One player's targets are positive, the other's negative (no draws among greedy players here),
        # and the last decision of each is worth the full result.
        assert np.isclose(np.abs(targets).max(), 1.0)
        assert (targets > 0).any() and (targets < 0).any()
    # A second call keeps the shards on disk.
    before = {path: path.stat().st_mtime_ns for path in games.glob("shard_*.npz")}
    record_teacher_games(RecordConfig(data_dir=str(games), teacher="greedy:plan_depth=0", games=4, shard_games=2, workers=0))
    assert before == {path: path.stat().st_mtime_ns for path in games.glob("shard_*.npz")}


def test_recording_distinguishes_elapsed_time_from_shard_and_game_times(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from ptcg_rl.rl import clone as recording

    # Advance a virtual clock during each game, keeping real simulation and shard writes.
    clock = SimpleNamespace(now=0)
    play = recording.play_game

    def timed_play(agents, seed, **kwargs):
        clock.now += {100: 20, 101: 40, 102: 30}[seed]
        return play(agents, seed, **kwargs)

    monkeypatch.setattr(recording, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(recording, "play_game", timed_play)
    record_teacher_games(RecordConfig(data_dir=str(tmp_path), teacher="random", first_seed=100, games=3, shard_games=2, workers=0))
    _, first, last = capsys.readouterr().out.splitlines()
    assert "1.0 min elapsed" in first and "shard_00000 took 60.0s, slowest game 40.0s (seed 101)" in first
    assert "1.5 min elapsed" in last and "shard_00001 took 30.0s, slowest game 30.0s (seed 102)" in last


def test_cloning_learns_the_teachers_answers(games, tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    config = CloneConfig(
        data_dir=str(games), run_dir=str(tmp_path / "clone"), net=SMALL, epochs=12, minibatch=64, learning_rate=3e-3,
        validation_every=1000, workers=0, eval_games=2, eval_opponents=("random",), device="cpu",
    )
    metrics = clone(config)
    lines = [json.loads(line) for line in (tmp_path / "clone" / "clone.jsonl").read_text().splitlines()]
    assert lines[-1]["train_accuracy"] > lines[0]["train_accuracy"] + 0.1
    assert lines[-1]["train_policy_loss"] < lines[0]["train_policy_loss"]
    assert "win_rate[random]" in metrics
    events = EventAccumulator(str(tmp_path / "clone")).Reload()
    assert [p.step for p in events.Scalars("eval/win_rate/absolutions:absolutions/random")] == [config.epochs]
    assert isinstance(make_agent(f"policy:checkpoint={tmp_path / 'clone' / 'latest.pt'}"), PolicyAgent)


def test_intermediate_win_rates_keep_the_final_evaluation_and_do_not_change_training(games, tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    config = CloneConfig(
        data_dir=str(games), run_dir=str(tmp_path / "final"), net=replace(SMALL, dropout=0.1),
        epochs=3, minibatch=64, workers=0, eval_games=1, eval_opponents=("random",), device="cpu",
    )
    clone(config)
    run = tmp_path / "periodic"
    clone(replace(config, run_dir=str(run), eval_every=2))
    records = [json.loads(line) for line in (run / "evaluations.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in records] == [2, 3]
    events = EventAccumulator(str(run)).Reload()
    assert [p.step for p in events.Scalars("eval/win_rate/absolutions:absolutions/random")] == [2, 3]
    reference = torch.load(tmp_path / "final/latest.pt", map_location="cpu", weights_only=False)
    periodic = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    for key, tensor in reference["state"].items():
        assert torch.equal(tensor, periodic["state"][key])


def test_the_anchor_keeps_the_policy_near_the_clone(games):
    dataset = load_dataset(str(games))
    rollout = dataset.data
    torch.manual_seed(0)
    anchor = PolicyValueNet(SMALL).eval()
    inputs, data = minibatch(rollout, np.arange(len(rollout)), "cpu")
    with torch.no_grad():
        rollout.log_probs = torch.log_softmax(anchor(inputs).logits, -1).gather(1, data["actions"][:, None]).squeeze(1).numpy()
    rollout.advantages = np.random.default_rng(0).normal(size=len(rollout)).astype(np.float32)

    def drift(weight):
        net = PolicyValueNet(SMALL)
        net.load_state_dict(anchor.state_dict())
        config = PPOConfig(epochs=4, minibatch=64, target_kl=None)
        stats = update(net, torch.optim.Adam(net.parameters(), lr=3e-3), rollout, config, "cpu", anchor=anchor, anchor_weight=weight)
        assert np.isfinite(stats["anchor_kl"])
        with torch.no_grad():
            reference = torch.log_softmax(anchor(inputs).logits, -1)
            current = torch.log_softmax(net.eval()(inputs).logits, -1)
            legal = inputs["option_mask"]
            return (reference.exp() * (reference - current).masked_fill(~legal, 0.0)).sum(-1).mean().item()

    assert drift(5.0) < drift(0.0) / 2

    # The anchor's probabilities, computed once for the whole rollout, are those of a direct forward pass.
    computed_once = _anchor_log_probs(anchor, rollout, PPOConfig(minibatch=64), "cpu", amp=False)
    index = np.arange(10, 90)
    part, _ = minibatch(rollout, index, "cpu")
    with torch.no_grad():
        direct = torch.log_softmax(anchor(part).logits, -1)
    legal = part["option_mask"]
    assert torch.allclose(computed_once[index, : legal.shape[1]][legal], direct[legal], atol=1e-5)


def test_a_warm_started_run_begins_from_the_clone_and_fades_the_anchor(games, tmp_path):
    clone(CloneConfig(data_dir=str(games), run_dir=str(tmp_path / "clone"), net=SMALL, epochs=1, minibatch=64, workers=0, eval_games=0, device="cpu"))
    config = TrainConfig(
        run_dir=str(tmp_path / "run"), iterations=2, workers=0, games_in_flight=4, decisions_per_iteration=300,
        ppo=PPOConfig(minibatch=128, epochs=1), mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}),
        eval_every=10, eval_games=2, eval_opponents=("random",), device="cpu",
        init=str(tmp_path / "clone" / "latest.pt"), anchor_weight=1.0, anchor_iterations=1,
    )
    assert config.anchor_at(1) == 1.0 and config.anchor_at(2) == 0.0
    train(config)
    assert config.net == SMALL  # the sizes come from the clone
    lines = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert "anchor_kl" in lines[0] and lines[0]["anchor_weight"] == 1.0
    assert "anchor_kl" not in lines[1]  # faded: no forward pass of the anchor any more
    # The checkpoint remembers its source, but after the fade we can resume without the clone file.
    (tmp_path / "clone" / "latest.pt").rename(tmp_path / "moved.pt")
    resumed = TrainConfig(**{**config.__dict__, "init": None, "iterations": 3, "net": NetConfig()})
    train(resumed, resume=True)
    assert resumed.init == config.init
    assert resumed.net == SMALL
    assert json.loads((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()[-1])["iteration"] == 3


@pytest.mark.parametrize("relocate", [False, True])
def test_resume_with_an_active_anchor_that_moved(tmp_path, relocate, capsys):
    source = tmp_path / "source.pt"
    torch.save(PolicyValueNet(SMALL).checkpoint(), source)
    config = TrainConfig(
        run_dir=str(tmp_path / "run"), iterations=1, workers=0, games_in_flight=2, decisions_per_iteration=100,
        ppo=PPOConfig(minibatch=128, epochs=1), mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}),
        eval_opponents=(), device="cpu", init=str(source), anchor_iterations=2,
    )
    train(config)
    moved = source.rename(tmp_path / "moved.pt")
    config.init, config.iterations = str(moved) if relocate else None, 2
    train(config, resume=True)
    records = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [r["anchor_weight"] for r in records] == [0.5, 0.25 if relocate else 0.0]
    assert ("anchor_kl" in records[-1]) == relocate
    assert ("continuing without the KL penalty" in capsys.readouterr().out) == (not relocate)


def test_recording_uses_the_requested_planning_depth_and_matchup(tmp_path, monkeypatch):
    from helpers import active, hand, start

    from ptcg_rl.engine import Game, observe
    from ptcg_rl.heuristic import planner
    from ptcg_rl.rl import clone as recording

    config = RecordConfig(
        data_dir=str(tmp_path), games=1, workers=0, teacher="greedy:plan_depth=2", matchup=("flygon_ex", "absolutions"),
    )
    depths = []
    best_plan = planner.best_plan

    def trace(position, depth, *args):
        depths.append(depth)
        return best_plan(position, depth, *args)

    def winning_position(agents, seed, *, decks, on_decision):
        assert tuple(deck.name for deck in decks) == config.matchup
        assert all(agent.settings["plan_depth"] == "2" for agent in agents)
        game = Game(decks=decks, seed=seed, start=False)
        active(game, 0, "Trapinch δ", evolutions=["Flygon ex"], energies=["React Energy", "Holon's Castform"])
        active(game, 1, "Absol ex")
        hand(game, 0, "Boost Energy")
        start(game)
        while not game.done:
            assert game.pending.player == 0
            view = observe(game, 0)
            choice = agents[0].choose(view)
            on_decision(game, game.pending, view, choice)
            game.step(choice)
        assert game.winner == 0
        return game

    monkeypatch.setattr(planner, "best_plan", trace)
    monkeypatch.setattr(recording, "play_game", winning_position)
    record_teacher_games(config)
    assert depths and set(depths) == {2}
    assert len(load_dataset(str(tmp_path))) > 0
    metadata = json.loads((tmp_path / "record.json").read_text())
    assert metadata["teacher"] == config.teacher and tuple(metadata["matchup"]) == config.matchup
    config.teacher = "greedy:plan_depth=0"
    with pytest.raises(ValueError, match="different teacher or matchup"):
        record_teacher_games(config)
    config.teacher, config.matchup = metadata["teacher"], ("flygon_ex", "flygon_ex")
    with pytest.raises(ValueError, match="different teacher or matchup"):
        record_teacher_games(config)
    assert json.loads((tmp_path / "record.json").read_text()) == metadata
