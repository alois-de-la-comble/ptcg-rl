"""PPO: advantages, rollouts, the update, collection and the training loop."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.agents import make_agent  # noqa: E402
from ptcg_rl.rl.encode import Batch, collate, merge  # noqa: E402
from ptcg_rl.rl.env import GameBatch, Learner  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402
from ptcg_rl.rl.policy import PolicyAgent, act_on_requests  # noqa: E402
from ptcg_rl.rl.ppo import PPOConfig, update  # noqa: E402
from ptcg_rl.rl.rollout import concat, gae, minibatch, rollout_from_episodes  # noqa: E402
from ptcg_rl.rl.train import TrainConfig, pick_device, train  # noqa: E402
from ptcg_rl.rl.vocab import DECISION_KINDS  # noqa: E402
from ptcg_rl.rl.workers import CollectConfig, Collectors, CollectTask, EvaluateTask, OpponentMix  # noqa: E402

SMALL = NetConfig(width=32, layers=1, heads=2)


def test_worker_inference_defaults_to_cuda_only(monkeypatch):
    config = TrainConfig()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert config.inference_device(pick_device(config.device)) == torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert config.inference_device(pick_device(config.device)) is None
    assert config.inference_device(torch.device("cuda:1")) == torch.device("cuda:1")
    assert config.inference_device(torch.device("mps")) is None
    assert TrainConfig(gpu_inference=False).inference_device(torch.device("cuda")) is None
    assert TrainConfig(gpu_inference=True).inference_device(torch.device("mps")) == torch.device("mps")
    assert TrainConfig(gpu_inference=True).inference_device(torch.device("cpu")) is None
    assert TrainConfig(workers=0).inference_device(torch.device("cuda")) is None


def test_gae_blends_td_errors_and_the_final_result():
    values = [0.0, 0.5]
    advantages, targets = gae(values, 1.0, gamma=1.0, lam=1.0)
    assert np.allclose(advantages, [1.0, 0.5])  # λ = 1: result minus value
    assert np.allclose(targets, [1.0, 1.0])
    advantages, _ = gae(values, 1.0, gamma=1.0, lam=0.0)
    assert np.allclose(advantages, [0.5, 0.5])  # λ = 0: one TD error each
    advantages, _ = gae(values, -1.0, gamma=0.5, lam=1.0)
    assert np.allclose(advantages, [0.5 * 0.5 - 0.0 + 0.5 * (-1.5), -1.5])


def _episodes(net, games=4, seed=0):
    torch.manual_seed(seed)
    batch = GameBatch(games, lambda number: (Learner(), Learner()), first_seed=seed, games=games)
    episodes = []
    while requests := batch.requests():
        actions, extras = act_on_requests(net, requests)
        episodes += batch.answer(actions, extras)
    return episodes


def test_rollouts_concatenate_and_trim_their_padding():
    torch.manual_seed(0)
    net = PolicyValueNet(SMALL).eval()
    first = rollout_from_episodes(_episodes(net, 2, seed=0), gamma=0.999, lam=0.95, draw_reward=-0.1)
    second = rollout_from_episodes(_episodes(net, 2, seed=5), gamma=0.999, lam=0.95, draw_reward=-0.1)
    both = concat([first, second])
    assert len(both) == len(first) + len(second)
    assert both.batch.option_ints.dtype == np.int16 and both.batch.zones.dtype == np.float16
    index = np.arange(10)
    inputs, data = minibatch(both, index, "cpu")
    assert inputs["option_ints"].dtype == torch.int64 and inputs["zones"].dtype == torch.float32
    assert inputs["option_mask"].shape[1] == int(both.batch.option_mask[index].sum(1).max())
    assert torch.all(data["actions"] < inputs["option_mask"].sum(1))
    # The network reads a trimmed minibatch as it read the observation while playing (float16 storage
    # rounds the numbers a little).
    with torch.no_grad():
        log_probs = torch.log_softmax(net(inputs).logits, -1).gather(1, data["actions"][:, None]).squeeze(1)
    assert torch.allclose(log_probs, data["log_probs"], atol=0.02)


def test_update_makes_good_actions_more_likely():
    torch.manual_seed(0)
    net = PolicyValueNet(SMALL).eval()
    rollout = rollout_from_episodes(_episodes(net, 3), gamma=0.999, lam=0.95, draw_reward=-0.1)
    # Good: every choice made in a main action; bad: every other choice. Easy to tell apart.
    main = rollout.batch.decision[:, 0] == DECISION_KINDS["main"]
    rollout.advantages = np.where(main, 1.0, -1.0).astype(np.float32)
    inputs, data = minibatch(rollout, np.arange(len(rollout)), "cpu")

    def chosen_log_probs():
        with torch.no_grad():
            return torch.log_softmax(net(inputs).logits, -1).gather(1, data["actions"][:, None]).squeeze(1)

    # Start from the network that "played" the rollout, so the ratios start at 1.
    rollout.log_probs = chosen_log_probs().numpy()
    before = chosen_log_probs()
    config = PPOConfig(epochs=3, minibatch=256, target_kl=None, entropy_weight=0.0)
    stats = update(net, torch.optim.Adam(net.parameters(), lr=1e-3), rollout, config, "cpu")
    after = chosen_log_probs()
    good = torch.from_numpy(main)
    assert (after - before)[good].mean() > 0 > (after - before)[~good].mean()
    assert all(np.isfinite(value) for value in stats.values())


def test_collection_and_evaluation_in_process():
    config = CollectConfig(net=SMALL, mix=OpponentMix(self_play=0.5, snapshots=0.0, agents={"random": 0.5}), games_in_flight=4)
    with Collectors(0, config) as collectors:
        state = PolicyValueNet(SMALL).state_dict()
        [(rollout, summaries, lag)] = collectors.run(CollectTask(1, state, 300, [], {}))
        assert len(rollout) >= 300 and summaries and lag == 0
        assert {summary.opponent for summary in summaries} <= {"self", "random"}
        [results] = collectors.run(EvaluateTask(state, "random", first_seed=123, games=3))
        assert sorted(seed for seed, _ in results) == [123, 124, 125]


def test_collection_replays_exactly_with_the_same_seed():
    config = CollectConfig(net=SMALL, mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}), games_in_flight=4, seed=3)
    torch.manual_seed(0)
    state = PolicyValueNet(SMALL).state_dict()

    def actions():
        with Collectors(0, config) as collectors:
            [(rollout, _, _)] = collectors.run(CollectTask(1, state, 200, [], {}))
        torch.rand(5)  # the global generator moves on; the workers' sampling must not depend on it
        return rollout.actions

    assert np.array_equal(actions(), actions())


def test_a_snapshot_dropped_from_the_pool_finishes_its_games():
    config = CollectConfig(net=SMALL, mix=OpponentMix(self_play=0.0, snapshots=1.0, agents={}), games_in_flight=4)
    state = PolicyValueNet(SMALL).state_dict()
    with Collectors(0, config) as collectors:
        worker = collectors.local
        collectors.run(CollectTask(1, state, 10, ["snapshot:1"], {"snapshot:1": state}))
        assert "snapshot:1" in worker.games.learner_names()  # games against it go on
        # The pool moves on while those games still run (this raised a KeyError on "snapshot:1").
        collectors.run(CollectTask(2, state, 10, ["snapshot:2"], {"snapshot:2": state}))
        iteration = 3
        while "snapshot:1" in worker.games.learner_names():
            collectors.run(CollectTask(iteration, state, 50, ["snapshot:2"], {}))
            iteration += 1
        collectors.run(CollectTask(iteration, state, 10, ["snapshot:2"], {}))
        assert set(worker.nets) == {"current", "snapshot:2"}


def test_workers_fill_one_shared_count_of_decisions():
    config = CollectConfig(net=SMALL, mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}), games_in_flight=2)
    state = PolicyValueNet(SMALL).state_dict()
    with Collectors(2, config) as collectors:
        results = collectors.run(CollectTask(1, state, 400, [], {}))
        recorded = sum(len(rollout) for rollout, _, _ in results if rollout is not None)
        assert recorded >= 400 and collectors.recorded.value == recorded
        # Not shared: each worker records its own share.
        results = collectors.run(CollectTask(2, state, 150, [], {}, shared=False))
        assert all(len(rollout) >= 150 for rollout, _, _ in results)


def test_merged_batches_equal_one_collated_batch():
    batch = GameBatch(6, lambda number: (Learner(), Learner()), first_seed=11, games=6)
    encoded = [request.encoded for request in batch.requests()]
    merged, whole = merge([collate(encoded[:2]), collate(encoded[2:3]), collate(encoded[3:])]), collate(encoded)
    for name in Batch.__slots__:
        assert np.array_equal(getattr(merged, name), getattr(whole, name)), name


def test_workers_served_by_the_main_process_record_the_current_policy():
    """Each reply reaches the request it answers: recorded log-probabilities are the network's own."""
    config = CollectConfig(net=SMALL, mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}), games_in_flight=6)
    torch.manual_seed(0)
    net = PolicyValueNet(SMALL).eval()
    with Collectors(2, config, inference_device="cpu") as collectors:
        results = collectors.run(CollectTask(1, net.state_dict(), 200, [], {}, shared=False))
        assert collectors.server.served["forwards"] > 0 and collectors.server.served["rows"] >= 400
    rollout = concat([rollout for rollout, _, _ in results])
    assert len(rollout) >= 400
    inputs, _ = minibatch(rollout, np.arange(len(rollout)), "cpu")
    with torch.no_grad():
        log_probs = torch.log_softmax(net(inputs).logits, dim=-1)
    recomputed = log_probs.gather(1, torch.from_numpy(rollout.actions).unsqueeze(-1)).squeeze(-1).numpy()
    assert np.allclose(recomputed, rollout.log_probs, atol=2e-2)  # the rollout keeps its numbers in float16


def test_served_workers_play_snapshots_agents_and_evaluations():
    config = CollectConfig(net=SMALL, mix=OpponentMix(self_play=0.4, snapshots=0.4, agents={"random": 0.2}), games_in_flight=4)
    state = PolicyValueNet(SMALL).state_dict()
    with Collectors(2, config, inference_device="cpu") as collectors:
        results = collectors.run(CollectTask(1, state, 300, ["snapshot:1"], {"snapshot:1": state}))
        opponents = {summary.opponent for _, summaries, _ in results for summary in summaries}
        assert opponents <= {"self", "snapshot", "random"} and sum(len(rollout) for rollout, _, _ in results if rollout is not None) >= 300
        # The pool moves on: the server keeps snapshot:1 while games against it still run, then drops it.
        iteration = 2
        collectors.run(CollectTask(iteration, state, 50, ["snapshot:2"], {"snapshot:2": state}))
        while "snapshot:1" in collectors.server.playing:
            iteration += 1
            collectors.run(CollectTask(iteration, state, 50, ["snapshot:2"], {}))
        collectors.run(CollectTask(iteration + 1, state, 10, ["snapshot:2"], {}))
        assert set(collectors.server.nets) == {"current", "snapshot:2"}
        chunks = collectors.run(EvaluateTask(state, "random", first_seed=500, games=3))
        assert sorted(seed for chunk in chunks for seed, _ in chunk) == [500, 501, 502, 503, 504, 505]


def test_training_writes_metrics_and_a_playable_checkpoint(tmp_path):
    config = TrainConfig(
        run_dir=str(tmp_path / "run"),
        iterations=2,
        workers=0,
        games_in_flight=4,
        decisions_per_iteration=300,
        net=SMALL,
        ppo=PPOConfig(minibatch=128, epochs=1),
        mix=OpponentMix(self_play=0.8, snapshots=0.2, agents={}),
        snapshot_every=1,
        eval_every=2,
        eval_games=2,
        eval_opponents=("random",),
        device="cpu",
    )
    train(config)
    run = tmp_path / "run"
    lines = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [line["iteration"] for line in lines] == [1, 2]
    assert json.loads((run / "evaluations.jsonl").read_text())["games"] == 2
    agent = make_agent(f"policy:checkpoint={run / 'latest.pt'}")
    assert isinstance(agent, PolicyAgent)
    config.iterations = 3
    train(config, resume=True)  # picks up at iteration 3
    assert json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])["iteration"] == 3


def test_resume_requires_network_weights_before_writing_anything(tmp_path):
    run = tmp_path / "run"
    config = TrainConfig(run_dir=str(run), iterations=1, workers=0, device="cpu")
    with pytest.raises(FileNotFoundError, match="latest.pt"):
        train(config, resume=True)
    assert not run.exists()

    run.mkdir()
    torch.save({"iteration": 770}, run / "latest.pt")
    with pytest.raises(ValueError, match="missing network weights"):
        train(config, resume=True)
    assert list(run.iterdir()) == [run / "latest.pt"]


@pytest.mark.parametrize("iteration", [None, 770])
def test_resume_old_network_without_training_state(tmp_path, iteration, capsys, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from ptcg_rl.rl import train as trainer

    source = PolicyValueNet(SMALL).checkpoint()
    original_update = trainer.update

    def check_weights(net, *args, **kwargs):
        loaded = net.state_dict()
        assert all(torch.equal(value, loaded[name]) for name, value in source["state"].items())
        return original_update(net, *args, **kwargs)

    monkeypatch.setattr(trainer, "update", check_weights)
    if iteration is not None:
        source["iteration"] = iteration
    torch.save(source, tmp_path / "latest.pt")
    start = (iteration or 0) + 1
    config = TrainConfig(
        run_dir=str(tmp_path), iterations=start, workers=0, games_in_flight=2, decisions_per_iteration=100,
        ppo=PPOConfig(minibatch=128, epochs=1), eval_opponents=(), device="cpu",
        mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}),
    )
    train(config, resume=True)
    log = capsys.readouterr().out
    assert "fresh Adam" in log
    assert ("no saved iteration" in log) == (iteration is None)
    saved = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert saved["iteration"] == start and saved["optimizer"]["state"] and not saved["snapshots"]
    lightweight = torch.load(tmp_path / f"iteration_{start:06d}.pt", map_location="cpu", weights_only=True)
    assert lightweight["iteration"] == start and "optimizer" not in lightweight
    events = EventAccumulator(str(tmp_path)).Reload()
    assert [event.step for event in events.Scalars("ppo/approx_kl")] == [start]


def test_training_writes_tensorboard_curves_and_restarts_them_on_resume(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    config = TrainConfig(
        run_dir=str(tmp_path / "run"), iterations=2, workers=0, games_in_flight=4, decisions_per_iteration=300, net=SMALL,
        ppo=PPOConfig(minibatch=128, epochs=1), mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}),
        eval_every=2, eval_games=2, eval_opponents=("random",), device="cpu",
    )
    train(config)
    config.iterations = 3
    config.net = NetConfig()  # a fresh CLI invocation doesn't repeat the original dimensions
    train(config, resume=True)
    assert config.net == SMALL
    events = EventAccumulator(str(tmp_path / "run"))
    events.Reload()
    tags = set(events.Tags()["scalars"])
    assert {"ppo/approx_kl", "ppo/explained_variance", "games/turns", "speed/decisions_per_second"} <= tags
    assert [event.step for event in events.Scalars("eval/win_rate/absolutions:absolutions/random")] == [2, 3]
    assert [event.step for event in events.Scalars("ppo/approx_kl")] == [1, 2, 3]


def test_resume_uses_the_configured_learning_rate_not_the_saved_one(tmp_path):
    config = TrainConfig(
        run_dir=str(tmp_path / "run"), iterations=1, workers=0, games_in_flight=4, decisions_per_iteration=300, net=SMALL,
        ppo=PPOConfig(minibatch=128, epochs=1, learning_rate=3e-4), mix=OpponentMix(self_play=1.0, snapshots=0.0, agents={}),
        eval_every=2, eval_games=2, eval_opponents=("random",), device="cpu",
    )
    train(config)
    config.iterations, config.ppo.learning_rate = 2, 1e-4
    train(config, resume=True)
    checkpoint = torch.load(tmp_path / "run" / "latest.pt", map_location="cpu", weights_only=False)
    assert checkpoint["iteration"] == 2
    assert [group["lr"] for group in checkpoint["optimizer"]["param_groups"]] == [1e-4]
