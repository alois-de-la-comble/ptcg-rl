"""One-shot supervised corrections from paired full-game simulations."""

import json
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.rl import bank  # noqa: E402
from ptcg_rl.rl.bank import BankConfig, BankReport, Preference, encode_position, verify_preferences  # noqa: E402
from ptcg_rl.rl.branch import score  # noqa: E402
from ptcg_rl.rl.encode import collate  # noqa: E402
from ptcg_rl.rl.network import PolicyValueNet, to_tensors  # noqa: E402
from ptcg_rl.rl.ppo import PPOConfig  # noqa: E402
from ptcg_rl.rl.preferences import preference_loss, update_preferences  # noqa: E402
from ptcg_rl.rl.rollout import rollout_from_episodes  # noqa: E402
from ptcg_rl.rl.train import TrainConfig, train  # noqa: E402
from ptcg_rl.rl.workers import CollectConfig, Collectors, CollectTask, OpponentMix  # noqa: E402
from test_bank import SMALL, two_option_positions  # noqa: E402
from test_branch_train import random_games  # noqa: E402

CONFIG = BankConfig(preferences=True, rollouts=8, options=2, mine=8, min_regret=0)
SELF_PLAY = OpponentMix(self_play=1.0, snapshots=0.0, agents={})


def test_confirmation_compares_the_chosen_pair_on_fresh_rollouts(monkeypatch):
    net = PolicyValueNet(SMALL).eval()
    items = score(net, two_option_positions(4))
    # Make the favourite index 1 and the challenger index 0, regardless of the initial weights.
    for item in items:
        item.probabilities[:] = 0
        item.probabilities[:2] = [0.2, 0.8]
    calls = []

    def outcomes(net, positions, options, rollouts, seeds, *, first=0):
        calls.append((positions, options, seeds, first))
        assert rollouts == 4
        win = np.ones(4)
        if first == 0:
            # One tie and three candidates whose challenger won the selection round.
            return [np.stack([win, win])] + [np.stack([-win, win])] * 3
        # A tie, an uncertain gain and one decisive win. Pooling both rounds would accept the tie.
        return [np.stack([win, win]), np.stack([[1, 1, 1, -1], win]), np.stack([-win, win])]

    monkeypatch.setattr(bank, "many_option_outcomes", outcomes)
    pairs = verify_preferences(net, items, CONFIG, seed=7)
    assert len(calls) == 2
    assert calls[1] == (calls[0][0][1:], [[1, 0]] * 3, calls[0][2][1:], 4)
    pair, = pairs
    assert (pair.favourite, pair.preferred, pair.gain) == (1, 0, 2.0)


def test_pair_loss_is_plain_two_action_cross_entropy_even_for_rare_moves():
    logits = torch.tensor([[100., -100., 500.], [-10., 10., -torch.inf], [0., 0., 1.]], requires_grad=True)
    losses = preference_loss(logits, torch.tensor([0, 0, 0]), torch.tensor([1, 1, 1]))
    torch.testing.assert_close(losses, torch.tensor([200., 2.0611537e-9, 0.69314718]), atol=1e-12, rtol=1e-5)
    losses.sum().backward()
    assert logits.grad[0].tolist() == [1, -1, 0]
    assert 0 < logits.grad[1, 0] < 1e-8
    assert logits.grad[2].tolist() == [0.5, -0.5, 0]


@pytest.fixture
def example():
    torch.manual_seed(7)
    net = PolicyValueNet(SMALL).eval()
    rollout = rollout_from_episodes(random_games(1), gamma=0.999, lam=0.95, draw_reward=-0.1)
    pos = two_option_positions(1)[0]
    encoded = encode_position(pos)
    logits = net(to_tensors(collate([encoded]))).logits.detach()[0]
    best, other = logits.topk(2).indices.tolist()
    return net, rollout, Preference(pos.seed, encoded, best, other, 0.5)


def run_step(net, rollout, pairs, **overrides):
    config = replace(CONFIG, **overrides)
    report = BankReport(preferences=pairs, candidates=len(pairs))
    return update_preferences(net, rollout, [None, report], config, "cpu", np.random.default_rng(42))


def test_one_pair_per_game_stale_skipped_and_no_change_to_value_head(example):
    net, rollout, pair = example
    stale = replace(pair, favourite=pair.preferred, preferred=pair.favourite)
    inputs = to_tensors(collate([pair.encoded]))

    def margin():
        scores = net(inputs).logits.detach()[0]
        return scores[pair.preferred] - scores[pair.favourite]

    before = margin()
    value = {k: v.clone() for k, v in net.value.state_dict().items()}
    assert run_step(net, rollout, [])["preference_pairs"] == 0
    assert run_step(net, rollout, [stale])["preference_stale"] == 1
    assert margin() == before
    stats = run_step(net, rollout, [pair, pair, stale], preference_lr=0.01)
    assert stats["preference_pairs"] == stats["preference_stale"] == stats["preference_applied"] == 1
    assert stats["preference_kl"] <= CONFIG.preference_kl
    assert margin() > before
    assert all(torch.equal(value[k], v) for k, v in net.value.state_dict().items())


def test_fixed_divisor_and_no_gain_weighting(example):
    net, rollout, pair = example
    initial = {k: v.clone() for k, v in net.state_dict().items()}
    stats = run_step(net, rollout, [pair], preference_pairs=2, preference_lr=0.01)
    assert stats["preference_applied"]
    after = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(initial)
    # Halve both K and lr. Even a very different gain should yield the identical step.
    stats = run_step(net, rollout, [replace(pair, gain=1.9)], preference_pairs=1, preference_lr=0.005)
    assert stats["preference_applied"]
    assert all(torch.equal(after[k], v) for k, v in net.state_dict().items())


def test_kl_rollback_restores_exact_post_ppo_weights(example):
    net, rollout, pair = example
    initial = {k: v.clone() for k, v in net.state_dict().items()}
    stats = run_step(net, rollout, [pair], preference_lr=1.0, preference_kl=0)
    assert stats["preference_kl"] > 0
    assert stats["preference_rejected"] == 1 and not stats["preference_applied"]
    assert all(torch.equal(initial[k], v) for k, v in net.state_dict().items())


def test_preferences_use_cpu_workers_and_report_once_on_the_next_collection():
    config = CollectConfig(net=SMALL, mix=SELF_PLAY, games_in_flight=3, bank=CONFIG)
    state = PolicyValueNet(SMALL).state_dict()
    with Collectors(1, config) as collectors:
        for i in range(1, 3):
            collectors.run(CollectTask(i, state, 350, [], {}))
            if i == 1:
                assert collectors.reports == [None]
        report, = collectors.reports
        assert report.candidates == 1 and not report.verified and not report.restarts


def test_train_preferences_and_resume_without_replaying_old_rows(tmp_path, monkeypatch):
    def decisive(net, positions, options, rollouts, seeds, *, first=0):
        return [np.stack([-np.ones(rollouts), np.ones(rollouts)]) for _ in positions]

    monkeypatch.setattr(bank, "many_option_outcomes", decisive)
    config = TrainConfig(
        run_dir=str(tmp_path), iterations=2, workers=0, games_in_flight=3, decisions_per_iteration=350,
        net=SMALL, mix=SELF_PLAY, bank=CONFIG, eval_opponents=(), device="cpu",
        ppo=PPOConfig(minibatch=512, epochs=1, learning_rate=0.0),
    )
    train(config)
    config.iterations += 1
    train(config, resume=True)
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len(records) == 3 and not (tmp_path / "bank.jsonl").exists()
    assert all("branch_kl" not in r and "bank_rows" not in r for r in records)
    assert sum(r["preference_applied"] for r in records) >= 1
    checkpoint = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert checkpoint["train_config"]["bank"]["preferences"]
    assert all(int(s["step"]) == sum(r["gradient_steps"] for r in records) for s in checkpoint["optimizer"]["state"].values())


@pytest.mark.parametrize("invalid", [
    {"enabled": True}, {"rollouts": 3}, {"preference_pairs": 0}, {"preference_probe": 0},
    {"preference_lr": -0.1}, {"preference_kl": float("nan")}, {"threshold": -1},
])
def test_preference_configuration_checks(invalid):
    with pytest.raises(ValueError):
        replace(CONFIG, **invalid)
