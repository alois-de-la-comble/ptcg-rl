"""Training on branched positions: the helpers of branch.py the bank uses, and the update with extra rows."""

import random
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.engine import Game  # noqa: E402
from ptcg_rl.rl.branch import (  # noqa: E402
    Position,
    branchable_plies,
    episode_history,
    group_advantages,
    many_option_outcomes,
    option_outcomes,
)
from ptcg_rl.rl.env import GameBatch, Learner  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402
from ptcg_rl.rl.ppo import DUAL_CLIP, PPOConfig, _step, update  # noqa: E402
from ptcg_rl.rl.rollout import minibatch, rollout_from_episodes  # noqa: E402
from ptcg_rl.rl.workers import _plies  # noqa: E402

SMALL = NetConfig(width=32, layers=1, heads=2)


def random_games(count: int, first_seed: int = 40) -> list:
    """Self-play episodes of random play, each step with its ply, value and log-probability, as the workers record them."""
    batch = GameBatch(count, lambda number: (Learner(), Learner()), first_seed=first_seed, games=count)
    rng, episodes = random.Random(0), []
    while requests := batch.requests():
        plies = _plies(batch, requests)
        actions = [rng.randrange(request.encoded.options) for request in requests]
        extras = [{"ply": ply, "value": 0.0, "log_prob": -float(np.log(r.encoded.options))} for ply, r in zip(plies, requests)]
        episodes += batch.answer(actions, extras)
    return episodes


def test_episode_history_replays_a_self_play_game():
    for episode in random_games(3):
        history = episode_history(episode)
        assert history is not None
        game = Game(seed=episode.seed, keep_log=False)
        for index in history:
            game.step(index)
        assert game.done and game.winner == episode.winner and game.turn == episode.turns
    # A game where one seat was not recorded can't be replayed.
    episode = random_games(1)[0]
    episode.steps.pop(1)
    assert episode_history(episode) is None


def test_group_advantages_sum_to_zero_under_the_policy():
    q = np.array([0.5, -0.25, 0.1])
    p = np.array([0.6, 0.1, 0.1])  # renormalized over the evaluated options
    advantages, baseline = group_advantages(q, p)
    assert abs((p / p.sum()) @ advantages) < 1e-6
    assert baseline == pytest.approx((p / p.sum()) @ q)
    assert np.argmax(advantages) == 0 and advantages[1] < 0


def test_many_option_outcomes_equal_one_position_at_a_time_and_extend():
    net = PolicyValueNet(SMALL).eval()
    episode = random_games(1, first_seed=7)[0]
    history = episode_history(episode)
    plies = branchable_plies(episode.seed, history)
    positions = [Position(episode.seed, history[:ply]) for ply in (plies[5], plies[20])]
    options = [[0, 1], [1, 0]]
    together = many_option_outcomes(net, positions, options, 4, [11, 12], horizon=1, batch_size=5)
    for position, chosen, seed, outcome in zip(positions, options, [11, 12], together):
        np.testing.assert_allclose(outcome, option_outcomes(net, position, chosen, 4, seed=seed, horizon=1), atol=1e-6)
    # Rollouts 2 and 3 alone are the last two columns: an estimate extends with the same random numbers.
    later = many_option_outcomes(net, positions, options, 2, [11, 12], horizon=1, first=2)
    for outcome, extension in zip(together, later):
        np.testing.assert_allclose(outcome[:, 2:], extension, atol=1e-6)


def _rows():
    """A main rollout and extra rows (option 0 better at every state) of random games."""
    rollout = rollout_from_episodes(random_games(2), gamma=0.999, lam=0.95, draw_reward=-0.1)
    rows = rollout_from_episodes(random_games(1, first_seed=90), gamma=0.999, lam=0.95, draw_reward=-0.1)
    rows.advantages = np.where(rows.actions == 0, 1.0, -1.0).astype(np.float32)
    return rollout, rows


def test_update_without_extra_rows_is_plain_ppo():
    """No rows, or both weights 0, leave the update exactly as before."""
    rollout, rows = _rows()
    torch.manual_seed(1)
    start = PolicyValueNet(SMALL).state_dict()
    config = PPOConfig(epochs=2, minibatch=128, target_kl=None)

    def trained(**options):
        net = PolicyValueNet(SMALL)
        net.load_state_dict(start)
        stats = update(net, torch.optim.Adam(net.parameters(), lr=1e-3), rollout, config, "cpu", seed=3, **options)
        return net.state_dict(), stats

    plain, plain_stats = trained()
    for options in ({"branch": None}, {"branch": rows, "branch_weight": 0.0, "branch_value_weight": 0.0}):
        state, stats = trained(**options)
        assert all(torch.equal(plain[name], state[name]) for name in plain)
        assert stats == plain_stats
    state, stats = trained(branch=rows, branch_weight=0.5)
    assert not all(torch.equal(plain[name], state[name]) for name in plain)
    assert {"branch_policy_loss", "branch_kl", "branch_clip_fraction"} <= set(stats)
    assert all(np.isfinite(value) for value in stats.values())


def test_extra_rows_move_the_policy_toward_the_better_option():
    _, rows = _rows()
    net = PolicyValueNet(SMALL)
    inputs, _ = minibatch(rows, np.arange(len(rows)), "cpu")

    def log_prob_of_0():
        with torch.no_grad():
            return torch.log_softmax(net(inputs).logits, -1)[:, 0].mean()

    before = log_prob_of_0()
    main = rollout_from_episodes(random_games(1, first_seed=90), gamma=0.999, lam=0.95, draw_reward=-0.1)
    main.advantages = np.zeros_like(main.advantages)  # only the extra rows push the policy
    config = PPOConfig(epochs=4, minibatch=len(main), target_kl=None, entropy_weight=0.0, value_weight=0.0)
    update(net, torch.optim.Adam(net.parameters(), lr=3e-3), main, config, "cpu", branch=rows, branch_weight=1.0)
    assert log_prob_of_0() > before


def test_a_row_far_from_its_ratio_stops_pushing():
    """Dual clip: an option whose probability rose 1000-fold, with a negative advantage, costs at most 3·|A|."""
    rollout, rows = _rows()
    net = PolicyValueNet(SMALL)
    inputs, data = minibatch(rows, np.arange(len(rows)), "cpu")
    with torch.no_grad():
        data["start_log_probs"] = torch.log_softmax(net(inputs).logits, -1)
        current = data["start_log_probs"].gather(1, data["actions"][:, None]).squeeze(1)
    data["log_probs"] = current - np.log(1000.0)  # every ratio is 1000
    data["advantages"] = -torch.ones(len(rows))
    main_inputs, main_data = minibatch(rollout, np.arange(64), "cpu")
    metrics = _step(net, torch.optim.SGD(net.parameters(), lr=0.0), torch.amp.GradScaler("cpu", enabled=False),
                    main_inputs, main_data, PPOConfig(entropy_weight=0.0), branch=(inputs, data, 1.0, 0.0))
    assert metrics["branch_policy_loss"] == pytest.approx(DUAL_CLIP, rel=1e-3)


def test_branch_rows_pull_like_self_play_rows():
    """With branch_weight 1, steps given as branch rows move the network exactly as the same steps given
    as self-play rows: a branch row pulls as hard as a self-play row, however few they are."""
    rollout, _ = _rows()
    inputs, data = minibatch(rollout, np.arange(48), "cpu")
    advantages = data["advantages"]
    data["advantages"] = (advantages - advantages.mean()) / (advantages.std() + 1e-8)  # as _step normalizes them
    config = PPOConfig(entropy_weight=0.0, value_weight=0.0, amp=False)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    torch.manual_seed(1)
    start = PolicyValueNet(SMALL).state_dict()

    def stepped(main_data, branch):
        net = PolicyValueNet(SMALL)
        net.load_state_dict(start)
        _step(net, torch.optim.SGD(net.parameters(), lr=0.1), scaler, inputs, main_data, config, branch=branch)
        return net.state_dict()

    as_self_play = stepped(data, None)
    with torch.no_grad():
        net = PolicyValueNet(SMALL)
        net.load_state_dict(start)
        branch_data = dict(data, start_log_probs=torch.log_softmax(net(inputs).logits, -1))
    silent = dict(data, advantages=torch.zeros_like(data["advantages"]))  # the self-play rows pull nothing
    as_branch = stepped(silent, (inputs, branch_data, 1.0, 0.0))
    assert all(torch.allclose(as_self_play[name], as_branch[name], atol=1e-6) for name in start)


def test_the_early_stop_watches_the_branch_rows():
    """Branch rows pulling hard move the policy at their states: the epochs stop on their KL, measured
    from the policy at the start of the update, and the update says so."""
    rollout, rows = _rows()
    quiet = replace(rollout, advantages=np.zeros_like(rollout.advantages))  # only the branch rows pull
    config = PPOConfig(epochs=8, minibatch=128, target_kl=0.05, amp=False, entropy_weight=0.0, value_weight=0.0)

    def trained(weight):
        torch.manual_seed(1)
        net = PolicyValueNet(SMALL)
        return update(net, torch.optim.SGD(net.parameters(), lr=1.0), quiet, config, "cpu", seed=3, branch=rows, branch_weight=weight)

    steps = config.epochs * max(1, round(len(rollout) / config.minibatch))
    gentle, hard = trained(1.0), trained(10.0)
    assert hard["stopped_by_branch"] == 1.0 and hard["branch_kl"] > gentle["branch_kl"]
    assert hard["gradient_steps"] < steps


def test_a_rare_good_option_can_keep_rising():
    """The ratio's reference is the network at the start of each update, not the stored log-probabilities:
    an option whose stored probability is tiny still has ratio 1 at the first step, and rises."""
    rollout, rows = _rows()
    stale = replace(rows, log_probs=np.full(len(rows), np.log(1e-4), dtype=np.float32))
    config = PPOConfig(epochs=1, minibatch=len(rollout), target_kl=None, amp=False)
    torch.manual_seed(1)
    net = PolicyValueNet(SMALL)
    stats = update(net, torch.optim.Adam(net.parameters(), lr=1e-3), rollout, config, "cpu", seed=3, branch=stale, branch_weight=1.0)
    assert stats["branch_clip_fraction"] < 0.5  # with the stale reference, every ratio would be far outside
