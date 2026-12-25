"""Mirror specialists, soft targets and transfer to the full matchup grid."""

import json
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.rl.clone import _policy_loss, load_dataset, record_teacher_games  # noqa: E402
from ptcg_rl.rl.env import GameBatch, GameSetup, Learner  # noqa: E402
from ptcg_rl.rl.mirrors import plan_mirrors, run_mirrors  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402
from ptcg_rl.rl.policy import act_on_requests  # noqa: E402
from ptcg_rl.rl.ppo import PPOConfig, update  # noqa: E402
from ptcg_rl.rl.rollout import concat, minibatch, rollout_from_episodes  # noqa: E402

DECKS = ["absolutions", "flygon_ex"]
SMALL = NetConfig(width=32, layers=1)
CROSS = ":".join(DECKS)


def recipe(tmp_path):
    record = {"games": 3, "workers": 0, "shard_games": 4}
    fit = {"epochs": 1, "minibatch": 64, "device": "cpu", "net": {"width": 32, "layers": 1}, "eval_games": 0}
    train = {"iterations": 1, "workers": 0, "device": "cpu", "games_in_flight": 4, "decisions_per_iteration": 128,
             "eval_games": 2, "eval_opponents": ["random"], "ppo": {"epochs": 1}, "mix": {"self_play": 1}}
    return {
        "run": str(tmp_path / "run"), "decks": DECKS,
        "teacher": {"agent": "random", "record": record, "clone": fit, "train": train},
        "distill": {"batch_size": 2, "record": record, "clone": fit},
        "train": train | {"eval_initial": True, "ppo": {"epochs": 1, "anchor_mirrors_only": True}},
        "evaluate": [CROSS],
    }


def test_defaults_and_invalid_plans(tmp_path):
    raw = recipe(tmp_path)
    assert list(plan_mirrors(raw).teachers) == DECKS
    supplied = {DECKS[0]: "policy:model=alois-destiny-mirror-v1", DECKS[1]: "some/model.pt"}
    plan = plan_mirrors(raw | {"checkpoints": supplied})
    assert not plan.teachers and not plan.root.exists()
    assert plan.distill.record.matchups[1].teacher == "policy:checkpoint=some/model.pt"
    with pytest.raises(FileNotFoundError):
        run_mirrors(plan_mirrors(raw | {"checkpoints": {DECKS[1]: str(tmp_path / "missing.pt")}}))
    assert not plan.root.exists()
    for changes in ({"decks": DECKS * 2}, {"checkpoints": {"typo": None}}, {"train": {"init": "other.pt"}},
                    {"evaluate": ["unknown"]}, {"distill": {"batch_size": 0}}, {"distill": {"record": {"games": 1}}},
                    {"checkpoints": {DECKS[1]: supplied[DECKS[0]]}}):
        with pytest.raises(ValueError):
            plan_mirrors(raw | changes)


def test_one_supplied_one_trained_soft_distillation_then_all_pairs(tmp_path):
    torch.set_num_threads(1)
    src = tmp_path / "source.pt"
    torch.save(PolicyValueNet(SMALL).checkpoint(), src)
    raw = recipe(tmp_path) | {"checkpoints": {DECKS[0]: str(src), DECKS[1]: None}}
    plan = plan_mirrors(raw)
    assert list(plan.teachers) == ["flygon_ex"]
    run_mirrors(plan)
    root = plan.root
    assert not (root / "teachers" / "absolutions").exists()
    assert (root / "teachers/flygon_ex/ppo/latest.pt").exists()
    data = load_dataset(plan.distill.record.data_dir)
    assert set(data.games) == set(range(6))
    assert np.allclose(data.policy.sum(axis=1), 1)
    assert not data.policy[~data.data.batch.option_mask].any()
    assert np.array_equal(data.policy.argmax(1), data.data.actions)
    # The first shard straddles the boundary. The last shard has only two games.
    for i, row in enumerate(plan.distill.record.matchups):
        net = PolicyValueNet.from_checkpoint(torch.load(row.teacher.split("=", 1)[1], weights_only=True)).eval()
        ix = np.flatnonzero(data.games // 3 == i)
        inputs, _ = minibatch(data.data, ix, "cpu")
        with torch.no_grad():
            expected = net(inputs).logits.softmax(-1).numpy()
        # Inputs in the shard have been rounded to float16 since teacher inference.
        np.testing.assert_allclose(data.policy[ix, :expected.shape[1]], expected, atol=0.001)
    metrics = json.loads((root / "distill/clone/clone.jsonl").read_text())
    for i, row in enumerate(plan.distill.record.matchups):
        assert metrics["decisions/" + row.matchup] == (data.games == 3 * i).sum()
    assert np.isfinite(metrics["policy_loss"])
    student = root / "student/ppo"
    config = json.loads((student / "config.json").read_text())
    assert config["init"] == str(root / "distill/clone/latest.pt")
    assert [r["matchup"] for r in config["matchups"]] == [f"{a}:{b}" for a in DECKS for b in DECKS]
    scores = [json.loads(line) for line in (student / "evaluations.jsonl").read_text().splitlines()]
    assert [(s["iteration"], s["matchup"]) for s in scores] == [(0, CROSS), (1, CROSS)]
    checkpoints = {p: p.stat().st_mtime_ns for p in root.rglob("latest.pt")}
    with pytest.raises(ValueError, match="Nonempty"):
        run_mirrors(plan_mirrors(raw))
    run_mirrors(plan_mirrors(raw), resume=True)
    assert checkpoints == {p: p.stat().st_mtime_ns for p in root.rglob("latest.pt")}
    with pytest.raises(ValueError, match="distillation settings"):
        record_teacher_games(plan.distill.record)
    with pytest.raises(ValueError, match="plan.json"):
        run_mirrors(plan_mirrors(raw | {"evaluate": [CROSS, "flygon_ex:flygon_ex"]}), resume=True)
    torch.save(PolicyValueNet(SMALL).checkpoint(), src)
    with pytest.raises(ValueError, match="sources.json"):
        run_mirrors(plan_mirrors(raw), resume=True)


def test_masked_distillation_gradient_uses_non_argmax_probabilities():
    logits = torch.tensor([[1., 0., -torch.inf], [0., -torch.inf, -torch.inf]], requires_grad=True)
    target = np.array([[0.55, 0.45, 0], [1., 0, 0]], dtype=np.float32)
    loss = _policy_loss(logits, None, logits.isfinite(), target, np.arange(2))
    loss.backward()
    assert torch.isfinite(loss)
    torch.testing.assert_close(logits.grad, (logits.detach().softmax(-1) - torch.from_numpy(target)) / 2)


def test_mirror_mask_follows_episodes_and_removes_cross_anchor_gradient():
    torch.set_num_threads(1)
    net, anchor = PolicyValueNet(SMALL).eval(), PolicyValueNet(SMALL).eval()
    config = PPOConfig(epochs=1, minibatch=4096, anchor_mirrors_only=True)
    parts = []
    for decks in (tuple(DECKS), ("absolutions", "absolutions")):
        games = GameBatch(1, lambda _: GameSetup((Learner(), Learner()), decks), games=1)
        while not games.done:
            done = games.answer(*act_on_requests(net, games.requests(), sample=False))
        parts.append(rollout_from_episodes(done, gamma=0.999, lam=0.95, draw_reward=-0.1))
    cross, mirror = parts
    both = concat(parts)
    assert not cross.mirrors.any() and mirror.mirrors.all()

    def kl(data, cfg=config):
        return update(net, torch.optim.SGD(net.parameters(), lr=0.0), data, cfg, "cpu", anchor=anchor, anchor_weight=1.)["anchor_kl"]

    assert kl(cross) == 0
    assert kl(cross, replace(config, anchor_mirrors_only=False)) > 0
    assert kl(both) == pytest.approx(kl(mirror) * len(mirror) / len(both), abs=1e-6)
