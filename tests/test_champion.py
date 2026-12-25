"""Paired duels, promotion, scheduler patience and recovery across PPO resumes."""

import json
import runpy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.rl.champion import Champion  # noqa: E402
from ptcg_rl.rl.experiment import read_recipe, resolve  # noqa: E402
from ptcg_rl.rl.matchups import Matchup, OpponentMix  # noqa: E402
from ptcg_rl.rl.mirrors import plan_mirrors  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402
from ptcg_rl.rl.ppo import PPOConfig  # noqa: E402
from ptcg_rl.rl.schedule import ScheduleConfig  # noqa: E402
from ptcg_rl.rl.train import TrainConfig, train  # noqa: E402
from ptcg_rl.rl.workers import CollectConfig, Collectors, DuelTask  # noqa: E402

SMALL = NetConfig(width=32, layers=1, heads=2)
CONFIGS = Path(__file__).parents[1] / "configs"
A, B = "absolutions", "flygon_ex"
GRID = [(A, A), (A, B), (B, A), (B, B)]


def test_new_recipes_use_neural_opponents_only_after_recording():
    main = resolve(read_recipe(CONFIGS / "absolutions-flygon.json"), {}, pipeline=True)
    mirror = resolve(read_recipe(CONFIGS / "absolutions-mirror.json"), {}, pipeline=True)
    assert mirror.train.iterations == 5450
    assert mirror.train.champion_matchups() == [(A, A)]
    assert [row.decks for row in mirror.record.matchups] == [(A, A)]
    assert mirror.train.eval_games == 400
    assert main.train.champion_matchups() == GRID
    mirrors = plan_mirrors(read_recipe(CONFIGS / "mirrors.json"))
    assert mirrors.student.train.champion_matchups() == GRID
    assert mirrors.teachers[B].train.champion_matchups() == [(B, B)]
    for exp in [main, mirror, mirrors.student, mirrors.teachers[B]]:
        assert exp.clone.eval_games == 0
        assert exp.train.mix == OpponentMix(0.8, 0.2, {})
        assert exp.train.champion_threshold == 0.55
        assert exp.train.scheduler.kind == "plateau"


def test_validate_paired_evaluations():
    for value in (0.5, 1.1, float("nan")):
        with pytest.raises(ValueError, match="champion_threshold"):
            TrainConfig(champion_threshold=value).champion_matchups()
    with pytest.raises(ValueError, match="even"):
        TrainConfig(eval_games=3).champion_matchups()
    with pytest.raises(ValueError, match="alone"):
        TrainConfig(eval_opponents=("random", "champion")).champion_matchups()
    cross = Matchup(f"{A}:{B}")
    assert TrainConfig(matchups=(cross,)).champion_matchups() == [(A, B), (B, A)]
    with pytest.raises(ValueError, match="both directions"):
        TrainConfig(matchups=(cross, Matchup(f"{B}:{A}", eval_opponents=()))).champion_matchups()


@pytest.mark.parametrize("workers,device", [(0, None), (2, None), (2, "cpu")])
def test_identical_networks_split_every_deal_even_with_uneven_workers(workers, device):
    config = CollectConfig(SMALL, OpponentMix(), games_in_flight=2)
    weights = PolicyValueNet(SMALL).state_dict()
    with Collectors(workers, config, inference_device=device) as collectors:
        for matchup in [(A, A), (A, B)]:
            task = DuelTask(weights, weights, 17, 3, collectors.count, matchup)
            pairs = [pair for chunk in collectors.run(task) for pair in chunk]
            assert [seed for seed, _, _ in pairs] == [17, 18, 19]
            assert all(a == -b for _, a, b in pairs)


@pytest.mark.parametrize("draw,expected", [(0, True), (-1, False)])
def test_threshold_inclusive_across_all_pairs_with_draws(tmp_path, draw, expected):
    # 40 games. 21 wins and 2 draws give 22 points (55%). One fewer draw gives 53.75%.
    champion = Champion({"model": 0}, 0, 100)
    calls = []

    def result(task):
        calls.append((task.matchup, task.first_seed, task.deals))
        outcomes = [(1, -1)] * task.deals
        if task.matchup == (A, B):
            outcomes[:3] = [(1, 1), (1, 0), (1, draw)]
        return [[(task.first_seed + i, a, b) for i, (a, b) in enumerate(outcomes)]]

    metrics = champion.challenge(tmp_path, Mock(count=1, run=result), Mock(), {"model": 50}, 50, GRID, 10, 0.55)
    assert calls == [((A, A), 100, 5), ((A, B), 105, 10), ((B, B), 115, 5)]
    assert metrics["champion_score"] == (0.55 if expected else 0.5375)
    assert metrics["champion_promoted"] is expected
    assert champion.weights["model"] == champion.iteration == (50 if expected else 0)
    assert champion.next_seed == 120
    rows = [json.loads(line) for line in (tmp_path / "evaluations.jsonl").read_text().splitlines()]
    assert [row["matchup"] for row in rows] == [":".join(pair) for pair in GRID]
    assert all(row["games"] == 10 and row["champion_iteration"] == 0 for row in rows)


def test_promotions_reset_patience_and_resume_preserves_frozen_champion(tmp_path, monkeypatch):
    cfg = TrainConfig(
        run_dir=str(tmp_path), iterations=3, workers=0, games_in_flight=2, decisions_per_iteration=80,
        net=SMALL, ppo=PPOConfig(epochs=1), device="cpu", eval_every=1, eval_games=2, eval_initial=True,
        scheduler=ScheduleConfig("plateau", patience=1, factor=0.5), snapshot_every=1, max_snapshots=1,
    )
    original = Collectors.run
    duels = iter([(1, -1), (1, 1), (1, -1), (1, -1)])
    seeds = []

    def run(self, task):
        if isinstance(task, DuelTask):
            seeds.append(task.first_seed)
            return [[(task.first_seed, *next(duels))]]
        return original(self, task)

    monkeypatch.setattr(Collectors, "run", run)
    train(cfg)
    checkpoint = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert checkpoint["scheduler"]["rate"] == cfg.ppo.learning_rate
    assert checkpoint["scheduler"]["plateau"]["num_bad_epochs"] == 1
    assert checkpoint["champion"]["iteration"] == 2
    assert list(checkpoint["snapshots"]) == ["snapshot:3"]
    # Recovery uses the authoritative state in latest.pt, even without the playable export.
    (tmp_path / "champion.pt").unlink()
    train(replace(cfg, iterations=4), resume=True)
    checkpoint = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert checkpoint["scheduler"]["rate"] == cfg.ppo.learning_rate / 2
    assert seeds == list(range(cfg.eval_seed, cfg.eval_seed + 4))
    deployed = torch.load(tmp_path / "champion.pt", weights_only=True)
    promoted = torch.load(tmp_path / "iteration_000002.pt", weights_only=True)
    assert deployed["iteration"] == 2
    torch.testing.assert_close(deployed["state"], promoted["state"])
    torch.testing.assert_close(checkpoint["champion"]["weights"], promoted["state"])
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["champion_iteration"] for r in records] == [0, 0, 2, 2]
    assert [r["champion_promoted"] for r in records] == [False, True, False, False]


def test_switch_from_fixed_plateau_starts_a_new_champion_history(tmp_path):
    cfg = TrainConfig(
        run_dir=str(tmp_path), iterations=2, workers=0, games_in_flight=2, decisions_per_iteration=80,
        net=SMALL, ppo=PPOConfig(epochs=1), device="cpu", eval_every=1, eval_games=2,
        scheduler=ScheduleConfig("plateau", patience=1, threshold_mode="abs", threshold=2),
        eval_opponents=("random",),
    )
    train(cfg)
    checkpoint = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert checkpoint["scheduler"]["plateau"]["num_bad_epochs"] == 1
    checkpoint.pop("champion")
    checkpoint["train_config"].pop("champion_threshold")
    torch.save(checkpoint, tmp_path / "latest.pt")
    train(replace(cfg, iterations=3, eval_opponents=("champion",)), resume=True)
    latest = torch.load(tmp_path / "latest.pt", weights_only=True)
    record = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[-1])
    assert record["champion_iteration"] == 2
    assert latest["scheduler"]["rate"] == cfg.ppo.learning_rate
    assert latest["scheduler"]["plateau"]["num_bad_epochs"] == int(not record["champion_promoted"])
    assert latest["champion"]["next_seed"] == cfg.eval_seed + 1


def test_final_comparison_counts_half_draws_and_clusters_by_deal():
    summarize = runpy.run_path(str(CONFIGS.parent / "scripts/compare_absolutions.py"))["summarize"]

    result = summarize([(100, 1, -1), (101, 0, 0)])
    assert result == {"games": 4, "wins": 1, "losses": 1, "draws": 2, "score": 0.5,
                      "paired_95pct_interval": [0.5, 0.5]}
    result = summarize([(100, 1, 0), (101, 1, 1)])
    assert result["score"] == 0.875
    assert result["paired_95pct_interval"] == pytest.approx([0.875 - 1.96 * 0.125, 1.0])
