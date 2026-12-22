"""The combined launcher and the individual stages consume one recipe."""

import json
import runpy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.rl.cli import parse_cli  # noqa: E402
from ptcg_rl.rl.experiment import read_recipe, resolve  # noqa: E402
from ptcg_rl.rl.schedule import LearningRate, ScheduleConfig  # noqa: E402

PRESET = Path(__file__).parents[1] / "configs/absolutions-flygon.json"
CONFIG = ["--config", str(PRESET)]


def test_same_recipe_and_derived_paths_for_all_four_commands():
    pipeline, _ = parse_cli("train_end_to_end", "", CONFIG)
    for command, args in [("clone", ["record"]), ("clone", ["fit"]), ("train_ppo", [])]:
        stage, _ = parse_cli(command, "", args + CONFIG)
        assert stage == pipeline
    assert pipeline.clone.data_dir == pipeline.record.data_dir == f"{pipeline.run}/games"
    assert pipeline.train.init == f"{pipeline.clone.run_dir}/latest.pt"
    assert pipeline.clone.scheduler.kind == "cosine"
    assert pipeline.train.scheduler == ScheduleConfig("plateau")
    assert pipeline.train.ppo.learning_rate == 3e-4


def test_explicit_stage_flags_win_over_smoke_and_file_and_round_trip(tmp_path, capsys):
    args = CONFIG + [
        "--run", str(tmp_path / "run"), "--smoke", "--print-config", "--record-games", "5",
        "--clone-epochs", "3", "--clone-eval-every", "1", "--train-epochs", "2", "--train-learning-rate", "0.001",
        "--train-lr-scheduler", "cosine", "--train-min-lr", "0.0001", "--train-opponent", "random=0.05",
        "--train-eval-opponent", "random", "--train-no-amp", "--train-reproducible",
    ]
    with pytest.raises(SystemExit) as done:
        parse_cli("train_end_to_end", "", args)
    assert done.value.code == 0 and not (tmp_path / "run").exists()
    raw = json.loads(capsys.readouterr().out)
    exp = resolve(raw, {}, pipeline=True)
    assert exp.record.games == 5 and exp.record.workers == 3
    assert exp.clone.epochs == 3 and exp.train.ppo.epochs == 2
    assert exp.clone.eval_every == 1 and exp.train.eval_every == 50
    assert exp.clone.net.width == exp.train.net.width == 32
    assert exp.train.ppo.learning_rate == 0.001 and not exp.train.ppo.amp and exp.train.reproducible
    assert exp.train.scheduler == ScheduleConfig("cosine", min_lr=0.0001)
    assert exp.train.mix.agents == {"random": 0.05} and exp.train.eval_opponents == ("random",)
    moved = resolve(raw, {"run": "runs/new"}, pipeline=True)
    assert moved.record.data_dir == moved.clone.data_dir == "runs/new/games"
    assert moved.train.init == "runs/new/clone/latest.pt" and moved.train.run_dir == "runs/new/ppo"


def test_legacy_lists_and_standalone_flags_still_work(tmp_path):
    path = tmp_path / "list.json"
    path.write_text('[{"matchup": "absolutions:absolutions", "teacher": "random"}]')
    exp, _ = parse_cli("train_ppo", "", ["--config", str(path), "--run", "runs/old", "--no-amp", "--opponent", "none"])
    assert exp.train.scheduler.kind == "constant"
    assert exp.train.run_dir == "runs/old" and exp.train.init is None
    assert exp.train.matchups[0].teacher == "random" and exp.train.mix.agents == {} and not exp.train.ppo.amp
    exp, _ = parse_cli("clone", "", ["record", "--matchup", "flygon_ex:absolutions", "--teacher", "random"])
    assert exp.record.matchup == ("flygon_ex", "absolutions") and exp.record.teacher == "random"


@pytest.mark.parametrize("changes, error", [
    ({"train": {"ppo": {"leaning_rate": 0.2}}}, "train.ppo.leaning_rate"),
    ({"record": {"workers": False}}, "record.workers"),
    ({"clone": {"scheduler": {"patience": -1}}}, "patience"),
    ({"clone": {"eval_every": -1}}, "clone.eval_every"),
    ({"train": {"eval_every": 0}}, "train.eval_every"),
    ({"train": {"scheduler": {"kind": "plateau"}, "eval_games": 0}}, "requires evaluation"),
    ({"train": {"scheduler": {"kind": "plateau"}, "eval_opponents": []}}, "requires evaluation"),
    ({"train": {"scheduler": {"kind": "plateau", "factor": 1}}}, "factor"),
    ({"train": {"scheduler": {"kind": "other"}}}, "scheduler.kind"),
])
def test_bad_settings_fail_before_recording(changes, error):
    with pytest.raises(ValueError, match=error):
        resolve(read_recipe(PRESET), changes, pipeline=True)


def test_plateau_counts_evaluations_preserves_patience_and_honours_floor():
    def create():
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
        return LearningRate(optimizer, ScheduleConfig("plateau", patience=1, factor=0.5, min_lr=0.003), 10, "max")

    schedule = create()
    schedule.observe(0.6)
    schedule.observe(0.5)
    schedule.step(3)  # no evaluation
    assert schedule.rate == 0.01
    resumed = create()
    resumed.resume(3, schedule.state_dict())
    resumed.observe(0.6)
    assert resumed.rate == 0.005
    resumed.observe(0.7)
    resumed.observe(0.65)
    assert resumed.rate == 0.005
    resumed.observe(0.65)
    assert resumed.rate == 0.003


def test_cosine_uses_the_absolute_step_on_resume():
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
    schedule = LearningRate(optimizer, ScheduleConfig("cosine", min_lr=0.002), 10, "min")
    schedule.resume(5, None)
    assert schedule.rate == pytest.approx(0.006)
    schedule.step(10)
    assert schedule.rate == 0.002


def test_pipeline_saves_recipe_and_plateau_survives_cli_resume(tmp_path, monkeypatch):
    # An unreachable threshold forces a deterministic decrease after the initial measurement.
    schedule = {"kind": "plateau", "factor": 0.5, "patience": 0, "threshold_mode": "abs", "threshold": 100}
    source = tmp_path / "recipe.json"
    run = tmp_path / "out"
    source.write_text(json.dumps({
        "run": str(run),
        "matchups": [{"matchup": "absolutions:absolutions", "teacher": "random"}],
        "record": {"games": 4, "workers": 0},
        "clone": {"net": {"width": 32, "layers": 1}, "epochs": 2, "workers": 0, "eval_games": 0,
                  "device": "cpu", "scheduler": schedule},
        "train": {"iterations": 2, "workers": 0, "games_in_flight": 2, "decisions_per_iteration": 60,
                  "ppo": {"epochs": 1, "learning_rate": 0.0008}, "device": "cpu", "scheduler": schedule,
                  "eval_every": 1, "eval_games": 1, "eval_opponents": ["random"],
                  "mix": {"self_play": 1, "snapshots": 0, "agents": {}}},
    }))
    monkeypatch.setattr(sys, "argv", ["train_end_to_end.py", "--config", str(source)])
    runpy.run_path(str(PRESET.parents[1] / "scripts/train_end_to_end.py"), run_name="__main__")
    restored = resolve(read_recipe(run / "config.json"), {}, pipeline=True)
    assert restored == resolve(read_recipe(source), {}, pipeline=True)
    assert json.loads((run / "clone/clone.jsonl").read_text().splitlines()[-1])["next_learning_rate"] == 0.0005
    with pytest.raises(SystemExit, match="Checkpoint already exists"):
        runpy.run_path(str(PRESET.parents[1] / "scripts/train_end_to_end.py"), run_name="__main__")
    monkeypatch.setattr(sys, "argv", ["train_ppo.py", "--resume", "--run", str(run / "ppo"), "--iterations", "3"])
    runpy.run_path(str(PRESET.parents[1] / "scripts/train_ppo.py"), run_name="__main__")
    records = [json.loads(line) for line in (run / "ppo/metrics.jsonl").read_text().splitlines()]
    assert [r["learning_rate"] for r in records] == [0.0008, 0.0008, 0.0004]
    checkpoint = torch.load(run / "ppo/latest.pt", map_location="cpu", weights_only=False)
    assert checkpoint["scheduler"]["rate"] == checkpoint["optimizer"]["param_groups"][0]["lr"] == 0.0002


def test_plateau_metric_gives_each_matchup_equal_weight(tmp_path, monkeypatch):
    from ptcg_rl.rl import train as training
    from ptcg_rl.rl.board import Board
    from ptcg_rl.rl.matchups import Matchup

    rows = (Matchup("absolutions:absolutions", eval_opponents=("random", "greedy")),
            Matchup("flygon_ex:absolutions", eval_opponents=("random",)))
    config = training.TrainConfig(matchups=rows, eval_opponents=(), eval_games=3)
    results = iter([1, 2, 3])

    def evaluate(collectors, weights, opponent, seed, games, matchup):
        wins = next(results)
        return {"opponent": opponent, "matchup": ":".join(matchup), "games": games, "wins": wins, "win_rate": round(wins / games, 4)}

    monkeypatch.setattr(training, "evaluate_against", evaluate)
    board = Board(tmp_path)
    try:
        score = training._evaluate(tmp_path, None, torch.nn.Linear(1, 1), 1, config, board)
    finally:
        board.close()
    assert score == 0.75  # first matchup (1/3 + 2/3)/2, second 3/3
