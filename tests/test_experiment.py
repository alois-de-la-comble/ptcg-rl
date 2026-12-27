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


def test_pipeline_saves_recipe_and_plateau_survives_cli_resume(tmp_path, monkeypatch, capsys):
    # An unreachable threshold forces a deterministic decrease after the initial measurement.
    schedule = {"kind": "plateau", "factor": 0.5, "patience": 0, "threshold_mode": "abs", "threshold": 100}
    source = tmp_path / "recipe.json"
    run = tmp_path / "out"
    source.write_text(json.dumps({
        "run": str(run),
        "matchups": [{"matchup": "absolutions:absolutions", "teacher": "random"}],
        "record": {"games": 4, "shard_games": 3, "workers": 0},
        "clone": {"net": {"width": 32, "layers": 1}, "epochs": 2, "workers": 0, "eval_games": 0,
                  "device": "cpu", "scheduler": schedule},
        "train": {"iterations": 2, "workers": 0, "games_in_flight": 2, "decisions_per_iteration": 60,
                  "ppo": {"epochs": 1, "learning_rate": 0.0008}, "device": "cpu", "scheduler": schedule,
                  "eval_every": 1, "eval_games": 1, "eval_opponents": ["random"],
                  "mix": {"self_play": 1, "snapshots": 0, "agents": {}}},
    }))
    monkeypatch.setattr(sys, "argv", ["train_end_to_end.py", "--config", str(source)])
    runpy.run_path(str(PRESET.parents[1] / "scripts/train_end_to_end.py"), run_name="__main__")
    assert "4 games in 2 shards (up to 3 games per shard)" in capsys.readouterr().out
    assert len(list((run / "games").glob("shard_*.npz"))) == 2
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


@pytest.mark.parametrize("priority", [False, True])
@pytest.mark.parametrize("fast", [False, True])
def test_greedy_teacher_switches_apply_only_to_collection(priority, fast, tmp_path):
    from ptcg_rl.rl.matchups import load_matchups
    from ptcg_rl.rl.mirrors import plan_mirrors

    settings = {"priority_discards": priority, "fast_mentor_discard": fast}
    suffix = "".join(f",{name}=1" for name, enabled in settings.items() if enabled)
    raw = read_recipe(PRESET) | {"greedy_teacher": settings}
    exp = resolve(raw, {}, pipeline=True)
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(raw))
    assert load_matchups(path) == exp.record.matchups
    assert all(row.teacher == row.opponent == f"greedy:plan_depth=1{suffix}" for row in exp.record.matchups)
    assert exp.train.eval_opponents == ("champion",) and exp.clone.eval_games == 0
    assert exp.train.mix.agents == {}
    saved = resolve(json.loads(json.dumps(exp.to_dict())), {}, pipeline=True)
    assert saved.record.matchups == exp.record.matchups

    plan = plan_mirrors(read_recipe(PRESET.with_name("mirrors.json")) | {"greedy_teacher": settings})
    assert plan.teachers["flygon_ex"].record.matchups[0].teacher == f"greedy:plan_depth=0{suffix}"
    assert plan.distill.record.matchups[0].teacher == "policy:model=alois-destiny-mirror-v1"
    assert all(row.teacher.startswith("policy:") for row in plan.distill.record.matchups)
    # Plans saved before greedy_eval existed must keep the same identity when it is off.
    assert "greedy_eval" not in plan.settings()["student"]["train"]


def test_greedy_teacher_defaults_respect_explicit_specs_and_single_teacher():
    settings = {"priority_discards": True, "fast_mentor_discard": True}
    exp = resolve({"greedy_teacher": settings, "record": {"teacher": "greedy"}}, {})
    assert exp.record.teacher == "greedy:priority_discards=1,fast_mentor_discard=1"
    exp = resolve({"greedy_teacher": settings, "matchups": [
        {"matchup": "absolutions:flygon_ex", "teacher": "greedy:fast_mentor_discard=0", "opponent": "greedy"},
        {"matchup": "flygon_ex:flygon_ex", "teacher": "random"},
    ]}, {})
    cross, mirror = exp.record.matchups
    assert cross.teacher == "greedy:fast_mentor_discard=0,priority_discards=1"
    assert cross.opponent == "greedy"
    assert mirror.teacher == mirror.opponent == "random"


@pytest.mark.parametrize("bad", [None, {"priority_discards": 1}, {"fast_mentor_discard": 1}, {"priority_discards": "false"}, {"typo": False}])
def test_greedy_teacher_requires_known_boolean_settings(bad):
    with pytest.raises(ValueError, match="greedy_teacher"):
        resolve({"greedy_teacher": bad}, {})


def test_ppo_greedy_eval_applies_to_default_and_per_row_opponents_only(tmp_path, monkeypatch):
    from ptcg_rl.rl import train as training
    from ptcg_rl.rl.board import Board

    raw = read_recipe(PRESET)
    raw["train"]["eval_opponents"] = ["greedy:plan_depth=0"]
    raw["matchups"][0]["eval_opponents"] = ["random", "greedy:priority_discards=0"]
    raw["matchups"][1]["eval_opponents"] = []
    raw["train"]["greedy_eval"] = {"priority_discards": True, "fast_mentor_discard": True}
    exp = resolve(raw, {}, pipeline=True)
    assert exp.record.matchups[0].teacher == "greedy:plan_depth=1"
    assert exp.train.mix.agents == {}
    assert exp.clone.matchups[0].eval_opponents == ("random", "greedy:priority_discards=0")
    assert exp.clone.eval_opponents == ("greedy:plan_depth=0",)
    calls = []

    def evaluate(collectors, weights, opponent, seed, games, matchup):
        calls.append((matchup, opponent))
        return {"opponent": opponent, "matchup": ":".join(matchup), "games": games, "wins": games, "win_rate": 1.0}

    monkeypatch.setattr(training, "evaluate_against", evaluate)
    board = Board(tmp_path)
    try:
        training._evaluate(tmp_path, None, torch.nn.Linear(1, 1), 0, exp.train, board)
    finally:
        board.close()
    assert calls == [
        (("absolutions", "absolutions"), "random"),
        (("absolutions", "absolutions"), "greedy:priority_discards=0,fast_mentor_discard=1"),
        (("flygon_ex", "absolutions"), "greedy:plan_depth=0,priority_discards=1,fast_mentor_discard=1"),
        (("flygon_ex", "flygon_ex"), "greedy:plan_depth=0,priority_discards=1,fast_mentor_discard=1"),
    ]
    restored = resolve(json.loads(json.dumps(exp.to_dict())), {}, pipeline=True)
    assert restored.train.evaluation_rows() == exp.train.evaluation_rows()


def test_mirror_teacher_and_student_choose_independent_ppo_evaluations():
    from ptcg_rl.rl.mirrors import plan_mirrors

    raw = read_recipe(PRESET.with_name("mirrors.json"))
    raw["train"]["eval_opponents"] = raw["teacher"]["train"]["eval_opponents"] = ["greedy:plan_depth=0"]
    raw["teacher"]["train"]["greedy_eval"]["priority_discards"] = True
    raw["train"]["greedy_eval"]["fast_mentor_discard"] = True
    plan = plan_mirrors(raw)
    teacher = plan.teachers["flygon_ex"]
    assert teacher.record.matchups[0].teacher == "greedy:plan_depth=0"
    assert plan.settings()["student"]["train"]["greedy_eval"]["fast_mentor_discard"] is True
    assert teacher.train.evaluation_rows()[0].eval_opponents == ("greedy:plan_depth=0,priority_discards=1",)
    assert all(row.eval_opponents == ("greedy:plan_depth=0,fast_mentor_discard=1",) for row in plan.student.train.evaluation_rows())
    with pytest.raises(ValueError, match="greedy_eval.fast_mentor_discard"):
        resolve({"train": {"greedy_eval": {"fast_mentor_discard": 1}}}, {})


def test_fast_mentor_eval_override_and_mirror_plan_compatibility():
    from ptcg_rl.rl.mirrors import plan_mirrors

    raw = read_recipe(PRESET.with_name("mirrors.json"))
    raw["train"]["eval_opponents"] = ["greedy", "greedy:fast_mentor_discard=0"]
    raw["train"]["greedy_eval"] = {"fast_mentor_discard": True}
    plan = plan_mirrors(raw)
    assert all(row.eval_opponents == ("greedy:fast_mentor_discard=1", "greedy:fast_mentor_discard=0")
               for row in plan.student.train.evaluation_rows())
    assert plan.settings()["student"]["train"]["greedy_eval"]["fast_mentor_discard"] is True
    raw["train"]["greedy_eval"] = {"priority_discards": True}
    assert "fast_mentor_discard" not in plan_mirrors(raw).settings()["student"]["train"]["greedy_eval"]


def test_absolutions_clone_experiments_isolate_teacher_depth_and_game_count():
    reference = None
    outputs = set()
    for depth, games in [(0, 10000), (0, 5000), (1, 10000)]:
        name = f"d{depth}-{games // 1000}k"
        raw = read_recipe(PRESET.parent / "absolutions-clone" / f"{name}.json")
        exp = resolve(raw, {}, pipeline=True)
        assert exp.run == f"runs/absolutions-clone/{name}"
        assert exp.record.games == games
        assert exp.record.data_dir == exp.clone.data_dir
        assert exp.train.init == f"{exp.clone.run_dir}/latest.pt"
        outputs.update([exp.record.data_dir, exp.clone.run_dir, exp.train.run_dir])
        row, = exp.record.matchups
        assert row.matchup == "absolutions:absolutions"
        assert row.teacher == row.opponent == f"greedy:plan_depth={depth},priority_discards=1,fast_mentor_discard=1"
        assert exp.record.shard_games == 100
        assert exp.clone.epochs == 8 and exp.clone.eval_games == 0
        assert exp.train.iterations == 5450
        assert exp.train.mix.self_play == 0.8 and exp.train.mix.snapshots == 0.2
        assert not exp.train.mix.agents
        assert exp.train.scheduler.kind == "plateau" and exp.train.scheduler.patience == 12
        assert exp.train.champion_threshold == 0.54
        assert (exp.train.eval_every, exp.train.eval_games) == (50, 400)
        assert exp.train.champion_matchups() == [("absolutions", "absolutions")]
        # Align the three intended differences and check every other resolved setting.
        raw["record"]["games"] = 10000
        raw["matchups"][0]["teacher"] = "greedy:plan_depth=0"
        normalized = resolve(raw, {"run": "runs/control"}, pipeline=True).to_dict()
        if reference is None:
            reference = normalized
        assert normalized == reference
    assert len(outputs) == 9
