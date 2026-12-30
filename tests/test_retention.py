"""Storage policy, resume, and offline cleanup against disposable experiment directories."""

import json
import runpy
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.rl.cli import parse_cli  # noqa: E402
from ptcg_rl.rl.clone import RecordConfig, load_dataset, record_teacher_games  # noqa: E402
from ptcg_rl.rl.experiment import resolve  # noqa: E402
from ptcg_rl.rl.network import NetConfig  # noqa: E402
from ptcg_rl.rl.ppo import PPOConfig  # noqa: E402
from ptcg_rl.rl.train import TrainConfig, train  # noqa: E402
from ptcg_rl.rl.workers import OpponentMix  # noqa: E402

SCRIPTS = Path(__file__).parents[1] / "scripts"
cleanup = runpy.run_path(str(SCRIPTS / "cleanup_runs.py"))["main"]


def numbers(run):
    return sorted(int(p.stem.split("_")[1]) for p in run.glob("iteration_*.pt") if not p.is_symlink())


def test_settings_and_validation(tmp_path):
    defaults = resolve({}, {})
    assert defaults.record.compress and defaults.train.keep_last_evaluations == 10
    args = ["--config", str(SCRIPTS.parent / "configs/absolutions-flygon.json"), "--no-record-compress",
            "--train-keep-last-evaluations", "all", "--train-keep-promotions", "--train-keep-iteration", "3"]
    plan, _ = parse_cli("train_end_to_end", "", args)
    assert not plan.record.compress and plan.train.keep_last_evaluations is None
    assert plan.train.keep_promotions and plan.train.keep_iterations == (3,)
    assert resolve(json.loads(json.dumps(plan.to_dict())), {}, pipeline=True) == plan
    for bad in [{"keep_last_evaluations": -1}, {"keep_iterations": [True]}, {"keep_iterations": [0]}]:
        with pytest.raises(ValueError, match="keep_"):
            resolve({"train": bad}, {})
    with pytest.raises(SystemExit):
        cleanup([str(tmp_path), "--keep-last-evaluations", "-1", "--apply"])


def test_train_retention_and_resume(tmp_path):
    torch.set_num_threads(1)
    cfg = TrainConfig(
        run_dir=str(tmp_path), iterations=5, workers=0, device="cpu", net=NetConfig(width=32, layers=1),
        ppo=PPOConfig(epochs=1), mix=OpponentMix(1.0, 0.0, {}), games_in_flight=2, decisions_per_iteration=32,
        checkpoint_every=1, snapshot_every=1, eval_every=2, eval_games=2, eval_opponents=("champion",),
        keep_last_evaluations=2, keep_iterations=(1,),
    )
    train(cfg)
    assert numbers(tmp_path) == [1, 4, 5]
    assert (tmp_path / "champion.pt").exists()
    latest = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert latest["iteration"] == 5 and len(latest["snapshots"]) == 5 and latest["optimizer"]["state"]
    plan, _ = parse_cli("train_ppo", "", ["--run", str(tmp_path), "--resume", "--iterations", "6"])
    assert plan.train.keep_iterations == (1,) and plan.train.keep_last_evaluations == 2
    train(plan.train, resume=True)
    assert numbers(tmp_path) == [1, 5, 6]
    cfg.keep_last_evaluations, cfg.iterations = 0, 7
    train(cfg, resume=True)
    assert numbers(tmp_path) == [1]
    assert torch.load(tmp_path / "latest.pt", weights_only=True)["iteration"] == 7
    cfg.keep_last_evaluations, cfg.iterations = None, 10
    train(cfg, resume=True)
    assert numbers(tmp_path) == [1, 8, 9, 10]


def test_promotions_and_legacy_history(tmp_path, monkeypatch):
    from ptcg_rl.rl.champion import Champion

    def challenge(self, run, collectors, board, weights, iteration, *args):
        if iteration == 1:
            self.iteration, self.weights = iteration, weights
        return {"champion_promoted": iteration == 1, "champion_score": 0.6 if iteration == 1 else 0.4}

    monkeypatch.setattr(Champion, "challenge", challenge)
    cfg = TrainConfig(
        run_dir=str(tmp_path), workers=0, device="cpu", net=NetConfig(width=32, layers=1), iterations=3,
        ppo=PPOConfig(epochs=1), mix=OpponentMix(1.0, 0.0, {}), games_in_flight=2, decisions_per_iteration=32,
        eval_every=1, eval_games=2, eval_opponents=("champion",), keep_last_evaluations=1, keep_promotions=True,
    )
    train(cfg)
    assert numbers(tmp_path) == [1, 3]
    log = tmp_path / "metrics.jsonl"
    log.write_text(log.read_text().replace('"evaluation_checkpoint"', '"legacy"'))
    cfg.iterations = 4
    train(cfg, resume=True)
    assert numbers(tmp_path) == [1, 3, 4]  # resume never prunes unmarked legacy files
    cleanup([str(tmp_path), "--apply"])
    assert numbers(tmp_path) == [1, 4]  # stored policy includes promoted checkpoints


def test_cleanup_uses_logged_evaluations_and_ignores_unrelated_files(tmp_path, capsys):
    run = tmp_path / "nested/ppo"
    run.mkdir(parents=True)
    torch.save({"iteration": 9, "state": {"w": torch.ones(1)}}, run / "latest.pt")
    rows = [{"iteration": i} for i in range(1, 11)]
    rows[0]["champion_promoted"] = True
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "evaluations.jsonl").write_text("".join(json.dumps({"iteration": i}) + "\n" for i in [1, 4, 7, 7, 9]))
    for i in [1, 2, 4, 6, 7, 8, 9, 10, 11]:
        (run / f"iteration_{i:06d}.pt").write_bytes(b"model")
    for name in ["champion.pt", "iteration_001.pt.bak", "iteration_000007.tmp", "events.out", "config.json"]:
        (run / name).write_bytes(b"untouched")
    (run / "iteration_000003.pt").symlink_to(run / "champion.pt")
    before = {p: p.read_bytes() for p in run.iterdir()}
    args = [str(tmp_path), "--keep-last-evaluations", "2", "--keep-promotions", "--keep-iteration", "2"]
    cleanup(args)
    assert "Preview only" in capsys.readouterr().out
    assert before == {p: p.read_bytes() for p in run.iterdir()}
    cleanup(args + ["--apply"])
    assert numbers(run) == [1, 2, 7, 9, 10, 11]
    assert all(p.read_bytes() == before[p] for p in run.iterdir())
    assert (run / "iteration_000003.pt").is_symlink()
    cleanup(args + ["--apply"])
    assert "Reclaimed: 0.00 MiB" in capsys.readouterr().out


def test_shard_round_trip_and_idempotence(tmp_path):
    config = RecordConfig(data_dir=str(tmp_path), teacher="random", games=2, workers=0, shard_games=1, compress=False)
    record_teacher_games(config)
    first, second = sorted(tmp_path.glob("*.npz"))
    with ZipFile(first) as src:
        assert all(m.compress_type == ZIP_STORED for m in src.infolist())
    config.games, config.compress = 3, True
    record_teacher_games(config)
    third = tmp_path / "shard_00002.npz"
    with ZipFile(third) as src:
        assert all(m.compress_type == ZIP_DEFLATED for m in src.infolist())
    before = {p: p.read_bytes() for p in [first, second, third]}
    dataset = load_dataset(str(tmp_path))
    tmp = tmp_path / "shard_00003.tmp.npz"
    tmp.write_bytes(b"partial")
    cleanup([str(tmp_path)])
    assert all(p.read_bytes() == data for p, data in before.items())
    cleanup([str(tmp_path), "--apply"])
    assert first.stat().st_size < len(before[first]) and second.stat().st_size < len(before[second])
    assert third.read_bytes() == before[third] and tmp.read_bytes() == b"partial"
    assert np.array_equal(load_dataset(str(tmp_path)).data.actions, dataset.data.actions)
    stamps = [p.stat().st_mtime_ns for p in before]
    cleanup([str(tmp_path), "--apply"])
    assert stamps == [p.stat().st_mtime_ns for p in before]


def test_unreadable_files_never_replace_originals(tmp_path):
    for name in ("latest.pt", "metrics.jsonl", "iteration_000001.pt", "shard_00000.npz"):
        (tmp_path / name).write_bytes(b"broken")
    (tmp_path / "record.json").write_text("{}")
    with pytest.raises(SystemExit):
        cleanup([str(tmp_path), "--apply"])
    assert (tmp_path / "iteration_000001.pt").exists()
    (tmp_path / "metrics.jsonl").unlink()
    with pytest.raises(SystemExit):
        cleanup([str(tmp_path), "--apply"])
    assert (tmp_path / "shard_00000.npz").read_bytes() == b"broken"
