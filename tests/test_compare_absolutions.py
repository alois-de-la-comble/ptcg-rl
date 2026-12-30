"""Selection of completed PPO checkpoints and paired comparison against V1."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402

script = runpy.run_path(str(Path(__file__).parents[1] / "scripts/compare_absolutions.py"))
select = script["select_checkpoints"]


def test_window_uses_completed_duels_regardless_of_promotion(tmp_path):
    rows = [
        {"iteration": 50, "champion_score": 0.6, "champion_promoted": True},
        {"iteration": 100, "champion_score": 0.0, "champion_promoted": False},
        {"iteration": 100, "champion_score": 0.0, "champion_promoted": False},
        {"iteration": 120},
        {"iteration": 121},
        {"iteration": 137, "champion_score": 0.7},  # final evaluation off cadence
    ]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"iter')
    for i in [50, 100, 120, 137, 140]:
        (tmp_path / f"iteration_{i:06d}.pt").touch()
    assert [i for i, _ in select(tmp_path, 2)] == [100, 137]
    assert [i for i, _ in select(tmp_path, 2, all_saves=True)] == [120, 137]
    with pytest.raises(ValueError, match="Only 3"):
        select(tmp_path, 4)
    with pytest.raises(ValueError, match="positive"):
        select(tmp_path, 0)
    (tmp_path / "iteration_000100.pt").unlink()
    with pytest.raises(ValueError, match="iteration_000100.pt"):
        select(tmp_path, 2)


def test_shared_deals_are_the_sampling_unit():
    summarize = script["summarize_window"]
    scores = [0.75, 1.0]
    single = summarize([scores])
    repeated = summarize([scores] * 10)
    assert repeated["games"] == 40
    assert repeated["score"] == 0.875
    assert repeated["paired_95pct_interval"] == single["paired_95pct_interval"]
    assert repeated["checkpoint_score_std"] == 0
    opposite = summarize([scores, [0.25, 0.0]])
    assert opposite["paired_95pct_interval"] == [0.5, 0.5]
    assert opposite["checkpoint_score_min"] == 0.125
    assert opposite["checkpoint_score_max"] == 0.875
    assert opposite["checkpoint_score_std"] == pytest.approx(0.375 * 2**0.5)


def test_cli_reuses_seeds_and_orders_results_by_deal(tmp_path, monkeypatch, capsys):
    net = PolicyValueNet(NetConfig(width=32, layers=1, heads=2))
    checkpoints = range(50, 551, 50)
    with (tmp_path / "metrics.jsonl").open("w") as log:
        for i in checkpoints:
            print(json.dumps({"iteration": i, "champion_score": 0.5}), file=log)
            torch.save(net.checkpoint(), tmp_path / f"iteration_{i:06d}.pt")
    main = script["main"]
    monkeypatch.setitem(main.__globals__, "load_net", lambda _: net)
    run = Mock(side_effect=[[[(8, 1, 1), (7, -1, -1)]], [[(7, 1, 1), (8, -1, -1)]]] * 5)
    monkeypatch.setattr(script["Collectors"], "run", run)
    monkeypatch.setattr(sys, "argv", ["compare", "--run", str(tmp_path), "--deals", "2",
                                     "--workers", "0", "--first-seed", "7"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert [r["iteration"] for r in report["checkpoints"]] == list(checkpoints)[1:]
    assert report["games"] == 40
    assert report["paired_95pct_interval"] == [0.5, 0.5]
    assert [(call.args[0].first_seed, call.args[0].deals) for call in run.call_args_list] == [(7, 2)] * 10
    run.side_effect = None
    run.return_value = [[(7, 1, 1), (7, -1, -1)]]
    with pytest.raises(RuntimeError, match="mismatched"):
        main()


def test_live_window_survives_pruning_during_reference_loading(tmp_path, monkeypatch, capsys):
    net = PolicyValueNet(NetConfig(width=32, layers=1, heads=2))
    path = tmp_path / "iteration_000050.pt"
    torch.save(net.checkpoint(), path)
    (tmp_path / "metrics.jsonl").write_text('{"iteration":50,"champion_score":0.5}\n')

    def load_reference(_):
        path.unlink()
        return net

    main = script["main"]
    monkeypatch.setitem(main.__globals__, "load_net", load_reference)
    monkeypatch.setattr(script["Collectors"], "run", Mock(return_value=[[(7, 1, 1), (8, -1, -1)]]))
    monkeypatch.setattr(sys, "argv", ["compare", "--run", str(tmp_path), "--last", "1",
                                     "--deals", "2", "--workers", "0", "--first-seed", "7"])
    main()
    assert json.loads(capsys.readouterr().out)["checkpoints"][0]["candidate"] == str(path)
