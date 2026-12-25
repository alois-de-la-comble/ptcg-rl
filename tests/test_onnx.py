"""Run with uv run --group export pytest tests/test_onnx.py. No network access."""

import copy
import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from ptcg_rl.agents import make_agent  # noqa: E402
from ptcg_rl.engine import Game, observe  # noqa: E402
from ptcg_rl.rl import hub  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402
from ptcg_rl.rl.onnx_policy import OnnxAgent  # noqa: E402
from ptcg_rl.rl.policy import PolicyAgent  # noqa: E402
from ptcg_rl.web import Session  # noqa: E402
from scripts import build_play, export_model  # noqa: E402


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    root = tmp_path_factory.mktemp("onnx")
    net = PolicyValueNet(NetConfig(width=32, layers=1, heads=2)).eval()
    path = root / "latest.pt"
    torch.save(net.checkpoint() | {"iteration": 17}, path)
    api = Mock()
    api.upload_folder.return_value.oid = "pinned"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("huggingface_hub.HfApi", lambda: api)
        patch.setattr(hub, "MANIFEST", root / "models.json")
        patch.setattr(export_model, "LOCAL_DIR", root / "models")
        patch.setattr(sys, "argv", [
            "export_model.py", str(path), "--id", "tiny", "--plays", "absolutions:absolutions",
            "--upload", "--repo", "me/models", "--author", "me",
        ])
        export_model.main()
        entry = hub.Manifest.read().get("tiny")
    assert b"pkg.torch.onnx.stack_trace" not in (root / "models/tiny" / hub.GRAPH).read_bytes()
    assert set(api.upload_folder.call_args.kwargs["allow_patterns"]) == {*hub.FILES, hub.GRAPH}
    assert entry.revision == "pinned" and not hub.problems(hub.Manifest((entry,)))
    return root, entry


@pytest.fixture
def model(published, monkeypatch):
    root, entry = published
    monkeypatch.setattr(hub, "LOCAL_DIR", root / "models")
    monkeypatch.setattr(hub, "MANIFEST", root / "models.json")
    return root, entry


def test_new_export_uses_verified_graph_and_source_keeps_pytorch(model, tmp_path, monkeypatch):
    root, entry = model
    assert isinstance(make_agent("policy:model=tiny"), PolicyAgent)
    local = Session(42, 0, f"policy:checkpoint={root / 'latest.pt'}")
    assert isinstance(local.agent, PolicyAgent)
    monkeypatch.setattr(build_play, "export_graph", Mock(side_effect=AssertionError("unexpected conversion")))
    staged = build_play.stage_model(entry, tmp_path)
    assert staged.sha256 == ((hub.GRAPH, dict(entry.sha256)[hub.GRAPH]),)
    assert [p.name for p in (tmp_path / "models/tiny").iterdir()] == [hub.GRAPH]

    hub.Manifest((staged,)).write(tmp_path / "models.json")
    monkeypatch.setattr(hub, "LOCAL_DIR", tmp_path / "models")
    monkeypatch.setattr(hub, "MANIFEST", tmp_path / "models.json")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    with pytest.raises(ValueError, match="source version"):
        make_agent("policy:checkpoint=local.pt")
    game = Session(42, 0, "policy:model=tiny")
    assert isinstance(game.agent, OnnxAgent)
    game.play(0)
    assert game.undo()
    (tmp_path / "models/tiny/model.onnx").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="damaged"):
        make_agent("policy:model=tiny")


def test_decisions_assessments_and_rng_rewind(model):
    torch_agent = make_agent("policy:model=tiny")
    agent = OnnxAgent("tiny", sample=False, temperature=1.0)
    game = Game(seed=42)
    for _ in range(20):
        obs = observe(game, game.pending.player)
        probs, value = agent.assess(obs)
        expected, expected_value = torch_agent.assess(obs)
        assert probs == pytest.approx(expected, abs=1e-4)
        assert value == pytest.approx(expected_value, abs=1e-4)
        choice = agent.choose(obs)
        assert choice == torch_agent.choose(obs) or expected[choice] == pytest.approx(max(expected), abs=1e-4)
        game.step(0)
    agent.sample = True
    agent.start_game(1, 42)
    agent.choose(obs)
    snapshot = copy.deepcopy(agent)
    assert snapshot.session is agent.session and snapshot.generator is not agent.generator
    assert [agent.choose(obs) for _ in range(10)] == [snapshot.choose(obs) for _ in range(10)]


def test_legacy_model_is_converted_without_mutating_the_manifest(model, tmp_path):
    _, entry = model
    legacy = replace(entry, sha256=tuple(pair for pair in entry.sha256 if pair[0] != hub.GRAPH))
    staged = build_play.stage_model(legacy, tmp_path)
    assert staged.sha256 == ((hub.GRAPH, hub.sha256(tmp_path / "models/tiny/model.onnx")),)
    assert hub.Manifest.read().get("tiny") == entry


def test_vocab_growth_regenerates_graph(model, tmp_path, monkeypatch):
    _, entry = model
    monkeypatch.setattr(build_play, "current_vocab", lambda: {})
    export = Mock(side_effect=lambda net, path: path.write_bytes(b"adapted"))
    monkeypatch.setattr(build_play, "export_graph", export)
    build_play.stage_model(entry, tmp_path)
    export.assert_called_once()


def test_damaged_graph_is_rejected_during_build(model, tmp_path):
    _, entry = model
    bad = replace(entry, revision=None, sha256=tuple((name, "bad" if name == hub.GRAPH else digest)
                                                      for name, digest in entry.sha256))
    with pytest.raises(ValueError, match="doesn't hold its files"):
        build_play.stage_model(bad, tmp_path)
