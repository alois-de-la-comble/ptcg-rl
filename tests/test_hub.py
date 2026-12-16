"""Published models: the manifest, the files of a model, downloading, and playing one in the browser."""

import json
import shutil
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from ptcg_rl.agents import make_agent  # noqa: E402
from ptcg_rl.engine import observe  # noqa: E402
from ptcg_rl.rl import hub  # noqa: E402
from ptcg_rl.rl.hub import Manifest, ModelEntry, Side, problems  # noqa: E402
from ptcg_rl.rl.network import NetConfig, PolicyValueNet  # noqa: E402
from ptcg_rl.rl.policy import PolicyAgent  # noqa: E402
from ptcg_rl.web import Session  # noqa: E402
from ptcg_rl.web.server import options  # noqa: E402

SMALL = NetConfig(width=32, layers=1, heads=2)
MIRROR = (Side("absolutions", "absolutions"),)


@pytest.fixture
def published(tmp_path, monkeypatch):
    """A model exported to a temporary models/ folder and listed in a temporary manifest."""
    net = PolicyValueNet(SMALL).eval()
    entry = hub.save(net.checkpoint(), tmp_path / "models" / "tiny", ModelEntry("tiny", MIRROR, notes="test"))
    manifest = Manifest((entry,))
    manifest.write(tmp_path / "models.json")
    monkeypatch.setattr(hub, "MANIFEST", tmp_path / "models.json")
    monkeypatch.setattr(hub, "LOCAL_DIR", tmp_path / "models")
    return net, entry


def test_a_saved_model_loads_with_the_same_weights(published):
    net, _ = published
    loaded = hub.load_net("tiny")
    for name, tensor in net.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor), name


def test_the_manifest_round_trips_and_lists_models_by_matchup(tmp_path):
    entry = ModelEntry("both", (Side("absolutions", "other"), Side("other", "absolutions")), "abc", (("model.json", "1"),), "n", "me", "me/m")
    manifest = Manifest((ModelEntry("mirror", MIRROR), entry))
    manifest.write(tmp_path / "m.json")
    read = Manifest.read(tmp_path / "m.json")
    assert read == manifest
    assert [e.id for e in read.models_for("absolutions", "absolutions")] == ["mirror"]
    assert [e.id for e in read.models_for("other", "absolutions")] == ["both"]
    assert read.models_for("other", "other") == []
    assert [e.id for e in read.with_entry(ModelEntry("mirror", MIRROR, notes="v2")).models] == ["both", "mirror"]
    with pytest.raises(ValueError, match="unknown model"):
        read.get("nope")


def test_a_side_parses_from_deck_colon_against():
    assert Side.parse("absolutions:gardevoir") == Side("absolutions", "gardevoir")
    with pytest.raises(ValueError):
        Side.parse("absolutions")


def test_a_model_is_downloaded_at_its_revision_and_checked(published, tmp_path, monkeypatch):
    _, entry = published
    entry = replace(entry, repo="someone/models", revision="abc123")
    shutil.move(tmp_path / "models" / "tiny", tmp_path / "hub")  # no local copy: it has to download
    calls = []

    def fake_download(repo, filename, revision):
        calls.append((repo, filename, revision))
        return str(tmp_path / "hub" / filename.removeprefix("tiny/"))

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    assert hub.fetch(entry) == tmp_path / "hub"
    assert calls == [("someone/models", "tiny/model.safetensors", "abc123"), ("someone/models", "tiny/model.json", "abc123")]

    (tmp_path / "hub" / "model.json").write_text("{}")  # changed on the Hub
    with pytest.raises(ValueError, match="don't match"):
        hub.fetch(entry)


def test_a_model_without_revision_needs_its_local_copy(published, tmp_path):
    _, entry = published
    shutil.rmtree(tmp_path / "models" / "tiny")
    with pytest.raises(ValueError, match="not uploaded"):
        hub.fetch(entry)


def test_a_published_model_is_an_agent(published):
    net, _ = published
    agent = make_agent("policy:model=tiny,sample=1")
    assert isinstance(agent, PolicyAgent) and agent.sample
    with pytest.raises(ValueError):
        make_agent("policy:model=tiny,checkpoint=x.pt")
    with pytest.raises(ValueError, match="unknown model"):
        make_agent("policy:model=nope")


def test_the_browser_plays_a_model_only_in_its_matchups(published, tmp_path):
    session = Session(3, 0, "policy:model=tiny")
    assert session.view()["players"][1]["label"] == "tiny"
    assert isinstance(session.agent, PolicyAgent)
    assert observe(session.game, 0)["decision"] is not None

    other = Manifest((replace(published[1], plays=(Side("absolutions", "gardevoir"),)),))
    other.write(tmp_path / "models.json")
    with pytest.raises(ValueError, match="doesn't play absolutions against absolutions"):
        Session(3, 0, "policy:model=tiny")


def test_the_page_options_list_decks_agents_and_models(published):
    listed = options()
    assert "absolutions" in listed["decks"]
    assert "random" in listed["agents"] and "policy" not in listed["agents"]
    assert listed["models"] == [{"id": "tiny", "author": "", "notes": "test", "plays": [{"deck": "absolutions", "against": "absolutions"}]}]


def test_the_model_files_carry_their_matchups(published, tmp_path):
    metadata = json.loads((tmp_path / "models" / "tiny" / "model.json").read_text())
    assert metadata["plays"] == [{"deck": "absolutions", "against": "absolutions"}] and metadata["format"] == 1


def test_the_manifest_is_checked_before_a_model_is_shared(published):
    _, entry = published
    assert problems(Manifest((entry,))) == ["tiny: not uploaded (no repo or no revision): export it with --upload"]
    uploaded = replace(entry, repo="someone/models", revision="abc")
    assert problems(Manifest((uploaded,))) == []
    broken = replace(uploaded, id="Tiny Model", sha256=(), plays=(Side("absolutions", "nodeck"),))
    each = [
        "Tiny Model: an id is lower case letters, digits, '.', '_' and '-'",
        "Tiny Model: needs the sha256 of model.safetensors and model.json",
        "Tiny Model: no deck list data/decks/nodeck.json",
    ]
    assert problems(Manifest((broken, broken))) == ["Tiny Model: listed twice"] + each * 2

def test_every_shared_model_can_load():
    """A pull request that adds a model to data/models.json must keep this test green."""
    assert problems(Manifest.read(hub.MANIFEST)) == []
