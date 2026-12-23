"""Exercise the release lifecycle without GitHub credentials or a real tag."""

import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import Mock, call

import pytest

spec = importlib.util.spec_from_file_location("release_play", Path(__file__).parents[1] / "scripts/release_play.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def version(number, *, draft=False):
    return {
        "id": number,
        "tag_name": f"v{number}",
        "draft": draft,
        "body": f"<!-- ptcg-play run={number} -->\nInstructions",
        "author": {"login": "github-actions[bot]"},
        "assets": [{"name": name, "state": "uploaded", "size": 100} for name in release.TARGETS.values()],
        "html_url": "https://example.org/release",
    }


@pytest.fixture
def api(monkeypatch):
    client = Mock()
    monkeypatch.setattr(release, "api", client)
    monkeypatch.setattr(release, "subprocess", Mock(check_output=Mock(return_value="commit\n")))
    return client


def test_prepare_creates_a_marked_draft_and_keeps_the_live_release(api):
    api.side_effect = [[version(1), version(2, draft=True)], None, {"id": 3}]
    assert release.prepare("v3", 3) == 3
    assert api.call_args_list[1] == call("DELETE", "releases/2")
    assert api.call_args.args == ("POST", "releases")
    assert api.call_args.kwargs["draft"] is True
    assert api.call_args.kwargs["body"].startswith("<!-- ptcg-play run=3 -->")


def test_publish_before_retiring_only_our_previous_release(api):
    manual = version(1) | {"author": {"login": "human"}}
    other_workflow = version(2) | {"body": None}
    api.side_effect = [
        version(4, draft=True), {"sha": "commit"}, version(4),
        [manual, other_workflow, version(3), version(4)], None,
    ]
    release.finish("v4", 4, 4, True)
    assert api.call_args_list == [
        call("GET", "releases/4"),
        call("GET", "commits/refs%2Ftags%2Fv4"),
        call("PATCH", "releases/4", draft=False, make_latest="true"),
        call("GET", "releases?per_page=100", paginate=True),
        call("DELETE", "releases/3"),
    ]


def test_failed_build_discards_only_its_draft(api):
    api.side_effect = [version(2, draft=True), None]
    release.finish("v2", 2, 2, False)
    assert api.call_args_list == [call("GET", "releases/2"), call("DELETE", "releases/2")]


def test_partial_upload_cannot_go_live(api):
    draft = version(2, draft=True)
    draft["assets"][0]["state"] = "starter"
    api.side_effect = [draft, None]
    with pytest.raises(RuntimeError, match="Incomplete"):
        release.finish("v2", 2, 2, True)
    assert api.call_args_list == [call("GET", "releases/2"), call("DELETE", "releases/2")]


def test_publication_error_never_deletes_the_previous_version(api):
    api.side_effect = [version(2, draft=True), {"sha": "commit"}, RuntimeError("publish failed")]
    with pytest.raises(RuntimeError, match="publish failed"):
        release.finish("v2", 2, 2, True)
    assert [c.args[0] for c in api.call_args_list] == ["GET", "GET", "PATCH"]


def test_retry_of_an_older_tag_can_only_finish_cleanup(api):
    api.side_effect = [[version(1), version(3)], None]
    assert release.prepare("v2", 2) is None
    assert api.call_args_list == [call("GET", "releases?per_page=100", paginate=True), call("DELETE", "releases/1")]


def test_cancel_after_mac_upload_leaves_the_live_release_alone(api):
    api.return_value = version(2)
    release.finish("v2", 2, 2, False)
    api.assert_called_once_with("GET", "releases/2")


def test_changed_tag_prevents_publication(api):
    api.side_effect = [version(2, draft=True), {"sha": "another commit"}]
    with pytest.raises(RuntimeError, match="commit differ"):
        release.finish("v2", 2, 2, True)
    assert [c.args[0] for c in api.call_args_list] == ["GET", "GET"]


@pytest.mark.parametrize("valid", [True, False])
def test_mac_upload_verifies_the_digest_before_publishing(api, monkeypatch, tmp_path, valid):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/project")
    archive = Path("dist/ptcg-play-macos-arm64.tar.gz")
    archive.parent.mkdir()
    archive.write_bytes(b"test archive")
    draft = version(2, draft=True)
    draft["assets"] = [a | {"uploader": draft["author"]} for a in draft["assets"] if a["name"] != archive.name]
    complete = version(2, draft=True)
    mac = next(a for a in complete["assets"] if a["name"] == archive.name)
    mac["digest"] = "sha256:" + hashlib.sha256(archive.read_bytes()).hexdigest() if valid else "wrong"
    api.side_effect = [
        {"sha": "commit"}, [draft], complete, complete, {"sha": "commit"}, version(2), [version(2)]
    ]
    if valid:
        release.upload_macos("v2")
        assert call("PATCH", "releases/2", draft=False, make_latest="true") in api.call_args_list
    else:
        with pytest.raises(RuntimeError, match="digest"):
            release.upload_macos("v2")
        assert all(c.args[0] == "GET" for c in api.call_args_list)
