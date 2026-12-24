"""Portable game updates, without publishing anything or making external requests."""

import hashlib
import io
import json
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest

from ptcg_rl import play_updates as updates
from ptcg_rl.web import Session, serve

CURRENT = updates.Build(12, "v9", "ptcg-play-linux-arm64.tar.gz")
NEXT = replace(CURRENT, run=13, tag="alpha/test")


def stamp(folder, build):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "release.json").write_text(json.dumps(asdict(build)))


def test_only_tagged_official_builds_are_stamped(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_NUMBER", str(CURRENT.run))
    monkeypatch.setenv("GITHUB_REF_NAME", CURRENT.tag)
    for repo, ref in [("someone/fork", "tag"), (updates.REPOSITORY, "branch"), (updates.REPOSITORY, "tag")]:
        monkeypatch.setenv("GITHUB_REPOSITORY", repo)
        monkeypatch.setenv("GITHUB_REF_TYPE", ref)
        updates.stamp_release(tmp_path, CURRENT.asset)
        expected = CURRENT if repo == updates.REPOSITORY and ref == "tag" else None
        assert updates.Build.read(tmp_path) == expected


def release(build=NEXT):
    bot = {"login": "github-actions[bot]"}
    return {
        "body": f"<!-- ptcg-play run={build.run} -->\nInstructions", "draft": False,
        "prerelease": False, "tag_name": build.tag, "author": bot,
        "assets": [{"name": build.asset, "uploader": bot, "id": 123, "state": "uploaded",
                    "size": 500, "digest": "sha256:" + "a" * 64}],
    }


def test_choose_by_run_and_target_even_for_non_numeric_tags(monkeypatch):
    wrong = release(replace(NEXT, run=14, asset="other.zip"))
    releases = [wrong, release(CURRENT), release(NEXT), release(replace(CURRENT, run=1))]
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(releases).encode()))
    assert updates.latest(CURRENT).build == NEXT
    assert updates.latest(NEXT) is None


@pytest.mark.parametrize("changes", [
    {"draft": True}, {"prerelease": True}, {"author": {"login": "human"}}, {"body": None},
    {"asset": {"digest": None}}, {"asset": {"size": 2**31}}, {"asset": {"state": "starter"}},
    {"asset": {"uploader": {"login": "human"}}},
])
def test_ignore_unverified_releases(monkeypatch, changes):
    item = release()
    if "asset" in changes:
        item["assets"][0].update(changes["asset"])
    else:
        item.update(changes)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps([item]).encode()))
    assert updates.latest(CURRENT) is None


def test_macos_owner_upload_and_draft_metadata(tmp_path, monkeypatch):
    from scripts.release_play import stamp_macos

    mac = replace(NEXT, asset=updates.MAC_ASSET)
    item = release(mac)
    item["assets"][0]["uploader"] = {"login": "alois-de-la-comble"}
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps([item]).encode()))
    assert updates.latest(replace(CURRENT, asset=mac.asset)).build == mac
    (tmp_path / "ptcg-play.app/Contents/Resources").mkdir(parents=True)
    file = tmp_path / mac.asset
    shutil.make_archive(str(tmp_path / "ptcg-play-macos-arm64"), "gztar", tmp_path, "ptcg-play.app")
    sign = Mock()
    monkeypatch.setattr("scripts.release_play.subprocess.run", sign)
    stamp_macos(file, mac.tag, mac.run)
    shutil.unpack_archive(file, tmp_path / "result", filter="data")
    assert updates.Build.read(tmp_path / "result/ptcg-play.app") == mac
    assert [call.args[0][:2] for call in sign.call_args_list] == [["codesign", "--force"], ["codesign", "--verify"]]


def test_finder_app_installs_and_activates_outside_the_original_bundle(tmp_path, monkeypatch):
    def app(parent, build):
        contents = parent / "ptcg-play.app/Contents"
        stamp(contents / "Resources", build)
        (contents / "Frameworks").mkdir()
        (contents / "MacOS").mkdir()
        binary = contents / "MacOS/ptcg-play"
        binary.write_bytes(b"test")
        binary.chmod(0o755)
        return binary

    original = app(tmp_path, replace(CURRENT, asset=updates.MAC_ASSET))
    new = replace(NEXT, asset=updates.MAC_ASSET)
    app(tmp_path / "source", new)
    shutil.make_archive(str(tmp_path / "new"), "gztar", tmp_path / "source", "ptcg-play.app")
    data = (tmp_path / "new.tar.gz").read_bytes()
    offer = updates.Download(new, 123, len(data), "sha256:" + hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(data))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(original))
    monkeypatch.setattr(updates.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(updates, "_launch", Mock(side_effect=SystemExit))
    root = tmp_path / "Library/Application Support/ptcg-play"
    assert updates.start().root == root
    updates.install(root, offer, lambda count: None)
    with pytest.raises(SystemExit):
        updates.start()
    bundle = root / updates.UPDATES / "run-13.app"
    binary = bundle / "Contents/MacOS/ptcg-play"
    updates._launch.assert_called_once_with(binary)
    monkeypatch.setattr(sys, "executable", str(binary))
    with updates.keep_in_use(updates.current_bundle()):
        assert updates.start().current == new
        assert updates.start().root == root
    assert not (tmp_path / "ptcg-play.app" / updates.UPDATES).exists()


def archive(tmp_path, build):
    folder = tmp_path / "source" / "ptcg-play"
    stamp(folder, build)
    (folder / "_internal").mkdir()
    binary = folder / updates.BINARY
    binary.write_bytes(b"test")
    binary.chmod(0o755)
    kind = "zip" if build.asset.endswith(".zip") else "gztar"
    filename = shutil.make_archive(str(tmp_path / "archive"), kind, folder.parent, folder.name)
    with open(filename, "rb") as file:
        data = file.read()
    return data, updates.Download(build, 123, len(data), "sha256:" + hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize("invalid", ["checksum", "short", "oversize", "version"])
def test_failed_download_never_becomes_launchable(tmp_path, monkeypatch, invalid):
    data, offer = archive(tmp_path, NEXT)
    if invalid == "checksum":
        offer = replace(offer, digest="sha256:" + "0" * 64)
    elif invalid == "short":
        data = data[:-1]
    elif invalid == "oversize":
        data += b"!"
    else:
        offer = replace(offer, build=CURRENT)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(data))
    with pytest.raises(ValueError):
        updates.install(tmp_path, offer, lambda count: None)
    assert not list((tmp_path / updates.UPDATES).iterdir())


@pytest.mark.parametrize("windows", [True, False])
def test_no_extraction_outside_staging(tmp_path, windows):
    file = tmp_path / "download"
    name = "ptcg-play/../../outside"
    if windows:
        with zipfile.ZipFile(file, "w") as source:
            source.writestr(name, "bad")
    else:
        with tarfile.open(file, "w:gz") as source:
            source.addfile(tarfile.TarInfo(name))
    with pytest.raises((ValueError, tarfile.FilterError)):
        updates._extract(file, tmp_path / "work", windows=windows)
    assert not (tmp_path / "outside").exists()


def test_download_is_opt_in_atomic_and_activated_on_restart(tmp_path, monkeypatch):
    stamp(tmp_path, CURRENT)
    data, offer = archive(tmp_path, NEXT)
    monkeypatch.setattr(updates, "latest", Mock(return_value=offer))
    release_download = threading.Event()

    def fetch(request, timeout):
        assert request.full_url == updates.RELEASES + "/assets/123"
        assert release_download.wait(timeout=5)
        return io.BytesIO(data)

    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / updates.BINARY))
    monkeypatch.setattr(sys, "argv", ["ptcg-play", "--port", "8001"])
    launch = Mock(side_effect=SystemExit)
    monkeypatch.setattr(updates, "_launch", launch)
    updater = updates.start()
    assert updater.status()["state"] == "checking"
    wait_for(updater, "available")
    assert not (tmp_path / updates.UPDATES).exists()
    assert updates.latest.call_count == 1
    with pytest.raises(ValueError):
        updater.status(99)
    assert updater.status(NEXT.run)["state"] == "downloading"
    with pytest.raises(ValueError):
        updater.status(NEXT.run)
    assert updates.start().current == CURRENT
    release_download.set()
    wait_for(updater, "ready")
    launch.assert_not_called()
    with pytest.raises(SystemExit):
        updates.start()
    binary = tmp_path / updates.UPDATES / "run-13" / updates.BINARY
    launch.assert_called_once_with(binary)
    monkeypatch.setattr(sys, "executable", str(binary))
    assert updates.start().root == tmp_path
    assert updates.start().current == NEXT
    monkeypatch.setattr(sys, "argv", ["ptcg-play", "--original"])
    assert updates.start() is None


def wait_for(updater, state):
    deadline = time.monotonic() + 5
    while updater.status()["state"] != state:
        assert time.monotonic() < deadline, updater.status()
        time.sleep(0.01)


def test_offline_check_is_cached_and_can_recover(tmp_path, monkeypatch):
    updater = updates.Updater(tmp_path, CURRENT)
    latest = Mock(side_effect=[OSError("offline"), None])
    monkeypatch.setattr(updates, "latest", latest)
    updater.status()
    wait_for(updater, "offline")
    assert latest.call_count == 1
    updater.next_check = 0
    wait_for(updater, "current")


def test_only_the_local_page_can_request_the_offered_update():
    with serve(Session(1, 0, "random"), port=0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        origin = f"http://127.0.0.1:{server.server_port}"
        url = origin + "/api/update"
        try:
            with urllib.request.urlopen(url) as response:
                assert json.load(response) == {"state": "disabled"}
            updater = server.updater = Mock()
            updater.status.return_value = {"state": "downloading"}
            headers = {"Content-Type": "application/json", "Origin": origin}
            for override in [{"Origin": "https://example.com"}, {"Host": "example.com"},
                             {"Content-Type": "text/plain"}]:
                with pytest.raises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(urllib.request.Request(url, b'{"run":13}', headers | override))
                assert error.value.code == 403
            updater.status.assert_not_called()
            with urllib.request.urlopen(urllib.request.Request(url, b'{"run":13}', headers)) as response:
                assert json.load(response)["state"] == "downloading"
            updater.status.assert_called_once_with(13)
        finally:
            server.shutdown()


def test_prune_preserves_original_active_newer_and_unrelated_folders(tmp_path):
    stamp(tmp_path, CURRENT)
    folders = tmp_path / updates.UPDATES
    old = folders / "run-12"
    stamp(old, CURRENT)
    stamp(folders / "run-13", NEXT)
    stamp(folders / "run-14", replace(NEXT, run=14))
    stamp(folders / "run-11", replace(CURRENT, run=11, asset="other.zip"))
    stamp(folders / "pending", CURRENT)
    updater = updates.Updater(tmp_path, NEXT)
    if sys.platform != "win32":
        with updates.keep_in_use(old):
            updater.prune()
            assert old.is_dir()
    updater.prune()
    assert updates.Build.read(tmp_path) == CURRENT
    assert {p.name for p in folders.iterdir()} == {"run-11", "run-13", "run-14", "pending"}


def test_zip_bundle_layout(tmp_path):
    data, _ = archive(tmp_path, replace(NEXT, asset="ptcg-play-windows-x86_64.zip"))
    file = tmp_path / "download"
    file.write_bytes(data)
    updates._extract(file, tmp_path / "work", windows=True)
    assert (tmp_path / "work/ptcg-play" / updates.BINARY).read_bytes() == b"test"


def test_download_can_retry_after_a_network_failure(tmp_path, monkeypatch):
    updater = updates.Updater(tmp_path, CURRENT)
    data, offer = archive(tmp_path, NEXT)
    monkeypatch.setattr(updates, "latest", lambda current: offer)
    fetch = Mock(side_effect=[OSError("offline"), io.BytesIO(data)])
    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    wait_for(updater, "available")
    updater.status(NEXT.run)
    wait_for(updater, "failed")
    assert not list(updates.installed(tmp_path, CURRENT.asset))
    updater.status(NEXT.run)
    wait_for(updater, "ready")
    assert updater.status()["received"] == len(data)
    assert fetch.call_count == 2


def test_source_and_unstamped_binaries_do_not_launch_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "executable", str(tmp_path / updates.BINARY))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert updates.start() is None
    stamp(tmp_path, CURRENT)
    monkeypatch.setattr(sys, "frozen", False)
    assert updates.start() is None
