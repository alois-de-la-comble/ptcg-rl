"""Coordinate the tag workflow. Only retire releases created by this workflow."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote

TARGETS = {
    "windows-2025": "ptcg-play-windows-x86_64.zip",
    "macos-15": "ptcg-play-macos-arm64.tar.gz",
    "ubuntu-24.04": "ptcg-play-linux-x86_64.tar.gz",
    "ubuntu-24.04-arm": "ptcg-play-linux-arm64.tar.gz",
}


def api(method, path, *, paginate=False, **fields):
    command = ["gh", "api", "--method", method, f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    if paginate:
        command.extend(["--paginate", "--slurp"])
    if fields:
        command.extend(["--input", "-"])
    raw = subprocess.check_output(command, input=json.dumps(fields).encode() if fields else None)
    if paginate:
        return [item for page in json.loads(raw) for item in page]
    return json.loads(raw) if raw else None


def managed_run(release):
    marker = re.match(r"<!-- ptcg-play run=(\d+) -->", release["body"] or "")
    if marker and release["author"]["login"] == "github-actions[bot]":
        return int(marker[1])
    return None


def retire_older(releases, run):
    for release in releases:
        number = managed_run(release)
        if number is not None and number < run:
            # Deleting a GitHub release leaves its Git tag in place.
            api("DELETE", f"releases/{release['id']}")


def prepare(tag, run):
    releases = api("GET", "releases?per_page=100", paginate=True)
    published = max((managed_run(r) or 0 for r in releases if not r["draft"]), default=0)
    if published >= run:
        # A retry after a cleanup failure must never downgrade the live game.
        retire_older(releases, published)
        return None
    for release in releases:
        number = managed_run(release)
        if release["draft"] and number is not None and number <= run:
            api("DELETE", f"releases/{release['id']}")
        elif release["tag_name"] == tag:
            raise RuntimeError(f"A release already exists for {tag}")
    body = (
        f"<!-- ptcg-play run={run} -->\n"
        "Extract the archive for your platform and open `ptcg-play.app` on macOS, "
        "`ptcg-play.exe` on Windows or `ptcg-play` on Linux. The game opens in your browser. "
        "Click **Quit** to stop the app. Trained models are included. Card images download on first use."
    )
    return api("POST", "releases", tag_name=tag, name=f"PTCG Play {tag}", body=body, draft=True)["id"]


def check_tag(tag):
    # Publishing must not recreate or move a tag while builds are running.
    commit = api("GET", "commits/" + quote("refs/tags/" + tag, safe=""))
    if commit["sha"] != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip():
        raise RuntimeError("The tag and the checked-out commit differ")


def finish(tag, run, draft, success):
    path = f"releases/{draft}"
    release = api("GET", path)
    if managed_run(release) != run or release["tag_name"] != tag:
        raise RuntimeError("The workflow no longer owns this draft")
    if not release["draft"]:
        # A local Mac may have completed the release while the runner was queued.
        print(release["html_url"])
        return
    if not success:
        api("DELETE", path)
        return
    assets = release["assets"]
    if sorted(a["name"] for a in assets) != sorted(TARGETS.values()) or not all(
        a["state"] == "uploaded" and 0 < a["size"] < 2**31 for a in assets
    ):
        api("DELETE", path)
        raise RuntimeError("Incomplete or unexpected release assets")
    check_tag(tag)
    live = api("PATCH", path, draft=False, make_latest="true")
    if live["draft"]:
        raise RuntimeError("The new release was not published")
    print(live["html_url"])
    retire_older(api("GET", "releases?per_page=100", paginate=True), run)


def stamp_macos(archive, tag, run):
    """The local build did not know the draft's run number. Stamp it before testing and hashing."""
    with tempfile.TemporaryDirectory(dir=archive.parent) as temp:
        root = Path(temp)
        shutil.unpack_archive(archive, root, filter="data")
        metadata = {"run": run, "tag": tag, "asset": archive.name}
        app = root / "ptcg-play.app"
        (app / "Contents/Resources/release.json").write_text(json.dumps(metadata), encoding="utf-8")
        # The metadata is a sealed resource. Renew the ad hoc signature before publishing.
        subprocess.run(["codesign", "--force", "--sign", "-", str(app)], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
        stamped = shutil.make_archive(str(root / "stamped"), "gztar", root, app.name)
        Path(stamped).replace(archive)


def upload_macos(tag):
    """Complete an active tag build when only the hosted Mac is missing."""
    check_tag(tag)
    releases = api("GET", "releases?per_page=100", paginate=True)
    drafts = [r for r in releases if r["draft"] and r["tag_name"] == tag and managed_run(r)]
    if len(drafts) != 1:
        raise RuntimeError("Expected one active workflow draft for this tag")
    draft = drafts[0]
    run = managed_run(draft)
    if any((managed_run(r) or 0) >= run for r in releases if not r["draft"]):
        raise RuntimeError("A newer build is already live")
    archive = Path("dist/ptcg-play-macos-arm64.tar.gz")
    assets = draft["assets"]
    if {a["name"] for a in assets} != set(TARGETS.values()) - {archive.name} or not all(
        a["state"] == "uploaded" and a["uploader"]["login"] == "github-actions[bot]" for a in assets
    ):
        raise RuntimeError("Wait for the three Linux and Windows uploads and check that macOS is missing")
    if os.environ["GITHUB_REPOSITORY"] == "alois-de-la-comble/ptcg-rl":
        stamp_macos(archive, tag, run)
    test_env = {k: v for k, v in os.environ.items() if k not in {"GH_TOKEN", "GITHUB_TOKEN"}}
    test_env.update(GITHUB_REF_TYPE="tag", GITHUB_RUN_NUMBER=str(run), GITHUB_REF_NAME=tag)
    subprocess.run([sys.executable, "-X", "utf8", "scripts/check_play.py", str(archive)], check=True, env=test_env)
    with archive.open("rb") as file:
        digest = "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()
    subprocess.run(["gh", "release", "upload", "-R", os.environ["GITHUB_REPOSITORY"], "--", tag, str(archive)], check=True)
    uploaded = api("GET", f"releases/{draft['id']}")
    if not any(a["name"] == archive.name and a["digest"] == digest for a in uploaded["assets"]):
        raise RuntimeError("GitHub did not confirm the local archive digest")
    finish(tag, run, draft["id"], True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "upload-macos":
        upload_macos(sys.argv[2])
        return
    if sys.argv[1:] not in (["prepare"], ["finish"]):
        raise SystemExit("Usage: release_play.py prepare | finish | upload-macos TAG")
    tag = os.environ["GITHUB_REF_NAME"]
    run = int(os.environ["GITHUB_RUN_NUMBER"])
    if sys.argv[1] == "prepare":
        draft = prepare(tag, run)
        if draft is not None:
            targets = [dict(runner=runner, asset=asset) for runner, asset in TARGETS.items()]
            with open(os.environ["GITHUB_OUTPUT"], "a") as output:
                print(f"draft={draft}", file=output)
                print(f"targets={json.dumps(targets)}", file=output)
    elif sys.argv[1] == "finish":
        finish(tag, run, int(os.environ["DRAFT"]), os.environ["BUILD_RESULT"] == "success")


if __name__ == "__main__":
    main()
