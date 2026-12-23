"""Coordinate the tag workflow. Only retire releases created by this workflow."""

import json
import os
import re
import subprocess
import sys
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
        "Download the archive for your OS and CPU. Extract the entire folder, run "
        "`ptcg-play` (Windows: `ptcg-play.exe`) and open http://127.0.0.1:8000. "
        "Keep the terminal open. Trained models are included. Card images download on first use."
    )
    return api("POST", "releases", tag_name=tag, name=f"PTCG Play {tag}", body=body, draft=True)["id"]


def finish(tag, run, draft, success):
    path = f"releases/{draft}"
    release = api("GET", path)
    if managed_run(release) != run or release["tag_name"] != tag or not release["draft"]:
        raise RuntimeError("The workflow no longer owns this draft")
    if not success:
        api("DELETE", path)
        return
    assets = release["assets"]
    if sorted(a["name"] for a in assets) != sorted(TARGETS.values()) or not all(
        a["state"] == "uploaded" and 0 < a["size"] < 2**31 for a in assets
    ):
        api("DELETE", path)
        raise RuntimeError("Incomplete or unexpected release assets")
    # Publishing must not recreate a tag that was deleted while the jobs ran.
    commit = api("GET", "commits/" + quote("tags/" + tag, safe=""))
    if commit["sha"] != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip():
        raise RuntimeError("The tag moved during the build")
    live = api("PATCH", path, draft=False, make_latest="true")
    if live["draft"]:
        raise RuntimeError("The new release was not published")
    print(live["html_url"])
    retire_older(api("GET", "releases?per_page=100", paginate=True), run)


if __name__ == "__main__":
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
