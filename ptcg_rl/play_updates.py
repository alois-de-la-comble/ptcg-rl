"""Updates for the portable game. Keep the original launcher and its fallback bundle intact."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

REPOSITORY = "alois-de-la-comble/ptcg-rl"
RELEASES = f"https://api.github.com/repos/{REPOSITORY}/releases"
UPDATES = ".ptcg-updates"
BINARY = "ptcg-play.exe" if os.name == "nt" else "ptcg-play"
CHECK_INTERVAL = 6 * 60 * 60
RETRY_INTERVAL = 5 * 60
MAC_ASSET = "ptcg-play-macos-arm64.tar.gz"


def current_bundle() -> Path:
    directory = Path(sys.executable).resolve().parent
    if directory.parts[-2:] == ("Contents", "MacOS"):
        return directory.parent.parent
    return directory


def _metadata(bundle: Path) -> Path:
    if bundle.suffix == ".app":
        return bundle / "Contents/Resources/release.json"
    return bundle / "release.json"


def _binary(bundle: Path) -> Path:
    if bundle.suffix == ".app":
        return bundle / "Contents/MacOS/ptcg-play"
    return bundle / BINARY


def _launchable(bundle: Path) -> bool:
    binary = _binary(bundle)
    libraries = bundle / ("Contents/Frameworks" if bundle.suffix == ".app" else "_internal")
    return (not bundle.is_symlink() and libraries.is_dir() and not binary.is_symlink()
            and binary.is_file() and os.access(binary, os.X_OK))


@dataclass(frozen=True)
class Build:
    run: int
    tag: str
    asset: str

    @classmethod
    def read(cls, directory: Path) -> Build | None:
        try:
            build = cls(**json.loads(_metadata(directory).read_bytes()))
            if type(build.run) is int and build.run > 0 and build.tag and build.asset:
                return build
        except (OSError, ValueError, TypeError):
            pass
        return None

    @property
    def install_name(self) -> str:
        return f"run-{self.run}.app" if self.asset == MAC_ASSET else f"run-{self.run}"


def stamp_release(directory: Path, asset: str) -> None:
    """Only tagged builds of this repository subscribe to its release channel."""
    if os.getenv("GITHUB_REPOSITORY") != REPOSITORY or os.getenv("GITHUB_REF_TYPE") != "tag":
        return
    build = Build(int(os.environ["GITHUB_RUN_NUMBER"]), os.environ["GITHUB_REF_NAME"], asset)
    (directory / "release.json").write_text(json.dumps(asdict(build)), encoding="utf-8")


@dataclass(frozen=True)
class Download:
    build: Build
    asset_id: int
    size: int
    digest: str


def latest(current: Build) -> Download | None:
    # A manual release may be marked "latest". Use the same ordering as release_play.py.
    with urllib.request.urlopen(f"{RELEASES}?per_page=100", timeout=10) as response:
        releases = json.load(response)
    # upload-macos can also complete the workflow from the repository owner's Mac.
    uploaders = {"github-actions[bot]"}
    if current.asset == MAC_ASSET:
        uploaders.add(REPOSITORY.split("/")[0])
    best = None
    for release in releases:
        marker = re.match(r"<!-- ptcg-play run=(\d+) -->", release["body"] or "")
        if (not marker or release["draft"] or release["prerelease"]
                or release["author"]["login"] != "github-actions[bot]"):
            continue
        run = int(marker[1])
        if run <= (best.build.run if best else current.run):
            continue
        build = Build(run, release["tag_name"], current.asset)
        for asset in release["assets"]:
            if (asset["name"] == current.asset and asset["state"] == "uploaded"
                    and asset["uploader"]["login"] in uploaders
                    and type(asset["id"]) is int and 0 < asset["size"] < 2**31
                    and re.fullmatch(r"sha256:[0-9a-f]{64}", asset.get("digest") or "")):
                best = Download(build, asset["id"], asset["size"], asset["digest"])
    return best


def _extract(archive: Path, destination: Path, *, windows: bool) -> None:
    destination.mkdir()
    if windows:
        # ZipFile extracts entries as ordinary files or directories, never links.
        with zipfile.ZipFile(archive) as source:
            for name in source.namelist():
                if not name.startswith("ptcg-play/") or ".." in name.split("/") or "\\" in name or ":" in name:
                    raise ValueError("Invalid archive path")
            source.extractall(destination)
    else:
        # PyInstaller can include relative library symlinks. Confine them to the new bundle.
        with tarfile.open(archive, "r:gz") as source:
            source.extractall(destination, filter="data")


def install(root: Path, download: Download, progress: Callable[[int], None]) -> None:
    """Publish a complete folder in one rename on the same filesystem as the staging area."""
    updates = root / UPDATES
    updates.mkdir(parents=True, exist_ok=True)
    if updates.is_symlink():
        raise ValueError("Invalid updates directory")
    with tempfile.TemporaryDirectory(dir=updates) as temporary:
        work = Path(temporary)
        archive = work / "download"
        request = urllib.request.Request(
            f"{RELEASES}/assets/{download.asset_id}", headers={"Accept": "application/octet-stream"}
        )
        digest = hashlib.sha256()
        with urllib.request.urlopen(request, timeout=30) as response, archive.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                if target.tell() + len(chunk) > download.size:
                    raise ValueError("Oversized download")
                digest.update(chunk)
                target.write(chunk)
                progress(target.tell())
            if target.tell() != download.size or "sha256:" + digest.hexdigest() != download.digest:
                raise ValueError("Download failed verification")

        _extract(archive, work / "unpacked", windows=download.build.asset.endswith(".zip"))
        bundle = work / "unpacked" / ("ptcg-play.app" if download.build.asset == MAC_ASSET else "ptcg-play")
        if not _launchable(bundle) or Build.read(bundle) != download.build:
            raise ValueError("Wrong or incomplete game bundle")
        destination = updates / download.build.install_name
        if destination.exists():
            raise ValueError("This update directory already exists")
        bundle.rename(destination)


def _launch(binary: Path) -> None:
    env = os.environ | {"PYINSTALLER_RESET_ENVIRONMENT": "1"}
    args = [str(binary), *sys.argv[1:]]
    if sys.platform.startswith("linux"):
        # Don't load the launcher's bundled libraries in the new executable.
        env.pop("LD_LIBRARY_PATH", None)
        if "LD_LIBRARY_PATH_ORIG" in env:
            env["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH_ORIG"]
    if os.name == "nt":
        # Windows cannot replace the running process with execve.
        try:
            raise SystemExit(subprocess.call(args, env=env))
        except KeyboardInterrupt:
            raise SystemExit(0) from None
    os.execve(binary, args, env)


def installed(root: Path, asset: str) -> Iterator[tuple[int, Path]]:
    for folder in (root / UPDATES).glob("run-*"):
        if folder.is_symlink() or not folder.is_dir():
            continue
        build = Build.read(folder)
        if build and build.asset == asset and folder.name == build.install_name:
            yield build.run, folder


@contextmanager
def keep_in_use(directory: Path, *, exclusive: bool = False) -> Iterator[None]:
    # Windows refuses to move a directory containing a running executable.
    # On Unix a rename would succeed, breaking late imports in another game.
    if os.name == "nt":
        yield
    else:
        import fcntl

        with _metadata(directory).open("rb") as file:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(file, mode | fcntl.LOCK_NB)
            yield


def start() -> Updater | None:
    """Called before loading the game. A source checkout never executes an installed binary."""
    if not getattr(sys, "frozen", False) or "--original" in sys.argv[1:]:
        return None
    directory = current_bundle()
    current = Build.read(directory)
    if not current:
        return None
    if current.asset == MAC_ASSET:
        # The original app may be read-only or translocated by macOS.
        root = Path.home() / "Library/Application Support/ptcg-play"
    else:
        root = directory.parent.parent if directory.parent.name == UPDATES else directory
    updates = root / UPDATES
    if updates.is_symlink():
        return None
    for run, folder in sorted(installed(root, current.asset), reverse=True):
        if run <= current.run:
            break
        if _launchable(folder):
            try:
                _launch(_binary(folder))
            except OSError as error:
                print(f"Could not start build {run}: {error}", file=sys.stderr)
    return Updater(root, current)


class Updater:
    """One offer per game server, shared by all tabs. No network I/O under the game lock."""

    def __init__(self, root: Path, current: Build):
        self.root = root
        self.current = current
        self.lock = threading.Lock()
        self.offer: Download | None = None
        self.state = "idle"
        self.received = 0
        self.next_check = 0.0

    def prune(self) -> None:
        """After a successful startup, retire only older installs. Always keep the original."""
        for run, folder in installed(self.root, self.current.asset):
            if run >= self.current.run:
                continue
            try:
                with keep_in_use(folder, exclusive=True), tempfile.TemporaryDirectory(dir=folder.parent) as trash:
                    folder.rename(Path(trash) / "old")
            except OSError:
                continue  # in use or read-only: retry on another launch

    def status(self, run: int | None = None) -> dict:
        """A missing run only checks the offer. A POST must match the one the player saw."""
        with self.lock:
            if run is not None:
                if not self.offer or run != self.offer.build.run or self.state not in ("available", "failed"):
                    raise ValueError("This update is no longer available. Refresh the page.")
                self.state = "downloading"
                self.received = 0
                threading.Thread(target=self._download, args=(self.offer,), daemon=True).start()
            elif self.state not in ("checking", "downloading", "ready") and time.monotonic() >= self.next_check:
                self.state = "checking"
                threading.Thread(target=self._check, daemon=True).start()
            busy = self.state in ("checking", "downloading")
            poll = 1 if busy else max(1, round(self.next_check - time.monotonic()))
            result = {"current": self.current.tag, "state": self.state, "poll": poll}
            if self.offer:
                result.update(tag=self.offer.build.tag, run=self.offer.build.run, size=self.offer.size,
                              received=self.received)
            return result

    def _check(self) -> None:
        try:
            offer = latest(self.current)
        except Exception as error:
            print(f"Update check failed: {error}", file=sys.stderr)
            with self.lock:
                self.offer = None
                self.state = "offline"
                self.next_check = time.monotonic() + RETRY_INTERVAL
            return
        with self.lock:
            self.offer = offer
            self.state = "available" if offer else "current"
            self.next_check = time.monotonic() + CHECK_INTERVAL

    def _download(self, offer: Download) -> None:
        def progress(received: int) -> None:
            with self.lock:
                self.received = received

        try:
            install(self.root, offer, progress)
        except Exception as error:
            print(f"Update failed: {error}", file=sys.stderr)
            with self.lock:
                self.state = "failed"
                self.next_check = time.monotonic() + RETRY_INTERVAL
            return
        with self.lock:
            self.state = "ready"
