"""Exercise the extracted release without the repository or a Hugging Face cache."""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory


def check_macos_libraries(frameworks: Path) -> None:
    """PyInstaller should link to the bundled torch libraries, even after extraction."""
    libraries = frameworks / "torch" / "lib"
    cpu = "libtorch_cpu.dylib"
    if not (libraries / cpu).is_file() or not (frameworks / cpu).is_file():
        raise RuntimeError(f"Missing or broken {cpu} in Frameworks or Frameworks/torch/lib")
    for library in libraries.glob("*.dylib"):
        alias = frameworks / library.name
        if alias.exists() and not alias.samefile(library):
            raise RuntimeError(
                f"Duplicate {library.name} in Frameworks and Frameworks/torch/lib. "
                "Install PyInstaller and PyTorch together with the play-build group."
            )


def check(archive: Path) -> None:
    if not 0 < archive.stat().st_size < 2**31:
        raise ValueError("A GitHub release asset must be nonempty and smaller than 2 GiB")
    manifest = json.loads((Path(__file__).resolve().parents[1] / "data/models.json").read_bytes())
    with TemporaryDirectory() as directory:
        root = Path(directory)
        shutil.unpack_archive(archive, root)
        if sys.platform == "darwin":
            check_macos_libraries(root / "ptcg-play.app/Contents/Frameworks")
            size = sum(p.stat().st_size for p in root.rglob("*") if not p.is_symlink() and p.is_file())
            print(f"macOS: {archive.stat().st_size / 2**20:.2f} MiB compressed, {size / 2**20:.2f} MiB extracted")
            binary = root / "ptcg-play.app/Contents/MacOS/ptcg-play"
        else:
            binary = root / "ptcg-play" / ("ptcg-play.exe" if os.name == "nt" else "ptcg-play")
        if os.getenv("GITHUB_REPOSITORY") == "alois-de-la-comble/ptcg-rl" and os.getenv("GITHUB_REF_TYPE") == "tag":
            folder = root / "ptcg-play.app/Contents/Resources" if sys.platform == "darwin" else binary.parent
            metadata = json.loads((folder / "release.json").read_bytes())
            expected = {"run": int(os.environ["GITHUB_RUN_NUMBER"]), "tag": os.environ["GITHUB_REF_NAME"],
                        "asset": archive.name}
            if metadata != expected:
                raise ValueError("Wrong update metadata in game archive")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = os.environ | {"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(root / "empty-cache")}
        if sys.platform == "darwin":
            # Do not activate locally installed updates when testing a release.
            env["HOME"] = str(root)
            subprocess.run(["codesign", "--verify", "--deep", "--strict", str(root / "ptcg-play.app")], check=True)
        with subprocess.Popen([binary, "--no-browser", "--port", str(port)], cwd=root, env=env) as server:
            try:
                verify(server, port, manifest["models"])
            finally:
                server.kill()


def verify(server: subprocess.Popen, port: int, models: list[dict]) -> None:
    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        origin = f"http://127.0.0.1:{port}"
        req = urllib.request.Request(origin + path, data, {"Origin": origin, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as response:
            return response.read()

    deadline = time.monotonic() + 60
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"Game exited with code {server.returncode}")
        try:
            request("/")
            break
        except urllib.error.HTTPError:
            raise
        except urllib.error.URLError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)
    request("/app.js")
    options = json.loads(request("/api/options"))
    if not models or [m["id"] for m in options["models"]] != [m["id"] for m in models]:
        raise RuntimeError("Published models missing from the game")
    for model in models:
        matchup = model["plays"][0]
        agent = "policy:model=" + model["id"]
        game = {"agent": agent, "seed": 42, "deck": matchup["against"], "agent_deck": matchup["deck"]}
        state = json.loads(request("/api/new", game))
        move = {"steps": state["steps"], "index": state["decision"]["options"][0]["index"]}
        result = json.loads(request("/api/play", move))
        if result["agent"] != agent or result["steps"] <= state["steps"]:
            raise RuntimeError(f"Failed to play against {agent}")
        print(f"Played against {agent} with the Hub offline")
    request("/api/quit", {"token": options["desktopToken"]})
    if server.wait(timeout=10) != 0:
        raise RuntimeError("The app did not quit cleanly")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
