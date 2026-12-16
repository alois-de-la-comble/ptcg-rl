"""Build a native archive of the browser game. See docs/build-play.md."""

import platform
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ptcg_rl.play_updates import stamp_release
from ptcg_rl.rl.hub import GRAPH, Manifest, ModelEntry, fetch, problems, read_checkpoint, sha256
from ptcg_rl.rl.network import PolicyValueNet, current_vocab
from ptcg_rl.rl.onnx_export import check_graph, export_graph

ROOT = Path(__file__).resolve().parents[1]


def stage_model(entry: ModelEntry, root: Path) -> ModelEntry:
    """Keep the original Hub revision intact, including for pre-ONNX publications."""
    checkpoint = read_checkpoint(fetch(entry))
    net = PolicyValueNet.from_checkpoint(checkpoint).eval()
    target = root / "models" / entry.id / GRAPH
    target.parent.mkdir(parents=True)
    if GRAPH in dict(entry.sha256) and checkpoint["vocab"] == current_vocab():
        shutil.copyfile(fetch(entry, (GRAPH,)) / GRAPH, target)
        check_graph(net, target)
    else:
        # A graph freezes the embedding rows. Re-export after vocabulary growth to
        # preserve the same name-based adaptation as local PyTorch inference.
        export_graph(net, target)
    return replace(entry, sha256=((GRAPH, sha256(target)),))


def main() -> None:
    manifest = Manifest.read()
    errors = problems(manifest)
    if errors or not manifest.models:
        raise SystemExit("\n".join(errors) or "No published models in data/models.json")

    system = platform.system().lower()
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    output = ROOT / "dist" / f"ptcg-play-{system.replace('darwin', 'macos')}-{arch}"
    archive_format = "zip" if sys.platform == "win32" else "gztar"
    with TemporaryDirectory() as temporary:
        build = Path(temporary)
        # Stage verified files before packaging so they are inside the macOS app signature.
        Manifest(tuple(stage_model(entry, build) for entry in manifest.models)).write(build / "models.json")

        suffix = ".zip" if archive_format == "zip" else ".tar.gz"
        stamp_release(build, output.name + suffix)
        metadata = build / "release.json"
        mac_metadata = sys.platform == "darwin" and metadata.is_file()
        # Freeze in a separate environment. Neither the exporter nor torch is installed there.
        subprocess.run([
            "uv", "run", "--isolated", "--locked", "--only-group", "play-build", "python", "-m", "PyInstaller",
            "--name", "ptcg-play", "--onedir", "--windowed", "--noupx",
            "--python-option", "X utf8",
            "--specpath", temporary, "--workpath", str(build / "work"),
            "--distpath", str(build / "dist"), "--paths", str(ROOT),
            "--add-data", f"{ROOT}/data/cards.json:data",
            "--add-data", f"{ROOT}/data/decks:data/decks",
            "--add-data", f"{ROOT}/data/vocab.json:data",
            "--add-data", f"{build}/models.json:data",
            "--add-data", f"{build}/models:models",
            "--add-data", f"{ROOT}/ptcg_rl/web/static:ptcg_rl/web/static",
            *(["--add-data", f"{metadata}:."] if mac_metadata else []),
            "--exclude-module", "torch", "--exclude-module", "ptcg_rl.rl.policy",
            "--exclude-module", "huggingface_hub", "--exclude-module", "safetensors",
            str(ROOT / "scripts" / "play.py"),
        ], cwd=ROOT, check=True)

        bundle = "ptcg-play.app" if sys.platform == "darwin" else "ptcg-play"
        if metadata.is_file() and not mac_metadata:
            shutil.copyfile(metadata, build / "dist" / bundle / metadata.name)
        archive = shutil.make_archive(str(output), archive_format, build / "dist", bundle)
        print(f"Built {archive}")


if __name__ == "__main__":
    main()
