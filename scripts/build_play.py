"""Build a native archive of the browser game. See docs/build-play.md."""

import platform
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ptcg_rl.play_updates import stamp_release
from ptcg_rl.rl.hub import FILES, Manifest, fetch, problems

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    from PyInstaller.__main__ import run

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
        run([
            "--name", "ptcg-play", "--onedir", "--console", "--noupx",
            "--python-option", "X utf8",
            "--specpath", temporary, "--workpath", str(build / "work"),
            "--distpath", str(build / "dist"), "--paths", str(ROOT),
            "--add-data", f"{ROOT}/data/cards.json:data",
            "--add-data", f"{ROOT}/data/deck_*.json:data",
            "--add-data", f"{ROOT}/data/vocab.json:data",
            "--add-data", f"{ROOT}/data/models.json:data",
            "--add-data", f"{ROOT}/ptcg_rl/web/static:ptcg_rl/web/static",
            "--hidden-import", "huggingface_hub.file_download",
            "--copy-metadata", "huggingface_hub",
            str(ROOT / "scripts" / "play.py"),
        ])

        # Match hub.LOCAL_DIR inside the onedir bundle. Copy only the verified files,
        # dereferencing the symlinks in the Hugging Face cache.
        for entry in manifest.models:
            source = fetch(entry)
            target = build / "dist" / "ptcg-play" / "_internal" / "models" / entry.id
            target.mkdir(parents=True)
            for name in FILES:
                shutil.copyfile(source / name, target / name)

        suffix = ".zip" if archive_format == "zip" else ".tar.gz"
        stamp_release(build / "dist" / "ptcg-play", output.name + suffix)
        archive = shutil.make_archive(str(output), archive_format, build / "dist", "ptcg-play")
        print(f"Built {archive}")


if __name__ == "__main__":
    main()
