"""Preview or apply retention and lossless NPZ compression to stopped runs.

    uv run python scripts/cleanup_runs.py runs/
    uv run python scripts/cleanup_runs.py runs/example --keep-last-evaluations 10 --compress-games --apply
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import torch

from ptcg_rl.rl.retention import DEFAULT_LIMIT, Exports, parse_limit, validate_retention


def regular(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def signature(path: Path) -> tuple[int, int, int]:
    stat = path.lstat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def checkpoint_cleanup(run: Path, args) -> int:
    latest = run / "latest.pt"
    log = run / "metrics.jsonl"
    before = signature(latest), signature(log)
    try:
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
    except (RuntimeError, EOFError, IndexError, pickle.UnpicklingError) as exc:
        raise ValueError(f"unreadable latest.pt: {exc}") from exc
    if not isinstance(checkpoint, dict) or not checkpoint.get("state") or type(checkpoint.get("iteration")) is not int:
        raise ValueError("missing network or iteration in latest.pt")
    config = checkpoint.get("train_config") or {}
    limit = getattr(args, "keep_last_evaluations", config.get("keep_last_evaluations", DEFAULT_LIMIT))
    pins = tuple(config.get("keep_iterations", ())) + tuple(args.keep_iteration)
    promotions = args.keep_promotions or config.get("keep_promotions", False)
    exports = Exports.read(run, checkpoint["iteration"], legacy=True)
    expired = exports.obsolete(limit, promotions, pins)
    size = sum(exports.files[i].stat().st_size for i in expired)
    print(f"{run} | PPO: {len(expired)}/{len(exports.files)} exports to remove, {size / 2**20:.2f} MiB")
    if expired:
        print("  iterations:", *expired)
    if args.apply and expired:
        if before != (signature(latest), signature(log)) or (run / "latest.tmp").exists():
            raise ValueError("run changed or has an unfinished save, skipping pruning")
        exports.remove(expired)
    return size


def compress_shard(path: Path, apply: bool) -> int:
    """Copy the raw NPY members without deserializing arrays. Check every byte before replacement."""
    before = signature(path)
    with ZipFile(path) as src:
        names = src.namelist()
        if not {"actions.npy", "games.npy", "targets.npy"}.issubset(names) or len(names) != len(set(names)):
            raise ValueError(f"{path}: unexpected shard members")
        if not any(member.compress_type == ZIP_STORED for member in src.infolist()):
            return 0
        # The preview writes only to the OS temporary directory. Apply on the same filesystem.
        with tempfile.TemporaryDirectory(dir=path.parent if apply else None) as directory:
            tmp = Path(directory) / path.name
            with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as dst:
                for name in names:
                    with src.open(name) as original, dst.open(name, "w") as copied:
                        shutil.copyfileobj(original, copied)
            gain = before[1] - tmp.stat().st_size
            if gain <= 0:
                return 0
            if apply:
                with ZipFile(tmp) as check:
                    for name in names:
                        if src.read(name) != check.read(name):
                            raise ValueError(f"{path}: verification failed for {name}")
                src.close()  # Windows cannot replace an open archive.
                if before != signature(path):
                    raise ValueError(f"{path}: file changed during compression")
                shutil.copymode(path, tmp)
                tmp.replace(path)
            return gain


def game_cleanup(run: Path, apply: bool) -> int:
    count = size = 0
    for path in sorted(run.glob("shard_*.npz")):
        if regular(path) and re.fullmatch(r"shard_[0-9]{5,}\.npz", path.name):
            gain = compress_shard(path, apply)
            size += gain
            count += gain > 0
    print(f"{run} | games: {count} shards to compress, {size / 2**20:.2f} MiB")
    return size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="a run, stage directory or parent of multiple runs")
    parser.add_argument("--keep-last-evaluations", type=parse_limit, default=argparse.SUPPRESS, metavar="N|all",
                        help="override saved retention (default for legacy runs: 10). Use all for compression only")
    parser.add_argument("--keep-promotions", action="store_true", help="also protect historical promotions")
    parser.add_argument("--keep-iteration", action="append", type=int, default=[], help="protect an extra iteration (repeatable)")
    parser.add_argument("--compress-games", action=argparse.BooleanOptionalAction, default=True,
                        help="recompress uncompressed NPZ shards (default: enabled)")
    parser.add_argument("--apply", action="store_true", help="modify stopped runs, otherwise preview only")
    args = parser.parse_args(argv)
    if args.root.is_symlink() or not args.root.is_dir():
        parser.error("root must be a directory, not a symlink")
    try:
        validate_retention(getattr(args, "keep_last_evaluations", None), tuple(args.keep_iteration))
    except ValueError as exc:
        parser.error(str(exc))
    print("Applying cleanup" if args.apply else "Preview only. Add --apply to modify stopped runs.")
    total = errors = 0
    for run, _, files in args.root.walk():
        try:
            if "metrics.jsonl" in files and regular(run / "metrics.jsonl") and regular(run / "latest.pt"):
                total += checkpoint_cleanup(run, args)
            if args.compress_games and "record.json" in files and regular(run / "record.json"):
                json.loads((run / "record.json").read_text())
                total += game_cleanup(run, args.apply)
        except (OSError, ValueError, TypeError, KeyError, BadZipFile, RuntimeError) as exc:
            print(f"{run}: {exc}", file=sys.stderr)
            errors += 1
    print(f"{'Reclaimed' if args.apply else 'Reclaimable'}: {total / 2**20:.2f} MiB")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
