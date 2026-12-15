"""Publish a trained checkpoint as a model others can download (docs/publishing-models.md).

    uv run python scripts/export_model.py runs/ppo1/latest.pt --id absolutions-mirror-v1 \\
        --plays absolutions:absolutions --notes "PPO 400 iterations, 78% against greedy"
    uv run python scripts/export_model.py runs/ppo1/latest.pt --id absolutions-mirror-v1 \\
        --plays absolutions:absolutions --upload --repo <user>/ptcg-rl-models

Writes models/<id>/model.safetensors and models/<id>/model.json, and adds the model to
data/models.json. `--plays deck:against` (repeatable) is a side the model can take: it plays `deck`
against `against`. Without --upload the model only loads on this machine (its revision is null);
with it the folder goes to your Hub repo (log in first: `hf auth login`, with a write token), and the
entry records the commit, so that the code downloads exactly these files. Then open a pull request
with data/models.json: the model becomes playable for everyone.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from ptcg_rl.engine.carddb import DATA_DIR
from ptcg_rl.rl.hub import LOCAL_DIR, Manifest, ModelEntry, Side, save
from ptcg_rl.rl.network import PolicyValueNet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="a checkpoint of a run: latest.pt or iteration_XXXXXX.pt")
    parser.add_argument("--id", required=True, help="the model's name; never reuse one, publish a -v2 instead")
    parser.add_argument("--plays", action="append", required=True, type=Side.parse, help="deck:against, repeatable")
    parser.add_argument("--notes", default="", help="how it was trained, how well it plays")
    parser.add_argument("--upload", action="store_true", help="upload to the Hub repo --repo")
    parser.add_argument("--repo", help="your Hub model repo, <user>/<name>; created if needed")
    parser.add_argument("--author", help="who trained it, credited in the game (default: your Hub user name)")
    args = parser.parse_args()

    for side in args.plays:
        for deck in (side.deck, side.against):
            if not (DATA_DIR / f"deck_{deck}.json").exists():
                parser.error(f"no deck list data/deck_{deck}.json")
    manifest = Manifest.read()
    if args.upload and not args.repo:
        parser.error("name your Hub model repo with --repo <user>/<name>")
    if any(entry.id == args.id and entry.revision for entry in manifest.models):
        parser.error(f"model {args.id!r} is already published: give the new one another id")

    author = args.author or ""
    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        author = author or api.whoami()["name"]  # also fails early when not logged in

    # A run's checkpoint also holds the optimizer and the snapshots; going through the network keeps
    # only the network, with its embedding rows moved to the current vocabularies.
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint = PolicyValueNet.from_checkpoint(saved).checkpoint()
    folder = LOCAL_DIR / args.id
    entry = save(checkpoint, folder, ModelEntry(args.id, tuple(args.plays), notes=args.notes, author=author))
    print(f"wrote {folder}/")

    if args.upload:
        api.create_repo(args.repo, exist_ok=True)
        commit = api.upload_folder(repo_id=args.repo, folder_path=folder, path_in_repo=args.id, commit_message=f"Add {args.id}")
        entry = replace(entry, repo=args.repo, revision=commit.oid)
        print(f"uploaded to https://huggingface.co/{args.repo}/tree/{commit.oid}/{args.id}")

    manifest.with_entry(entry).write()
    if args.upload:
        print(f"data/models.json lists {args.id}: open a pull request with it to share the model")
    else:
        print(f"data/models.json lists {args.id}, on this machine only: don't commit it before --upload")


if __name__ == "__main__":
    main()
