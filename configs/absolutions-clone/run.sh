#!/usr/bin/env bash
# Launch all three experiments from the repository root, recording D0 only once.
set -euo pipefail

recipes=configs/absolutions-clone
runs=runs/absolutions-clone
for variant in d0-10k d0-5k d1-10k; do
    if [[ -e "$runs/$variant" || -L "$runs/$variant" ]]; then
        echo "Existing run at $runs/$variant. Use the individual commands in $recipes/README.md." >&2
        exit 1
    fi
done

uv run python scripts/train_end_to_end.py --config "$recipes/d0-10k.json"

# The recorder validates record.json and skips complete shards. The clone reads
# every shard in games/, so only copy the first 50 shards of 100 games each.
mkdir "$runs/d0-5k"
mkdir "$runs/d0-5k/games"
cp "$runs/d0-10k/games/"{record.json,shard_000{0..4}{0..9}.npz} "$runs/d0-5k/games/"
uv run python scripts/train_end_to_end.py --config "$recipes/d0-5k.json"
uv run python scripts/train_end_to_end.py --config "$recipes/d1-10k.json"
