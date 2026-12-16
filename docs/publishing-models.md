# Publishing and downloading trained models

**English** / [Français](publishing-models.fr.md)

**Trained a model? Share it.** Every model that plays well, or plays in an interesting way, makes the project better: a stronger opponent to play against, a new matchup covered, another training recipe to compare. Upload your model to the Hugging Face Hub and open a pull request that adds it to the list. Once it is merged, anyone who clones the repository can pick your model in the browser, credited with your name.

This guide explains how models are shared, how to publish yours, and how the code finds and downloads models. Publishing takes three commands and a pull request. Downloading takes none: picking a model in the browser is enough.

## Why it works this way

**Where the files live.** The weights go to a [Hugging Face](https://huggingface.co) **model repo**: a git repository on the Hugging Face Hub, made for model files. Each contributor uses their own model repo: it is free for public models, anyone can download from it without an account, and every upload is a commit, so one exact version of a file can be asked for.

**Why the list of models lives in the code.** A network only loads with the code it was trained with: the encoder turns a game into the inputs the network expects, and the network's layers must match its weights. For example, `runs/clone-feat/latest.pt` was trained on a branch whose network had an extra setting, and the code on `main` refuses it. So the list of shared models is a file of this repository, `data/models.json`, called the **manifest**. A given commit of the code lists only the models it can play, and adding a model is a pull request like any other.

**Why a model lists matchups.** A **matchup** is one deck against another, for example Absolutions against Absolutions. A model learns to play one deck against one opponent's deck: one **side** of a matchup. A model trained as Absolutions against Gardevoir has never played Gardevoir, so it can't take the other side. Some models are trained on several sides at once. The manifest lists every side each model can play, and the game only offers a model where it can play.

**Which files need review?** Only load trusted PyTorch checkpoints (`.pt`) because they can contain executable code. The exporter saves weights in safetensors and creates a self-contained ONNX graph. SHA-256 checks protect file integrity. Review the origin of the graph before accepting a contribution.

## What a shared model is

Each model has an **id**, its name, such as `absolutions-mirror-v1`. On the Hub it is the folder `<id>/` of its author's model repo, with three files. Older publications may omit the graph.

| File | Holds |
|---|---|
| `model.onnx` | self-contained graph with weights for the portable game |
| `model.safetensors` | the weights |
| `model.json` | the network's sizes, the names of its embedding rows (so it still loads after cards are added), and the model's id, author, sides and notes |

Its entry in the manifest:

```json
{
  "models": [
    {
      "id": "absolutions-mirror-v1",
      "author": "<your Hub user name>",
      "repo": "<your Hub user name>/ptcg-rl-models",
      "revision": "3f2a9c...",
      "sha256": {"model.safetensors": "6e7b...", "model.json": "ccfd...", "model.onnx": "821a..."},
      "plays": [{"deck": "absolutions", "against": "absolutions"}],
      "notes": "PPO 1,000 iterations from the greedy clone; 64% against greedy over 2,000 games"
    }
  ]
}
```

- `author` is who trained the model. The browser shows it next to the model's id.
- `repo` is the Hub model repo that holds the model's folder.
- `revision` is the commit of that repo that holds this model's files. The code downloads exactly that commit, so a later upload never changes a shared model.
- `sha256` is a fingerprint of each file. A downloaded file whose fingerprint differs (changed on the Hub, or corrupted) is refused.
- `plays` lists the sides: the model plays `deck` against `against`. Deck names are the files `data/decks/<name>.json`.
- `notes` says how the model was trained and how well it plays. Other players read it in the browser when they hover over the model.

## Sharing your model

### 1. Train it

Any way you like: the step-by-step guide is [training-on-ubuntu.md](training-on-ubuntu.md), and [Learning by playing](https://alois-de-la-comble.github.io/ptcg-rl/ppo.html) explains what the training does. Train from an up-to-date `main`, so that the model loads with the code everyone runs. A new recipe, longer training or a new matchup are all welcome.

### 2. Measure it

Players choose a model by its notes, so give them a number. The usual benchmark is a match against `greedy`, the heuristic agent, on seeds that training never used:

```bash
OMP_NUM_THREADS=1 uv run python scripts/simulate.py --agents policy:checkpoint=runs/<run>/latest.pt greedy \
    --games 2000 --workers 8 --first-seed 3000000000000000
```

Put the win rate in `--notes` in the next step, with a few words on how the model was trained.

### 3. Upload it

You need a Hugging Face account and a **write token** (Settings → Access Tokens on huggingface.co). Log in once on the machine that holds the checkpoint:

```bash
hf auth login
```

Then export the checkpoint, upload it to your model repo and add it to the manifest:

```bash
uv run --group export python scripts/export_model.py runs/<run>/latest.pt --id <your-name>-absolutions-mirror-v1 \
    --plays absolutions:absolutions --notes "PPO 1,000 iterations from the greedy clone; 64% against greedy over 2,000 games" \
    --upload --repo <your Hub user name>/ptcg-rl-models
```

- `--id`: lower case, digits, `.`, `_` and `-`. Starting it with your name keeps ids from colliding.
- `--plays deck:against` is one side; repeat it for a model that plays several (`--plays absolutions:gardevoir --plays gardevoir:absolutions`).
- `--repo` is your model repo; it is created if it doesn't exist. `--author` defaults to your Hub user name.
- The script keeps only the network from the checkpoint (a run's `latest.pt` also holds the optimizer and past copies), writes the files to `models/<id>/` (not committed) and uploads them.

The `export` group is optional for experiments. Before uploading, the script compares logits and value against PyTorch on an opening position, a larger position and a padded opening. It requires absolute errors of at most `0.0001` and `-inf` for masked options. This empirical margin is about twice the largest difference measured on `alois-destiny-mirror-v1` on an ARM64 Mac. A failed check blocks upload. You can still play your local checkpoint.

### 4. Open a pull request

Commit the new entry of `data/models.json` on a branch of your fork, and open a pull request:

```bash
git checkout -b add-<your model id>
git add data/models.json && git commit -m "feat: share <your model id>"
```

Run the tests first: `tests/test_hub.py` checks that every model of the manifest is uploaded, names its repo, has its fingerprints and only plays decks that exist.

```bash
uv run pytest -q tests/test_hub.py
```

In the pull request, say how you trained the model and paste the match result. The review plays a few games against it; once merged, your model is in everyone's opponent list.

**Never reuse an id.** A retrained model is a new model: share it as `-v2`. The script refuses an id that is already uploaded, because players of the old version would silently get the new one.

**Trying a model before sharing it.** Leave out `--upload`. The model is written to `models/<id>/` and added to the manifest with `"revision": null`: it plays on your machine only. Don't commit that entry; run the command again with `--upload` when the model is ready.

## Playing a shared model

**In the browser.** Start the game server, then pick your deck, the opponent's deck and the opponent above the board:

```bash
uv run python scripts/play.py
```

The opponent list has the built-in agents (`random`, `greedy`…), which play any deck, and the shared models that can play the opponent's side of that matchup, each with its author. The first game against a model downloads it (a second or two); later games read it from the cache.

**Anywhere an agent is named.** A shared model is the agent `policy:model=<id>`, next to `policy:checkpoint=<path>` for a local file:

```bash
uv run python scripts/play.py --agent policy:checkpoint=runs/<run>/latest.pt
uv run python scripts/play.py --agent policy:model=absolutions-mirror-v1
uv run python scripts/simulate.py --agents policy:model=absolutions-mirror-v1 greedy --games 200
```

```python
from ptcg_rl.agents import make_agent

agent = make_agent("policy:model=absolutions-mirror-v1,sample=1,temperature=0.5")
```

Both play commands use PyTorch from source. The portable game runs bundled models with ONNX Runtime on CPU and rejects `.pt` files. Both pick the best move by default. With `sample=1`, different random number generators can produce different moves for the same seed.

## Where the files go

From source, the game only needs the weights and JSON metadata. It looks in two places, in this order:

1. `models/<id>/`, when its files match the fingerprints in the manifest: the machine that exported the model doesn't download it again.
2. The Hugging Face cache (`~/.cache/huggingface/hub`), downloading the model's commit the first time.

Set `HF_HUB_OFFLINE=1` to forbid downloads (on a plane): models already in the cache still load.

The code is in `ptcg_rl/rl/hub.py`: `Manifest` reads the manifest, `Manifest.models_for(deck, against)` lists the models of a side, `fetch` finds or downloads a model's files, `load_net` builds its network, and `problems` lists what would keep a model from loading for everyone.

## Troubleshooting

- **`model X is not uploaded yet`.** Its manifest entry has `"revision": null` and this machine has no `models/X/`: it was exported without `--upload`. Upload it from the machine that has it.
- **`the files of model X don't match their digests`.** The files on the Hub, or in the cache, are not the ones shared. Delete the model's folder from `~/.cache/huggingface/hub` and try again; if it persists, the Hub repo was changed by hand: share a new id.
- **`model X doesn't play A against B`.** The browser or the server asked for a matchup the manifest doesn't list for that model.
- **`NetConfig.__init__() got an unexpected keyword argument`** while exporting. The checkpoint comes from a branch whose network differs from this one: export it from that branch, or retrain on `main`.
- **`401` or `403` while uploading.** Log in again with a token that can write (`hf auth login`).
