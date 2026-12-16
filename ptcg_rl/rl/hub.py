"""Published models: which matchups each one plays, and fetching it from the Hugging Face Hub.

`data/models.json` lists the published models. It lives with the code because a network only loads
with the encoder and the architecture it was trained with: a commit lists the models it can play.
Anyone can train a model, upload it to their own Hub repo and open a pull request that adds it here.

    {"models": [{"id": "absolutions-mirror-v1", "author": "<who trained it>",
                 "repo": "<user>/ptcg-rl-models", "revision": "<commit sha>",
                 "sha256": {"model.safetensors": "...", "model.json": "..."},
                 "plays": [{"deck": "absolutions", "against": "absolutions"}], "notes": "..."}]}

Each model is the folder `<id>/` of its Hub repo, at the commit `revision`. It holds the training files:
`model.safetensors` (the weights, which unlike a pickle can't run code when loaded) and `model.json`
(the network's sizes, the names of its embedding rows, and the manifest entry). New exports also include
`model.onnx`, a self-contained inference graph for desktop releases. Local PyTorch play only needs
the two training files. `plays` lists the sides a model can take: it plays `deck` against `against`, so a model of one side may not play the
other. `scripts/export_model.py` writes these files, uploads them and adds the entry.

A model is read from `models/<id>/` when that folder holds the published files (the machine that
exported it), and otherwise downloaded once to the Hugging Face cache (`~/.cache/huggingface`).
This module only needs the standard library to read the manifest; loading a model needs the `rl`
dependency group.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from ptcg_rl.engine.carddb import DATA_DIR
from ptcg_rl.engine.decks import deck_names

MANIFEST = DATA_DIR / "models.json"
LOCAL_DIR = DATA_DIR.parent / "models"  # exported models, not committed
FILES = ("model.safetensors", "model.json")
GRAPH = "model.onnx"
MODEL_ID = re.compile(r"[a-z0-9][a-z0-9._-]*")


@dataclass(frozen=True)
class Side:
    """A model playing `deck` against `against` (deck names: data/decks/<name>.json)."""

    deck: str
    against: str

    @classmethod
    def parse(cls, text: str) -> "Side":
        """"absolutions:gardevoir" -> plays absolutions against gardevoir."""
        deck, separator, against = text.partition(":")
        if not separator or not deck or not against:
            raise ValueError(f"a side is deck:against, got {text!r}")
        return cls(deck, against)


@dataclass(frozen=True)
class ModelEntry:
    id: str
    plays: tuple[Side, ...]
    revision: str | None = None  # commit of the Hub repo; None until uploaded (only a local copy)
    sha256: tuple[tuple[str, str], ...] = ()  # (file name, digest) for each published file
    notes: str = ""
    author: str = ""  # who trained it, credited in the browser
    repo: str = ""  # the Hub model repo holding the folder <id>/

    @classmethod
    def from_json(cls, raw: dict) -> "ModelEntry":
        return cls(
            id=raw["id"],
            plays=tuple(Side(side["deck"], side["against"]) for side in raw["plays"]),
            revision=raw.get("revision"),
            sha256=tuple(sorted(raw.get("sha256", {}).items())),
            notes=raw.get("notes", ""),
            author=raw.get("author", ""),
            repo=raw.get("repo", ""),
        )

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "author": self.author,
            "repo": self.repo,
            "revision": self.revision,
            "sha256": dict(self.sha256),
            "plays": [{"deck": side.deck, "against": side.against} for side in self.plays],
            "notes": self.notes,
        }

    def can_play(self, deck: str, against: str) -> bool:
        return Side(deck, against) in self.plays


@dataclass(frozen=True)
class Manifest:
    models: tuple[ModelEntry, ...]

    @classmethod
    def read(cls, path: Path | None = None) -> "Manifest":
        path = path or MANIFEST
        if not path.exists():
            return cls(())
        raw = json.loads(path.read_text())
        return cls(tuple(ModelEntry.from_json(entry) for entry in raw.get("models", [])))

    def write(self, path: Path | None = None) -> None:
        path = path or MANIFEST
        raw = {"models": [entry.to_json() for entry in self.models]}
        path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n")

    def get(self, model_id: str) -> ModelEntry:
        for entry in self.models:
            if entry.id == model_id:
                return entry
        raise ValueError(f"unknown model {model_id!r}; known models: {', '.join(e.id for e in self.models) or 'none'}")

    def models_for(self, deck: str, against: str) -> list[ModelEntry]:
        """The models that can play `deck` against `against`."""
        return [entry for entry in self.models if entry.can_play(deck, against)]

    def with_entry(self, entry: ModelEntry) -> "Manifest":
        """This manifest with `entry` added, or in place of the entry with its id."""
        others = tuple(other for other in self.models if other.id != entry.id)
        return Manifest(tuple(sorted(others + (entry,), key=lambda e: e.id)))


def problems(manifest: Manifest) -> list[str]:
    """What keeps the manifest's models from loading for everyone (checked by the tests, so by a
    pull request that adds a model): each one uploaded, with its repo, digests and known decks."""
    found = []
    ids = [entry.id for entry in manifest.models]
    found += [f"{model_id}: listed twice" for model_id in sorted({i for i in ids if ids.count(i) > 1})]
    for entry in manifest.models:
        if not MODEL_ID.fullmatch(entry.id):
            found.append(f"{entry.id}: an id is lower case letters, digits, '.', '_' and '-'")
        if not entry.repo or entry.revision is None:
            found.append(f"{entry.id}: not uploaded (no repo or no revision): export it with --upload")
        if set(dict(entry.sha256)) not in (set(FILES), set(FILES) | {GRAPH}):
            found.append(f"{entry.id}: needs the sha256 of {' and '.join(FILES)}")
        if not entry.plays:
            found.append(f"{entry.id}: plays no matchup")
        for deck in sorted({deck for side in entry.plays for deck in (side.deck, side.against)}):
            if deck not in deck_names():
                found.append(f"{entry.id}: no deck list data/decks/{deck}.json")
    return found


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _matches(folder: Path, entry: ModelEntry, files: tuple[str, ...]) -> bool:
    """Whether `folder` holds the files of `entry`, unchanged."""
    expected = dict(entry.sha256)
    return all((folder / name).is_file() and sha256(folder / name) == expected.get(name) for name in files)


def fetch(entry: ModelEntry, files: tuple[str, ...] = FILES) -> Path:
    """The folder holding the files of `entry`: the local export, or a download from the Hub.

    Downloads happen once (the Hugging Face cache keeps the files). Every file is checked against
    the digest in the manifest, so a file changed on the Hub, or a corrupted download, is refused."""
    local = LOCAL_DIR / entry.id
    if _matches(local, entry, files):
        return local
    if entry.revision is None:
        raise ValueError(f"model {entry.id!r} is not uploaded yet, and models/{entry.id}/ doesn't hold its files")
    if not entry.repo:
        raise ValueError(f"model {entry.id!r} names no Hub repo in data/models.json")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:  # pragma: no cover - the rl group installs it
        raise ValueError("downloading a model needs huggingface_hub: uv sync --group rl") from error
    paths = [
        Path(hf_hub_download(entry.repo, f"{entry.id}/{name}", revision=entry.revision)) for name in files
    ]
    folder = paths[0].parent
    if not _matches(folder, entry, files):
        raise ValueError(f"the files of model {entry.id!r} don't match their digests in data/models.json")
    return folder


# ------------------------------------------------------------------------------ the files of a model


def save(checkpoint: dict, folder: Path, entry: ModelEntry) -> ModelEntry:
    """Write a network checkpoint ({"config", "state", "vocab"}) as the files of `entry` in `folder`.

    Returns `entry` with the digests of the files."""
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in checkpoint["state"].items()}
    save_file(state, folder / "model.safetensors")
    metadata = {"format": 1, "config": checkpoint["config"], "vocab": checkpoint.get("vocab")} | entry.to_json()
    del metadata["repo"], metadata["revision"], metadata["sha256"]  # known once the files exist and are uploaded
    (folder / "model.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    return replace(entry, sha256=tuple((name, sha256(folder / name)) for name in FILES))


def read_checkpoint(folder: Path) -> dict:
    """The checkpoint ({"config", "state", "vocab"}) saved in `folder`."""
    from safetensors.torch import load_file

    metadata = json.loads((folder / "model.json").read_text())
    if metadata.get("format") != 1:
        raise ValueError(f"model format {metadata.get('format')!r} is not known to this version of the code")
    return {"config": metadata["config"], "state": load_file(folder / "model.safetensors"), "vocab": metadata["vocab"]}


def load_net(model_id: str, manifest: Manifest | None = None):
    """The PolicyValueNet of a published model, downloaded if needed."""
    from .network import PolicyValueNet

    manifest = manifest or Manifest.read()
    return PolicyValueNet.from_checkpoint(read_checkpoint(fetch(manifest.get(model_id))))
