# Distributing the game with trained models

**English** / [Français](build-play.fr.md)

Each build produces **one archive for the operating system and processor of the build machine**.
Players extract the archive and open the app. The game opens in their default browser.
They don’t need Python, `uv` or a Hugging Face account.

## Publish a release with GitHub Actions

Once the commit you want to distribute includes the [workflow](../.github/workflows/release.yml)
and scripts, push **a new tag** pointing to that commit. Any tag name works. For example,
if `v0.1.0` is available, you can use it for the first release.

```sh
git tag -a v0.1.0 -m "PTCG Play v0.1.0"
git push origin refs/tags/v0.1.0
```

[Follow the build in Actions](https://github.com/alois-de-la-comble/ptcg-rl/actions/workflows/release.yml).
Give players the link to the [latest release](https://github.com/alois-de-la-comble/ptcg-rl/releases/latest).
Push tags separately. GitHub [doesn’t trigger the event when you push more than three tags at once](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#push).
Moving or deleting an existing tag won’t publish a release.

1. The workflow creates a draft using the automatic `GITHUB_TOKEN` with `contents: write`
   permission. You don’t need a personal secret.
2. Four machines build the archives in parallel. CI installs the [`play-build` group](../pyproject.toml),
   including CPU-only PyTorch on Windows and Linux.
   It skips TensorBoard. Each machine extracts its archive, starts the game and
   [plays a move against each model](../scripts/check_play.py) with the Hub offline.
3. The machines upload files directly to the draft. Actions keeps no intermediate artifacts
   or dependency caches. Each file must be [smaller than 2 GiB](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas).
4. [The release script](../scripts/release_play.py) checks all four files and the commit the tag
   points to. It publishes the release before deleting older releases created by this workflow
   and their files. Git tags and manual releases stay intact. Keep the hidden comment at the
   top of the release notes so the script can identify the releases it manages.

**If something fails**, the last working release stays online. A failed build deletes the draft.
In Actions, select **Re-run all jobs** to recreate it. If cleanup failed after publication,
rerunning the workflow or pushing the next tag resumes cleanup. Two releases may therefore
coexist briefly. GitHub [queues releases](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency).
The workflow run number determines which release is newest, even for nonnumeric tags.
Rerunning an older workflow run never replaces a newer release.

### If GitHub cannot find an ARM64 Mac

The previous release stays available until the new one is published. To finish publishing
from an Apple Silicon Mac, use a tag that includes the `upload-macos` command and the `play-build` group.
You need the GitHub CLI (`gh`) and an account with permission to publish releases.
Replace `v0.1.1` with the target tag.

From the repository root, build in a clean checkout of the tag while the macOS job
waits for a runner.

```sh
tag=v0.1.1
git fetch origin "refs/tags/$tag:refs/tags/$tag"
git worktree add --detach "../ptcg-play-$tag" "refs/tags/$tag"
cd "../ptcg-play-$tag"
uv run --isolated --locked --only-group play-build python -X utf8 -m scripts.build_play
```

Once all three Windows and Linux jobs succeed, **while the draft still exists** and
if the macOS job is still waiting, publish from the same checkout.

```sh
GITHUB_REPOSITORY=alois-de-la-comble/ptcg-rl uv run --no-project --python 3.13 python scripts/release_play.py upload-macos "$tag"
```

The script checks the commit, the three files uploaded by Actions and the local game.
It uploads the Mac archive without overwriting an existing file, verifies its SHA-256
checksum and publishes all four archives together. Wait for confirmation that the release
is live before cancelling the remaining job. If GitHub already deleted the draft after
a failure, select **Re-run all jobs** and reuse the archive for the same tag.

## Update the game

Open the local game page from an official archive with [update support](../ptcg_rl/play_updates.py).
Players on `v0.1.0` need to install a compatible archive manually once.

1. The page checks GitHub Releases when it opens and every six hours while it stays open.
   If a check fails, the page retries after five minutes. You can keep playing offline.
2. **Download** shows the size of the archive. Choose **Later** to dismiss the offer.
   Open ⚙ and choose **Version** to see it again.
3. After choosing **Download**, wait for the ready message. Finish or export your game,
   click **Quit**, then reopen the original app. Check the version in the ⚙ menu.
   Restarting does not automatically restore the game.

The app checks the size, SHA-256 reported by GitHub and build metadata for the matching platform.
It stages the game and models in `.ptcg-updates/` in the extracted folder on Windows and Linux
or in `~/Library/Application Support/ptcg-play/.ptcg-updates/` on macOS.
Allow space for both the download and the
extracted folder. Versions share the image cache. After the new server starts, it retires
unused older updates and keeps the original bundle. Add `--original` to your usual command
to launch that bundle with updates disabled. On macOS, use
`open ptcg-play.app --args --original` after quitting.

Checks are disabled in source checkouts, local builds without release metadata and servers
listening on the network. The `upload-macos` command adds the draft’s metadata before testing
and publishing. Use the repository owner’s GitHub account for the game to accept this Mac archive.

## 1. Choose the build machines

[PyInstaller](https://pyinstaller.org/en/stable/) builds for the operating system it runs on.
Use a native machine, VM or CI job for each target, all at the same Git revision.
For the following targets, [uv.lock](../uv.lock) lists a PyTorch 2.15.0 wheel for Python 3.13,
the version [this repository uses](../.python-version).

| Build machine | Expected archive in `dist/` | Local testing |
|---|---|---|
| macOS 14+ Apple Silicon | `ptcg-play-macos-arm64.tar.gz` | Tested on an ARM64 Mac |
| Windows x64 | `ptcg-play-windows-x86_64.zip` | Still to test on Windows |
| Linux x86-64 | `ptcg-play-linux-x86_64.tar.gz` | Still to test on Linux |
| Linux ARM64 | `ptcg-play-linux-arm64.tar.gz` | Still to test on Linux |

A matching wheel doesn’t guarantee that the archive will work. The current lockfile lists
no PyTorch wheel for Intel Macs. On Linux, the wheels target `manylinux_2_28`.
Build on the oldest glibc-based distribution you intend to support that accepts all the
dependencies ([Linux compatibility](https://pyinstaller.org/en/stable/usage.html#making-gnu-linux-apps-forward-compatible)).

## 2. Build on each machine

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the commands below
from the repository root. The [build script](../scripts/build_play.py) uses the `play-build` group
to install PyInstaller and the inference dependencies together. Both recipes leave your development
`.venv` intact.

**macOS** uses an isolated environment with versions from [uv.lock](../uv.lock).

```sh
uv run --isolated --locked --only-group play-build python -X utf8 -m scripts.build_play
```

**Windows and Linux** use a fresh build environment. The training lock includes CUDA on Linux,
so these builds select CPU wheels explicitly. The group pins direct dependencies and
`uv pip install` resolves transitive dependencies separately from `uv.lock`.

```sh
uv venv --python 3.13 dist/play-env
uv pip install --python dist/play-env --torch-backend cpu --group play-build
uv run --no-project --python dist/play-env python -X utf8 -m scripts.build_play
```

The first build needs internet access to download dependencies and models missing from the cache.
The script prints the archive path when it finishes. Rebuilding for the same target overwrites
the previous archive. Keep a copy of each version if you need it.

- The script validates [data/models.json](../data/models.json), then uses
  [fetch](../ptcg_rl/rl/hub.py) to verify SHA-256 checksums and copy
  `model.json` and `model.safetensors` for each published model. To add a model,
  [publish it and update the manifest](publishing-models.md), then rebuild.
  Private checkpoints in `runs/` stay out of the archive.
- [One-folder mode](https://pyinstaller.org/en/stable/operating-mode.html) avoids extracting
  PyTorch on every launch. Distribute **the entire archive**. It excludes card scans.
  The Mac app downloads scans into `~/Library/Caches/ptcg-play/images/`. On Windows and
  Linux, keep `_internal/` next to the executable and use a writable folder for the game.

## 3. Test the archive as a player

On Apple Silicon, run the same check as CI before sharing the archive.

```sh
uv run --no-project --python 3.13 python -X utf8 scripts/check_play.py dist/ptcg-play-macos-arm64.tar.gz
```

The [check](../scripts/check_play.py) extracts the archive, verifies the library layout and signature,
plays a move against each model with the Hub offline and checks that the game quits cleanly.
With PyInstaller 6.22.3 and PyTorch 2.15.0, our Apple Silicon build went from **283.77 to 174.56 MiB**
compressed and **1,017.60 to 572.55 MiB** extracted (sum of regular file sizes, excluding symlinks).
These measurements include the single published model and may change with the contents.

The old `--group rl --with pyinstaller` command split PyInstaller and PyTorch across environments.
PyInstaller collected six libraries twice. In a healthy build, `Contents/Frameworks/libtorch_cpu.dylib`
points to `torch/lib/libtorch_cpu.dylib` inside that directory. The check compares file identities
after extraction so it catches separate copies even if their bytes match.

Extract the archive outside the repository. Open the following file from your file manager.

| Platform | File |
|---|---|
| macOS | `ptcg-play.app` |
| Windows | `ptcg-play/ptcg-play.exe` |
| Linux | `ptcg-play/ptcg-play` (choose **Run** if prompted) |

1. Check that the game opens in your browser without a console window. The app uses
   port 8000 if available. Otherwise the OS assigns a free port.
2. Pick **Absolutions** on both sides, choose **alois-destiny-mirror-v1** under **Opponent**
   and click **New game**. Play a move and check that the game advances.
   Adjust this test if the manifest changes. The default opponent is `random`.
3. With internet access, check that the card images appear. If the first launch is offline,
   you can still play using the card names.
4. Reload the page and check that your game continues. Click **Quit** and confirm to stop
   the app for all tabs. If no tab connects within 30 seconds of launch or the last
   disconnection, the app exits. The Python CLI stays running until you press **Ctrl+C**.

### Check that the archive includes the weights

Use a fresh extraction and an empty Hugging Face cache. Seed 42 simply reproduces the same deal.
Run the command for your platform, then play a move in the browser. Seeing a model in the menu
alone doesn’t tell you whether it loads.

**macOS and Linux**

Run inside the extracted folder. On macOS, use `./ptcg-play.app/Contents/MacOS/ptcg-play` in place of `./ptcg-play`.

```sh
HF_HUB_OFFLINE=1 HF_HUB_CACHE="$(mktemp -d)" ./ptcg-play --agent policy:model=alois-destiny-mirror-v1 --seed 42
```

**Windows, in a new PowerShell window that you close after the test**

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_CACHE = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
.\ptcg-play.exe --agent policy:model=alois-destiny-mirror-v1 --seed 42
```

This test blocks access to the Hub. Images come from a separate service.
If the test fails, look for both model files under `_internal/models/alois-destiny-mirror-v1/`
or `ptcg-play.app/Contents/Resources/models/alois-destiny-mirror-v1/` on macOS.

The build does not provide an installer, publisher signing or notarization. Before public
distribution, test the download and launch on a machine for each target.
