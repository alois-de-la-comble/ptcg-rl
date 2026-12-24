# Distribuer le jeu avec les modèles entraînés

[English](build-play.md) / **Français**

Chaque build produit **une archive pour le système et le processeur de la machine de build**.
Le joueur décompresse l’archive et lance l’application. Le jeu s’ouvre dans son navigateur par défaut.
Il n'a besoin ni de Python, ni de `uv`, ni d'un compte Hugging Face.

## Publier une version avec GitHub Actions

Une fois le [workflow](../.github/workflows/release.yml) et les scripts présents dans le
commit à distribuer, pousser **un nouveau tag** sur ce commit. Tous les noms de tags sont
acceptés. Par exemple, pour une première version `v0.1.0` si ce tag est libre,

```sh
git tag -a v0.1.0 -m "PTCG Play v0.1.0"
git push origin refs/tags/v0.1.0
```

Suivre [le build dans Actions](https://github.com/alois-de-la-comble/ptcg-rl/actions/workflows/release.yml).
Le lien à communiquer aux joueurs est [la dernière release](https://github.com/alois-de-la-comble/ptcg-rl/releases/latest).
Pousser les tags séparément. GitHub [ne déclenche pas l'événement au-delà de trois tags dans
un même push](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#push).
Déplacer ou supprimer un tag existant ne déclenche aucune publication.

1. Le workflow prépare un brouillon avec le jeton automatique `GITHUB_TOKEN` et le droit
   `contents: write`. Aucun secret personnel n'est nécessaire.
2. Quatre machines construisent les archives en parallèle. La CI installe le
   [groupe `play-build`](../pyproject.toml), dont PyTorch CPU sous Windows et
   Linux. Elle n'installe pas TensorBoard. Chaque machine extrait son archive, démarre
   le jeu et [joue un coup contre chaque modèle](../scripts/check_play.py) avec le Hub hors ligne.
3. Les machines envoient directement les fichiers au brouillon. Aucun artefact intermédiaire
   ni cache de dépendances Actions n'est conservé. Chaque fichier doit rester
   [strictement sous 2 Gio](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas).
4. [Le script de publication](../scripts/release_play.py) vérifie les quatre fichiers et le commit
   du tag. Il publie la release avant de supprimer les anciennes releases de ce workflow
   et leurs fichiers. Les tags Git et les releases manuelles restent intacts. Conserver
   le commentaire invisible au début des notes de release, qui identifie les versions gérées.

**En cas d'échec**, la dernière version fonctionnelle reste en ligne. Un build échoué
entraîne la suppression du brouillon. Dans Actions, utiliser **Re-run all jobs** pour le
recréer. Si le nettoyage a échoué après publication, la relance ou le prochain tag
reprend le nettoyage. Deux versions peuvent donc coexister temporairement. Les publications
sont [mises en file](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency).
Le numéro d'exécution du workflow détermine la version la plus récente, même pour des tags
non numériques. Relancer une ancienne exécution ne remplace jamais une version plus récente.

### Si GitHub ne trouve pas de Mac ARM64

La version précédente reste disponible tant que la nouvelle n'est pas publiée.
Pour terminer la publication depuis un Mac Apple Silicon, utiliser la procédure ci-dessous
avec un tag qui contient la commande `upload-macos` et le groupe `play-build`. Elle nécessite GitHub CLI (`gh`) avec
un compte autorisé à publier. Remplacer `v0.1.1` par le tag visé.

Depuis la racine du dépôt, construire dans une copie propre du tag pendant que le job
macOS attend une machine.

```sh
tag=v0.1.1
git fetch origin "refs/tags/$tag:refs/tags/$tag"
git worktree add --detach "../ptcg-play-$tag" "refs/tags/$tag"
cd "../ptcg-play-$tag"
uv run --isolated --locked --only-group play-build python -X utf8 -m scripts.build_play
```

Une fois les trois jobs Windows et Linux réussis, **pendant que le brouillon existe encore**
et si macOS est toujours en attente, lancer la publication depuis cette même copie.

```sh
GITHUB_REPOSITORY=alois-de-la-comble/ptcg-rl uv run --no-project --python 3.13 python scripts/release_play.py upload-macos "$tag"
```

Le script contrôle le commit, les trois fichiers envoyés par Actions et le fonctionnement du
jeu local. Il envoie l'archive Mac sans écraser un fichier existant, vérifie son SHA-256 puis
publie les quatre archives ensemble. Attendre la confirmation de publication avant
d'annuler le job restant. Si GitHub a déjà supprimé le brouillon après un échec,
relancer **Re-run all jobs** et réutiliser l'archive du même tag.

## Mettre à jour le jeu

Avec une archive officielle équipée du [système de mise à jour](../ptcg_rl/play_updates.py),
ouvrir la page du serveur local. La version `v0.1.0` en est dépourvue. Il faut donc
installer une première archive compatible à la main.

1. La page vérifie les releases GitHub à l’ouverture, puis toutes les six heures si elle
   reste ouverte. En cas d’échec, elle réessaie après cinq minutes. Le jeu reste disponible.
2. **Download** affiche la taille du téléchargement. **Later** permet de continuer à jouer.
   Pour retrouver la proposition, ouvrir ⚙ puis **Version**.
3. Après avoir cliqué sur **Download**, attendre le message de fin. Terminer ou exporter
   la partie, cliquer sur **Quitter**, puis rouvrir l’application d’origine.
   Vérifier la version dans le menu ⚙.
   Le redémarrage ne restaure pas automatiquement la partie.

L’application vérifie la taille, le SHA-256 communiqué par GitHub et la version de l’archive
pour la même plateforme. Elle prépare le jeu et les modèles dans `.ptcg-updates/` dans
le dossier extrait sous Windows et Linux ou dans
`~/Library/Application Support/ptcg-play/.ptcg-updates/` sous macOS.
Prévoir de la place pour l’archive et sa décompression. Le cache des images reste partagé.
Une fois le nouveau serveur démarré, il retire les anciennes mises à jour inutilisées
et conserve toujours la version d’origine. Pour la lancer sans mise à jour,
ajouter `--original` à la commande habituelle. Sous macOS, après avoir quitté le jeu,
utiliser `open ptcg-play.app --args --original`.

La vérification est désactivée depuis les sources, avec un build local sans métadonnées
ou si le serveur écoute sur le réseau. La commande `upload-macos` ajoute les métadonnées
du brouillon avant le test et la publication. Pour que le jeu accepte cette archive Mac,
utiliser le compte GitHub propriétaire du dépôt.

## 1. Choisir les machines de build

[PyInstaller](https://pyinstaller.org/en/stable/) construit pour le système sur lequel il s'exécute.
Utiliser une machine, une VM ou un job de CI natif par cible, avec la même révision Git.
Voici les cibles pour lesquelles [uv.lock](../uv.lock) référence une roue PyTorch 2.15.0
pour Python 3.13, la version de [ce dépôt](../.python-version).

| Machine de build | Archive attendue dans `dist/` | Validation locale |
|---|---|---|
| macOS 14+ Apple Silicon | `ptcg-play-macos-arm64.tar.gz` | Testée sur Mac ARM64 |
| Windows x64 | `ptcg-play-windows-x86_64.zip` | À tester sur Windows |
| Linux x86-64 | `ptcg-play-linux-x86_64.tar.gz` | À tester sur Linux |
| Linux ARM64 | `ptcg-play-linux-arm64.tar.gz` | À tester sur Linux |

La disponibilité d'une roue ne garantit pas la compatibilité de l'archive. Le verrou actuel
ne propose pas de roue PyTorch pour Mac Intel. Sous Linux, les roues ciblent `manylinux_2_28`.
Construire sur la plus ancienne distribution glibc visée qui accepte toutes les dépendances
([compatibilité Linux](https://pyinstaller.org/en/stable/usage.html#making-gnu-linux-apps-forward-compatible)).

## 2. Construire sur chaque machine

Installer [uv](https://docs.astral.sh/uv/getting-started/installation/) puis exécuter les commandes
ci-dessous depuis la racine du dépôt. Le groupe `play-build` réunit PyInstaller et les dépendances
d’inférence du [script de build](../scripts/build_play.py) dans un même environnement.
Les deux procédures préservent le `.venv` de développement.

**Sous macOS**, utiliser un environnement isolé avec les versions de [uv.lock](../uv.lock).

```sh
uv run --isolated --locked --only-group play-build python -X utf8 -m scripts.build_play
```

**Sous Windows et Linux**, créer un environnement dédié. Le verrou d’entraînement inclut CUDA
sous Linux, d’où la sélection explicite des roues CPU. Le groupe fixe les versions des dépendances
directes et `uv pip install` résout les dépendances transitives indépendamment de `uv.lock`.

```sh
uv venv --python 3.13 dist/play-env
uv pip install --python dist/play-env --torch-backend cpu --group play-build
uv run --no-project --python dist/play-env python -X utf8 -m scripts.build_play
```

Le premier build nécessite Internet pour les dépendances et les modèles absents du cache.
Le script affiche le chemin de l'archive à la fin. Un nouveau build de la même cible remplace
l'archive précédente. Conserver une copie par version si nécessaire.

- Le script valide [data/models.json](../data/models.json), puis utilise
  [fetch](../ptcg_rl/rl/hub.py) pour vérifier les empreintes SHA-256 et copier
  `model.json` et `model.safetensors` de chaque modèle publié. Pour ajouter un modèle,
  [le publier et mettre à jour le manifeste](publishing-models.fr.md), puis reconstruire.
  Les checkpoints privés de `runs/` restent hors de l'archive.
- Le [format dossier](https://pyinstaller.org/en/stable/operating-mode.html) évite d'extraire
  PyTorch à chaque lancement. Distribuer **l’archive entière**. Elle ne contient aucune
  illustration de carte. L’application Mac télécharge les images dans
  `~/Library/Caches/ptcg-play/images/`. Sous Windows et Linux, garder `_internal/` à côté
  de l’exécutable et placer le jeu dans un dossier accessible en écriture.

## 3. Tester l'archive comme un joueur

Sur Mac Apple Silicon, effectuer le même contrôle que la CI avant de partager l’archive.

```sh
uv run --no-project --python 3.13 python -X utf8 scripts/check_play.py dist/ptcg-play-macos-arm64.tar.gz
```

Le [contrôle](../scripts/check_play.py) extrait l’archive, vérifie les bibliothèques et la signature,
joue un coup contre chaque modèle avec le Hub hors ligne et vérifie que le jeu se ferme proprement.
Avec PyInstaller 6.22.3 et PyTorch 2.15.0, notre build Apple Silicon est passé de **283,77 à 174,56 Mio**
au téléchargement et de **1 017,60 à 572,55 Mio** après extraction (somme des tailles des fichiers
ordinaires, hors liens symboliques). Ces mesures incluent le seul modèle publié et dépendent du contenu.

L’ancienne commande `--group rl --with pyinstaller` séparait PyInstaller et PyTorch dans deux
environnements. PyInstaller collectait alors six bibliothèques en double. Dans le build corrigé,
`Contents/Frameworks/libtorch_cpu.dylib` pointe vers `torch/lib/libtorch_cpu.dylib` dans ce même dossier.
Le contrôle vérifie que les deux chemins désignent le même fichier après extraction, ce qui permet
de détecter deux copies même si leur contenu est identique.

Extraire l’archive en dehors du dépôt. Ouvrir le fichier depuis le gestionnaire de fichiers.

| Système | Fichier |
|---|---|
| macOS | `ptcg-play.app` |
| Windows | `ptcg-play/ptcg-play.exe` |
| Linux | `ptcg-play/ptcg-play` (choisir **Exécuter** si nécessaire) |

1. Vérifier que le jeu s’ouvre dans le navigateur sans fenêtre de terminal.
   L’application utilise le port 8000 s’il est disponible. Sinon, le système attribue un port libre.
2. Sélectionner **Absolutions** des deux côtés, puis **alois-destiny-mirror-v1** dans
   **Opponent** et cliquer sur **New game**. Jouer un coup et vérifier que la partie avance.
   Adapter ce test si le manifeste change. Le lancement par défaut utilise `random`.
3. Vérifier la présence des illustrations avec Internet. Sans connexion au premier lancement,
   les cartes restent jouables avec leur nom.
4. Recharger la page et vérifier que la partie continue. Cliquer sur **Quitter** et confirmer
   pour arrêter l’application dans tous les onglets. Si aucun onglet ne se connecte dans
   les 30 secondes suivant le lancement ou la dernière déconnexion, l’application s’arrête.
   Avec la commande Python, le serveur reste actif jusqu’à **Ctrl+C**.

### Vérifier que les poids sont bien embarqués

Faire ce test sur une nouvelle extraction avec un cache Hugging Face vide. La graine 42
sert uniquement à rejouer la même donne. Lancer l'une des commandes suivantes puis jouer
un coup dans le navigateur. Un modèle présent dans le menu ne suffit pas à vérifier le chargement.

**macOS et Linux**

Depuis le dossier extrait, sous macOS, remplacer `./ptcg-play` par `./ptcg-play.app/Contents/MacOS/ptcg-play`.

```sh
HF_HUB_OFFLINE=1 HF_HUB_CACHE="$(mktemp -d)" ./ptcg-play --agent policy:model=alois-destiny-mirror-v1 --seed 42
```

**Windows, dans une nouvelle fenêtre PowerShell à fermer après le test**

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_CACHE = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
.\ptcg-play.exe --agent policy:model=alois-destiny-mirror-v1 --seed 42
```

Ce test bloque l'accès au Hub. Les images utilisent un service distinct.
En cas d’échec, vérifier les deux fichiers du modèle dans `_internal/models/alois-destiny-mirror-v1/`
ou, sous macOS, dans `ptcg-play.app/Contents/Resources/models/alois-destiny-mirror-v1/`.

Le build ne fournit ni installateur, ni signature d’éditeur, ni notarisation. Tester le téléchargement
et le lancement sur une machine de chaque cible avant diffusion publique.
