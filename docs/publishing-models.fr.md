# Publier et télécharger des modèles entraînés

[English](publishing-models.md) / **Français**

**Vous avez entraîné un modèle ? Partagez-le.** Un modèle performant ou original peut offrir un adversaire plus fort, couvrir un nouveau duel de decks ou permettre de comparer plusieurs méthodes d’entraînement. Publiez le vôtre sur le Hub Hugging Face et ouvrez une pull request pour l’ajouter à la liste. Une fois la modification intégrée, toute personne qui clone le dépôt peut choisir votre modèle dans le navigateur, où votre nom figure à côté du sien.

Ce guide explique comment partager votre modèle et comment le code retrouve et télécharge les fichiers. Pour publier, il suffit de trois commandes et d’une pull request. Pour télécharger, choisissez simplement le modèle dans le navigateur.

## Pourquoi ce fonctionnement

**Où sont stockés les fichiers ?** Les poids vont dans un **dépôt de modèles** [Hugging Face](https://huggingface.co), un dépôt Git du Hub conçu pour les fichiers de modèles. Chaque personne utilise son propre dépôt. L’hébergement des modèles publics est gratuit, tout le monde peut les télécharger sans compte et chaque envoi crée un commit, ce qui permet de demander une version précise d’un fichier.

**Pourquoi conserver la liste des modèles avec le code ?** Pour charger un réseau, il faut du code compatible avec celui de l’entraînement. L’encodeur doit produire les entrées attendues par le réseau et les couches doivent correspondre aux poids. Par exemple, `runs/clone-feat/latest.pt` a été entraîné sur une branche dont le réseau avait un paramètre supplémentaire. Le code de `main` refuse de le charger. La liste des modèles partagés se trouve donc dans ce dépôt, dans le fichier `data/models.json`, appelé **manifeste**. Chaque commit ne liste que les modèles qu’il peut faire jouer. L’ajout d’un modèle passe par une pull request classique.

**Pourquoi préciser les duels de decks ?** Un **matchup** est une confrontation entre deux decks, par exemple Absolutions contre Absolutions. Le modèle apprend à jouer un deck face à un deck adverse, soit un **côté** du matchup. Un modèle entraîné à jouer Absolutions contre Gardevoir n’a jamais joué Gardevoir et ne peut donc pas prendre l’autre côté. Certains modèles apprennent à jouer plusieurs côtés en parallèle. Le manifeste les énumère pour chaque modèle et le jeu ne propose le modèle que dans les configurations correspondantes.

**Quels fichiers vérifier ?** Réservez les checkpoints PyTorch (`.pt`) à vos expériences de confiance. Ils peuvent contenir du code exécutable. Pour partager un modèle, le script isole les poids dans un fichier safetensors et exporte un graphe ONNX autonome. Les empreintes SHA-256 garantissent l’intégrité des fichiers. Examinez aussi la provenance du graphe avant d’intégrer une contribution.

## Contenu d’un modèle partagé

Chaque modèle porte un **identifiant** comme `absolutions-mirror-v1`. Sur le Hub, il occupe le dossier `<id>/` du dépôt de modèles de son auteur. Les nouveaux exports contiennent trois fichiers. Les anciens peuvent ne pas avoir de graphe.

| Fichier | Contenu |
|---|---|
| `model.onnx` | Graphe autonome pour la version portable, avec ses poids |
| `model.safetensors` | Poids du réseau |
| `model.json` | Dimensions du réseau, noms des lignes de ses tables de plongements (pour permettre le chargement après l’ajout de cartes), identifiant, auteur, côtés joués et notes |

Voici l’entrée correspondante dans le manifeste.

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

- `author` indique qui a entraîné le modèle. Le navigateur affiche ce nom à côté de l’identifiant du modèle.
- `repo` désigne le dépôt du Hub qui contient le dossier du modèle.
- `revision` désigne le commit de ce dépôt qui contient les fichiers du modèle. Le code télécharge précisément ce commit, donc un envoi ultérieur ne modifie pas le modèle partagé.
- `sha256` donne l’empreinte de chaque fichier. Le code refuse tout fichier téléchargé dont l’empreinte diffère, qu’il ait été modifié sur le Hub ou corrompu.
- `plays` liste les côtés jouables. Le modèle joue `deck` face à `against`. Les noms des decks correspondent aux fichiers `data/decks/<name>.json`.
- `notes` décrit l’entraînement et les performances du modèle. Dans le navigateur, les joueurs voient ces notes en survolant le modèle.

## Partager votre modèle

### 1. Entraîner le modèle

Choisissez votre méthode. Le [guide Ubuntu](training-on-ubuntu.fr.md) détaille les étapes et [Apprendre en jouant](https://alois-de-la-comble.github.io/ptcg-rl/ppo.fr.html) explique le fonctionnement de l’entraînement. Partez d’une branche `main` à jour pour que le modèle soit compatible avec le code utilisé par les autres joueurs. Vous pouvez essayer une nouvelle méthode, prolonger l’entraînement ou ajouter un matchup.

### 2. Mesurer ses performances

Les joueurs se fient aux notes pour choisir un modèle. Donnez-leur un résultat chiffré. Le test habituel consiste à affronter l’agent heuristique `greedy` sur des graines jamais utilisées à l’entraînement.

```bash
OMP_NUM_THREADS=1 uv run python scripts/simulate.py --agents policy:checkpoint=runs/<run>/latest.pt greedy \
    --games 2000 --workers 8 --first-seed 3000000000000000
```

À l’étape suivante, indiquez le taux de victoire dans `--notes` avec quelques mots sur la méthode d’entraînement.

### 3. Envoyer les fichiers

Il vous faut un compte Hugging Face et un **jeton d’écriture** (Settings → Access Tokens sur huggingface.co). Connectez-vous une fois sur la machine qui contient le checkpoint.

```bash
hf auth login
```

Exportez ensuite le checkpoint, envoyez les fichiers vers votre dépôt de modèles et ajoutez le modèle au manifeste.

```bash
uv run --group export python scripts/export_model.py runs/<run>/latest.pt --id <your-name>-absolutions-mirror-v1 \
    --plays absolutions:absolutions --notes "PPO 1,000 iterations from the greedy clone; 64% against greedy over 2,000 games" \
    --upload --repo <your Hub user name>/ptcg-rl-models
```

- `--id` accepte les lettres minuscules, les chiffres et les caractères `.`, `_` et `-`. Commencez par votre nom pour éviter les doublons.
- `--plays deck:against` décrit un côté. Répétez l’option pour un modèle qui en joue plusieurs (`--plays absolutions:gardevoir --plays gardevoir:absolutions`).
- `--repo` désigne votre dépôt de modèles. Le script le crée au besoin. Par défaut, `--author` reprend votre nom d’utilisateur sur le Hub.
- Le script ne garde que le réseau du checkpoint (`latest.pt` contient aussi l’optimiseur et les versions précédentes), écrit les fichiers dans `models/<id>/` (hors Git) et les envoie.

Le groupe `export` reste facultatif pour les expériences. Le script compare les logits et la valeur du graphe à PyTorch sur une ouverture, une position plus fournie et une ouverture avec remplissage. Il impose une erreur absolue maximale de `0,0001` et exige `-inf` sur les options masquées. Cette marge empirique vaut environ deux fois l’écart maximal observé sur `alois-destiny-mirror-v1` sur Mac ARM64. Un échec bloque l’envoi. Vous pouvez continuer à jouer avec votre checkpoint local.

### 4. Ouvrir une pull request

Sur une branche de votre fork, créez un commit avec la nouvelle entrée de `data/models.json`, puis ouvrez une pull request.

```bash
git checkout -b add-<your model id>
git add data/models.json && git commit -m "feat: share <your model id>"
```

Avant d’ouvrir la pull request, lancez les tests. Le fichier `tests/test_hub.py` vérifie que chaque modèle du manifeste a été publié, indique son dépôt et ses empreintes, et joue uniquement des decks existants.

```bash
uv run pytest -q tests/test_hub.py
```

Dans la pull request, expliquez comment vous avez entraîné le modèle et collez le résultat du match. La revue comprend quelques parties contre le modèle. Après intégration, il apparaît dans la liste des adversaires de tous les joueurs.

**Ne réutilisez jamais un identifiant.** Publiez un modèle réentraîné sous un nouvel identifiant comme `-v2`. Le script refuse tout identifiant déjà publié, sinon les joueurs qui utilisent l’ancienne version recevraient la nouvelle sans le savoir.

**Essayer un modèle avant de le partager.** Omettez `--upload`. Le modèle est écrit dans `models/<id>/` et ajouté au manifeste avec `"revision": null`. Il fonctionne uniquement sur votre machine. Gardez cette entrée hors des commits et relancez la commande avec `--upload` quand le modèle est prêt.

## Jouer contre un modèle partagé

**Dans le navigateur.** Lancez le serveur de jeu, puis choisissez votre deck, le deck adverse et l’adversaire au-dessus du plateau.

```bash
uv run python scripts/play.py
```

La liste propose les agents intégrés (`random`, `greedy`…), qui jouent tous les decks, et les modèles partagés capables de jouer le côté adverse de ce matchup, accompagnés du nom de leur auteur. La première partie télécharge le modèle en une ou deux secondes. Les suivantes utilisent le cache.

**Partout où vous indiquez un agent.** Utilisez `policy:model=<id>` pour un modèle partagé et `policy:checkpoint=<path>` pour un fichier local.

```bash
uv run python scripts/play.py --agent policy:checkpoint=runs/<run>/latest.pt
uv run python scripts/play.py --agent policy:model=absolutions-mirror-v1
uv run python scripts/simulate.py --agents policy:model=absolutions-mirror-v1 greedy --games 200
```

```python
from ptcg_rl.agents import make_agent

agent = make_agent("policy:model=absolutions-mirror-v1,sample=1,temperature=0.5")
```

Depuis les sources, les deux commandes de jeu utilisent PyTorch. La version portable propose les modèles embarqués avec ONNX Runtime sur CPU et refuse les `.pt`. Le jeu choisit par défaut le meilleur coup. Avec `sample=1`, les générateurs aléatoires diffèrent entre les deux moteurs, donc une graine identique peut mener à des coups différents.

## Emplacement des fichiers

Depuis les sources, seuls les poids et les métadonnées JSON sont nécessaires. Le code cherche dans deux emplacements, dans cet ordre.

1. `models/<id>/`, si les fichiers ont les empreintes indiquées dans le manifeste. La machine qui a exporté le modèle évite ainsi de le télécharger à nouveau.
2. Le cache Hugging Face (`~/.cache/huggingface/hub`), avec téléchargement du commit du modèle à la première utilisation.

Définissez `HF_HUB_OFFLINE=1` pour interdire les téléchargements, par exemple en avion. Les modèles déjà en cache restent disponibles.

Dans `ptcg_rl/rl/hub.py`, `Manifest` lit le manifeste, `Manifest.models_for(deck, against)` liste les modèles jouables pour un côté, `fetch` trouve ou télécharge les fichiers d’un modèle, `load_net` construit son réseau et `problems` recense les problèmes qui empêcheraient les autres joueurs de charger le modèle.

## Dépannage

- **`model X is not uploaded yet`.** L’entrée contient `"revision": null` et le dossier `models/X/` est absent de cette machine. Le modèle a été exporté sans `--upload`. Publiez-le depuis la machine qui le contient.
- **`the files of model X don't match their digests`.** Les fichiers du Hub ou du cache diffèrent des fichiers partagés. Supprimez le dossier du modèle dans `~/.cache/huggingface/hub` et réessayez. Si le problème persiste, le dépôt du Hub a été modifié à la main. Publiez sous un nouvel identifiant.
- **`model X doesn't play A against B`.** Le navigateur ou le serveur a demandé un matchup absent du manifeste pour ce modèle.
- **`NetConfig.__init__() got an unexpected keyword argument`** à l’export. Le checkpoint vient d’une branche dont le réseau diffère de celui de la branche actuelle. Exportez-le depuis sa branche d’origine ou réentraînez-le sur `main`.
- **`401` ou `403` à l’envoi.** Reconnectez-vous avec un jeton d’écriture (`hf auth login`).
