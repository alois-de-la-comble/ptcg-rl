# Un fichier d’expérience pour l’enregistrement, le clonage et PPO

[English](README.md) / **Français**

Utilisez **le même fichier [absolutions-flygon.json](absolutions-flygon.json)** pour les trois scripts. Depuis la racine du dépôt, lancez toute l’expérience en une commande.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json
```

Vous pouvez aussi lancer ces mêmes étapes séparément. Le fichier fournit les chemins, les dimensions du réseau, les budgets, la répartition des adversaires et les taux d’apprentissage.

```bash
uv run python scripts/clone.py record --config configs/absolutions-flygon.json
uv run python scripts/clone.py fit    --config configs/absolutions-flygon.json
uv run python scripts/train_ppo.py    --config configs/absolutions-flygon.json
```

| Paramètre JSON | Étape | Chemin dérivé dans `run` |
| --- | --- | --- |
| `matchups` | Toutes les étapes | Mêmes paires ordonnées de decks, mêmes enseignants, mêmes poids d’échantillonnage et mêmes paramètres d’adversaire propres aux matchups |
| `record` | `clone.py record` | `record.data_dir` vaut `games/` par défaut |
| `clone` | `clone.py fit` | `clone.data_dir` reprend le chemin de l’enregistrement, `clone.run_dir` vaut `clone/` par défaut |
| `train` | `train_ppo.py` | `train.run_dir` vaut `ppo/` par défaut et `train.init` vaut `clone/latest.pt` |

Le lanceur enregistre la configuration complète après résolution dans `<run>/config.json`. Passez ce fichier à n’importe laquelle des commandes pour reproduire les réglages. Les fichiers dans `games/`, `clone/` et `ppo/` décrivent chacun leur étape. Gardez le point de contrôle du clone à disposition pour l’ancrage de PPO. Réglez `train.init` sur un point de contrôle externe pour démarrer PPO à partir d’un autre modèle, ou sur `null` en JSON pour partir d’un réseau neuf. Dans les deux cas, le lanceur saute l’enregistrement et le clonage. Pour un réseau neuf, réglez `train.net`. Si vous partez d’un point de contrôle, il fournit les dimensions du réseau.

## Consulter ou surcharger la configuration

Ajoutez `--print-config` à n’importe quelle commande pour afficher le JSON résolu sans créer de dossiers ni jouer de parties. Par priorité décroissante, les options explicites de la ligne de commande priment sur le préréglage de vérification rapide (`--smoke`) s’il est actif, puis viennent le JSON, les réglages sauvegardés lors d’une reprise de PPO et les valeurs par défaut du dépôt. Une option ne modifie que son propre champ. Les listes d’adversaires d’évaluation et les tables de poids des agents sont remplacées en bloc. Un `mix` ou un `eval_opponents` explicite pour un matchup prime toujours sur les valeurs par défaut de l’étape.

Le lanceur préfixe les options des commandes autonomes avec `--record-`, `--clone-` et `--train-`. Son option `--run` sans préfixe change le dossier de toute l’expérience, chemins dérivés compris. Dans une commande autonome, `--run` désigne toujours le dossier de sortie de l’étape. Utilisez `--help` pour voir les options de ligne de commande et leurs champs JSON.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json \
  --run runs/af-test --record-workers 4 --clone-epochs 3 --train-epochs 2 \
  --train-device cuda --train-lr-scheduler constant --print-config
```

Utilisez un dossier distinct pour vérifier la chaîne sur CPU.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json --smoke --run runs/af-smoke
```

Le préréglage de vérification rapide utilise 12 parties. Avec les graines par défaut, les quatre matchups ordonnés restent représentés après la mise de côté de la partie numéro 0. Le préréglage utilise trois processus d’enregistrement, une partie par fichier, une largeur de 32, une couche, une époque de clonage et une seule itération PPO (16 parties en cours, une cible de 2 048 décisions, une époque, des mini-lots de 256), ainsi que deux parties d’évaluation par matchup et par étape. Ces budgets servent uniquement à vérifier la chaîne.

## Taux d’apprentissage

Réglez `clone.learning_rate` et `train.ppo.learning_rate` indépendamment. Choisissez `constant`, `cosine` ou `plateau` dans le champ `scheduler.kind` de chaque étape. L’exemple avec Absolutions et Flygon utilise `cosine` pour le clonage et `plateau` pour PPO. Pour fixer le taux de PPO, passez `--train-lr-scheduler constant` au lanceur ou `--lr-scheduler constant` à `train_ppo.py`. En l’absence de planificateur configuré, PPO utilise `constant` par défaut.

| Planificateur | Clonage | PPO |
| --- | --- | --- |
| `constant` | Taux fixe | Taux fixe |
| `cosine` | Du taux initial à `min_lr` sur l’ensemble des mini-lots | Du taux initial à `min_lr` sur l’ensemble des itérations. Augmenter `iterations` recalcule la courbe au point de reprise. |
| `plateau` | Minimise l’entropie croisée de la politique sur les données de validation après chaque époque. | Maximise le taux de victoire moyen après chaque évaluation, y compris la dernière. Nécessite des parties d’évaluation et au moins un adversaire. |

PPO calcule le taux de victoire exact contre chaque adversaire en divisant le nombre de victoires par le nombre de parties, puis fait la moyenne sur les adversaires de chaque matchup. Les matchups évalués ont ensuite tous le même poids. Le score est ainsi indépendant des poids d’entraînement et du nombre d’adversaires par matchup. Un nul compte pour zéro victoire. Le journal enregistre ce score sous `eval_mean_win_rate`. Les deux étapes enregistrent `learning_rate` au début de l’époque ou de l’itération et `next_learning_rate` après le passage du planificateur.

Le préréglage expose les valeurs par défaut de `ReduceLROnPlateau` de PyTorch. Elles n’ont pas été ajustées sur ces parties. La première mesure sert de référence. Avec `patience=10`, la 11e mesure consécutive sans amélioration multiplie le taux d’apprentissage par `factor=0.1`. À la fréquence d’évaluation par défaut de 50 itérations, la première baisse possible sur une évaluation périodique arrive à l’itération 600. Avec seulement 8 époques de clonage, réduisez la patience pour qu’une baisse ait un effet sur l’apprentissage.

- `threshold_mode="rel"` et `threshold=0.0001` exigent une amélioration relative strictement supérieure à 0,01 %. Choisissez `"abs"` pour mesurer une différence absolue de perte ou de taux de victoire.
- `cooldown=0` ne saute aucune mesure après une baisse. `min_lr=0` fixe le plancher. `eps=1e-8` ignore les variations inférieures ou égales à cette valeur.
- Le point de contrôle PPO contient le taux courant, le meilleur score et les compteurs de patience et de temporisation. Si le planificateur et le taux initial restent identiques, l’entraînement reprend à partir de cet état. Modifier l’un des deux démarre une nouvelle courbe. Pour changer le groupe d’adversaires d’évaluation, utilisez une nouvelle exécution afin de conserver des scores comparables.

## Reprendre un entraînement PPO

```bash
uv run python scripts/train_ppo.py --config runs/absolutions-flygon/config.json --resume --iterations 2000
# Equivalent via the launcher
uv run python scripts/train_end_to_end.py --config runs/absolutions-flygon/config.json --train-resume --train-iterations 2000
```

Les deux commandes visent 2 000 itérations au total. Vous pouvez aussi utiliser `scripts/train_ppo.py --run runs/absolutions-flygon/ppo --resume --iterations 2000` pour reprendre les derniers réglages de l’étape. Un point de contrôle manquant provoque une erreur. Relancer le lanceur sans option de reprise réutilise les fichiers d’enregistrement achevés et s’arrête si un point de contrôle existe déjà à l’emplacement visé. Pour recommencer un clonage interrompu, passez les mêmes données à `clone.py fit` et indiquez un nouveau dossier de sortie.

## Échantillonnage et budgets

[absolutions-flygon.json](absolutions-flygon.json) attribue le même poids aux deux matchs miroirs et aux deux sens du matchup entre les decks. Chaque ligne a 25 % de chances d’être tirée pour chaque nouvelle partie aux deux étapes. Ces poids de départ n’ont pas été ajustés. Le tableau montre le résultat du tirage déterministe à l’enregistrement pour les 10 000 parties par défaut, à partir de la graine `2 × 10¹⁵`. PPO effectue son propre tirage.

| Premier deck | Second deck | Parties enregistrées | Validation | Clonage |
| --- | --- | ---: | ---: | ---: |
| Absolutions | Absolutions | 2 467 | 130 | 2 337 |
| Absolutions | Flygon ex | 2 411 | 107 | 2 304 |
| Flygon ex | Absolutions | 2 516 | 128 | 2 388 |
| Flygon ex | Flygon ex | 2 606 | 135 | 2 471 |

Les deux joueurs utilisent `greedy:plan_depth=1`, la valeur par défaut actuelle de greedy. Toutes les décisions des deux joueurs d’une même partie appartiennent au même ensemble, entraînement ou validation. Les parties plus longues fournissent davantage de cibles. La profondeur 2 reste une [expérience distincte sur l’enseignant](../docs/rl-memo.fr.md#profondeur-de-planification-de-lenseignant).

Le périphérique est sélectionné automatiquement (CUDA si disponible, sinon CPU). Réglez `clone.device` et `train.device` pour choisir les périphériques explicitement.

- **L’enregistrement et le clonage** utilisent 8 processus pour l’enregistrement et l’évaluation, des fichiers de 100 parties, 8 époques de clonage, une largeur de 128, 3 couches, des mini-lots de 1 024 et un taux d’apprentissage suivant une courbe cosinus à partir de 0,001.
- **PPO** part de `clone/latest.pt` et reprend sa liste de matchups. Son taux d’apprentissage initial est de 0,0003. Le poids de l’ancrage KL part de 0,5 et descend à zéro sur 200 itérations. Le budget est de 1 000 itérations, avec une cible de 65 536 décisions par itération. Les adversaires se répartissent entre autojeu (75 %), anciennes copies du réseau (20 %) et `greedy:plan_depth=0` (5 %). Jusqu’à la première copie, l’autojeu reçoit 95 %. En autojeu, les deux côtés alimentent l’entraînement.
- **L’évaluation** joue 400 parties contre `greedy:plan_depth=0` pour chaque paire ordonnée après le clonage, puis toutes les 50 itérations PPO. Comparez chaque ligne séparément dans `clone/evaluations.jsonl` et `ppo/evaluations.jsonl`. Vérifiez la répartition effective des adversaires dans `ppo/matchups.json`.

## Suivre les matchups dans TensorBoard

Lancez `uv run tensorboard --logdir runs` et filtrez les métriques sur `absolutions:absolutions` pour suivre le match miroir aux deux étapes.

| Métrique | Mesure |
| --- | --- |
| `clone/accuracy/<matchup>` | Après chaque époque, proportion des décisions de validation où l’action la plus probable du réseau est celle de l’enseignant |
| `clone/decisions/<matchup>` | Nombre de décisions de validation utilisées pour ce taux d’accord |
| `eval/win_rate/<matchup>/<opponent>` | Part des parties gagnées contre un adversaire fixe à chaque évaluation du clonage ou de PPO |

Par défaut, `clone.eval_every` vaut `0` et le taux de victoire n’est mesuré qu’à la dernière époque. Pour évaluer toutes les N époques, passez un intervalle positif avec `--clone-eval-every N` sur le lanceur ou `--eval-every N` sur `clone.py fit`. La dernière époque est toujours évaluée une fois, sauf si l’évaluation est désactivée par `clone.eval_games=0` ou par des listes d’adversaires vides. Chaque évaluation réutilise les mêmes graines. Avec quatre matchups, un adversaire et 400 parties par paire, évaluer à chaque époque coûte 12 800 parties sur huit époques, contre 1 600 pour la dernière seule. Le planificateur du clonage continue à utiliser la perte de la politique sur la validation.

Pendant la validation du clone, les décisions sont regroupées par matchup ordonné tiré lors de l’enregistrement de la partie. Quand les deux côtés utilisent le même enseignant, les décisions des deux joueurs comptent dans la même ligne. Chaque décision compte une seule fois dans le `clone/accuracy` global. La ventilation réutilise le passage sur la validation, même si `clone.eval_games` vaut zéro. Elle requiert le `record.json` original pour les enregistrements à plusieurs matchups. Un matchup sans décision de validation ne produit aucun point de taux d’accord. La vérification rapide par défaut met de côté uniquement la partie numéro 0.

Les mêmes valeurs figurent dans `clone/clone.jsonl` et les fichiers `evaluations.jsonl` des deux étapes. Les anciennes exécutions enregistraient le match miroir Absolutions sous `eval/win_rate/<opponent>`. À la reprise de PPO, les anciens points gardent cette clé et les nouveaux utilisent la clé qui précise le matchup.

## Anciennes listes de matchups

Un tableau JSON seul, comme [matchups.json](matchups.json), fonctionne toujours. Il fournit uniquement la liste des matchups. Indiquez explicitement les chemins et les autres options.

```bash
uv run python scripts/clone.py record --config configs/matchups.json --data runs/mixed-games
uv run python scripts/clone.py fit --data runs/mixed-games --run runs/mixed-clone
uv run python scripts/train_ppo.py --init runs/mixed-clone/latest.pt --run runs/mixed
uv run python scripts/train_ppo.py --resume --run runs/mixed --iterations 2000
```

Pour lancer PPO à partir d’un réseau neuf, utilisez `uv run python scripts/train_ppo.py --config configs/matchups.json --run runs/scratch`.

## Contenu de la liste de matchups

Attribuez à chaque matchup ordonné un enseignant et une répartition d’adversaires PPO. Pour imiter un spécialiste, indiquez `"teacher": "policy:checkpoint=runs/specialist/latest.pt"` ou utilisez `policy:model=<id>` pour un modèle publié. D’après `data/models.json`, un enseignant publié doit savoir jouer des deux côtés pour servir en autojeu. S’il joue uniquement le premier deck, réglez `"opponent": "greedy"` pour n’enregistrer que les décisions du spécialiste. Les points de contrôle locaux ne déclarent aucun côté.

| Champ | Signification |
| --- | --- |
| `matchup` | Obligatoire. Dans `flygon_ex:absolutions`, l’enseignant ou l’agent PPO joue Flygon EX. Chaque joueur garde son deck quand les places sont inversées. Ajoutez `absolutions:flygon_ex` pour évaluer l’autre sens. |
| `weight` | Poids relatif positif par partie, `1` par défaut. L’enregistrement et PPO tirent une ligne à chaque nouvelle partie. Des poids de 2 et 1 donnent des probabilités de 2/3 et 1/3. Le nombre réel de parties par ligne fluctue et les parties plus longues fournissent davantage de décisions. |
| `teacher` | Agent à imiter, `greedy` par défaut. Utilisez par exemple `greedy:plan_depth=2` pour régler sa profondeur de planification. |
| `opponent` | Adversaire pendant l’enregistrement. Par défaut, on reprend l’enseignant. Deux agents spécifiés à l’identique entraînent l’enregistrement des deux joueurs. Si les spécifications diffèrent, seules les actions de l’enseignant servent de cibles. |
| `mix` | Poids des adversaires PPO pour cette ligne. Si le champ est absent, la ligne hérite des réglages globaux de la ligne de commande, initialement 75 % d’autojeu, 20 % d’anciennes copies du réseau et 5 % de `greedy:plan_depth=0`. Dans un mélange explicite, les catégories omises reçoivent un poids nul. Pour de l’autojeu pur, utilisez `{"self_play": 1}`. Jusqu’à la première copie, la part des copies revient à l’autojeu. Celui-ci entraîne les deux côtés. |
| `eval_opponents` | Spécifications des agents pour les évaluations du clonage et de PPO. Par défaut, le champ reprend les options `--eval-opponent` de l’étape. Utilisez `[]` pour sauter cette ligne. Chaque couple distinct de matchup ordonné et d’adversaire reçoit son propre budget `--eval-games` à chaque évaluation, arrondi au multiple supérieur du nombre de processus. |

Les poids égaux de l’exemple illustrent le format. Ils n’ont pas été ajustés. Sans liste ni point de contrôle, le match miroir Absolutions d’origine reste le choix par défaut.

## Fichiers et ordre de priorité

- L’enregistrement écrit `record.json` et `matchups.json` à côté des fichiers de parties. La graine d’une partie fixe son matchup même si les processus changent. Pour poursuivre un enregistrement, gardez la même liste dans le même ordre. Les anciennes options `--matchup` et `--teacher` fonctionnent encore pour une seule entrée.
- Le clonage lit `record.json` automatiquement. Si vous fournissez un `--config`, il doit contenir la même liste de matchups que l’enregistrement. Le clonage et PPO sauvegardent tous deux la liste dans `matchups.json`, `config.json` et `latest.pt`. La liste PPO contient les poids effectifs des adversaires et les adversaires d’évaluation. Vous pouvez la repasser à `--config`.
- PPO prend la première liste disponible, dans l’ordre suivant. D’abord le `--config` explicite, puis le point de contrôle repris, puis le point de contrôle de `--init`. Les réglages de chaque ligne priment sur les valeurs globales. Pour remplacer la liste elle-même, passez le fichier modifié avec `--config`. Gardez le point de contrôle original du clone à disposition pour l’ancrage de PPO.

## Comparer les attributs imprimés des cartes sur Flygon ex

Utilisez deux dossiers de sortie distincts et un nouveau dossier d’enregistrement. Lancez les commandes dans cet ordre pour que la seconde réutilise les fichiers de parties de la première. Les anciens enregistrements sans les six caractéristiques par Pokémon et les cinq par option ne contiennent pas ces colonnes. Il faut donc les refaire.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json \
  --record-data runs/af-shared-games --run runs/af-without --no-clone-card-attributes
uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json \
  --record-data runs/af-shared-games --run runs/af-with --clone-card-attributes
```

| Paramètre JSON | Par défaut | Ce que reçoit le réseau quand l’option est active |
|---|---|---|
| `clone.net.computed_features` | `true` | Les estimations de l’heuristique sur les dégâts, les K.O. et les besoins en Énergie |
| `clone.net.card_attributes` | `false` | Une projection apprise des attributs imprimés, ajoutée à chaque représentation de carte |

Les deux commandes conservent les entrées de l’heuristique. Pour isoler les attributs imprimés en désactivant ces entrées, ajoutez `--no-clone-computed-features` aux **deux** commandes. Pour comparer l’ajout des deux types d’entrées à l’absence des deux, ajoutez cette option uniquement à la première commande. L’encodeur enregistre les mêmes colonnes dans tous les cas. Le modèle met à zéro les entrées de l’heuristique lorsqu’elles sont désactivées. Un entraînement PPO initialisé à partir du clone hérite des deux options de son point de contrôle. Pour lancer PPO à partir d’un réseau neuf, réglez ces options dans `train.net`.

Comparez le taux d’accord du clone et son entropie croisée sur les mêmes décisions de validation, puis les taux de victoire d’évaluation séparément pour chaque matchup. Cette procédure utilise une seule graine d’entraînement et une collecte PPO asynchrone. Répétez-la avec des graines appariées pour estimer la variabilité. Ajoutez `--train-reproducible` aux deux commandes pour fixer les quotas des processus de collecte. Les trajectoires PPO peuvent tout de même diverger lorsque les politiques diffèrent.
