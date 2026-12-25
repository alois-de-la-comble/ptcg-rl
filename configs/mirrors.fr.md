# Distiller un spécialiste par deck, puis entraîner un généraliste

[English](mirrors.md) / **Français**

Depuis la racine du dépôt, inspectez la [configuration](mirrors.json), vérifiez la chaîne avec de petits budgets, puis utilisez un dossier distinct pour le vrai lancement.

```bash
uv run python scripts/train_mirrors.py --config configs/mirrors.json --print-config
uv run python scripts/train_mirrors.py --config configs/mirrors.json --smoke --run runs/mirrors-smoke
uv run python scripts/train_mirrors.py --config configs/mirrors.json
```

Greedy sert à enregistrer les parties des spécialistes manquants. Les [réglages de Greedy](README.fr.md#réglages-de-greedy) pour les évaluations ne servent que si vous le demandez explicitement comme adversaire fixe.

## Les trois étapes

1. **Teachers.** Pour chaque nom de `decks`, renseignez dans `checkpoints` un chemin local comme `runs/flygon/ppo/latest.pt` (depuis la racine du dépôt) ou un modèle publié comme `policy:model=alois-destiny-mirror-v1`. Une entrée absente, vide ou `null` lance la même chaîne que `train_end_to_end.py` sur ce seul miroir avec les réglages `teacher.record`, `teacher.clone` et `teacher.train`. Sans objet `checkpoints`, tous les teachers sont entraînés successivement. Un chemin invalide produit une erreur. Vérifiez le périmètre des checkpoints locaux, qui ne déclarent pas les decks qu'ils maîtrisent.
2. **Distillation.** Chaque teacher joue les deux côtés de son miroir en choisissant l'argmax. `distill.record.games` fixe le nombre de parties **par deck**. Chaque lot regroupe au plus `distill.batch_size` parties simultanées par processus et par teacher. Le réseau élève apprend sur les deux sièges. La perte de politique est la moyenne par décision de KL(teacher ‖ élève) à température 1 sur les options légales. Les parties longues pèsent donc davantage. La valeur vise toujours le résultat actualisé de la partie. Le premier jeu de chaque miroir puis un jeu sur `validation_every` sont réservés à la validation. Le tag `clone/accuracy` mesure l'accord des argmax. Le modèle est écrit dans `distill/clone/latest.pt`.
3. **PPO.** Le checkpoint distillé initialise `student/ppo`. Chaque paire ordonnée de decks, miroirs compris, a le même poids au tirage d'une partie. L'autojeu conserve les deux trajectoires. Les snapshots et autres adversaires suivent `train.mix`. La liste facultative `evaluate` au premier niveau, par exemple `["absolutions:flygon_ex", "flygon_ex:absolutions"]`, limite uniquement les évaluations et donc le score suivi par le scheduler plateau. Par défaut toutes les paires sont évaluées. Les options de chaque étape sont décrites dans le [guide des expériences](README.fr.md).

La recette propose 2 500 parties par deck pour chaque collecte, soit les 10 000 parties de la recette à quatre matchups divisées par quatre. Elle reprend ses 8 époques et 1 000 itérations PPO. Le choix de Greedy profondeur 0 réduit le coût initial. La taille de lot 32 vient d'un essai sur Mac. Ces valeurs sont des points de départ non calibrés. Le chargement du dataset de clonage reste en mémoire vive. Pour 20 decks, surveillez la mémoire avant d'augmenter le budget.

## Mesurer l'adaptation aux autres decks

Le spécialiste et le généraliste ont chacun leur champion. Leur PPO utilise 80 % d’autojeu et 20 % de snapshots. Le clone devient le champion initial sans duel contre lui-même. Une promotion exige un score global d’au moins 55 %. Sélectionnez les deux sens de chaque croisement dans `evaluate`. Pour mesurer le transfert initial, utilisez un adversaire fixe avec `train.eval_initial=true`. Avec `train.ppo.anchor_mirrors_only=true`, toute décision croisée contribue zéro à la pénalité KL vers le clone. Le coefficient des miroirs reste inchangé, la moyenne porte sur tout le mini-lot. Le poids commence à 0,5 et atteint 0 à l'itération 201 dans cet exemple. Pour isoler cet effet, repartez du même clone avec l'option désactivée et une sortie distincte.

Pour le spécialiste croisé, utilisez le lanceur standard avec une seule ligne `absolutions:flygon_ex` pour la collecte et PPO. Pour isoler le seul périmètre PPO, lancez aussi ce spécialiste avec `--train-init runs/mirrors/distill/clone/latest.pt`. Dans ce témoin, utilisez les mêmes réglages d'ancrage et le même budget PPO que le généraliste. Pour le duel, échangez les modèles sur les deux decks en gardant la même distribution initiale de cartes.

## Reprise et coûts

Relancez la commande identique avec `--resume`. Le plan résolu est conservé dans `plan.json` et les sources dans `sources.json`. Les fichiers de parties complets sont réutilisés. Un clonage incomplet recommence à la première époque et PPO reprend au dernier checkpoint. Les étapes terminées sont conservées. Gardez les checkpoints disponibles. Pour modifier la recette, choisissez un autre `--run` et référencez dans `checkpoints` les teachers déjà entraînés, par exemple `runs/mirrors/teachers/flygon_ex/ppo/latest.pt`.

`timings.jsonl` donne le temps écoulé par étape. Avec N decks, K teachers à construire et B parties par ligne, la collecte passe de N² × B parties Greedy à K × B parties Greedy et N × B parties neurales. Ajoutez le coût de K entraînements complets. L'évaluation exhaustive reste quadratique. À 20 decks, 400 parties par paire et 20 évaluations représentent 3 200 000 parties pour un seul adversaire. Utilisez `evaluate` pour suivre un panel fixe pendant l'entraînement.
