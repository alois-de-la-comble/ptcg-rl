# Le nouveau PPO conserve-t-il le niveau d’Absolutions sur main ?

[English](absolutions-mirror.md) / **Français**

On entraîne uniquement `absolutions:absolutions`, puis on affronte le modèle publié de `main`, `alois-destiny-mirror-v1`. Le [manifeste](../data/models.json) indique 5 450 itérations PPO et deux baisses manuelles du taux d’apprentissage. Les poids PyTorch ont la même empreinte SHA-256 que ceux de `main` au commit `45940d3`.

## Lancer sur la machine d’entraînement

Depuis la racine d’un clone propre, récupérer la branche et inspecter la [configuration](absolutions-mirror.json).

```bash
git fetch origin
git switch feat/absolutions-mirror-champion-ppo
uv sync --group rl
uv run python scripts/train_end_to_end.py --config configs/absolutions-mirror.json --print-config
```

Pour vérifier rapidement la chaîne sur CPU, utiliser un dossier séparé. Ce petit réseau ne sert pas au duel final.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-mirror.json --smoke --run runs/absolutions-mirror-smoke
```

Lancer l’expérience complète dans un terminal persistant.

```bash
time uv run python scripts/train_end_to_end.py --config configs/absolutions-mirror.json
```

Si PPO a déjà écrit `latest.pt`, reprendre avec la configuration sauvegardée. Conserver le clone pour l’ancrage.

```bash
uv run python scripts/train_ppo.py --run runs/absolutions-mirror-champion/ppo --resume --iterations 5450
```

## Ce qui change

- La recette reprend les 10 000 parties de Greedy profondeur 1, les 8 époques de clonage et la cible de 65 536 décisions par itération du [preset Flygon](absolutions-flygon.json). Les 5 450 itérations alignent le budget sur la référence. Son historique complet de clonage et de mises à jour n’est pas établi.
- Après l’enregistrement, aucune partie contre Greedy. Le clonage utilise la validation hors entraînement. PPO tire 80 % d’autojeu et 20 % de snapshots, avec 100 % d’autojeu avant le premier snapshot à l’itération 10.
- Le clone est le champion initial. Toutes les 50 itérations, 200 nouvelles donnes sont jouées dans les deux sens. La promotion exige au moins 220 points sur 400, avec un demi-point par nul. Ce seuil fixe de 55 % ne comporte aucun test statistique. Après 11 duels sans promotion, le taux est multiplié par 0,1. Ces réglages de patience et de réduction viennent du preset et restent non calibrés.
- Suivre `ppo/metrics.jsonl` et `ppo/evaluations.jsonl` sous `runs/absolutions-mirror-champion/`. Le champion sert au scheduler. Le réseau courant continue son entraînement après chaque duel.

## Comparer à main

Le résultat principal est la moyenne des dix derniers checkpoints évalués contre le champion, qu’ils aient été promus ou non. À la fin du run prévu, cela couvre les itérations 5 000 à 5 450 par pas de 50. Chaque réseau affronte séparément la même référence V1. Le premier lancement peut la télécharger depuis Hugging Face.

```bash
run=runs/absolutions-mirror-champion/ppo
uv run python scripts/compare_absolutions.py --run "$run" --last 10 --deals 1000 | tee "$run/last10-vs-main.json"
```

Le script fige la sélection au lancement à partir de `metrics.jsonl`. Il faut dix évaluations terminées et leurs fichiers `iteration_*.pt`. Pour un contrôle intermédiaire, réduire `--last`. Avec `--all-saves`, les sauvegardes intermédiaires comptent aussi dans les dix. Les itérations et la progression s’affichent sur la sortie d’erreur.

Le budget par défaut de `--run` est une proposition non calibrée. Les dix réseaux partagent 1 000 donnes à partir de la graine `4000000000000000`, hors entraînement et promotions. Chaque donne est jouée deux fois en échangeant les réseaux, soit 20 000 parties au total. Ajuster avec `--deals`, `--first-seed` et `--workers` (8 par défaut).

- `score` est la moyenne à poids égaux, avec 1 point par victoire, 0,5 par nul et 0 par défaite. `checkpoints` détaille les résultats par itération.
- `checkpoint_score_std` est l’écart-type empirique entre les dix scores (diviseur 9). Le minimum et le maximum indiquent la sensibilité au choix du checkpoint. Tous les scores sont sur une échelle de 0 à 1.
- Pour `paired_95pct_interval`, on moyenne les deux parties et les dix réseaux **par donne**, puis on calcule la moyenne ± 1,96 erreur standard sur les 1 000 donnes (approximation normale, bornée à [0, 1]).

Pour mesurer séparément le champion, utiliser la commande ci-dessous avec les mêmes donnes. Le mode fichier seul conserve son défaut de 2 000 donnes si on omet `--deals`.

```bash
uv run python scripts/compare_absolutions.py "$run/champion.pt" --deals 1000 | tee "$run/champion-vs-main.json"
```

Un intervalle entièrement sous 50 % indique une dégradation face à la référence. Un intervalle qui recouvre 50 % laisse la question ouverte. Pour conclure à une non-infériorité, fixer une perte acceptable avant de regarder les scores. L’intervalle ne couvre que la variabilité des donnes. Un seul entraînement ne mesure ni la variance entre entraînements ni l’effet isolé du changement d’adversaires.
