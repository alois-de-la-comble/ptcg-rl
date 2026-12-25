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

Le résultat principal est celui de l’itération 5 450. Mesurer aussi le champion séparément, sans sélectionner le meilleur des deux après coup. Le premier lancement peut télécharger la référence depuis Hugging Face.

```bash
run=runs/absolutions-mirror-champion/ppo
uv run python scripts/compare_absolutions.py "$run/iteration_005450.pt" | tee "$run/final-vs-main.json"
uv run python scripts/compare_absolutions.py "$run/champion.pt" | tee "$run/champion-vs-main.json"
```

Les deux commandes utilisent les mêmes 2 000 donnes à partir de la graine `4000000000000000`, hors entraînement et promotions. Chaque donne est jouée deux fois en échangeant les réseaux, soit 4 000 parties par modèle. Ce budget proposé est configurable avec `--deals`. Le script rapporte les victoires, nuls et défaites du candidat et son score moyen. L’intervalle à 95 % utilise la moyenne par donne et l’approximation normale (±1,96 erreur standard).

Un intervalle entièrement sous 50 % indique une dégradation face à la référence. Un intervalle qui recouvre 50 % laisse la question ouverte. Pour conclure à une non-infériorité, fixer une perte acceptable avant de regarder les scores. L’intervalle ne couvre que la variabilité des donnes. Un seul entraînement ne mesure ni la variance entre entraînements ni l’effet isolé du changement d’adversaires.
