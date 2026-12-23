# Replays de référence

[English](README.md) / **Français**

Ces parties enregistrées doivent se rejouer à l’identique. Elles servent de filet de sécurité à la refonte qui prépare l’ajout de nouveaux decks (`MORE_DECKS_IMPLEMENTATION_PLAN.md`, phase 0). Déplacer les règles des cartes hors du cœur du moteur et les connaissances propres aux cartes hors de l’heuristique doit préserver chaque décision.

## Pourquoi des replays de référence

Une refonte peut modifier une décision par accident sans faire planter le jeu. Absolutions continuerait à jouer, un peu moins bien, et on pourrait seulement s’en apercevoir des semaines plus tard, en constatant une baisse inexpliquée du taux de victoire. Avec les enregistrements, le changement se voit dès la première décision qu’il touche. Tant que les parties se rejouent à l’identique, les mesures prises sur le code actuel restent valables, dont le taux de victoire du modèle publié contre greedy et les explorations de paramètres décrites dans le [guide de l’heuristique](../../docs/heuristic.fr.md) et le [mémo sur l’apprentissage par renforcement](../../docs/rl-memo.fr.md).

## Données enregistrées

Le fichier `replays.json` est produit par `ptcg_rl/golden.py`.

| Suite | Parties | Couverture |
|---|---|---|
| `random-mirror` | random contre random, graines 0 à 999 | Le moteur, via tous les types de décisions atteints en jouant au hasard |
| `greedy-mirror` | greedy contre greedy, graines 0 à 199 | Le jeu de l’heuristique actuelle, y compris son planificateur de tour |
| `greedy-fast-vs-greedy` | `greedy:plan_depth=0` contre greedy, graines 0 à 49, places inversées une partie sur deux | La variante rapide utilisée comme adversaire d’entraînement |
| `frozen-v1-vs-v2` | `greedy_v1` contre `greedy_v2`, graines 0 à 19, places inversées | Les agents de référence figés, qui gardent leur propre heuristique tout en utilisant le moteur |

Le fichier conserve les éléments suivants pour chaque partie.

- Le résultat, avec le gagnant, le motif de fin, le nombre de tours et le nombre de décisions.
- `trace`, une empreinte de toutes les décisions qui couvre le joueur qui décide, la question, chaque option (type, libellé, carte, cible) et la réponse.
- `choices`, les réponses elles-mêmes pour les suites qui utilisent une heuristique. La vérification peut ainsi indiquer la première décision qui a changé.

`encoder` contient une empreinte des tableaux lus par le réseau pour chaque décision des parties 0 à 199 de `random-mirror`. Les modèles publiés doivent continuer à recevoir exactement les mêmes entrées.

## Lancer la vérification

```bash
uv run python scripts/golden.py check            # every game, on every core (~5 min on an M5)
uv run python scripts/golden.py check --quick    # the subset pytest replays
uv run pytest tests/test_golden.py               # the same subset, with the test suite
PTCG_GOLDEN=full uv run pytest tests/test_golden.py   # every game, on one core (~25 min)
```

Lancez la vérification complète avant de fusionner chaque étape de la refonte. En cas d’échec, elle indique la partie modifiée et la nature du changement.

- **Une réponse a changé.** La vérification affiche la première décision qui a reçu une réponse différente, avec sa question et ses options.
- **Les décisions ont changé et les réponses sont identiques.** Une question, un libellé ou l’ordre des options a bougé. Affichez la partie sur les deux commits, puis comparez les sorties.

  ```bash
  uv run python scripts/golden.py show greedy-mirror 7 > after.txt
  ```

## Quand réenregistrer les parties

Réenregistrez uniquement lorsqu’un changement est *censé* modifier le comportement, par exemple une nouvelle règle, une amélioration de l’heuristique ou une nouvelle option. Faites l’enregistrement dans un commit dédié dont le message explique pourquoi les parties ont changé.

```bash
uv run python scripts/golden.py record
```

Pendant une refonte, l’échec d’une vérification est le signal à examiner. Conservez les parties de référence pour identifier l’écart.

## Déterminisme

Les enregistrements supposent que chaque partie est déterminée par sa graine. Deux autres sources de variation ont été identifiées.

- **Le processus Python.** L’enregistrement a révélé que l’heuristique parcourait `set(hand)` et départageait les ex æquo dans cet ordre. Or cet ordre varie avec le hachage des chaînes propre à chaque processus Python (`PYTHONHASHSEED`). L’heuristique parcourt désormais les cartes dans l’ordre de la main (`dict.fromkeys`). Parcourir un ensemble de chaînes quand l’ordre compte ferait revenir le problème. La vérification le signale par le message « the agents answer differently from one run to the next ».
- **Le système d’exploitation.** Φ utilise `math.log`, dont le dernier bit peut différer selon la bibliothèque C, notamment entre macOS et Linux. Le fichier indique où a été produit l’enregistrement. Un écart qui se manifeste uniquement sur un autre système peut provenir de cette différence de bibliothèque.

## Mesures de référence des performances

Mesures du 15 décembre 2026 sur un M5 à 10 cœurs, avant la refonte, avec un processus par mesure. Une étape de la refonte peut ralentir greedy de 5 % au maximum.

| Mesure | Commande | Résultat |
|---|---|---|
| Moteur, choix aléatoires, `observe()` à chaque décision | `uv run python scripts/bench.py --games 2000` | 383 parties/s, 68 690 décisions/s |
| Collecte en autojeu, réseau non entraîné sur CPU | `uv run python scripts/bench_rl.py --games 200` | 37,5 parties/s, 6 640 décisions/s (54 % du temps dans le réseau) |
| greedy contre greedy, graines 0 à 9 de `greedy-mirror` | `golden.play` sur chaque partie | 6,20 s/partie, 52,7 ms/décision |
| `greedy:plan_depth=0` contre greedy, graines 0 à 9 de `greedy-fast-vs-greedy` | `golden.play` sur chaque partie | 4,05 s/partie, 32,8 ms/décision |

Les mesures de greedy utilisent les parties enregistrées pour garantir une comparaison exacte. Tant que les parties se rejouent à l’identique, on mesure précisément les mêmes décisions avant et après le changement.

```bash
uv run python -c "
import time
from ptcg_rl import golden
for name in ('greedy-mirror', 'greedy-fast-vs-greedy'):
    suite, start, decisions = golden.SUITES_BY_NAME[name], time.perf_counter(), 0
    for seed in range(10):
        decisions += golden.play(suite, seed)['decisions']
    elapsed = time.perf_counter() - start
    print(f'{name}: {elapsed / 10:.2f} s/game, {1000 * elapsed / decisions:.1f} ms/decision')
"
```
