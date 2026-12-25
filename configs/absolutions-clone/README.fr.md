# Note technique · Quel Greedy cloner pour Absolutions ?

[English](README.md) / **Français**

**À profondeur 1, Greedy gagne 127 des 200 parties contre la profondeur 0** avec les deux raccourcis de défausse actifs des deux côtés. Sur le seul miroir Absolutions, le résultat est de 30/50. Le calcul supplémentaire améliore donc le jeu de l’enseignant sur ce panel. Reste à mesurer ce que le réseau conserve après clonage puis après PPO.

## Pourquoi séparer profondeur et défausse ?

À `plan_depth=0`, Greedy simule la carte candidate puis compare les attaques et la fin du tour. À `plan_depth=1`, il peut aussi simuler une action intermédiaire. Il peut ainsi voir qu’après Holon Mentor, attacher le Castform récupéré rend une attaque possible. Le calendrier des menaces à plusieurs tours reste actif aux deux profondeurs.

Pour évaluer Mentor, la recherche complète croise chaque défausse distincte avec chaque combinaison légale de zéro à trois Pokémon, puis évalue la suite. Sur un tour coûteux, avant et après Transceiver, cela représentait (9 + 10) × 60 = 1 140 positions. Greedy a finalement joué Adventurer.

- `priority_discards` applique les [priorités du matchup](../../docs/heuristic.fr.md#36-deux-options-indépendantes-pour-la-collecte). Elles peuvent notamment désigner Espeon ex.
- `fast_mentor_discard` choisit parmi les cartes restantes celle dont la défausse conserve le meilleur Φ immédiat. Il protège le dernier attachement légal, puis les évolutions en un seul exemplaire si possible. À égalité, la première carte en main l’emporte. La recherche des Pokémon reste exhaustive pour cette seule défausse, soit 120 positions dans l’exemple. Une synergie visible uniquement après la recherche peut lui échapper.

Chaque option est indépendante et désactivée par défaut. Les trois recettes ci-dessous activent les deux pour la collecte. Nous avons écarté la variante qui imposait de choisir le Supporter en premier. À profondeur 1, l’ajouter aux deux raccourcis a fait passer la moyenne de 9,66 à 16,54 s par partie sur le petit panel.

## Mesures sur Greedy

Chaque colonne donne les victoires du premier agent sur 50 parties. D1 et D0 désignent la profondeur avec les deux options actives. La référence de chaque colonne utilise la même profondeur avec les deux options coupées. Le premier deck appartient au premier agent.

| Deck 1 / deck 2 | D1 contre D0 | D1 contre référence D1 | D0 contre référence D0 |
|---|---:|---:|---:|
| Absolutions / Absolutions | 30 | 27 | 25 |
| Absolutions / Flygon | 42 | 31 | 37 |
| Flygon / Absolutions | 21 | 17 | 13 |
| Flygon / Flygon | 34 | 23 | 24 |
| **Victoires sur 200** | **127 (63,5 %)** | **98 (49 %)** | **99 (49,5 %)** |
| Intervalle à 95 % | 57,5–69,5 % | 45–53 % | 45,5–53,5 % |

Pour D1 contre D0, les deux sens du croisement donnent ensemble 63 victoires sur 100. D1 gagne les deux manches de 36 donnes, D0 celles de 9 donnes, et 55 se partagent. Test des signes bilatéral exact sur les 45 donnes départagées, p ≈ 0,000066. Aucune des 200 parties ne finit par épuisement du deck. Les deux autres duels restent compatibles avec une légère perte ou un léger gain lié aux raccourcis.

**Protocole.** Les trois duels réutilisent les mêmes 100 donnes. Pour chaque graine de 3 000 000 à 3 000 099, jouer deux fois en échangeant uniquement les agents. Les 25 premières donnes sont des miroirs Absolutions, les 25 suivantes des miroirs Flygon, puis l’ordre des decks alterne. Chaque agent commence 100 fois. Dans [deals.csv](deals.csv), le suffixe `seat_0` ou `seat_1` indique le siège du premier agent du duel, et 1 indique sa victoire. Aucun nul. Les bornes sont les quantiles 2,5 % et 97,5 % du bootstrap par donne, en conservant les manches ensemble et 25 donnes par ordre de decks. Elles décrivent la variabilité des donnes sur ces decks.

**Coût.** Dans le duel direct, les décisions ont pris 85,7 ms CPU en moyenne pour D1 (11 288 décisions) et 14,1 ms pour D0 (10 096), sur des positions différentes. Une mesure séparée de collecte en autojeu sur Mac, deux donnes par matchup, chronomètre la simulation, l’encodage et l’écriture par partie, hors démarrage des processus.

| Profondeur | Sans raccourci | Avec les deux | Temps économisé |
|---|---:|---:|---:|
| 0 | 6,49 s | 3,19 s | 50,9 % |
| 1 | 32,74 s | 9,66 s | 70,5 % |

Sur 194 positions identiques de début de tour, les deux options réduisent le temps CPU de 43,1 % à profondeur 0 et de 65,8 % à profondeur 1. Les durées de collecte dépendent de la charge et des trajectoires. Huit parties par configuration donnent un ordre de grandeur.

## À lancer sur le miroir Absolutions

- [ ] [D1 · 10 000 parties](d1-10k.json) — référence commune.
- [ ] [D1 · 5 000 parties](d1-5k.json) — diviser par deux le budget de collecte à profondeur constante.
- [ ] [D0 · 10 000 parties](d0-10k.json) — changer la profondeur à nombre de parties constant.
- [ ] Comparer les clones puis les trois politiques après 5 450 itérations PPO sur les mêmes donnes. Relever le temps de collecte et le nombre de décisions. Rapporter le champion séparément.

Les budgets reprennent la [recette Absolutions au commit 0aaae1b](https://github.com/alois-de-la-comble/ptcg-rl/blob/0aaae1b5c9ebf7e2fcbf8d232d2138996481a920/configs/absolutions-mirror.json). Les 5 000 premières graines du témoin sont reprises dans le petit jeu. Une partie sur 20 est gardée pour la validation (250 ou 500). Avec 8 époques fixes, réduire les données diminue aussi le nombre de mises à jour du clone. Changer la profondeur peut modifier les trajectoires et le nombre de décisions. Il s’agit donc de comparaisons à budget de parties fixé, sans égalisation du temps CPU.

PPO conserve 65 536 décisions cibles par itération, 80 % d’autojeu et 20 % de snapshots dès qu’ils sont disponibles. Le clone est le champion initial. Le seuil de promotion de 55 % sur 400 parties toutes les 50 itérations est celui de la recette, sans calibration supplémentaire. Les champions divergent entre entraînements, donc leurs scores internes ne donnent pas un classement commun.

Depuis la racine du dépôt, contrôler les paramètres avec `--print-config` puis lancer chaque commande séparément. Chaque recette écrit ses données et checkpoints dans son propre dossier sous `runs/absolutions-clone/`.

```bash
uv run python scripts/train_end_to_end.py --config configs/absolutions-clone/d1-10k.json
uv run python scripts/train_end_to_end.py --config configs/absolutions-clone/d1-5k.json
uv run python scripts/train_end_to_end.py --config configs/absolutions-clone/d0-10k.json
```

**Mesure commune.** Comparer chaque clone et la politique finale à `alois-destiny-mirror-v1` sur les mêmes 2 000 donnes, soit 4 000 parties par checkpoint avec échange des sièges. Le [script](../../scripts/compare_absolutions.py) reprend le budget et les graines de l’expérience de référence, à partir de 4 × 10¹⁵. Il peut télécharger le modèle à la première utilisation. Le score compte un demi-point par nul. L’intervalle à 95 % utilise la moyenne par donne et 1,96 erreur standard. Une seule graine d’entraînement ne mesure pas la variabilité entre entraînements.

```bash
for variant in d1-10k d1-5k d0-10k; do
  run="runs/absolutions-clone/$variant"
  for checkpoint in clone/latest ppo/iteration_005450 ppo/champion; do
    uv run python scripts/compare_absolutions.py "$run/$checkpoint.pt" > "$run/$checkpoint-vs-main.json"
  done
done
```
