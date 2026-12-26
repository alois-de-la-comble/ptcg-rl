# Un seul modèle peut-il maîtriser plusieurs decks ?

[English](multi-deck-moe.md) / **Français**

**Proposition de recherche.** On veut que le même modèle sache piloter une liste inédite et trouver une combinaison propre à un matchup. Le premier test proposé compare un mélange d’experts (MoE) à un réseau dense de taille comparable. Chaque variante apprend par **un seul clonage multi-deck, puis un seul entraînement PPO**. Le MoE reste à implémenter. On connaît la taille des modèles, leur niveau de jeu reste à mesurer.

## Une combinaison que les miroirs ne montrent jamais

Absolutions a une récompense à prendre, deux Eevee prêts à évoluer et Jolteon ex et Espeon ex en main. Le Flygon ex adverse a 40 dégâts sur le Banc. On fait évoluer un Eevee en Jolteon ex et on active *Evolutionary Thunder*. Flygon passe à 50 dégâts. Le deuxième Eevee évolue en Espeon ex et *Devo Flash* renvoie Flygon en main.

| Comment Flygon est arrivé en jeu | Pokémon qui reste après désévolution | Résultat dans le moteur |
| --- | --- | --- |
| Rare Candy directement sur Trapinch δ | Trapinch δ, 50 PV | K.O., dernière récompense et victoire |
| Évolution via Vibrava δ | Vibrava δ, 80 PV | 30 PV restants, la partie continue |

Ces deux positions construites à la main vérifient la [désévolution](../ptcg_rl/engine/cards/ex10_unseen_forces.py) après les [10 dégâts de Jolteon](../ptcg_rl/engine/cards/ex11_delta_species.py). Elles ne mesurent aucune politique. Pour tester la découverte du combo, laisser l’agent jouer **avant la première évolution**, sans lui indiquer la suite. Dans la variante avec Vibrava, la séquence peut rester utile même si elle ne gagne pas immédiatement.

Absolutions doit reconnaître l’occasion. Flygon doit anticiper le risque en choisissant son évolution. C’est pourquoi on mesure séparément A → B et B → A, où A → B signifie « je pilote A contre B ». Avec 20 decks, on obtient 20 miroirs et 190 paires distinctes hors miroir, soit 20 + 2 × 190 = **400 perspectives**. Une seule partie en autojeu fournit les deux trajectoires.

## Combien de fois faut-il cloner ?

Le clonage apprend à imiter les décisions d’un enseignant. PPO affine ensuite la politique à partir des résultats des parties. Le nombre de clones dépend de la recette choisie.

| Recette | Initialisation | Suite de l’entraînement |
| --- | --- | --- |
| [Généraliste dense actuel](../configs/absolutions-flygon.json) | Un clone Greedy sur les quatre paires ordonnées | Un PPO commun |
| [Teachers miroir actuels](../configs/mirrors.fr.md) | Un clone et un PPO par teacher manquant. Les checkpoints fournis sont réutilisés | Une distillation commune des distributions, puis un PPO sur toutes les paires |
| Spécialistes par deck proposés | Un clone commun, puis une copie du checkpoint par deck via `train.init` | Un PPO par deck contre un panel varié. Distillation facultative pour revenir à un seul modèle |
| MoE proposé | Un clone commun qui entraîne aussi le routeur et les experts | Un PPO commun, un seul modèle à distribuer |

**Attention au périmètre du spécialiste.** Le [collecteur](../ptcg_rl/rl/workers.py) conserve les deux côtés en autojeu. Filtrer les lignes A → B laisse donc entrer les décisions de B. Pour spécialiser A, on peut le faire jouer contre des adversaires figés en ne gardant que ses décisions, ou modifier la collecte pour affecter chaque trajectoire à son spécialiste. Un clonage commun réduit le travail d’initialisation. Il faut toujours couvrir les decks dans les données.

## Comment les experts se partagent une décision

Le [Transformer actuel](../ptcg_rl/rl/network.py) encode la position du point de vue du joueur. Un même petit réseau dense (MLP) attribue un score à chaque option légale. Si les gradients de deux tâches sur les poids partagés ont un produit scalaire négatif, un petit pas de descente sur l’une peut augmenter la perte de l’autre. Cette interférence reste à mesurer ici. Une exposition inégale aux décisions peut aussi expliquer un écart.

La variante proposée conserve l’encodeur et la tête de valeur. Elle remplace le MLP de score par plusieurs MLP et un routeur linéaire. Les experts sont des modules internes qui apprennent ensemble. Leur nombre est indépendant du nombre de decks.

1. Le Transformer calcule une fois le résumé $h$ de la position et de la décision. Les zones des deux joueurs sont distinctes et les listes sont publiques dans le [modèle d’observation](../ptcg_rl/engine/observe.py).
2. Le routeur calcule $w = \mathrm{softmax}(W h + b)$ une fois par décision. Il utilise ce contexte sans identifiant de deck imposé. Un deck inédit composé de cartes connues peut donc réutiliser les experts. Une carte à effet inédit pose en plus un problème de représentation.
3. Chaque expert $i$ note chaque option $a$ à partir du résumé et de la représentation $x_a$ de l’option. On combine les **logits** avant de normaliser sur les options légales.

$$
z(a) = \sum_{i=1}^{K} w_i f_i(h, x_a)
\qquad
\pi(a) = \frac{\exp z(a)}{\sum_{a' \in A_{\mathrm{legal}}} \exp z(a')}
$$

**Exemple fictif.** Deux experts reçoivent les poids 0,75 et 0,25. Ils donnent à l’action A les scores 2 et 0, à B les scores 0 et 2. Les logits combinés valent 1,5 et 0,5. Si A et B sont les seules options, la probabilité de A vaut $1/(1+e^{-1}) \approx 73{,}1\%$.

Le gradient de la perte par rapport au score de l’expert $i$ vaut $w_i$ fois celui du logit combiné. Les experts les plus sollicités reçoivent davantage de signal. Le routeur peut apprendre à reconnaître une phase de jeu, une mécanique ou simplement un deck. Les experts peuvent aussi tous apprendre la même chose.

Ce mélange calcule tous les scores. Un routage *top-k* ne solliciterait qu’un sous-ensemble des experts. Le [Soft MoE à slots](https://arxiv.org/abs/2308.00951) combine les tokens avant de les envoyer aux experts. Ces mécanismes ont des coûts et des gradients différents. Pour [réutiliser un clone dense](https://arxiv.org/abs/2212.05055), il faudrait aussi traiter la symétrie initiale. Avec des copies identiques et des poids uniformes, les experts reçoivent les mêmes gradients et le routeur ne peut pas les départager.

## Ce que montrent les expériences publiées

| Étude | Résultat et limite pour ce projet |
| --- | --- |
| [VGC-Bench, tableaux 3 et 4](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/angliss2026vgc.pdf) | Sur le jeu vidéo Pokémon, le modèle à 64 équipes gagne 30,2 % contre le spécialiste sur l’équipe commune et 66,9 % sur les équipes inédites. Les deux tests mesurent des capacités distinctes. |
| [Pokémon TCG, retour de la 14e équipe Kaggle](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1785817601057) | Un clone initialise 16 experts d’archétypes. Après spécialisation supplémentaire sur Slowking, le taux de victoire moyen contre le panel passe de 48 % à 76 %. Le budget supplémentaire et la spécialisation varient ensemble. |
| [Obando-Ceron et al., ICML 2024](https://arxiv.org/pdf/2402.08609) | Sur Atari, Soft MoE exploite mieux la capacité supplémentaire que certaines variantes denses élargies. Les auteurs utilisent DQN et Rainbow. |
| [Mixture of Experts in a Mixture of RL Settings, tableaux 14 à 16](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_130.pdf) | Avec PPO sur trois jeux MinAtar, les scores normalisés moyens sur dix graines valent 0,63 pour le dense, 0,60 pour Soft MoE en dernière couche et 0,72 avec des réseaux complets comme experts. Le partage du tronc peut limiter le gain. |
| [Alpha-Kitten, prépublication, tableau 9](https://arxiv.org/pdf/2611.40291) | Contre un adversaire aléatoire, passer du premier expert aux deux premiers change seulement 1,33 à 2,72 % des coups. Le routage varie pourtant selon la phase. Aucun témoin dense de même taille dans cette comparaison. |

## Expérience proposée

| Variante | Modification | Paramètres | Question |
| --- | --- | ---: | --- |
| A | Réseau actuel | 725 762 | Quel est le niveau de référence ? |
| B | MLP de score élargi de 128 à 512 unités cachées | 824 834 | La capacité seule suffit-elle ? |
| C | Quatre MLP de score de 128 unités et mélange des logits | 825 353 | Que gagne le routage à taille comparable à B ? |
| D | Experts dans le dernier bloc Transformer | À dimensionner | Faut-il spécialiser la représentation plus tôt ? |

**Origine des chiffres.** Avec le vocabulaire de la branche Flygon au commit `34f4918`, le réseau par défaut compte 725 762 paramètres, dont 33 025 pour le score (256 → 128 → 1). B remplace ce MLP par 256 → 512 → 1. C ajoute trois MLP et un routeur de 128 entrées vers quatre sorties, soit 725 762 + 3 × 33 025 + 129 × 4. Les 519 paramètres d’écart entre B et C ne préjugent pas du débit. Quatre experts constituent un exemple non calibré. Leur nombre, la place du routage et une éventuelle pénalité d’équilibrage restent ouverts.

### Protocole et critères de décision

1. **Isoler l’architecture.** Réutiliser les mêmes parties Greedy et la même séparation par partie, puis les mêmes graines, adversaires, réglages d’ancrage et budgets de décisions PPO. Garder des sorties distinctes. Comparer aussi à temps de calcul égal et relever le débit de collecte. Les trajectoires PPO divergent dès que les politiques changent.
2. **Séparer imitation et victoire.** Suivre l’accord avec Greedy et le nombre de décisions par rôle, puis évaluer avant PPO et au fil des mises à jour contre un panel figé. Le [regroupement du clone](../ptcg_rl/rl/clone.py) utilise la paire de la partie et mélange les deux sièges. Il faut identifier le joueur qui décide pour une mesure par rôle.
3. **Mesurer la marge de progrès.** Pour A → B, soustraire le score du généraliste à celui du spécialiste pilotant le même A contre le même adversaire B sur les mêmes donnes. Compter une victoire pour 1 et un nul pour 0,5 comme dans les duels du projet. Rapporter l’écart en points avec son incertitude sur les donnes appariées et plusieurs graines d’entraînement. Répéter pour B → A. Un matchup défavorable peut rester bien joué sous 50 %.
4. **Tester le transfert.** Avec deux decks, entraîner sur les miroirs seuls et réserver le croisement dans les deux sens. Avec davantage de decks, retirer une paire dans les deux sens en conservant chaque deck ailleurs, puis retirer un deck entier des deux rôles. Exclure les données réservées du clone, de PPO et du choix des checkpoints.
5. **Vérifier la spécialisation.** Mesurer les poids du routeur par rôle et type de décision, les désaccords entre experts et l’effet d’un routage uniforme à l’évaluation. Tester aussi la conversion des occasions de victoire comme celle de Flygon. Distinguer la fréquence des occasions rencontrées de la capacité à les convertir.

On retiendrait C si elle améliore le pilotage face à B à coût comparable tout en préservant le transfert. Si B fait aussi bien, elle simplifie l’inférence. Si les deux ratent les mêmes combinaisons rares, vérifier d’abord que l’agent rencontre ces positions et explore les séquences utiles. Voir le [guide des expériences](../configs/README.fr.md) pour les recettes disponibles.
