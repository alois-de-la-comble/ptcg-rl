# Découvrir un deck en mesurant le transfert entre variantes

[English](deck-search.md) / **Français**

**Proposition à reprendre après l’intégration des decks du metagame et des candidats.** Combien de parties faut-il à un pilote de Flygon pour exploiter trois nouvelles cartes ? Si son classement immédiat des variantes prédit mal leur classement après apprentissage, éliminer les perdantes dès le premier tour risque de supprimer les meilleures idées. La première expérience doit mesurer ce risque avant de fixer le budget de recherche.

## Quel terrain de jeu faut-il couvrir ?

Pour jouer une confrontation donnée, un modèle spécialisé peut apprendre les deux côtés. Pour construire un deck, on part de **k listes candidates** et de **n listes fixes du metagame**. Chaque famille regroupe un candidat et ses descendants. La recherche porte sur les k × n confrontations initiales puis sur celles des variantes contre le même metagame. Elle peut avancer sans jouer les decks du metagame entre eux, sans tournoi entre candidats et sans attendre un [modèle généraliste](multi-deck-moe.fr.md).

Pour une liste D, un pilote π et un adversaire de référence j, on note sⱼ(D, π) le score moyen du candidat. Une victoire vaut 1, un nul 0,5 et une défaite 0, comme dans les [duels du projet](../ptcg_rl/rl/champion.py). On conserve le vecteur des scores et on classe par moyenne pondérée.

$$
J(D,\pi) = \sum_{j=1}^{n} p_j\,s_j(D,\pi), \qquad \sum_j p_j=1
$$

Les poids pⱼ représentent les fréquences attendues du metagame. Les documenter avec leur source et leur date. Sans fréquences fiables, présenter la moyenne uniforme (1/n) comme un scénario explicite. Pour plusieurs pilotes du même deck, moyenner d’abord au sein du deck selon une répartition fixée. Ajouter des checkpoints ne doit pas augmenter son poids. Si les fréquences changent, on peut recalculer J à partir du vecteur tant que les adversaires restent comparables.

On cherche la liste qui donne le meilleur score une fois maîtrisée. À budget fini, on observe seulement le résultat du **couple liste et pilote après T décisions d’adaptation**. Une liste facile à prendre en main peut gagner à court terme et se faire dépasser ensuite.

## Comment faire évoluer les listes ?

1. **Initialiser les pilotes.** Réutiliser les checkpoints disponibles ou entraîner un clone commun sur candidats × metagame, puis spécialiser un pilote par famille. Conserver les listes et checkpoints d’origine. Chaque enfant hérite des poids de son parent ou du pilote familial. Aucun clonage systématique à chaque mutation.
2. **Proposer des variantes.** Tester les ratios, la substitution d’un Dresseur, une réponse à un matchup faible ou le remplacement conjoint d’une ligne d’évolution et de ses soutiens. Deux cartes utiles ensemble peuvent dégrader le score chacune isolément. Prévoir des mutations groupées et conserver des branches différentes.
3. **Vérifier et dédupliquer.** Contrôler les 60 cartes, les limites par nom et exceptions du format, la présence d’un Pokémon de base et la prise en charge des effets par le moteur. Identifier la liste par les quantités triées par identifiant d’impression. Distinguer une liste illégale d’une liste légale mais peu viable. Conserver les parents et le détail des cartes échangées.
4. **Mesurer avant adaptation.** Faire jouer les variantes par le même pilote hérité. Si le protocole ci-dessous valide un filtrage précoce, conserver aussi une part de variantes incertaines ou porteuses d’interactions nouvelles. Sinon les présenter toutes au PPO familial.
5. **Mutualiser puis spécialiser.** À chaque partie, tirer une variante et un adversaire. Entraîner un réseau commun à la famille, puis copier ses poids pour un PPO individuel court sur chaque finaliste **et sur le parent inchangé**. Donner au parent une exposition comparable pendant la phase commune puis le même budget individuel.
6. **Sélectionner et archiver.** Comparer les finalistes au parent sur des donnes appariées. Conserver aussi des listes aux profils de matchups complémentaires. Deux listes à 55 % de moyenne peuvent battre des adversaires très différents. Garder un parent si le gain reste incertain, puis muter les survivants tant qu’il reste du budget.

Les pilotes adverses peuvent progresser contre les candidats entre les générations. Garder un panel de référence figé pour comparer les générations et un panel indépendant pour la confirmation finale. Si la référence change, réévaluer les parents et les listes archivées avant de les comparer. Tester les finalistes contre des adversaires qui ont appris à les contrer permet de repérer une fragilité du panel initial.

## Première expérience · mesurer le transfert

### Préparer les listes et les témoins

Commencer avec un pilote entraîné sur Flygon EX contre le metagame. Répéter ensuite sur d’autres familles. Fixer la liste parent P, son checkpoint, le clone qui l’a initialisé, les adversaires et les poids avant de générer les variantes. Garder les variantes d’évaluation hors du préentraînement du parent.

La distance entre deux listes de 60 cartes compte les exemplaires remplacés. Pour les nombres de copies cᵢ de chaque impression i, elle vaut $d(P,D)=\tfrac12\sum_i |c_i(P)-c_i(D)|$. Retirer deux exemplaires et en ajouter deux donne d = 2. À distance égale, séparer les changements de ratios, l’introduction de cartes connues absentes du parent et les interactions inédites. Signaler à part les cartes dont les embeddings n’ont jamais été entraînés.

| Bras | Liste jouée | Initialisation | Question |
| --- | --- | --- | --- |
| Parent témoin | P inchangé | Checkpoint de P | Combien rapporte simplement plus de PPO ? |
| Héritage | Chaque variante D | Même checkpoint de P | Que vaut la variante immédiatement et après adaptation ? |
| Clone témoin | Même D | Clone commun avant le PPO de P | Que transfère le PPO du parent à budget additionnel égal ? |
| Mutualisation | P et les mêmes variantes | Même checkpoint de P | Le PPO partagé retrouve-t-il les bonnes listes à budget total égal ? |

Pour mesurer le coût complet, comptabiliser aussi la préparation du parent et indiquer combien de descendants la réutilisent. Le témoin clone mesure l’apport du PPO parental au-delà de l’imitation. Un départ aléatoire serait une expérience distincte.

### Tracer les courbes sans éliminer de variante

Grille exploratoire issue de la proposition initiale, **sans calibration**. Chaque cellule recevra le score pondéré et son incertitude sur plusieurs listes et graines. Le point 0 précède toute mise à jour. Pour chaque entraînement, sauvegarder les points intermédiaires d’une seule trajectoire.

| Cartes remplacées | 0 it. | 50 it. | 100 it. | 200 it. | 500 it. |
| --- | --- | --- | --- | --- | --- |
| 0 (parent) | — | — | — | — | — |
| 1 | — | — | — | — | — |
| 2 | — | — | — | — | — |
| 4 | — | — | — | — | — |
| 8 | — | — | — | — | — |
| 12 | — | — | — | — | — |

- Pour chaque distance non nulle, tirer plusieurs listes par type de modification réalisable. Répéter avec plusieurs graines PPO. **Aller au dernier point même pour les listes faibles au départ** afin de mesurer les faux rejets. Réserver d’autres familles ou variantes pour vérifier la règle de sélection retenue.
- Fixer adversaires d’entraînement, tirage des matchups, architecture, optimiseur et calendrier du taux d’apprentissage. Redémarrer Adam pour chaque bras. Pour isoler l’initialisation, proposer un poids d’ancrage KL de 0 dans tous les bras. Sinon chaque checkpoint impose aussi une référence différente. Tester l’ancrage séparément.
- Relever les décisions réellement apprises côté candidat, les parties et le temps par étape. Pour le PPO mutualisé, comparer d’abord à **budget total de décisions identique** à la somme des entraînements individuels, puis mesurer le coût requis pour retrouver leur classement. Rapporter l’exposition par variante. Un même nombre d’itérations partagées et individuelles ne garantit pas la même exposition.

### Comparer deux listes sur les mêmes conditions

Pour chaque adversaire, équilibrer les places et l’ordre de jeu. Dans chaque paire, le candidat garde sa place, la politique adverse et sa liste restent fixes. Aligner les cartes communes sur les mêmes emplacements avant d’appliquer la même permutation aux 60 cartes. Garder le véritable effet des mulligans. Une graine commune ne garantit plus des pioches identiques dès que les trajectoires consomment des tirages différents.

Calculer la différence de score par paire puis la moyenne pondérée par deck adverse. Estimer l’incertitude par bootstrap apparié, en gardant ensemble les deux ordres d’une donne et en stratifiant par adversaire. Pour les courbes agrégées, rééchantillonner aussi les variantes et les graines d’entraînement. Séparer les graines d’entraînement, de sélection et de confirmation. Ne consulter le panel de confirmation qu’après avoir choisi les listes et les budgets.

### Quelles décisions prendre avec ces mesures ?

Soit Sₜ(D) le score de D après adaptation depuis P et Cₜ(D) le score de la même liste depuis le clone, au même budget t.

| Mesure | Utilisation |
| --- | --- |
| Sₜ(D) − Sₜ(P) | Avantage de la variante face au parent qui a continué à apprendre |
| Sₜ(D) − Cₜ(D) | Gain d’héritage à budget égal. Comparer aussi les décisions nécessaires pour atteindre une cible commune fixée avant le test |
| Sₜ(D) − S₀(D) | Progression du pilote sur cette liste. Elle peut être forte même si le parent reste meilleur |
| Rang initial contre rang final | Calculer la corrélation de Spearman et la fraction des meilleurs finalistes que chaque présélection aurait conservés |
| Score du meilleur finaliste moins celui du meilleur survivant du filtre, tous deux au budget final | Perte due au filtrage précoce, en points de score |

Par exemple, si D passe de 46 à 62 % et P de 53 à 55 %, D progresse de 16 points et termine 7 points devant P. Ces chiffres fictifs illustrent le risque d’écarter D à l’itération 0. Si les courbes montent encore au dernier point, prolonger un sous-ensemble avant de conclure sur leur plafond.

Choisir la première étape qui conserve les bonnes variantes à un coût acceptable sur les données de validation. Si les mutations groupées demandent plus de temps, leur laisser un budget d’exploration dédié. Si la mutualisation efface leurs gains, avancer la spécialisation individuelle. Les tailles de population, seuils, quotas d’exploration, tolérance de perte et budgets restent à fixer après mesure.

## Coût et intégration dans le dépôt

**Exemple de calcul pour une famille et une génération.** Sur 100 variantes, en présélectionner 20, partager 500 itérations avec le parent, puis donner 200 itérations à chacun des quatre finalistes et au parent. Cela donne 500 + 5 × 200 = 1 500 itérations. Au rythme communiqué de 24 h pour 6 000 itérations, soit 14,4 s par itération, cela ferait **6 h de PPO** à débit inchangé. Ces effectifs sont illustratifs. Ajouter les évaluations, la préparation des pilotes et tout entraînement adverse. Le débit peut changer quand seul le candidat fournit des décisions.

- Le [moteur](../ptcg_rl/engine/game.py) accepte deux objets Deck en mémoire. Sur la branche Flygon avec 44 cartes distinctes, dont 17 Dresseurs, remplacer un seul Dresseur par un autre en limitant chaque Dresseur à quatre exemplaires a donné 142 variantes d’Absolutions et 184 de Flygon EX. Une partie aléatoire contre chacune des deux listes originales par variante a terminé sans erreur sur 652 parties et 129 142 décisions encodées. Ce contrôle technique ne valide ni le niveau de jeu ni toutes les règles de construction.
- Adapter la [résolution des listes](../ptcg_rl/engine/decks.py) et les [profils de Greedy](../ptcg_rl/decks/__init__.py) pour les variantes temporaires. Garder les listes expérimentales sous le répertoire de l’expérience. Seules les listes retenues rejoindraient le catalogue.
- Utiliser [train.init](../configs/README.fr.md) avec un répertoire neuf et des matchups explicites pour chaque branche d’adaptation. Réserver la reprise à une exécution interrompue. Le [collecteur](../ptcg_rl/rl/workers.py) garde les deux côtés en autojeu. Pour l’expérience contrôlée, entraîner le candidat contre des pilotes figés et conserver ses seules décisions. Pour entraîner deux réseaux en parallèle, affecter chaque trajectoire à son pilote.
- Enregistrer la généalogie, les listes, les checkpoints et le vocabulaire, les graines, le panel, les poids, les décisions par rôle, les résultats appariés et le temps par étape. Livrer les courbes par distance, la matrice des scores et des parties rejouables montrant les combinaisons découvertes.

## Travaux proches

L’[équipe bono sur Pokémon TCG](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786002125496) décrit 18 révisions avec transfert et rapporte environ 300 itérations par adaptation contre 800 à 1 200 depuis zéro. Ses itérations et son moteur diffèrent des nôtres. [MAP-Elites sur Hearthstone](https://arxiv.org/abs/1904.10656) motive l’archive de stratégies diverses. Le [modèle de substitution appris](https://arxiv.org/abs/2112.03534) offre une piste ultérieure pour proposer des variantes si les simulations deviennent le facteur limitant. Les parties jouées restent la mesure finale.
