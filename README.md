# Football : prévoir les scores avec Dixon-Coles, et pourquoi le critère de Kelly ne sauve pas un modèle moins bon que le marché

[![tests](https://github.com/hamelayen-create/football-dixon-coles/actions/workflows/tests.yml/badge.svg)](https://github.com/hamelayen-create/football-dixon-coles/actions/workflows/tests.yml)

Peut-on battre les bookmakers avec un modèle statistique publié en 1997 ? Ce dépôt teste la question honnêtement sur **8 294 matchs de Ligue 1 et de Premier League** (août 2015 → décembre 2026). Les prévisions sont faites hors échantillon, semaine par semaine, et comparées aux cotes de Pinnacle, le bookmaker réputé le plus précis.

- Le **modèle de Dixon et Coles** est codé à la main : buts poissonniens, correction des petits scores, oubli progressif du passé, maximum de vraisemblance avec gradient exact.
- **Effet mesuré** : pendant la saison 2020-2021, jouée à huis clos, l'avantage du terrain **disparaît** dans les deux championnats.
- **Verdict** : le modèle est bien calibré mais moins précis que le marché. Il perd **6,5 %** par pari, et le critère de Kelly mène à la ruine. Cette ruine illustre un point de théorie : quand la probabilité est estimée avec erreur, il faut miser une fraction du Kelly « plein ».

## Données

[football-data.co.uk](https://www.football-data.co.uk) fournit pour chaque match le score et les cotes 1N2 :

- les cotes de Pinnacle à l'ouverture et à la clôture (juste avant le coup d'envoi) ;
- la cote moyenne du marché et la meilleure cote disponible à la clôture.

`scripts/telecharger.py` construit [data/matchs.csv](data/matchs.csv).

| Période | Saisons | Usage |
|---|---|---|
| Apprentissage | 2015-2017 | historique des premières prévisions |
| Validation | 2017-2019 | choix de la décroissance ξ et du mélange avec le marché |
| Test | 2019-2027 | 5 254 matchs prédits, dont 4 672 avec les cotes Pinnacle ; jamais regardés pendant les réglages |

## Le modèle

Les buts du domicile suivent une loi X ~ Poisson(λ), ceux de l'extérieur Y ~ Poisson(μ), avec

```
log λ = γ + attaque[domicile] + défense[extérieur]
log μ =     attaque[extérieur] + défense[domicile]
```

γ est l'avantage du terrain. Dixon et Coles corrigent l'indépendance pour les petits scores, en multipliant les probabilités de 0-0, 1-0, 0-1 et 1-1 par un facteur τ(x, y ; λ, μ, ρ) qui préserve la somme à 1. Avec ρ < 0, il y a plus de 0-0 et de 1-1.

L'ajustement maximise la vraisemblance des matchs passés, pondérés par **exp(−ξ · âge)**. Il ajoute un a priori gaussien (ridge) sur les forces des équipes, centré sur l'équipe moyenne, ou sur la force typique d'un promu pour une équipe qui vient de monter. Le modèle est réajusté chaque lundi, sur les seuls matchs déjà joués.

## Résultats

### 1. Sans public, l'avantage du terrain disparaît

![Avantage du terrain](figures/01_avantage_terrain.png)

En temps normal, une équipe marque **environ 27 % de buts de plus à domicile** qu'à l'extérieur, à adversaire égal (de 7 à 45 % selon les saisons). En 2020-2021, saison jouée à huis clos, ce rapport tombe à **1,03** en Ligue 1 et **1,01** en Premier League. Ces valeurs ne se distinguent pas de 1. Parmi les 20 autres saisons, une seule a un intervalle de confiance qui touche 1. Le public est donc l'essentiel de l'avantage du terrain : ni le voyage, ni la connaissance du stade ne l'expliquent.

### 2. Les forces des équipes en décembre 2026

![Forces des équipes](figures/02_forces_equipes.png)

### 3. Le modèle est bien calibré, mais le marché est plus précis

| Prévision, 4 672 matchs de test | log-loss | RPS | écart à Pinnacle clôture (IC 95 %) |
|---|---|---|---|
| Fréquences de base (sans information) | 1,0697 | 0,2329 | +0,099 |
| Poisson indépendant (ρ = 0) | 0,9894 | 0,2047 | +0,019 [0,014 ; 0,024] |
| **Dixon-Coles** | **0,9901** | **0,2048** | **+0,020 [0,014 ; 0,024]** |
| Pinnacle, ouverture | 0,9736 | 0,1996 | +0,003 [0,001 ; 0,005] |
| **Pinnacle, clôture** | **0,9705** | **0,1986** | référence |

(La log-loss est la perte logarithmique, et le RPS le *ranked probability score*, qui respecte l'ordre domicile < nul < extérieur. Plus ces scores sont bas, meilleure est la prévision.)

- **Le modèle capte environ 80 % de l'information du marché**, mais pas le reste. Il utilise seulement les scores, alors que le marché connaît aussi les blessures, les compositions, les tirs, les transferts et le calendrier.
- Le marché s'améliore entre l'ouverture et la clôture : l'argent des parieurs informés **apporte de l'information**.
- **Le modèle n'ajoute rien au marché.** On a cherché, sur la période de validation, le meilleur mélange géométrique entre Pinnacle et Dixon-Coles. Le poids optimal du modèle est **0**.
- Les deux prévisions sont **bien calibrées** : quand l'une annonce 60 %, l'événement arrive environ 60 % du temps. La différence est donc dans la **finesse** : Pinnacle sait mieux distinguer les matchs entre eux.

![Calibration](figures/03_calibration.png)

### 4. La correction de Dixon-Coles n'aide plus

![Validation et petits scores](figures/05_validation_petits_scores.png)

La décroissance retenue en validation a une demi-vie de **231 jours** : un match d'il y a huit mois compte deux fois moins qu'un match d'hier.

Sur la période de test, la correction des petits scores n'améliore pas la prévision : la log-loss passe de 0,9894 à 0,9901, une différence non significative. ρ estimé vaut −0,036 en moyenne, bien moins que le −0,13 de l'article de 1997 sur le football anglais des années 1990. La correction rapproche bien les 1-1 et le total des nuls de l'observé, mais elle **surestime les 0-0** : 7,2 % prévus contre 6,2 % observés. Le football récent produit moins de 0-0 qu'un modèle de Poisson ne le prévoit, alors que la correction en ajoute.

### 5. Parier avec le modèle : la ruine, et ce qu'elle enseigne

On parie sur l'issue où le modèle voit la plus grande espérance de gain p · cote − 1, si elle est positive.

| Mise fixe de 1 jeton, contre Pinnacle | nombre de paris | gain moyen par pari (IC 95 %) |
|---|---|---|
| Cotes de clôture, tout avantage > 0 | 4 493 | **−6,5 %** [−11,7 ; −1,2] |
| Cotes de clôture, avantage annoncé > 20 % | 1 848 | −8,7 % [−18,4 ; +0,5] |
| Cotes d'ouverture, tout avantage > 0 | 4 444 | −5,5 % [−10,8 ; 0,0] |

![Paris et Kelly](figures/04_paris_kelly.png)

- **À gauche :** l'avantage annoncé par le modèle ne se réalise pas. Les paris où le modèle croit avoir **+63 %** d'avantage perdent 8 % en moyenne. Quand le modèle s'écarte du marché, c'est presque toujours le modèle qui se trompe. C'est la **malédiction du vainqueur** : en sélectionnant les plus grands écarts, on sélectionne les plus grandes erreurs.
- **Au centre :** le critère de Kelly mise la fraction f\* = (p·o − 1)/(o − 1) de la bankroll. Cette fraction maximise la croissance à long terme, *si p est exacte*. Avec les probabilités du modèle, le Kelly plein et le demi-Kelly sont ruinés (bankroll < 10⁻⁹). Le quart de Kelly finit à 0,03 % de la mise de départ, le dixième à 9 %.
- **À droite, la théorie :** on simule un pari à cote 2 avec un vrai avantage de 4 %, mais une probabilité estimée avec une erreur gaussienne σ. Plus σ est grand, plus la fraction optimale du Kelly est petite :

| erreur σ sur p | 0 | 2 % | 4 % | 6 % |
|---|---|---|---|---|
| fraction optimale du Kelly plein | 1 | 0,55 | 0,35 | 0,25 |

Au-delà de deux fois la fraction optimale, la croissance devient négative : un parieur qui a un vrai avantage peut quand même se ruiner. C'est pourquoi les praticiens, en paris comme en gestion de portefeuille, misent un quart ou la moitié du Kelly.

**Pour comparer** : une stratégie qui n'utilise aucun modèle, parier quand la meilleure cote du marché dépasse l'inverse de la probabilité de consensus (Kaunitz et coll., 2017), gagne **+2,4 %** par pari, IC 95 % [−3,9 ; +9,2]. Ce gain n'est pas significatif. En pratique, les bookmakers qui affichent la meilleure cote limitent vite les comptes gagnants.

## Limites

- Le modèle ne connaît que les scores. Des tirs, des buts attendus (xG) ou les compositions d'équipe le rapprocheraient du marché.
- La marge du bookmaker est retirée proportionnellement. Cela ignore le biais favori-outsider, dont la méthode de Shin tiendrait compte.
- Les paris sont simulés aux cotes affichées, sans limite de mise ni fermeture de compte.
- Pinnacle ne figure plus dans les données depuis la mi-saison 2025-2026. Les comparaisons avec Pinnacle s'arrêtent donc là.

## Reproduire

```bash
pip install -r requirements.txt
python scripts/telecharger.py   # optionnel : data/matchs.csv est fourni
python -m pytest -q             # 12 tests, ~2 s
python run_all.py               # figures/ et results.json, ~15 s
```

```
dc/model.py           Dixon-Coles : vraisemblance, gradient exact, ajustement, simulation
dc/backtest.py        prévision glissante, retrait de la marge, scores, Kelly, rendement
dc/data.py            lecture des matchs
scripts/telecharger.py
run_all.py            toutes les expériences et figures
```

Les tests vérifient, entre autres :

- que la matrice des scores somme à 1 pour tout ρ ;
- le gradient, par comparaison avec des différences finies ;
- que l'ajustement retrouve les paramètres sur une ligue simulée ;
- que la fraction de Kelly maximise bien la croissance logarithmique ;
- qu'avec des cotes justes, le rendement est nul.

## À maîtriser : questions d'entretien

1. **Pourquoi une loi de Poisson pour les buts ?** Les buts sont des événements rares et à peu près indépendants au cours du match. Leur nombre suit donc approximativement une loi de Poisson. Les écarts connus sont un léger excès de dispersion et la dépendance entre les deux équipes, d'où la correction τ.
2. **Pourquoi le modèle n'est-il pas identifiable sans contrainte ?** Ajouter c à toutes les attaques et retrancher c à toutes les défenses ne change aucun λ ni aucun μ. Il faut donc une contrainte : somme nulle, ou un a priori ridge comme ici.
3. **Log-loss ou RPS ?** Les deux sont des **règles de score propres** : on minimise leur espérance en annonçant ses vraies croyances. Le RPS tient compte de l'ordre des issues : prévoir un nul quand l'équipe à domicile gagne est moins grave que prévoir une victoire à l'extérieur.
4. **Pourquoi la cote de clôture est-elle la référence ?** C'est le prix au moment où le marché a intégré le plus d'information. Les professionnels mesurent leur talent par la *closing line value* : avoir obtenu de meilleures cotes que la clôture, plus que par le gain, qui est très bruité. Il faut plusieurs milliers de paris pour qu'un rendement de quelques pour cent soit significatif.
5. **D'où vient la formule de Kelly ?** On maximise g(f) = p·log(1 + f(o−1)) + (1−p)·log(1−f). En annulant la dérivée, on obtient f\* = (p·o − 1)/(o − 1). Miser plus que 2f\* donne une croissance négative, même avec un avantage réel. Pour un portefeuille, l'analogue est f\* = Σ⁻¹(μ − r) : c'est la stratégie de croissance optimale.
6. **Pourquoi miser une fraction du Kelly ?** La croissance g est concave et l'erreur sur p fait surestimer f\* en moyenne. Le quart de Kelly perd peu de croissance quand on a raison, et évite la ruine quand on se trompe. Le même argument justifie de « rétrécir » les rendements espérés en gestion de portefeuille (Black-Litterman, shrinkage).
7. **Le marché des paris est-il efficient ?** Sur ces championnats et chez Pinnacle, au sens faible : aucun modèle fondé sur les seuls scores passés ne le bat ici. C'est l'analogue de l'hypothèse d'efficience des marchés financiers. Les inefficacités restantes (cotes en retard chez certains bookmakers) sont petites et difficiles à exploiter.

## Références

- Maher, M. J. (1982). Modelling association football scores. *Statistica Neerlandica*.
- Dixon, M. J., Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *Journal of the Royal Statistical Society C*.
- Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal*.
- Thorp, E. O. (2006). The Kelly criterion in blackjack, sports betting and the stock market. *Handbook of Asset and Liability Management*.
- Constantinou, A. C., Fenton, N. E. (2012). Solving the problem of inadequate scoring rules for assessing probabilistic football forecast models. *Journal of Quantitative Analysis in Sports* (RPS).
- Kaunitz, L., Zhong, S., Kreiner, J. (2017). Beating the bookies with their own numbers, and how the online sports betting market is rigged. *arXiv:1710.02824*.
- McCarrick, D., Bilalic, M., Neave, N., Wolfson, S. (2021). Home advantage during the COVID-19 pandemic. *Psychology of Sport and Exercise*.

## Licence

MIT. Données : football-data.co.uk.
