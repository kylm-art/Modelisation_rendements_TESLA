# Modélisation des log-rendements de Tesla (TSLA)
Projet académique : séries temporelles financières
2026-12-06

- [Introduction et objectifs](#sec-intro)
- [Revue de littérature](#sec-litterature)
  - [Faits stylisés des rendements
    financiers](#faits-stylisés-des-rendements-financiers)
  - [Modèles linéaires : ARMA forts et ARMA
    faibles](#modèles-linéaires--arma-forts-et-arma-faibles)
  - [La famille ARCH-GARCH](#la-famille-arch-garch)
  - [Asymétrie : GJR-GARCH et EGARCH](#asymétrie--gjr-garch-et-egarch)
  - [Réseaux de neurones récurrents et
    volatilité](#réseaux-de-neurones-récurrents-et-volatilité)
  - [Diagnostics et évaluation des
    prévisions](#diagnostics-et-évaluation-des-prévisions)
  - [Travaux sur Tesla](#travaux-sur-tesla)
- [Configuration](#sec-config)
- [Modules de fonctions](#sec-modules)
- [Données et étude préalable](#sec-donnees)
  - [Importation](#importation)
  - [Pourquoi les log-rendements ? Stationnarité du
    log-prix](#pourquoi-les-log-rendements--stationnarité-du-log-prix)
  - [Statistiques descriptives et
    normalité](#statistiques-descriptives-et-normalité)
  - [Stationnarité des rendements](#stationnarité-des-rendements)
  - [Autocorrélation des rendements : bruit blanc faible ou fort
    ?](#autocorrélation-des-rendements--bruit-blanc-faible-ou-fort-)
  - [Hétéroscédasticité conditionnelle : carrés et valeurs
    absolues](#hétéroscédasticité-conditionnelle--carrés-et-valeurs-absolues)
  - [Asymétrie : un premier regard sur l’effet de
    levier](#asymétrie--un-premier-regard-sur-leffet-de-levier)
  - [Bilan de l’étude préalable](#bilan-de-létude-préalable)
- [Découpage apprentissage / test](#sec-decoupage)
- [Étape 1 : modèle ARMA faible pour la moyenne](#sec-arma)
  - [Ce que le modèle corrige](#ce-que-le-modèle-corrige)
  - [Forme mathématique et
    hypothèses](#forme-mathématique-et-hypothèses)
  - [Identification sur l’échantillon
    d’apprentissage](#identification-sur-léchantillon-dapprentissage)
  - [Estimation](#estimation)
  - [Validation : tests sur les
    résidus](#validation--tests-sur-les-résidus)
- [Étape 2 : modèle GARCH](#sec-garch)
  - [Ce que le modèle corrige](#ce-que-le-modèle-corrige-1)
  - [Forme mathématique et
    hypothèses](#forme-mathématique-et-hypothèses-1)
  - [Sélection de l’ordre et de la loi : la boucle
    GARCH](#sélection-de-lordre-et-de-la-loi--la-boucle-garch)
  - [Estimation du modèle retenu](#estimation-du-modèle-retenu)
  - [Diagnostics](#diagnostics)
- [Étape 3 : extensions asymétriques GJR-GARCH et EGARCH](#sec-asym)
  - [Ce que les modèles corrigent](#ce-que-les-modèles-corrigent)
  - [Forme mathématique et
    hypothèses](#forme-mathématique-et-hypothèses-2)
  - [Estimation](#estimation-1)
  - [Tests sur les nouveaux
    coefficients](#tests-sur-les-nouveaux-coefficients)
  - [Diagnostics des modèles
    asymétriques](#diagnostics-des-modèles-asymétriques)
  - [Courbes d’impact des nouvelles](#courbes-dimpact-des-nouvelles)
- [Comparaison sur l’échantillon d’apprentissage](#sec-comparaison)
- [Étape 4 : réseau LSTM pour la volatilité](#sec-lstm)
  - [Ce que le modèle corrige](#ce-que-le-modèle-corrige-2)
  - [Forme mathématique](#forme-mathématique)
  - [Hypothèses](#hypothèses)
  - [Estimation](#estimation-2)
  - [Courbe d’entraînement du LSTM](#courbe-dentraînement-du-lstm)
  - [Diagnostics du LSTM](#diagnostics-du-lstm)
- [Prévisions hors échantillon](#sec-prevision)
  - [Protocole](#protocole)
  - [Prévision de la moyenne](#prévision-de-la-moyenne)
  - [Prévision de la volatilité](#prévision-de-la-volatilité)
  - [Value-at-Risk à 1 %](#value-at-risk-à-1-)
  - [Prévision multi-pas et retour vers la volatilité de long
    terme](#prévision-multi-pas-et-retour-vers-la-volatilité-de-long-terme)
- [Synthèse et discussion](#sec-synthese)
- [Références](#références)
- [Informations de session](#informations-de-session)

# Introduction et objectifs

Ce document construit, étape par étape, un pipeline de modélisation des
**log-rendements journaliers de l’action Tesla (TSLA)**. La démarche
suit la logique de Box et Jenkins, prolongée par la modélisation de la
volatilité conditionnelle, puis par un réseau de neurones :

1.  **Étude préalable** de la série des log-rendements : faits stylisés,
    normalité, stationnarité, autocorrélation de la série, de ses carrés
    et de sa valeur absolue, asymétrie.
2.  **Découpage chronologique** en un échantillon d’apprentissage
    (estimation) et un échantillon de test (prévision hors échantillon).
3.  **Modèle ARMA faible** pour la moyenne conditionnelle, validé par
    des tests de blancheur *robustes à l’hétéroscédasticité
    conditionnelle* (Lobato).
4.  **Modèle GARCH** pour la variance conditionnelle : il corrige
    l’hétéroscédasticité que l’ARMA laisse dans ses résidus. L’ordre
    (jusqu’à 5) et la loi des innovations (normale ou Student) sont
    choisis par une boucle.
5.  **Extensions asymétriques GJR-GARCH et EGARCH**, avec le même ordre
    et la même loi que le GARCH retenu : elles corrigent la symétrie
    imposée par le GARCH (effet de levier).
6.  **Réseau LSTM** pour la volatilité, alimenté par les seuls
    rendements : il relâche la forme paramétrique imposée par les GARCH.
7.  **Prévisions hors échantillon** de la moyenne, de la volatilité
    (GARCH seul, puis GARCH contre LSTM) et de la **Value-at-Risk à 1
    %**.
8.  **Synthèse** commentée de l’ensemble des résultats.

Pour chaque modèle on présente : **ce qu’il corrige du modèle
précédent**, sa **forme mathématique**, ses **hypothèses**, son
**estimation** et les **tests qui le justifient**.

> [!TIP]
>
> ### Comment lire ce rapport
>
> Chaque section suit le même schéma : une question, le code qui y
> répond (replié derrière le bouton « Code » dans la version HTML ; le
> code complet est dans le dossier `R/`), le résultat (tableau ou
> graphique), puis un paragraphe **Lecture** qui dit en clair ce que le
> résultat signifie. Pour aller vite, on peut lire seulement les
> paragraphes **Lecture** et la **Synthèse** finale. Tous les nombres
> cités dans le texte sont calculés au moment de la compilation : ils se
> mettent à jour si l’on change les données ou la configuration.

> [!NOTE]
>
> ### Organisation du code
>
> Toutes les fonctions sont rangées dans le dossier `R/`, un fichier par
> **module** (utilitaires, données, tests, graphiques, ARMA, GARCH,
> prévision, LSTM), chargés par `source()` dans la
> <a href="#sec-modules" class="quarto-xref">Section 4</a>. Les sections
> d’analyse n’appellent que ces fonctions, ce qui garde le récit
> lisible. Tous les paramètres modifiables sont réunis dans l’objet
> `CONFIG` (<a href="#sec-config" class="quarto-xref">Section 3</a>).

# Revue de littérature

## Faits stylisés des rendements financiers

Depuis Mandelbrot (1963) et Fama (1965), on sait que les rendements
financiers s’écartent nettement de l’hypothèse gaussienne i.i.d. Cont
(2001) synthétise les **faits stylisés** observés sur la plupart des
actifs, que le cours de Zakoïan (Université de Montréal, 2007) reprend
aussi :

- les **prix** sont non stationnaires, alors que les **log-rendements**
  $r_t = \log(P_t/P_{t-1})$ peuvent être considérés comme stationnaires
  ;
- les rendements sont **peu ou pas autocorrélés**, alors que leurs
  **carrés** et leurs **valeurs absolues** le sont fortement et
  durablement ;
- la volatilité forme des **grappes** (*volatility clustering*) : les
  fortes variations sont suivies de fortes variations ;
- les distributions ont des **queues épaisses** (kurtosis supérieure
  à 3) ;
- il existe une **asymétrie** : une baisse des cours augmente davantage
  la volatilité future qu’une hausse de même ampleur. C’est l’**effet de
  levier** de Black (1976) et Christie (1982).

Ces propriétés montrent qu’un rendement peut être un **bruit blanc
faible** (non corrélé) sans être un **bruit blanc fort** (i.i.d.). Le
cours distingue trois notions emboîtées : bruit faible
(non-corrélation), bruit semi-fort (différence de martingale,
$E(\epsilon_t\mid\epsilon_{t-1},\dots)=0$) et bruit fort (indépendance).
Un GARCH est un bruit semi-fort sans être un bruit fort.

## Modèles linéaires : ARMA forts et ARMA faibles

La méthodologie de Box et Jenkins (1970) identifie, estime et valide un
ARMA$(p,q)$ à partir des autocorrélations empiriques. Dans la théorie
classique, l’innovation est un bruit **fort** et la validation repose
sur les portmanteaus de Box et Pierce (1970) et Ljung et Box (1978), qui
suivent asymptotiquement un $\chi^2$ sous cette hypothèse.

Avec des données financières, l’innovation n’est en général qu’un
**bruit faible**. Francq et Zakoïan (1998) montrent que les estimateurs
des moindres carrés et du quasi-maximum de vraisemblance d’un **ARMA
faible** restent convergents et asymptotiquement normaux, mais que leur
variance asymptotique change. Romano et Thombs (1996) montrent par
ailleurs que les tests portmanteaus usuels sont **invalides** (taille
réelle supérieure à la taille nominale) quand la série est non corrélée
mais dépendante, ce qui est le cas sous un GARCH. Trois réponses ont été
proposées :

- le **Box-Pierce modifié** de Lobato, Nankervis et Savin (2001), qui
  remplace la variance i.i.d. des autocovariances par un estimateur
  robuste à la dépendance conditionnelle ;
- le test **auto-normalisé** de Lobato (2001), qui n’exige aucun
  estimateur de variance ni aucun paramètre de lissage mais suit une loi
  non standard ;
- les portmanteaus modifiés de Francq, Roy et Zakoïan (2005) pour les
  résidus d’ARMA faibles, disponibles dans le package R `weakARMA`.

## La famille ARCH-GARCH

Engle (1982) introduit le modèle **ARCH**, dans lequel la variance
conditionnelle dépend des carrés des chocs passés. Bollerslev (1986) le
généralise en **GARCH** en ajoutant les variances passées, ce qui donne
une représentation parcimonieuse d’une mémoire longue de la volatilité.
Bollerslev (1987) remplace la loi normale par une **loi de Student**
pour capter les queues épaisses. Les conditions de stationnarité stricte
et du second ordre sont établies par Nelson (1990) et Bougerol et Picard
(1992). La théorie asymptotique du QMV est donnée par Francq et Zakoïan
(2004), et les écarts-types **robustes** par Bollerslev et Wooldridge
(1992). Hansen et Lunde (2005) montrent qu’en prévision le GARCH(1,1)
est très difficile à battre, ce qui justifie la recherche de modèles
parcimonieux. L’ouvrage de Francq et Zakoïan (2019) fait la synthèse de
ces résultats.

## Asymétrie : GJR-GARCH et EGARCH

Le GARCH répond de façon **symétrique** aux chocs positifs et négatifs,
puisque seul $\epsilon_{t-1}^2$ intervient. Deux extensions classiques
corrigent ce défaut :

- le **GJR-GARCH** de Glosten, Jagannathan et Runkle (1993) ajoute un
  terme $\gamma\,\epsilon_{t-1}^2\mathbb 1\{\epsilon_{t-1}<0\}$ : les
  chocs négatifs ont un coefficient $\alpha+\gamma$ au lieu de $\alpha$
  ;
- l’**EGARCH** de Nelson (1991) modélise le **logarithme** de la
  variance. Cela garantit sa positivité sans contrainte sur les
  paramètres, et sépare un effet de **signe** du choc et un effet de
  **taille**.

Engle et Ng (1993) proposent les **tests de biais de signe** et la
**courbe d’impact des nouvelles** pour détecter et visualiser cette
asymétrie.

## Réseaux de neurones récurrents et volatilité

Les réseaux **LSTM** (*Long Short-Term Memory*) de Hochreiter et
Schmidhuber (1997) sont des réseaux récurrents munis d’une mémoire
interne contrôlée par des « portes ». Ils apprennent une relation **non
linéaire** entre une séquence d’observations passées et la cible, sans
imposer de forme paramétrique. Kim et Won (2018) les appliquent à la
prévision de volatilité boursière et les comparent aux modèles de type
GARCH. L’intérêt ici est de vérifier si cette flexibilité améliore la
prévision de la volatilité de Tesla **à information égale**,
c’est-à-dire avec les seuls rendements passés.

## Diagnostics et évaluation des prévisions

Un modèle de volatilité se valide sur ses **résidus standardisés**
$\hat z_t=\hat\epsilon_t/\hat\sigma_t$, qui doivent être non corrélés,
sans effet ARCH résiduel (test ARCH-LM d’Engle (1982) et test de McLeod
et Li (1983) sur les carrés) et sans asymétrie résiduelle (Engle et Ng,
1993). La stabilité des paramètres se teste avec la statistique de
Nyblom (1989) et Hansen (1992).

Pour comparer des prévisions de volatilité, la variance réalisée est
inobservable et on la remplace par un proxy bruité, ici $r_t^2$. Patton
(2011) montre que certaines fonctions de perte, dont la **MSE**,
classent correctement les modèles malgré ce bruit. Les écarts de perte
se testent avec Diebold et Mariano (1995). La **Value-at-Risk** se juge
d’abord par son taux de violation, qui doit être proche du niveau visé.

## Travaux sur Tesla

Han (2024) estime un ARIMA(2,1,2) sur les **prix** de clôture de Tesla
(janvier 2022 à juillet 2024, 639 observations), détecte
l’hétéroscédasticité de ses résidus (tests Q et LM), puis estime un
modèle à seuil (forme GJR) gaussien et le valide par le test de Nyblom.
Le présent travail reprend cette logique en corrigeant plusieurs points
:

- on modélise les **log-rendements** plutôt que les prix, ce qui
  garantit la stationnarité et rend les paramètres interprétables ;
- on utilise un **échantillon plus long**, qui couvre plusieurs régimes
  de volatilité ;
- on applique des **tests de blancheur robustes** (Lobato), puisque les
  portmanteaus classiques sont invalides sous hétéroscédasticité
  conditionnelle ;
- on compare deux **lois d’innovation** (normale et Student) et deux
  formes d’asymétrie (GJR et EGARCH) ;
- on utilise des **écarts-types robustes** (Bollerslev-Wooldridge) ;
- on ajoute une **évaluation hors échantillon**, avec un réseau LSTM
  comme concurrent non paramétrique.

# Configuration

Tous les paramètres modifiables du pipeline sont dans `CONFIG`. Pour
travailler hors ligne, mettre `source = "csv"` : le fichier
`fichier_csv` est alors lu directement. Avec `source = "yahoo"`, le
téléchargement est tenté d’abord, puis le CSV sert de **solution de
repli** en cas d’échec réseau. Après un téléchargement réussi, le CSV
est mis à jour si `sauver_csv = TRUE`.

# Modules de fonctions

Tout le code de calcul est rangé dans le dossier `R/`, un fichier par
module. Ce document ne fait que **charger ces modules** puis **les
appeler** : on peut donc lire l’analyse sans entrer dans le code, ou
ouvrir un module pour voir comment un test ou un modèle est programmé.

| Fichier              | Contenu                                 |
|----------------------|-----------------------------------------|
| `R/packages.R`       | Vérification et chargement des packages |
| `R/00_utilitaires.R` | Utilitaires                             |
| `R/01_donnees.R`     | Données                                 |
| `R/02_tests.R`       | Tests statistiques                      |
| `R/03_graphiques.R`  | Graphiques                              |
| `R/04_arma.R`        | Modèle ARMA faible                      |
| `R/05_garch.R`       | Modèles GARCH, GJR-GARCH et EGARCH      |
| `R/06_prevision.R`   | Prévision et évaluation                 |
| `R/07_lstm.R`        | Réseau LSTM pour la volatilité          |

# Données et étude préalable

## Importation

    #> Source : fichier CSV 'data/TSLA.csv'

    #> Période : 2015-01-02 au 2022-12-29 - 2013 prix, 2012 rendements

Les données proviennent de : **fichier CSV ‘data/TSLA.csv’**. On utilise
le **prix ajusté** (corrigé des divisions d’actions et des dividendes)
lorsqu’il est disponible. C’est indispensable pour Tesla, qui a divisé
son action par 5 en 2020 puis par 3 en 2022 : sur des prix non ajustés,
ces divisions créeraient des « rendements » artificiels de -80 % et -67
%.

Les log-rendements sont exprimés en **pourcentage** : $$
r_t = 100 \times \log\left(\frac{P_t}{P_{t-1}}\right).
$$ Ce changement d’échelle ne modifie ni les tests ni les conclusions.
Il améliore en revanche la stabilité numérique de l’optimisation des
GARCH, car $\omega$ n’est plus de l’ordre de $10^{-5}$.

<div id="fig-prix-rendements">

<img
src="tesla_volatilite_files/figure-commonmark/fig-prix-rendements-1.png"
data-fig-align="center" />

Figure 1: Prix ajusté (échelle logarithmique) et log-rendements
journaliers

</div>

Le prix présente une tendance stochastique marquée, avec des phases de
hausse et de baisse prolongées. Les rendements fluctuent autour de zéro
avec des **grappes de volatilité** visibles : les périodes agitées
alternent avec des périodes calmes. C’est le fait stylisé (iii) du cours
de Zakoïan.

## Pourquoi les log-rendements ? Stationnarité du log-prix

| Test | H0 | Statistique | Valeur critique 5% | p_valeur | Conclusion |
|:---|:---|---:|---:|---:|:---|
| ADF (urca, trend, retards AIC) | Racine unitaire | -1.428 | -3.41 | NA | Non-rejet de H0 |
| Phillips-Perron | Racine unitaire | -4.073 | NA | 0.8825 | Non-rejet de H0 |
| KPSS | Stationnarité | 3.669 | NA | 0.0100 | Rejet de H0 |

Tests de racine unitaire sur le log-prix (avec tendance)

Sur le log-prix, l’ADF et le Phillips-Perron ne permettent en général
pas de rejeter la racine unitaire, et le KPSS rejette la stationnarité.
Le log-prix est donc intégré d’ordre 1. Modéliser
$r_t = \Delta \log P_t$ revient alors à modéliser $\log P_t$ par un
ARIMA$(p,1,q)$ : **l’ARMA des rendements est l’ARIMA du log-prix**. À
l’inverse, Han (2024) travaille directement sur les prix en niveau.

## Statistiques descriptives et normalité

| Indicateur                        |    Valeur |
|:----------------------------------|----------:|
| Nombre d’observations             | 2012.0000 |
| Moyenne                           |    0.1054 |
| Écart-type                        |    3.5707 |
| Minimum                           |  -23.6518 |
| 1er quartile                      |   -1.5425 |
| Médiane                           |    0.1174 |
| 3e quartile                       |    1.8699 |
| Maximum                           |   18.1445 |
| Asymétrie (skewness)              |   -0.1607 |
| Excès de kurtosis                 |    4.8075 |
| Volatilité annualisée (sd × √252) |   56.6829 |

Statistiques descriptives des log-rendements (%)

| Test         | H0        | Statistique | p_valeur | Conclusion  |
|:-------------|:----------|------------:|---------:|:------------|
| Jarque-Bera  | Normalité |   1946.2072 |        0 | Rejet de H0 |
| Shapiro-Wilk | Normalité |      0.9386 |        0 | Rejet de H0 |

Tests de normalité

<div id="fig-distribution">

<img
src="tesla_volatilite_files/figure-commonmark/fig-distribution-1.png"
data-fig-align="center" />

Figure 2: Distribution empirique des log-rendements comparée à la loi
normale

</div>

L’écart-type journalier vaut 3.57 %, soit une volatilité annualisée
d’environ 56.7 %. C’est très élevé pour une action de grande
capitalisation. L’excès de kurtosis vaut 4.81 (0 pour une normale) et
l’asymétrie -0.161. Le test de Jarque-Bera donne une p-valeur de \<
0.001 : on rejette nettement la normalité. Le QQ-plot montre des
**queues épaisses** aux deux extrémités. Ces constats justifient
d’essayer, dans les GARCH, des lois d’innovation à queues épaisses
(Student, Student asymétrique). Une partie de la kurtosis marginale est
toutefois produite par l’hétéroscédasticité conditionnelle elle-même,
puisqu’un GARCH gaussien est déjà leptokurtique.

## Stationnarité des rendements

| Test | H0 | Statistique | Valeur critique 5% | p_valeur | Conclusion |
|:---|:---|---:|---:|---:|:---|
| ADF (urca, drift, retards AIC) | Racine unitaire | -30.1870 | -2.86 | NA | Rejet de H0 |
| Phillips-Perron | Racine unitaire | -2090.7966 | NA | 0.01 | Rejet de H0 |
| KPSS | Stationnarité | 0.1956 | NA | 0.10 | Non-rejet de H0 |

Tests de stationnarité sur les log-rendements

Le Phillips-Perron rejette la racine unitaire, l’ADF également, et le
KPSS ne rejette pas la stationnarité. Les tests convergent vers des
**rendements stationnaires**, ce qui permet d’utiliser des modèles ARMA
et GARCH. Les p-valeurs du PP et du KPSS de `tseries` sont tronquées à
l’intervalle $[0{,}01;\,0{,}10]$.

## Autocorrélation des rendements : bruit blanc faible ou fort ?

<div id="fig-acf-rendements">

<img
src="tesla_volatilite_files/figure-commonmark/fig-acf-rendements-1.png"
data-fig-align="center" />

Figure 3: ACF et PACF des log-rendements

</div>

Pour savoir si les rendements sont autocorrélés, on confronte deux
familles de tests :

- les portmanteaus **classiques**
  $Q_{BP} = n\sum_{k=1}^{K}\hat\rho^2(k)$ et
  $Q_{LB} = n(n+2)\sum_{k=1}^{K}\hat\rho^2(k)/(n-k)$, qui suivent un
  $\chi^2_K$ **sous l’hypothèse de bruit fort (i.i.d.)** ;
- les tests **robustes** de Lobato, valides sous l’hypothèse plus faible
  de non-corrélation, y compris quand la série est conditionnellement
  hétéroscédastique.

| Retard | ddl | Box-Pierce p | Ljung-Box p | BP robuste (LNS) p |
|-------:|----:|-------------:|------------:|-------------------:|
|      5 |   5 |       0.1785 |      0.1773 |             0.4729 |
|     10 |  10 |       0.0889 |      0.0873 |             0.5495 |
|     20 |  20 |       0.0268 |      0.0253 |             0.2672 |

Portmanteaus classiques et Box-Pierce robuste (Lobato, Nankervis et
Savin, 2001)

| Retard | Stat_Lobato | Valeur critique 5% | p_valeur |
|-------:|------------:|-------------------:|---------:|
|      1 |      0.7082 |              44.62 |   0.7564 |
|      5 |    110.6980 |             358.56 |   0.4420 |
|     10 |    219.0254 |            1021.57 |   0.8122 |

Test auto-normalisé de Lobato (2001), loi limite simulée

> [!TIP]
>
> ### Détail du test de Lobato et contrôle de l’implémentation
>
> Notons $c_t(k)=(r_t-\bar r)(r_{t-k}-\bar r)$,
> $\hat\gamma = (\hat\gamma(1),\dots,\hat\gamma(K))'$ et
> $\hat S_t=\sum_{j\le t}(c_j-\hat\gamma)$.
>
> - **Box-Pierce robuste** :
>   $Q^*_K = n\,\hat\gamma'\hat\Sigma^{-1}\hat\gamma$ avec
>   $\hat\Sigma_{ij}=n^{-1}\sum_t c_t(i)c_t(j)$. Sous $H_0$ (différence
>   de martingale), $Q^*_K \to \chi^2_K$. Sous bruit fort,
>   $\hat\Sigma\approx \gamma(0)^2 I_K$ et on retrouve Box-Pierce.
> - **Auto-normalisé** : $C_K = n\,\hat\gamma'\hat B^{-1}\hat\gamma$
>   avec $\hat B = n^{-2}\sum_t \hat S_t\hat S_t'$. Sous $H_0$,
>   $C_K \to U_K = W(1)'\left[\int_0^1 B(r)B(r)'dr\right]^{-1}W(1)$, où
>   $W$ est un mouvement brownien de dimension $K$ et $B$ le pont
>   brownien associé. La loi de $U_K$ est simulée (`loi_lobato`).
>
> **Contrôle** : pour $K=1$, Lobato (2001) tabule une valeur critique à
> 5 % de **45,4** (et 28,31 à 10 %). Notre simulation donne 44.62 à 5 %
> et 28.54 à 10 %, ce qui valide l’implémentation.

**Lecture.** Au retard 10, Ljung-Box donne une p-valeur de 0.087 et le
Box-Pierce robuste 0.550. Quand le test classique rejette et que le test
robuste ne rejette pas, le rejet classique est **un artefact de
l’hétéroscédasticité conditionnelle** et non une vraie autocorrélation,
ce qu’avaient montré Romano et Thombs (1996). Ici, le test robuste ne
rejette pas l’absence d’autocorrélation : les rendements sont
compatibles avec un bruit blanc faible. Les ACF et PACF n’ont au mieux
que quelques pics isolés de faible amplitude.

## Hétéroscédasticité conditionnelle : carrés et valeurs absolues

<div id="fig-acf-carres">

<img src="tesla_volatilite_files/figure-commonmark/fig-acf-carres-1.png"
data-fig-align="center" />

Figure 4: ACF des rendements au carré et en valeur absolue

</div>

| Retard | ARCH-LM | ARCH-LM p | McLeod-Li (LB sur r²) p |
|-------:|--------:|----------:|------------------------:|
|      5 |   144.8 |         0 |                       0 |
|     10 |   150.6 |         0 |                       0 |
|     20 |   189.0 |         0 |                       0 |

Tests d’effet ARCH sur les rendements

Les carrés et les valeurs absolues ont des autocorrélations **positives,
significatives et persistantes**. Le test ARCH-LM d’Engle (régression de
$r_t^2$ sur ses retards, $LM = nR^2 \sim \chi^2_h$) donne une p-valeur
de \< 0.001 au retard 10 : on rejette l’homoscédasticité conditionnelle.
Les rendements ne sont donc **pas un bruit blanc fort**. La variance
conditionnelle dépend du passé, ce qui justifie la famille GARCH.

## Asymétrie : un premier regard sur l’effet de levier

<div id="fig-levier">

<img src="tesla_volatilite_files/figure-commonmark/fig-levier-1.png"
data-fig-align="center" />

Figure 5: Corrélation croisée entre rendement passé et rendement présent
au carré

</div>

Des corrélations **négatives** entre $r_{t-k}$ et $r_t^2$ indiquent
qu’une baisse passée annonce une volatilité plus forte, ce qui est
l’effet de levier. La corrélation au retard 1 vaut -0.024 (bande à 95 %
: $\pm$ 0.044). Le test formel est le **test de biais de signe** d’Engle
et Ng, appliqué aux résidus du GARCH symétrique
(<a href="#sec-garch" class="quarto-xref">Section 8</a>).

## Bilan de l’étude préalable

| Propriété | Résultat | Conséquence pour la modélisation |
|----|----|----|
| Stationnarité | log-prix I(1), rendements stationnaires | on modélise $r_t$ (ARIMA$(p,1,q)$ du log-prix) |
| Autocorrélation de $r_t$ | faible, à juger avec les tests robustes | ARMA faible d’ordre bas, éventuellement (0,0) |
| Autocorrélation de $r_t^2$, $\lvert r_t\rvert$ | forte et persistante | modèle GARCH pour la variance |
| Normalité | rejetée, queues épaisses | lois de Student ou Student asymétrique |
| Asymétrie | à tester | GJR-GARCH et EGARCH |

# Découpage apprentissage / test

| Echantillon   | Debut      | Fin        | Observations | Écart-type (%) |
|:--------------|:-----------|:-----------|-------------:|---------------:|
| Apprentissage | 2015-01-05 | 2021-05-25 |         1609 |          3.510 |
| Test          | 2021-05-26 | 2022-12-29 |          403 |          3.799 |

Découpage chronologique

<div id="fig-decoupage">

<img src="tesla_volatilite_files/figure-commonmark/fig-decoupage-1.png"
data-fig-align="center" />

Figure 6: Échantillons d’apprentissage et de test

</div>

Le découpage est **chronologique** : un découpage aléatoire laisserait
le futur informer le passé. Toute l’identification, l’estimation et la
sélection se font sur l’apprentissage. L’échantillon de test ne sert
qu’à l’évaluation finale des prévisions
(<a href="#sec-prevision" class="quarto-xref">Section 12</a>).

# Étape 1 : modèle ARMA faible pour la moyenne

## Ce que le modèle corrige

Le modèle de référence implicite est un **bruit blanc fort** autour
d’une moyenne constante. L’ARMA le généralise en exploitant toute
**dépendance linéaire** (autocorrélation) des rendements pour prévoir
leur moyenne conditionnelle. Dans sa version **faible**, il n’exige pas
que les innovations soient indépendantes.

## Forme mathématique et hypothèses

$$
r_t = \mu + \sum_{i=1}^{p}\phi_i\,(r_{t-i}-\mu) + \epsilon_t + \sum_{j=1}^{q}\theta_j\,\epsilon_{t-j},
\qquad (\epsilon_t)\sim BB_{\text{faible}}(0,\sigma^2),
$$

ce qui équivaut à un ARIMA$(p,1,q)$ sur $\log P_t$. Les hypothèses sont
les suivantes :

- **H1** : $(r_t)$ est stationnaire au second ordre ;
- **H2** : le polynôme $\Phi(z)=1-\sum\phi_i z^i$ n’a pas de racine dans
  le disque unité (**causalité**) ;
- **H3** : le polynôme $\Theta(z)=1+\sum\theta_j z^j$ n’a pas de racine
  dans le disque unité (**inversibilité**), et $\Phi$ et $\Theta$ n’ont
  pas de racine commune ;
- **H4** : $\epsilon_t$ est un **bruit blanc faible**, c’est-à-dire
  centré, de variance constante et non corrélé, **mais pas forcément
  indépendant**. Il peut être conditionnellement hétéroscédastique.

Sous H4, l’estimateur du QMV gaussien reste convergent et
asymptotiquement normal (Francq et Zakoïan, 1998). En revanche, **les
écarts-types usuels et les portmanteaus classiques ne sont plus
valides**, d’où l’usage de tests robustes.

## Identification sur l’échantillon d’apprentissage

<div id="fig-acf-train">

<img src="tesla_volatilite_files/figure-commonmark/fig-acf-train-1.png"
data-fig-align="center" />

Figure 7: ACF et PACF des rendements d’apprentissage

</div>

Les ACF et PACF n’ont pas de structure nette (pas de coupure franche ni
de décroissance géométrique). On procède donc à une **sélection par
critère d’information** sur la grille $p\le 3$, $q\le 3$, en retenant le
**BIC** parmi les modèles causaux et inversibles. Le BIC est convergent
: il retrouve le vrai ordre quand $n\to\infty$. L’AIC, lui, tend à
sur-paramétrer, ce qui en prévision se paie par de la variance
d’estimation.

|   p |   q |   k | LogVrais |  AIC |  BIC | Racines OK |   LB p |
|----:|----:|----:|---------:|-----:|-----:|:-----------|-------:|
|   0 |   0 |   1 |    -4303 | 8610 | 8621 | TRUE       | 0.1174 |
|   1 |   0 |   2 |    -4303 | 8612 | 8628 | TRUE       | 0.0787 |
|   0 |   1 |   2 |    -4303 | 8612 | 8628 | TRUE       | 0.0788 |
|   0 |   2 |   3 |    -4301 | 8611 | 8632 | TRUE       | 0.1088 |
|   2 |   0 |   3 |    -4302 | 8611 | 8633 | TRUE       | 0.1034 |
|   2 |   2 |   5 |    -4295 | 8601 | 8633 | TRUE       | 0.1310 |
|   1 |   1 |   3 |    -4303 | 8614 | 8635 | TRUE       | 0.0506 |
|   0 |   3 |   4 |    -4300 | 8609 | 8636 | TRUE       | 0.2064 |

Les 8 meilleurs ARMA(p,q) selon le BIC

    #> Modèle retenu : ARMA(0,0)  <=>  ARIMA(0,1,0) sur le log-prix

## Estimation

| Parametre | Estimation | Écart-type |     t | p_valeur |
|:----------|-----------:|-----------:|------:|---------:|
| intercept |     0.1631 |     0.0875 | 1.864 |   0.0623 |

Coefficients de l’ARMA(0,0) (écarts-types du maximum de vraisemblance)

    #> Module minimal des racines : AR =  Inf, MA =  Inf (doivent être > 1)

    #> sigma^2 = 12.3206 ; log-vraisemblance = -4302.89 ; AIC = 8609.78 ; BIC = 8620.54

| Moyenne | t HAC | p_valeur |
|--------:|------:|---------:|
|  0.1631 | 1.827 |   0.0677 |

Test de moyenne nulle robuste (HAC, Newey-West)

Le modèle retenu est un **ARMA(0,0)**. Les écarts-types affichés sont
ceux du maximum de vraisemblance, valides sous bruit fort seulement.
Sous bruit faible, leur matrice de variance a la forme « sandwich » de
Francq et Zakoïan (1998), et le test de moyenne HAC fournit une version
robuste pour la constante. La p-valeur robuste de la moyenne vaut 0.068
: la moyenne n’est pas significativement différente de zéro, ce qui est
typique des rendements journaliers. On la garde néanmoins dans le
modèle, car elle ne coûte qu’un paramètre.

## Validation : tests sur les résidus

Si l’ARMA est bien spécifié, ses résidus doivent être un **bruit blanc
faible**. Comme $p+q$ paramètres ont été estimés, les portmanteaus
utilisent $K-p-q$ degrés de liberté. Pour les tests robustes appliqués
aux résidus d’un ARMA avec $p+q>0$, cette correction est une
**approximation**. Les tests exacts sont ceux de Francq, Roy et Zakoïan
(2005) (package `weakARMA`). Lorsque l’ordre retenu est (0,0), seule la
moyenne est estimée et les tests sont exacts.

| Retard | ddl | Box-Pierce p | Ljung-Box p | BP robuste (LNS) p |
|-------:|----:|-------------:|------------:|-------------------:|
|      5 |   5 |       0.0828 |      0.0817 |             0.3620 |
|     10 |  10 |       0.1197 |      0.1174 |             0.6278 |
|     20 |  20 |       0.0409 |      0.0383 |             0.4279 |

Résidus ARMA : portmanteaus classiques et robustes

| Retard | Stat_Lobato | Valeur critique 5% | p_valeur |
|-------:|------------:|-------------------:|---------:|
|      1 |      0.0963 |              44.62 |   0.9092 |
|      5 |     78.6030 |             358.56 |   0.5930 |
|     10 |    286.1477 |            1021.57 |   0.6921 |

Résidus ARMA : test auto-normalisé de Lobato

| Retard |    LM | p_valeur |
|-------:|------:|---------:|
|      5 | 130.8 |        0 |
|     10 | 137.7 |        0 |
|     20 | 169.8 |        0 |

Résidus ARMA : test ARCH-LM

| Test         | H0        | Statistique | p_valeur | Conclusion  |
|:-------------|:----------|------------:|---------:|:------------|
| Jarque-Bera  | Normalité |   2442.5221 |        0 | Rejet de H0 |
| Shapiro-Wilk | Normalité |      0.9216 |        0 | Rejet de H0 |

Résidus ARMA : normalité

<div id="fig-residus-arma">

<img
src="tesla_volatilite_files/figure-commonmark/fig-residus-arma-1.png"
data-fig-align="center" />

Figure 8: Diagnostics graphiques des résidus de l’ARMA

</div>

**Conclusion de l’étape 1.** Au retard 10, le Box-Pierce robuste sur les
résidus donne une p-valeur de 0.628. La moyenne conditionnelle est donc
correctement spécifiée : les résidus sont un bruit blanc faible. En
revanche, le test ARCH-LM sur les résidus donne \< 0.001 au retard 10
(p-valeur minimale sur les retards testés : \< 0.001).
**L’hétéroscédasticité conditionnelle reste donc entière.** L’ARMA
modélise la moyenne mais suppose une variance conditionnelle constante :
il ne peut pas reproduire les grappes de volatilité, et ses intervalles
de prévision, de largeur constante, sont trop larges en période calme et
trop étroits en période agitée. **C’est ce défaut que corrige le
GARCH.** Les résidus restent par ailleurs fortement non gaussiens.

# Étape 2 : modèle GARCH

## Ce que le modèle corrige

L’ARMA traite $\epsilon_t$ comme homoscédastique :
$\text{Var}(\epsilon_t\mid\mathcal F_{t-1})=\sigma^2$. L’étude préalable
et les résidus de l’étape 1 montrent que cette hypothèse est fausse. Le
GARCH **conserve l’équation de moyenne de l’ARMA** et rend la **variance
conditionnelle** dynamique. Il reproduit ainsi les grappes de
volatilité, l’autocorrélation des carrés et une partie des queues
épaisses.

## Forme mathématique et hypothèses

$$
\begin{aligned}
r_t &= \mu_t + \epsilon_t, \qquad \mu_t = \text{équation ARMA}(0,0) \text{ de l'étape 1},\\
\epsilon_t &= \sigma_t\,\eta_t, \qquad \eta_t \overset{iid}{\sim} \mathcal D(0,1),\\
\sigma_t^2 &= \omega + \sum_{i=1}^{q}\alpha_i\,\epsilon_{t-i}^2 + \sum_{j=1}^{p}\beta_j\,\sigma_{t-j}^2 .
\end{aligned}
$$

Les hypothèses sont les suivantes :

- **positivité** : $\omega>0$, $\alpha_i\ge0$, $\beta_j\ge0$ ;
- **stationnarité au second ordre** : $\sum\alpha_i+\sum\beta_j<1$. La
  variance non conditionnelle vaut alors
  $\omega/(1-\sum\alpha_i-\sum\beta_j)$ ;
- **stationnarité stricte** (GARCH(1,1)) :
  $E\log(\alpha\eta_t^2+\beta)<0$ (Nelson, 1990), une condition plus
  faible que la précédente ;
- $\eta_t$ i.i.d., centré réduit, de loi $\mathcal D$ **normale** ou
  **Student** ($\nu>2$, renormalisée pour être de variance 1) ;
- $\epsilon_t$ est un **bruit semi-fort** :
  $E(\epsilon_t\mid\mathcal F_{t-1})=0$. Il est donc non corrélé, ce qui
  est cohérent avec l’étape 1, alors que $\epsilon_t^2$ suit un
  ARMA$(\max(p,q),p)$.

La **persistance** $\sum\alpha_i+\sum\beta_j$ mesure la durée de vie
d’un choc de volatilité. Sa **demi-vie** vaut
$\log(0{,}5)/\log(\text{persistance})$.

**Estimation.** On estime par maximum de vraisemblance conditionnelle
(`rugarch`). Lorsque la loi est mal spécifiée, l’estimateur reste un QMV
convergent (Francq et Zakoïan, 2004) et les écarts-types **robustes** de
Bollerslev et Wooldridge (1992) restent valides. Ce sont eux que l’on
affiche.

**Note sur `rugarch`** : `garchOrder = c(q, p)` donne d’abord l’ordre
**ARCH** ($\alpha$), puis l’ordre **GARCH** ($\beta$). Les noms affichés
`sGARCH(q,p)` suivent cet ordre.

## Sélection de l’ordre et de la loi : la boucle GARCH

On parcourt **tous les ordres** ARCH $q\in\{1,\dots,5\}$ et GARCH
$p\in\{0,\dots,5\}$ ($p=0$ donne un ARCH pur), pour les deux lois
candidates (normale et Student). La règle de choix est la suivante :

1.  on ne conserve que les modèles qui **convergent**. Les warnings de
    l’optimiseur ne sont pas traités comme des échecs, sinon on
    éliminerait des estimations valides ;
2.  parmi eux, on ne garde que les modèles **validés** : Ljung-Box sur
    $z_t$ et sur $z_t^2$, et ARCH-LM sur $z_t$, non rejetés à 5 % ;
3.  on retient celui qui a le **BIC minimal**. Le BIC pénalise fortement
    les paramètres supplémentaires, ce qui favorise les ordres bas
    (Hansen et Lunde, 2005).

<!-- -->

    #> 60 modèles essayés, 60 ont convergé. Modèle retenu : sGARCH(1,1)-std

| Modele | k | LogVrais | AIC | BIC | Persistance | LB z p | LB z² p | ARCH-LM z p | Sign bias p | Nyblom joint | Nyblom crit 5% | Params signif. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| sGARCH(1,2)-std | 6 | -4034 | 5.022 | 5.042 | 0.9913 | 0.6480 | 0.0117 | 0.0704 | 0.7610 | 0.8616 | 1.68 | FALSE |
| sGARCH(1,1)-std | 5 | -4038 | 5.026 | 5.042 | 0.9954 | 0.6847 | 0.0731 | 0.2274 | 0.3280 | 0.7798 | 1.47 | TRUE |
| sGARCH(2,1)-std | 6 | -4038 | 5.027 | 5.047 | 0.9954 | 0.6854 | 0.0453 | 0.2272 | 0.3285 | 1.0218 | 1.68 | FALSE |
| sGARCH(2,2)-std | 7 | -4034 | 5.024 | 5.047 | 0.9913 | 0.6480 | 0.0061 | 0.0704 | 0.7610 | 0.9827 | 1.90 | FALSE |
| sGARCH(1,3)-std | 7 | -4035 | 5.024 | 5.047 | 0.9914 | 0.6429 | 0.0032 | 0.0431 | 0.7715 | 0.9281 | 1.90 | FALSE |
| sGARCH(3,1)-std | 7 | -4038 | 5.028 | 5.052 | 0.9954 | 0.6847 | 0.0262 | 0.2287 | 0.3292 | 1.3977 | 1.90 | FALSE |
| sGARCH(2,3)-std | 8 | -4035 | 5.025 | 5.052 | 0.9914 | 0.6429 | 0.0014 | 0.0431 | 0.7715 | 1.5094 | 2.11 | FALSE |
| sGARCH(3,2)-std | 8 | -4035 | 5.025 | 5.052 | 0.9914 | 0.6474 | 0.0029 | 0.0702 | 0.7595 | 1.2616 | 2.11 | FALSE |
| sGARCH(1,4)-std | 8 | -4035 | 5.025 | 5.052 | 0.9914 | 0.6422 | 0.0015 | 0.0440 | 0.7741 | 1.2638 | 2.11 | FALSE |
| sGARCH(1,5)-std | 9 | -4034 | 5.026 | 5.056 | 0.9911 | 0.6475 | 0.0008 | 0.0507 | 0.7970 | 2.6743 | 2.32 | FALSE |
| sGARCH(3,3)-std | 9 | -4035 | 5.026 | 5.056 | 0.9914 | 0.6429 | 0.0006 | 0.0431 | 0.7715 | 1.5506 | 2.32 | FALSE |
| sGARCH(4,1)-std | 8 | -4038 | 5.029 | 5.056 | 0.9954 | 0.6841 | 0.0139 | 0.2311 | 0.3258 | 4.6715 | 2.11 | FALSE |
| sGARCH(2,4)-std | 9 | -4035 | 5.026 | 5.056 | 0.9914 | 0.6422 | 0.0006 | 0.0440 | 0.7741 | 4.3670 | 2.32 | FALSE |
| sGARCH(4,2)-std | 9 | -4035 | 5.026 | 5.056 | 0.9914 | 0.6469 | 0.0012 | 0.0711 | 0.7689 | 3.2433 | 2.32 | FALSE |
| sGARCH(3,4)-std | 10 | -4033 | 5.026 | 5.059 | 0.9769 | 0.6539 | 0.0031 | 0.2331 | 0.6415 | 1.8134 | 2.54 | FALSE |

Les 15 meilleurs GARCH selon le BIC (critères divisés par le nombre
d’observations)

Le tableau ne montre que les 15 premiers modèles, l’objet
`sel_garch$tableau` les contient tous. Le meilleur BIC sous loi normale
vaut 5.1703 et sous loi de Student 5.0424. La loi de Student l’emporte
nettement : les innovations standardisées gardent des queues épaisses
que la loi normale ne peut pas reproduire. Le modèle retenu est le
**sGARCH(1,1)-std**.

## Estimation du modèle retenu

| Parametre | Estimation | ES robuste |       t | p_valeur |
|:----------|-----------:|-----------:|--------:|---------:|
| mu        |     0.1342 |     0.0637 |   2.107 |   0.0352 |
| omega     |     0.0895 |     0.0338 |   2.646 |   0.0082 |
| alpha1    |     0.0348 |     0.0055 |   6.310 |   0.0000 |
| beta1     |     0.9606 |     0.0022 | 427.909 |   0.0000 |
| shape     |     3.7723 |     0.3782 |   9.976 |   0.0000 |

Coefficients de sGARCH(1,1)-std (écarts-types robustes)

| Indicateur                               |   Valeur |
|:-----------------------------------------|---------:|
| Persistance (somme alpha + beta)         |   0.9954 |
| Demi-vie d’un choc (jours)               | 149.4575 |
| Volatilité de long terme journalière (%) |   4.3970 |
| Volatilité de long terme annualisée (%)  |  69.8003 |

Propriétés du GARCH estimé

La persistance estimée vaut 0.9954. Elle est strictement inférieure à 1
: la condition de stationnarité au second ordre est satisfaite, et un
choc de volatilité met environ 149.5 jours de bourse à se résorber de
moitié. Une persistance proche de 1 est typique des données
journalières. La volatilité de long terme implicite, d’environ 69.8 %
par an, est à comparer à la volatilité empirique de l’apprentissage,
55.7 %. Le degré de liberté de la loi de Student vaut 3.77. Il est
inférieur à 4 : le moment d’ordre 4 des innovations n’existe pas, ce qui
traduit des queues très épaisses.

## Diagnostics

| Retard | LB z p | LB z² p | ARCH-LM z p |
|-------:|-------:|--------:|------------:|
|      5 | 0.6787 |  0.0146 |      0.0871 |
|     10 | 0.6847 |  0.0731 |      0.2274 |
|     20 | 0.5460 |  0.2961 |      0.5019 |

Résidus standardisés : autocorrélation et effet ARCH résiduels

| Retard | ddl | Q_robuste | p_valeur |
|-------:|----:|----------:|---------:|
|      5 |   5 |     3.129 |   0.6801 |
|     10 |  10 |     7.582 |   0.6696 |
|     20 |  20 |    20.800 |   0.4090 |

Résidus standardisés : Box-Pierce robuste

| Test               |      t | p_valeur |
|:-------------------|-------:|---------:|
| Sign Bias          | 0.7069 |   0.4797 |
| Negative Sign Bias | 1.8457 |   0.0651 |
| Positive Sign Bias | 0.0143 |   0.9886 |
| Joint Effect       | 3.4447 |   0.3280 |

Tests de biais de signe (Engle et Ng, 1993)

| Parametre | Statistique | Critique 5% |
|:----------|------------:|------------:|
| mu        |      0.1464 |        0.47 |
| omega     |      0.1972 |        0.47 |
| alpha1    |      0.2574 |        0.47 |
| beta1     |      0.2582 |        0.47 |
| shape     |      0.1277 |        0.47 |
| Jointe    |      0.7798 |        1.47 |

Test de stabilité de Nyblom-Hansen

| Groupes | Statistique | p_valeur |
|--------:|------------:|---------:|
|      20 |       21.17 |   0.3276 |
|      30 |       22.32 |   0.8068 |
|      40 |       42.04 |   0.3407 |
|      50 |       38.51 |   0.8593 |

Adéquation de la loi d’innovation (Pearson ajusté)

<div id="fig-diagnostics-garch">

<img
src="tesla_volatilite_files/figure-commonmark/fig-diagnostics-garch-1.png"
data-fig-align="center" />

Figure 9: Diagnostics du GARCH retenu

</div>

**Lecture des diagnostics.**

- **Effet ARCH résiduel** : sur $z_t^2$, Ljung-Box donne 0.073 et
  ARCH-LM 0.227. Le GARCH a absorbé l’hétéroscédasticité conditionnelle
  détectée à l’étape 1. C’est exactement ce qu’il devait corriger.
- **Asymétrie** : le test joint de biais de signe donne 0.328 (biais de
  signe négatif : 0.065). Le test joint ne détecte pas d’asymétrie
  résiduelle au seuil retenu. On estime néanmoins les modèles
  asymétriques à l’étape 3, pour le vérifier par un test plus direct :
  la significativité du coefficient d’asymétrie.
- **Stabilité** : la statistique jointe de Nyblom vaut 0.780, pour une
  valeur critique à 5 % de 1.470. La constance des paramètres n’est pas
  rejetée.
- **Loi** : le QQ-plot et le test d’adéquation de Pearson indiquent si
  la loi std capte bien les queues de $z_t$.

# Étape 3 : extensions asymétriques GJR-GARCH et EGARCH

## Ce que les modèles corrigent

Dans le GARCH, $\sigma_t^2$ dépend de $\epsilon_{t-1}^2$ : un choc de
$-5$ % et un choc de $+5$ % ont le **même effet** sur la volatilité
future. La courbe d’impact des nouvelles est donc une parabole
**symétrique**. Le fait stylisé (vi) du cours (effet de levier)
contredit cette hypothèse. Les deux extensions ajoutent un paramètre qui
laisse les chocs négatifs et positifs peser différemment.

Pour **isoler l’effet de l’asymétrie**, on garde exactement l’**ordre**
$(1,1)$, la **loi** (std) et l’**équation de moyenne** du GARCH retenu.
La seule différence entre les trois modèles est donc la façon dont
$\sigma_t$ réagit au signe des chocs.

## Forme mathématique et hypothèses

**GJR-GARCH (Glosten, Jagannathan et Runkle, 1993).** C’est la forme
appelée « TGARCH » par Han (2024). Il modélise la **variance** : $$
\sigma_t^2 = \omega + \sum_{i=1}^{q}\left(\alpha_i + \gamma_i\,\mathbb 1_{\{\epsilon_{t-i}<0\}}\right)\epsilon_{t-i}^2 + \sum_{j=1}^{p}\beta_j\,\sigma_{t-j}^2 .
$$

- un choc positif a l’effet $\alpha_i$, un choc négatif l’effet
  $\alpha_i+\gamma_i$ : il y a **effet de levier si $\gamma_i>0$** ;
- positivité : $\omega>0$, $\alpha_i\ge0$, $\alpha_i+\gamma_i\ge0$,
  $\beta_j\ge0$ ;
- stationnarité au second ordre :
  $\sum\alpha_i+\kappa\sum\gamma_i+\sum\beta_j<1$, avec
  $\kappa=P(\eta_t<0)$ ($=1/2$ pour une loi symétrique) ;
- le modèle **emboîte** le GARCH ($\gamma_i=0$), ce qui permet un **test
  du rapport de vraisemblance**.

**EGARCH (Nelson, 1991).** Il modélise le **logarithme** de la variance,
à partir des chocs standardisés $\eta_t=\epsilon_t/\sigma_t$. Dans la
paramétrisation de `rugarch` : $$
\log\sigma_t^2 = \omega + \sum_{i=1}^{q}\left(\alpha_i\,\eta_{t-i} + \gamma_i\left(|\eta_{t-i}|-E|\eta_{t-i}|\right)\right) + \sum_{j=1}^{p}\beta_j\,\log\sigma_{t-j}^2 .
$$

- $\gamma_i$ est l’**effet de taille** : un choc fort, quel que soit son
  signe, augmente la volatilité si $\gamma_i>0$ ;
- $\alpha_i$ est l’**effet de signe** : un choc négatif ($\eta<0$)
  augmente davantage la volatilité si $\alpha_i<0$. Il y a donc **effet
  de levier si $\alpha_i<0$** ;
- aucune contrainte de positivité n’est nécessaire, puisque
  $\sigma_t^2=\exp(\log\sigma_t^2)>0$ : c’est l’intérêt principal du
  modèle ;
- stationnarité : $\left|\sum\beta_j\right|<1$. La persistance est
  $\sum\beta_j$ ;
- l’EGARCH n’emboîte pas le GARCH. On le compare donc par les critères
  d’information, et on teste l’effet de signe par un rapport de
  vraisemblance entre l’EGARCH et le même EGARCH contraint à
  $\alpha_i=0$ (comme dans le « code B »).

Les autres hypothèses (loi i.i.d. de $\eta_t$, bruit semi-fort,
estimation par MV avec écarts-types robustes) sont celles de l’étape 2.

## Estimation

| Parametre | Estimation | ES robuste |        t | p_valeur |
|:----------|-----------:|-----------:|---------:|---------:|
| mu        |     0.1326 |     0.0646 |   2.0535 |   0.0400 |
| omega     |     0.0914 |     0.0359 |   2.5452 |   0.0109 |
| alpha1    |     0.0334 |     0.0090 |   3.6946 |   0.0002 |
| beta1     |     0.9593 |     0.0027 | 355.7404 |   0.0000 |
| gamma1    |     0.0053 |     0.0181 |   0.2922 |   0.7701 |
| shape     |     3.7688 |     0.3762 |  10.0181 |   0.0000 |

Coefficients de gjrGARCH(1,1)-std (écarts-types robustes)

| Parametre | Estimation | ES robuste |       t | p_valeur |
|:----------|-----------:|-----------:|--------:|---------:|
| mu        |     0.1303 |     0.0801 |  1.6256 |   0.1040 |
| omega     |     2.5625 |     0.5305 |  4.8301 |   0.0000 |
| alpha1    |    -0.0946 |     0.0539 | -1.7542 |   0.0794 |
| beta1     |     0.0113 |     0.1663 |  0.0679 |   0.9459 |
| gamma1    |     0.3816 |     0.0680 |  5.6126 |   0.0000 |
| shape     |     3.1068 |     0.3167 |  9.8087 |   0.0000 |

Coefficients de eGARCH(1,1)-std (écarts-types robustes)

## Tests sur les nouveaux coefficients

| Modele | Coefficient | Role | Levier si | Estimation | p-valeur robuste |
|:---|:---|:---|:---|---:|---:|
| GJR-GARCH | gamma1 | asymétrie | \> 0 | 0.0053 | 0.7701 |
| EGARCH | alpha1 | effet de signe | \< 0 | -0.0946 | 0.0794 |
| EGARCH | gamma1 | effet de taille | (sans objet) | 0.3816 | 0.0000 |

Significativité des coefficients ajoutés (test t robuste, H0 :
coefficient nul)

| H0                            | Alternative       |        LR | ddl | p_valeur |
|:------------------------------|:------------------|----------:|----:|---------:|
| sGARCH(1,1)-std               | gjrGARCH(1,1)-std |    0.1485 |   1 |      0.7 |
| eGARCH(1,1)-std \[alpha = 0\] | eGARCH(1,1)-std   | -104.5118 |   1 |      1.0 |

Tests du rapport de vraisemblance (H0 : modèle sans asymétrie)

**Lecture.**

- **GJR** : $\hat\gamma_1=$ 0.0053 (p = 0.770), coefficient non
  significatif : pas d’asymétrie établie. Le rapport de vraisemblance
  contre le GARCH donne p = 0.700.
- **EGARCH, effet de signe** : $\hat\alpha_1=$ -0.0946 (p = 0.079),
  coefficient non significatif : pas d’asymétrie établie. Le rapport de
  vraisemblance contre l’EGARCH contraint ($\alpha=0$) donne p = 1.000.
- **EGARCH, effet de taille** : $\hat\gamma_1=$ 0.3816 (p = \< 0.001).
  L’ampleur des chocs passés augmente significativement la volatilité
  future : c’est l’équivalent de l’effet ARCH du GARCH.

Un coefficient d’asymétrie non significatif n’invalide pas la démarche :
il **montre**, par un test, que la symétrie imposée par le GARCH est
acceptable pour Tesla sur cette période.

## Diagnostics des modèles asymétriques

**GJR**

| Retard | LB z p | LB z² p | ARCH-LM z p |
|-------:|-------:|--------:|------------:|
|      5 | 0.6966 |  0.0120 |      0.0746 |
|     10 | 0.6840 |  0.0608 |      0.2008 |
|     20 | 0.5319 |  0.2586 |      0.4599 |

GJR : autocorrélation et effet ARCH résiduels

| Test               |      t | p_valeur |
|:-------------------|-------:|---------:|
| Sign Bias          | 0.6416 |   0.5213 |
| Negative Sign Bias | 1.6910 |   0.0910 |
| Positive Sign Bias | 0.1022 |   0.9186 |
| Joint Effect       | 2.8859 |   0.4095 |

GJR : biais de signe

| Parametre | Statistique | Critique 5% |
|:----------|------------:|------------:|
| mu        |      0.1542 |        0.47 |
| omega     |      0.2150 |        0.47 |
| alpha1    |      0.3028 |        0.47 |
| beta1     |      0.2863 |        0.47 |
| gamma1    |      0.1239 |        0.47 |
| shape     |      0.1372 |        0.47 |
| Jointe    |      1.2728 |        1.68 |

GJR : stabilité de Nyblom

**EGARCH**

| Retard | LB z p | LB z² p | ARCH-LM z p |
|-------:|-------:|--------:|------------:|
|      5 | 0.1252 |       0 |           0 |
|     10 | 0.0667 |       0 |           0 |
|     20 | 0.0345 |       0 |           0 |

EGARCH : autocorrélation et effet ARCH résiduels

| Test               |      t | p_valeur |
|:-------------------|-------:|---------:|
| Sign Bias          | 0.2940 |   0.7688 |
| Negative Sign Bias | 0.1466 |   0.8834 |
| Positive Sign Bias | 0.4997 |   0.6173 |
| Joint Effect       | 0.6854 |   0.8766 |

EGARCH : biais de signe

| Parametre | Statistique | Critique 5% |
|:----------|------------:|------------:|
| mu        |      0.2354 |        0.47 |
| omega     |      7.3252 |        0.47 |
| alpha1    |      0.5857 |        0.47 |
| beta1     |      6.3730 |        0.47 |
| gamma1    |      0.2320 |        0.47 |
| shape     |      4.9380 |        0.47 |
| Jointe    |     11.2008 |        1.68 |

EGARCH : stabilité de Nyblom

<div id="fig-diagnostics-egarch">

<img
src="tesla_volatilite_files/figure-commonmark/fig-diagnostics-egarch-1.png"
data-fig-align="center" />

Figure 10: Diagnostics de l’EGARCH

</div>

## Courbes d’impact des nouvelles

La courbe d’impact des nouvelles (Engle et Ng, 1993) trace la variance
conditionnelle $\sigma_t^2$ en fonction du choc de la veille
$\epsilon_{t-1}$, toutes les autres informations passées étant fixées à
leur niveau moyen. Elle montre visuellement ce que chaque modèle suppose
de la réaction aux bonnes et aux mauvaises nouvelles.

<div id="fig-news-impact">

<img
src="tesla_volatilite_files/figure-commonmark/fig-news-impact-1.png"
data-fig-align="center" />

Figure 11: Réponse de la variance conditionnelle à un choc, à volatilité
passée fixée

</div>

- **GARCH** : une parabole **symétrique**, centrée en zéro. Par
  construction, seul $\epsilon_{t-1}^2$ compte.
- **GJR** : deux demi-paraboles de courbures différentes, raccordées en
  zéro. La branche de gauche est plus pentue si $\gamma>0$.
- **EGARCH** : une courbe **exponentielle**, dont les deux branches ont
  des pentes différentes si $\alpha\neq0$. Elle croît moins vite que la
  parabole pour les chocs extrêmes, parce que l’EGARCH agit sur $|\eta|$
  et non sur $\epsilon^2$.

Plus les branches gauche et droite d’une même courbe sont différentes,
plus l’asymétrie estimée est forte. Les tests ci-dessus disent si cette
différence est **statistiquement significative**.

# Comparaison sur l’échantillon d’apprentissage

| Modele | k | LogVrais | AIC | BIC | Persistance | LB z p | LB z² p | ARCH-LM z p | Sign bias p | Nyblom joint | Nyblom crit 5% | Params signif. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| ARMA(0,0) homoscédastique | 2 | -4303 | 5.351 | 5.358 | NA | 0.1174 | 0.0000 | 0.0000 | NA | NA | NA | NA |
| sGARCH(1,1)-std | 5 | -4038 | 5.026 | 5.042 | 0.9954 | 0.6847 | 0.0731 | 0.2274 | 0.3280 | 0.7798 | 1.47 | TRUE |
| gjrGARCH(1,1)-std | 6 | -4038 | 5.027 | 5.047 | 0.9954 | 0.6840 | 0.0608 | 0.2008 | 0.4095 | 1.2728 | 1.68 | FALSE |
| eGARCH(1,1)-std | 6 | -4089 | 5.090 | 5.111 | 0.0113 | 0.0667 | 0.0000 | 0.0000 | 0.8766 | 11.2008 | 1.68 | FALSE |

Comparaison des modèles (AIC et BIC par observation : plus petit =
meilleur)

Les AIC et BIC sont divisés par le nombre d’observations, selon la
convention de `rugarch`. Ceux de l’ARMA sont ramenés à la même échelle.
Sur l’échantillon d’apprentissage, le BIC le plus faible est obtenu par
**sGARCH(1,1)-std**. Le passage de l’ARMA au GARCH fait baisser le BIC
de 0.3153 par observation, contre -0.0045 pour le passage du GARCH au
meilleur modèle asymétrique (une valeur négative signifie une
dégradation). L’essentiel du gain vient donc de la modélisation de la
variance.

# Étape 4 : réseau LSTM pour la volatilité

## Ce que le modèle corrige

Les trois modèles précédents imposent une **forme paramétrique** à la
variance conditionnelle : quadratique pour le GARCH et le GJR,
log-linéaire pour l’EGARCH, avec quelques paramètres. Si la vraie
dynamique est **non linéaire** (effets de seuil multiples, mémoire qui
varie selon les régimes), ces formes ne peuvent pas la capter. Le
**LSTM** apprend directement à partir des données une fonction non
linéaire d’une **séquence** de rendements passés, avec une mémoire dont
la durée est elle-même apprise.

Pour une comparaison **équitable**, le réseau ne reçoit **que les
rendements** : $r_t$ et $|r_t|$ sur les 20 derniers jours. C’est
exactement l’information dont dispose un GARCH. Si le LSTM fait mieux,
ce sera grâce à sa flexibilité et non grâce à des variables
supplémentaires.

## Forme mathématique

Le LSTM (Hochreiter et Schmidhuber, 1997) lit la fenêtre jour après
jour. Il met à jour un **état caché** $h_t$ et une **mémoire de
cellule** $c_t$, contrôlés par trois **portes** à valeurs dans $]0,1[$ :
$$
\begin{aligned}
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) && \text{porte d'oubli : quelle part de } c_{t-1} \text{ garder}\\
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) && \text{porte d'entrée : quelle part de la nouveauté ajouter}\\
\tilde c_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c) && \text{information candidate}\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde c_t && \text{mise à jour de la mémoire}\\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) && \text{porte de sortie}\\
h_t &= o_t \odot \tanh(c_t) && \text{état caché transmis}
\end{aligned}
$$ où $\sigma(u)=1/(1+e^{-u})$ et $\odot$ est le produit terme à terme.
Une couche linéaire transforme l’état final en une prévision du
**logarithme** de la variance, ce qui garantit $\hat\sigma^2>0$ : $$
\log\hat\sigma^2_{t+1} = w'h_t + b .
$$

**Le lien avec le GARCH** : la mémoire se met à jour additivement,
$c_t = f_t\odot c_{t-1}+\dots$, comme
$\sigma_t^2=\beta\sigma_{t-1}^2+\dots$ dans le GARCH. Mais la «
persistance » $f_t$ n’est plus un paramètre fixe : elle **varie** avec
les données.

## Hypothèses

Le LSTM ne fait **aucune hypothèse de loi** ni de linéarité. Il repose
sur des hypothèses implicites :

1.  **stabilité** de la relation entre passé et volatilité entre
    l’apprentissage et le test, d’où l’usage de **rendements**
    stationnaires (un réseau n’extrapole pas) ;
2.  **pas de fuite d’information** : la fenêtre ne contient que des
    données connues la veille, et la standardisation utilise les
    moyennes et écarts-types de l’**apprentissage** uniquement ;
3.  **assez de données** au regard du nombre de paramètres, sinon le
    réseau apprend le bruit (sur-apprentissage).

## Estimation

- **Perte** : l’opposé de la **log-vraisemblance gaussienne**,
  $\frac1n\sum_t\left(\log\hat\sigma^2_{t+1}+\epsilon_{t+1}^2/\hat\sigma^2_{t+1}\right)$
  à une constante près, c’est-à-dire **le critère du QMV d’un GARCH**.
  Les deux familles de modèles sont donc entraînées avec le même
  objectif.
- **Découpage interne** : les premiers 80 % de l’apprentissage servent à
  entraîner, les 20 % suivants (**validation**, dans l’ordre
  chronologique) à surveiller le sur-apprentissage.
- **Optimisation** : algorithme Adam (taux $10^{-3}$, lots de 64
  séquences), **arrêt précoce** après 10 époques sans amélioration de la
  validation, en gardant les meilleurs poids.
- **Ensemble** : 5 réseaux entraînés avec des graines différentes, dont
  on moyenne les variances prévues. Cela réduit l’instabilité due à
  l’initialisation aléatoire.

> [!NOTE]
>
> ### Installer `torch` (facultatif, une seule fois)
>
> `torch` s’installe en **deux temps**. Sans la deuxième étape, le
> package est présent mais ne peut rien calculer : c’est la cause la
> plus fréquente d’un LSTM qui « ne s’affiche pas ».
>
> ``` r
> install.packages("torch")     # 1. le package R
> options(timeout = 600)        #    le délai par défaut (60 s) coupe le téléchargement
> torch::install_torch()        # 2. les bibliothèques de calcul (environ 200 Mo)
> # 3. redémarrer R (RStudio : Session > Restart R), puis vérifier :
> torch::torch_is_installed()   # doit renvoyer TRUE
> ```
>
> Quarto compile avec le R trouvé sur le système : si vous avez
> plusieurs versions de R, installez `torch` dans celle-là
> (`quarto check` l’indique). Si `torch` n’est pas opérationnel, le
> document le dit dans l’encadré ci-dessous et utilise le moteur R
> natif. Les prévisions sont sauvegardées dans
> `resultats/resultats_lstm.rds`.

    #> Séquences : 1271 d'entraînement, 318 de validation, 403 de test (fenêtre de 20 jours, 2 variables)

> [!NOTE]
>
> ### Exécution du LSTM
>
> **torch indisponible** : le package R `torch` n’est pas installé. Pour
> l’utiliser :
> `install.packages("torch") ; options(timeout = 600) ; torch::install_torch() ; puis redémarrer R`.
> LSTM entraîné avec le **moteur R natif** en 0.5 min.
>
> Le réseau compte **1233 paramètres**, contre 5 pour le GARCH retenu.

## Courbe d’entraînement du LSTM

La courbe d’entraînement montre, époque par époque, la perte sur les
séquences d’**entraînement** (bleu) et sur la période de **validation**
(orange), qui n’est jamais utilisée pour ajuster les poids. Chaque
réseau de l’ensemble a sa propre paire de courbes (traits fins) ; les
traits épais en font la moyenne. Le point rouge marque, pour chaque
réseau, l’époque où la validation est la meilleure : ce sont les poids
de cette époque qui sont gardés. Elle est produite de la même façon avec
le moteur `torch` et avec le moteur R natif.

<div id="fig-lstm-apprentissage">

<img
src="tesla_volatilite_files/figure-commonmark/fig-lstm-apprentissage-1.png"
data-fig-align="center" />

Figure 12: Courbe d’entraînement du LSTM : pertes d’entraînement et de
validation au fil des époques

</div>

## Diagnostics du LSTM

| Test                                                 | p_valeur |
|:-----------------------------------------------------|---------:|
| Ljung-Box sur les rendements au carré (avant modèle) |        0 |
| Ljung-Box sur z_t² (après LSTM)                      |        0 |
| ARCH-LM sur z_t (après LSTM)                         |        0 |

Résidus standardisés du LSTM sur l’apprentissage (retard 10 )

**Comment lire ces diagnostics.** Sur les courbes d’apprentissage, la
perte d’entraînement baisse puis la perte de validation se stabilise ou
remonte : c’est le moment où le réseau commence à apprendre le bruit, et
l’arrêt précoce garde les poids d’avant. Si la perte de validation
**baisse nettement** au début, c’est que la variance contient une
structure apprenable. Comme pour un GARCH, si le LSTM capte bien la
dynamique de la variance, les résidus standardisés
$z_t=\epsilon_t/\hat\sigma_t$ ne doivent plus avoir de carrés
autocorrélés.

# Prévisions hors échantillon

## Protocole

- **Paramètres** : ceux estimés sur l’apprentissage, **fixés** pendant
  tout le test (pas de réestimation, donc aucune fuite d’information).
- **Prévisions à un pas** : pour chaque jour $t$ du test,
  $\hat\mu_{t\mid t-1}$ et $\hat\sigma_{t\mid t-1}$ sont calculés à
  partir des rendements observés jusqu’à $t-1$. Pour les GARCH, on
  applique le filtre `ugarchfilter` avec les paramètres fixés, et on
  vérifie qu’il reproduit exactement l’estimation sur l’apprentissage.
  Pour le LSTM, la fenêtre glisse sur les 20 derniers rendements
  observés.
- **Référence** : l’ARMA, dont la variance conditionnelle est
  **constante**.
- **Proxy de la variance réalisée** :
  $\tilde\sigma_t^2=(r_t-\bar r_{\text{app}})^2$. Ce proxy est bruité,
  mais sans biais conditionnel.
- **Fonction de perte robuste** (Patton, 2011) :
  $MSE=\frac1n\sum(\hat\sigma_t^2-\tilde\sigma_t^2)^2$.

## Prévision de la moyenne

Tous les modèles partagent la même équation de moyenne (l’ARMA de
l’étape 1, réestimée conjointement avec la variance pour les GARCH).
Leurs prévisions de rendement sont donc **presque identiques**. On les
compare à la prévision la plus simple, un rendement nul (marche
aléatoire sur le log-prix).

| Modele                  |  RMSE |   MAE | Direction correcte (%) |
|:------------------------|------:|------:|-----------------------:|
| ARMA(0,0)               | 3.805 | 2.780 |                  52.11 |
| GARCH                   | 3.803 | 2.780 |                  52.11 |
| GJR                     | 3.803 | 2.780 |                  52.11 |
| EGARCH                  | 3.803 | 2.780 |                  52.11 |
| Zéro (marche aléatoire) | 3.796 | 2.783 |                     NA |

Prévision de la moyenne conditionnelle (échantillon de test)

- **RMSE** et **MAE** : écart moyen entre le rendement observé et le
  rendement prévu, en points de pourcentage. Plus c’est petit, mieux
  c’est.
- **Direction correcte** : part des jours où le signe du rendement est
  bien prévu. Il n’est pas défini pour la prévision nulle.

Les RMSE vont de 3.796 à 3.805 : les écarts entre modèles sont
négligeables, et le taux de bonne direction reste proche de 50 %, comme
à pile ou face. Ce résultat est attendu : quand les rendements sont un
bruit blanc faible, leur moyenne conditionnelle est **quasiment
imprévisible**, ce qui est cohérent avec l’efficience faible des
marchés. **L’apport des modèles de volatilité ne porte pas sur la
moyenne mais sur le risque.**

## Prévision de la volatilité

### Le GARCH seul

<div id="fig-prevision-garch">

<img
src="tesla_volatilite_files/figure-commonmark/fig-prevision-garch-1.png"
data-fig-align="center" />

Figure 13: Volatilité prévue à un pas par le GARCH sur l’échantillon de
test

</div>

Les barres grises sont les écarts absolus observés, une mesure bruitée
de la volatilité du jour. La courbe rouge est la volatilité prévue **la
veille** par le GARCH. Elle monte après les fortes variations et
redescend lentement en période calme, au rythme de la persistance. Elle
revient progressivement vers la volatilité de long terme (pointillés).

### GARCH contre LSTM

<div id="fig-prevision-garch-lstm">

<img
src="tesla_volatilite_files/figure-commonmark/fig-prevision-garch-lstm-1.png"
data-fig-align="center" />

Figure 14: Volatilité prévue à un pas : GARCH et LSTM

</div>

| Modele    |   MSE | Sigma moyenne (%) |
|:----------|------:|------------------:|
| GJR       | 643.0 |             3.731 |
| GARCH     | 643.9 |             3.715 |
| LSTM      | 661.4 |             3.517 |
| ARMA(0,0) | 667.9 |             3.510 |
| EGARCH    | 733.8 |             3.794 |

Pertes de prévision de la variance (plus petit = meilleur)

| Comparaison        | Perte | Stat DM | p_valeur | Lecture                         |
|:-------------------|:------|--------:|---------:|:--------------------------------|
| ARMA(0,0) vs GARCH | MSE   |  1.7478 |   0.0805 | Pas de différence significative |
| GJR vs GARCH       | MSE   | -0.7941 |   0.4271 | Pas de différence significative |
| EGARCH vs GARCH    | MSE   |  3.3283 |   0.0009 | GARCH meilleur                  |
| LSTM vs GARCH      | MSE   |  1.6320 |   0.1027 | Pas de différence significative |

Tests de Diebold-Mariano contre le GARCH (MSE)

**Lecture.**

- Selon la MSE, le meilleur modèle hors échantillon est **GJR**. La MSE
  est sensible aux journées extrêmes du proxy : quelques chocs peuvent
  peser lourd dans la moyenne.
- Par rapport à la variance constante de l’ARMA, le GARCH réduit la MSE
  de 23.999 (Diebold-Mariano : p = 0.081). Le gain n’est pas
  significatif sur cet échantillon de test.
- **GARCH contre LSTM** : à information égale, le LSTM obtient une MSE
  de 661.4071 contre 643.8836 pour le GARCH (Diebold-Mariano : p =
  0.103). La différence n’est pas significative : la flexibilité du
  réseau n’apporte pas de gain mesurable, alors qu’il compte beaucoup
  plus de paramètres. C’est le constat de Hansen et Lunde (2005) : le
  GARCH est difficile à battre.
- Avec quelques centaines de jours de test et un proxy très bruité, les
  différences entre modèles dynamiques sont souvent non significatives.

## Value-at-Risk à 1 %

### La démarche

La **Value-at-Risk à 1 %** est la perte journalière qui ne devrait être
dépassée qu’**un jour sur cent**. Pour une position longue sur Tesla, on
la calcule chaque jour du test, la veille pour le lendemain, en quatre
étapes :

1.  **Prévoir la moyenne** $\hat\mu_t$ et la **volatilité**
    $\hat\sigma_t$ du lendemain avec le modèle (prévisions à un pas
    ci-dessus).
2.  **Prendre le quantile à 1 %** $q_{0{,}01}$ de la loi des innovations
    du modèle : la loi de Student estimée pour les GARCH si elle a été
    retenue, la loi normale pour l’ARMA et pour le LSTM. Plus les queues
    sont épaisses, plus ce quantile est éloigné de zéro.
3.  **Calculer la VaR** :
    $\text{VaR}_t = \hat\mu_t + \hat\sigma_t\,q_{0{,}01}$. C’est un
    rendement négatif : le seuil sous lequel le rendement ne devrait
    tomber qu’avec 1 % de probabilité.
4.  **Compter les violations** : il y a violation le jour $t$ si
    $r_t<\text{VaR}_t$. Une bonne VaR à 1 % donne environ **1 % de
    violations**. Beaucoup plus signifie que le risque est
    **sous-estimé**, beaucoup moins qu’il est **surestimé** (trop de
    capital immobilisé).

| Modele | Quantile q | VaR moyenne (%) | Violations attendues | Violations observées | Taux observé (%) | Perte moyenne si violation (%) |
|:---|---:|---:|---:|---:|---:|---:|
| ARMA(0,0) | -2.326 | -8.003 | 4.03 | 12 | 2.978 | -10.191 |
| GARCH | -2.656 | -9.734 | 4.03 | 5 | 1.241 | -11.833 |
| GJR | -2.656 | -9.776 | 4.03 | 5 | 1.241 | -11.833 |
| EGARCH | -2.637 | -9.875 | 4.03 | 7 | 1.737 | -11.140 |
| LSTM | -2.326 | -8.019 | 4.03 | 13 | 3.226 | -9.809 |

VaR à 1 % d’un jour sur l’échantillon de test (403 jours)

<div id="fig-var">

<img src="tesla_volatilite_files/figure-commonmark/fig-var-1.png"
data-fig-align="center" />

Figure 15: Rendements observés, VaR à 1 % du GARCH et violations

</div>

**Lecture.** Sur 403 jours de test, on attend environ 4.0 violations. Le
taux observé le plus proche de 1 % est celui du modèle **GARCH**. La VaR
de l’ARMA est une **droite** : trop prudente en période calme, elle est
dépassée en série lors des épisodes agités. La VaR du GARCH
**s’élargit** après les fortes variations et se resserre ensuite. Avec
une loi de Student, elle tient aussi compte des queues épaisses, ce qui
compte particulièrement à 1 %. La dernière colonne du tableau donne la
perte moyenne les jours de violation : elle mesure l’ampleur du
dépassement, au-delà de sa fréquence.

## Prévision multi-pas et retour vers la volatilité de long terme

<div id="fig-multi-pas">

<img src="tesla_volatilite_files/figure-commonmark/fig-multi-pas-1.png"
data-fig-align="center" />

Figure 16: Prévision de la volatilité de 1 à H jours depuis la fin de
l’apprentissage

</div>

Pour un GARCH(1,1),
$\sigma^2_{t+h\mid t}=\bar\sigma^2+(\alpha+\beta)^{h-1}\left(\sigma^2_{t+1\mid t}-\bar\sigma^2\right)$.
La prévision converge **géométriquement** vers la variance de long terme
$\bar\sigma^2$, au rythme de la persistance. Au-delà de quelques
semaines, un GARCH n’apporte donc plus d’information par rapport à la
volatilité moyenne.

# Synthèse et discussion

| Etape | Ce que le modèle corrige | Modèle retenu | Résultat clé |
|:---|:---|:---|:---|
| 1\. ARMA faible | Dépendance linéaire de la moyenne (bruit fort trop restrictif) | ARMA(0,0) | BP robuste résidus p = 0.628 ; ARCH-LM résidus p = \< 0.001 |
| 2\. GARCH | Variance conditionnelle constante de l’ARMA (grappes de volatilité) | sGARCH(1,1)-std | LB z² p = 0.073 ; ARCH-LM z p = 0.227 ; biais de signe p = 0.328 |
| 3\. GJR-GARCH et EGARCH | Réponse symétrique du GARCH aux chocs (effet de levier) | gjrGARCH(1,1)-std ; eGARCH(1,1)-std | gamma1 (GJR) p = 0.770 ; alpha1 (EGARCH) p = 0.079 |
| 4\. LSTM | Forme paramétrique imposée à la variance (non-linéarités) | LSTM, 1233 paramètres | MSE test = 661.4071 (GARCH : 643.8836) |

Synthèse de la démarche

**Principaux enseignements.**

1.  **Étude préalable.** Les log-rendements de Tesla sont stationnaires,
    très volatils (environ 57 % par an) et leptokurtiques. Ils sont peu
    autocorrélés en niveau mais fortement autocorrélés en carré : c’est
    un **bruit blanc faible, non fort**. Les tests robustes de Lobato
    permettent de l’établir rigoureusement là où les portmanteaus
    classiques peuvent conclure à tort à une autocorrélation.
2.  **ARMA.** La moyenne conditionnelle est quasi imprévisible.
    L’ARMA(0,0) retenu blanchit les résidus mais laisse
    l’hétéroscédasticité (ARCH-LM p = \< 0.001).
3.  **GARCH.** La boucle sur 60 spécifications retient le
    **sGARCH(1,1)-std**. Il absorbe l’essentiel de l’effet ARCH, avec
    une persistance de 0.995, et fait la plus forte amélioration du BIC
    de toute la démarche.
4.  **Asymétrie.** Le GJR ($\hat\gamma_1$ = 0.005, p = 0.770) et
    l’EGARCH ($\hat\alpha_1$ = -0.095, p = 0.079) mesurent la réaction
    différenciée de la volatilité aux bonnes et aux mauvaises nouvelles.
    Aucun des deux coefficients n’est significatif : la volatilité de
    Tesla réagit de façon comparable aux hausses et aux baisses. C’est
    cohérent avec le profil d’une action de croissance très suivie par
    les investisseurs particuliers, dont les fortes hausses génèrent
    elles aussi de la volatilité.
5.  **Prévision.** La moyenne n’est pas prévisible. Pour la volatilité,
    le GARCH améliore la MSE de 23.999 par rapport à la variance
    constante (p = 0.081), et le meilleur modèle hors échantillon est
    **GJR**. Le LSTM, à information égale, ne fait pas significativement
    mieux que le GARCH, malgré ses nombreux paramètres. Pour la VaR à 1
    %, le taux de violation le plus proche de 1 % est celui du modèle
    **GARCH**.

**Limites et prolongements.**

- Les paramètres sont fixés sur l’apprentissage. Une **réestimation
  glissante** (`rugarch::ugarchroll`) serait plus réaliste, surtout si
  le test de Nyblom rejette la stabilité.
- Le proxy $r_t^2$ est très bruité. Une **volatilité réalisée**
  intrajournalière rendrait l’évaluation plus puissante.
- Pour les résidus d’un ARMA avec $p+q>0$, les tests robustes utilisés
  ici sont approximatifs. Les tests de Francq, Roy et Zakoïan (2005)
  (package `weakARMA`) sont exacts dans ce cadre.
- Le LSTM dépend de choix d’architecture (fenêtre, nombre de neurones)
  qui n’ont pas été optimisés. Lui donner des variables supplémentaires
  (volume, volatilité intrajournalière) changerait la nature de la
  comparaison avec le GARCH.

# Références

- Black, F. (1976). Studies of stock price volatility changes.
  *Proceedings of the American Statistical Association, Business and
  Economic Statistics Section*, 177–181.
- Bollerslev, T. (1986). Generalized autoregressive conditional
  heteroskedasticity. *Journal of Econometrics*, 31, 307–327.
- Bollerslev, T. (1987). A conditionally heteroskedastic time series
  model for speculative prices and rates of return. *Review of Economics
  and Statistics*, 69, 542–547.
- Bollerslev, T. et Wooldridge, J. M. (1992). Quasi-maximum likelihood
  estimation and inference in dynamic models with time-varying
  covariances. *Econometric Reviews*, 11, 143–172.
- Bougerol, P. et Picard, N. (1992). Stationarity of GARCH processes and
  of some nonnegative time series. *Journal of Econometrics*, 52,
  115–127.
- Box, G. E. P. et Jenkins, G. M. (1970). *Time Series Analysis:
  Forecasting and Control*. Holden-Day.
- Box, G. E. P. et Pierce, D. A. (1970). Distribution of residual
  autocorrelations in ARIMA time series models. *JASA*, 65, 1509–1526.
- Christie, A. A. (1982). The stochastic behavior of common stock
  variances. *Journal of Financial Economics*, 10(4), 407–432.
- Cont, R. (2001). Empirical properties of asset returns: stylized facts
  and statistical issues. *Quantitative Finance*, 1(2), 223–236.
- Diebold, F. X. et Mariano, R. S. (1995). Comparing predictive
  accuracy. *Journal of Business & Economic Statistics*, 13, 253–263.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity
  with estimates of the variance of United Kingdom inflation.
  *Econometrica*, 50, 987–1007.
- Engle, R. F. et Ng, V. K. (1993). Measuring and testing the impact of
  news on volatility. *Journal of Finance*, 48(5), 1749–1778.
- Fama, E. F. (1965). The behavior of stock-market prices. *Journal of
  Business*, 38(1), 34–105.
- Francq, C. et Zakoïan, J.-M. (1998). Estimating linear representations
  of nonlinear processes. *Journal of Statistical Planning and
  Inference*, 68, 145–165.
- Francq, C. et Zakoïan, J.-M. (2004). Maximum likelihood estimation of
  pure GARCH and ARMA-GARCH processes. *Bernoulli*, 10(4), 605–637.
- Francq, C. et Zakoïan, J.-M. (2019). *GARCH Models: Structure,
  Statistical Inference and Financial Applications* (2e éd.). Wiley.
- Francq, C., Roy, R. et Zakoïan, J.-M. (2005). Diagnostic checking in
  ARMA models with uncorrelated errors. *JASA*, 100, 532–544.
- Glosten, L. R., Jagannathan, R. et Runkle, D. E. (1993). On the
  relation between the expected value and the volatility of the nominal
  excess return on stocks. *Journal of Finance*, 48(5), 1779–1801.
- Han, Y. (2024). ARIMA-TGARCH modeling analysis of Tesla stock data.
  *Journal of Statistics and Economics*, 1(4), 48–52.
- Hansen, B. E. (1992). Testing for parameter instability in linear
  models. *Journal of Policy Modeling*, 14(4), 517–533.
- Hansen, P. R. et Lunde, A. (2005). A forecast comparison of volatility
  models: does anything beat a GARCH(1,1)? *Journal of Applied
  Econometrics*, 20, 873–889.
- Hochreiter, S. et Schmidhuber, J. (1997). Long short-term memory.
  *Neural Computation*, 9(8), 1735–1780.
- Kim, H. Y. et Won, C. H. (2018). Forecasting the volatility of stock
  price index: a hybrid model integrating LSTM with multiple GARCH-type
  models. *Expert Systems with Applications*, 103, 25–37.
- Ljung, G. M. et Box, G. E. P. (1978). On a measure of lack of fit in
  time series models. *Biometrika*, 65(2), 297–303.
- Lobato, I. N. (2001). Testing that a dependent process is
  uncorrelated. *JASA*, 96, 1066–1076.
- Lobato, I. N., Nankervis, J. C. et Savin, N. E. (2001). Testing for
  autocorrelation using a modified Box-Pierce Q test. *International
  Economic Review*, 42(1), 187–205.
- Mandelbrot, B. (1963). The variation of certain speculative prices.
  *Journal of Business*, 36(4), 394–419.
- McLeod, A. I. et Li, W. K. (1983). Diagnostic checking ARMA time
  series models using squared-residual autocorrelations. *Journal of
  Time Series Analysis*, 4, 269–273.
- Nelson, D. B. (1990). Stationarity and persistence in the GARCH(1,1)
  model. *Econometric Theory*, 6, 318–334.
- Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns:
  a new approach. *Econometrica*, 59, 347–370.
- Nyblom, J. (1989). Testing for the constancy of parameters over time.
  *JASA*, 84, 223–230.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect
  volatility proxies. *Journal of Econometrics*, 160, 246–256.
- Romano, J. P. et Thombs, L. A. (1996). Inference for autocorrelations
  under weak assumptions. *JASA*, 91, 590–600.
- Zakoïan, J.-M. (2007). *Modèles GARCH et à volatilité stochastique*,
  chapitre 1 : séries financières et modèles GARCH. Cours, Laboratoire
  de statistique du CRM, Université de Montréal.
- Ghalanos, A. (2024). *rugarch: Univariate GARCH Models*. Package R.
- Falbel, D. et Luraschi, J. (2024). *torch: Tensors and Neural Networks
  with GPU Acceleration*. Package R.

# Informations de session

    #> R version 4.3.3 (2024-02-29)
    #> Platform: x86_64-conda-linux-gnu (64-bit)
    #> Running under: Ubuntu 24.04.5 LTS
    #> 
    #> Matrix products: default
    #> BLAS/LAPACK: /opt/renv/lib/libopenblasp-r0.3.34.so;  LAPACK version 3.12.0
    #> 
    #> locale:
    #>  [1] LC_CTYPE=C.UTF-8       LC_NUMERIC=C           LC_TIME=C.UTF-8       
    #>  [4] LC_COLLATE=C.UTF-8     LC_MONETARY=C.UTF-8    LC_MESSAGES=C.UTF-8   
    #>  [7] LC_PAPER=C.UTF-8       LC_NAME=C              LC_ADDRESS=C          
    #> [10] LC_TELEPHONE=C         LC_MEASUREMENT=C.UTF-8 LC_IDENTIFICATION=C   
    #> 
    #> time zone: Etc/UTC
    #> tzcode source: system (glibc)
    #> 
    #> attached base packages:
    #> [1] parallel  stats     graphics  grDevices utils     datasets  methods  
    #> [8] base     
    #> 
    #> other attached packages:
    #> [1] rugarch_1.5-1 xts_0.14.1    zoo_1.8-14   
    #> 
    #> loaded via a namespace (and not attached):
    #>  [1] gtable_0.3.6                xfun_0.53                  
    #>  [3] ggplot2_3.5.2               ks_1.15.1                  
    #>  [5] lattice_0.22-7              numDeriv_2016.8-1.1        
    #>  [7] quadprog_1.5-8              vctrs_0.6.5                
    #>  [9] tools_4.3.3                 generics_0.1.4             
    #> [11] curl_7.0.0                  tibble_3.3.0               
    #> [13] pkgconfig_2.0.3             Matrix_1.6-5               
    #> [15] KernSmooth_2.23-26          RColorBrewer_1.1-3         
    #> [17] DistributionUtils_0.6-2     lifecycle_1.0.4            
    #> [19] truncnorm_1.0-9             compiler_4.3.3             
    #> [21] farver_2.1.2                spd_2.0-1                  
    #> [23] codetools_0.2-20            htmltools_0.5.8.1          
    #> [25] SkewHyperbolic_0.4-2        Rsolnp_2.0.1               
    #> [27] yaml_2.3.10                 pracma_2.4.4               
    #> [29] pillar_1.11.0               nloptr_2.0.3               
    #> [31] GeneralizedHyperbolic_0.8-7 MASS_7.3-60.0.1            
    #> [33] mclust_6.1.1                nlme_3.1-168               
    #> [35] parallelly_1.45.1           fracdiff_1.5-3             
    #> [37] digest_0.6.37               mvtnorm_1.3-3              
    #> [39] future_1.67.0               listenv_0.9.1              
    #> [41] tseries_0.10-58             fastmap_1.2.0              
    #> [43] grid_4.3.3                  colorspace_2.1-1           
    #> [45] cli_3.6.5                   magrittr_2.0.3             
    #> [47] future.apply_1.20.0         scales_1.4.0               
    #> [49] forecast_8.24.0             TTR_0.24.4                 
    #> [51] rmarkdown_2.29              globals_0.18.0             
    #> [53] quantmod_0.4.28             nnet_7.3-20                
    #> [55] timeDate_4041.110           urca_1.3-4                 
    #> [57] evaluate_1.0.5              knitr_1.50                 
    #> [59] lmtest_0.9-40               rlang_1.1.6                
    #> [61] Rcpp_1.1.0                  glue_1.8.0                 
    #> [63] jsonlite_2.0.0              R6_2.6.1
