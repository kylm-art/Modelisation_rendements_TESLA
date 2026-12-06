# Volatilité de Tesla : ARMA faible, GARCH, GJR-GARCH, EGARCH et LSTM

Projet académique de séries temporelles financières en R. On modélise les **log-rendements journaliers de l'action Tesla (TSLA)** en suivant une démarche par étapes : chaque modèle corrige un défaut mis en évidence par les tests sur le modèle précédent.

| Étape | Modèle | Ce qu'il corrige |
|---|---|---|
| 1 | ARMA faible | Dépendance linéaire de la moyenne, validée par des tests robustes (Lobato) |
| 2 | GARCH | Hétéroscédasticité conditionnelle laissée par l'ARMA |
| 3 | GJR-GARCH et EGARCH | Réponse symétrique du GARCH aux bonnes et mauvaises nouvelles (effet de levier) |
| 4 | LSTM | Forme paramétrique imposée à la variance par les GARCH |

Les modèles sont ensuite comparés **hors échantillon** : prévision de la moyenne, de la volatilité et de la Value-at-Risk à 1 %.

## Lire les résultats

* **[RAPPORT.md](RAPPORT.md)** : le rapport complet, lisible directement sur GitHub (texte, tableaux et graphiques, sans le code).
* **`tesla_volatilite.html`** : le même rapport avec le code, à télécharger puis ouvrir dans un navigateur.

## Principaux résultats

Ces résultats viennent de la compilation livrée : prix ajustés du 2 janvier 2015 au 29 décembre 2022, soit 2 012 rendements. L'apprentissage va jusqu'au 25 mai 2021 et le test couvre les 403 jours suivants. Si vous recompilez avec des données plus récentes, les chiffres du rapport se mettent à jour automatiquement.

* **Les rendements sont un bruit blanc faible, pas un bruit blanc fort.** Ils ne sont presque pas autocorrélés en niveau, mais leurs carrés le sont fortement. Les tests robustes de Lobato évitent de confondre cette dépendance de la variance avec une autocorrélation des rendements.
* **La moyenne n'est pas prévisible.** L'ARMA retenu est un ARMA(0,0) : les résidus sont blancs, mais l'effet ARCH reste très significatif.
* **Le GARCH capte la volatilité.** Sur 60 spécifications (ordres jusqu'à 5, loi normale ou de Student), la boucle retient un **GARCH(1,1) avec loi de Student**. Sa persistance est très élevée (0,995).
* **Pas d'effet de levier significatif.** Ni le coefficient d'asymétrie du GJR ni celui de l'EGARCH ne sont significatifs : la volatilité de Tesla réagit de façon comparable aux hausses et aux baisses.
* **Hors échantillon, le GARCH reste difficile à battre.** Selon la MSE, le meilleur modèle est le GJR, mais sans différence significative avec le GARCH (Diebold-Mariano). Le LSTM, nourri des mêmes rendements, ne fait pas mieux. Pour la VaR à 1 %, les GARCH donnent le taux de violation le plus proche de 1 % (1,2 %), contre environ 3 % pour l'ARMA et le LSTM.

## Arborescence

```
tesla-volatilite/
├── README.md
├── tesla_volatilite.qmd      # document principal : analyse et commentaires
├── RAPPORT.md                # rapport compilé, lisible sur GitHub
├── tesla_volatilite.html     # rapport compilé avec le code
├── tesla_volatilite_files/   # figures de RAPPORT.md
├── R/                        # code, un fichier par module
│   ├── packages.R            # vérification et chargement des packages
│   ├── 00_utilitaires.R      # formatage, tableaux, variance de long terme
│   ├── 01_donnees.R          # téléchargement Yahoo, lecture CSV, log-rendements, découpage
│   ├── 02_tests.R            # normalité, stationnarité, Box-Pierce, Lobato, ARCH-LM, levier
│   ├── 03_graphiques.R       # graphiques de l'étude préalable et de l'ARMA
│   ├── 04_arma.R             # sélection et estimation de l'ARMA
│   ├── 05_garch.R            # GARCH, GJR-GARCH, EGARCH : boucle, diagnostics, impact des nouvelles
│   ├── 06_prevision.R        # prévisions à un pas, pertes, Diebold-Mariano, VaR
│   └── 07_lstm.R             # LSTM : moteur torch et moteur R natif
├── data/
│   └── TSLA.csv              # prix ajustés (solution de repli hors ligne)
└── resultats/
    └── resultats_lstm.rds    # prévisions sauvegardées du LSTM
```

Le document `tesla_volatilite.qmd` charge les modules avec `source()`, puis enchaîne l'analyse. Il ne contient pas de fonction : tout le calcul est dans `R/`.

## Exécuter le projet

### 1. Prérequis

* R (version 4.3 ou plus récente) et [Quarto](https://quarto.org).
* Les packages R :

```r
install.packages(c("quantmod", "xts", "zoo", "tseries", "urca", "forecast", "rugarch", "knitr", "rmarkdown"))
```

* **Facultatif** : `torch`, pour entraîner le LSTM plus vite. Sans lui, le projet utilise un moteur LSTM écrit en R de base, qui donne le même réseau. `torch` s'installe en deux temps :

```r
install.packages("torch")
options(timeout = 600)
torch::install_torch()        # bibliothèques de calcul, environ 200 Mo
# redémarrer R, puis vérifier :
torch::torch_is_installed()   # doit renvoyer TRUE
```

### 2. Compiler

Depuis le dossier du projet :

```bash
quarto render tesla_volatilite.qmd --to html   # rapport HTML avec le code
quarto render tesla_volatilite.qmd --to gfm    # RAPPORT.md pour GitHub
```

Compilez le HTML **avant** le GFM : le rendu HTML autonome nettoie le dossier de figures dont `RAPPORT.md` a besoin. Comptez quelques minutes pour chaque rendu, surtout pour la boucle GARCH et le LSTM.

### 3. Configurer

Tous les paramètres sont dans l'objet `CONFIG`, au début de `tesla_volatilite.qmd` :

* **Données** : `source = "yahoo"` télécharge les prix depuis Yahoo Finance, puis enregistre `data/TSLA.csv`. Si le téléchargement échoue, le CSV est utilisé. `source = "csv"` lit directement le CSV. La période est fixée par `date_debut` et `date_fin`.
* **Découpage** : `part_test` (20 % par défaut) ou `date_debut_test`.
* **GARCH** : `arch_max`, `garch_max` et `distributions`.
* **LSTM** : `lstm_moteur` vaut `"auto"` (torch s'il fonctionne, sinon R), `"torch"` ou `"R"`. Avec `lstm_reentrainer = FALSE`, le document relit `resultats/resultats_lstm.rds` au lieu de réentraîner, si la sauvegarde correspond aux données.

## Références principales

* Bollerslev (1986), Glosten, Jagannathan et Runkle (1993), Nelson (1991) pour la famille GARCH.
* Francq et Zakoïan (2019) pour les ARMA faibles ; Lobato (2001) et Lobato, Nankervis et Savin (2001) pour les tests robustes.
* Engle et Ng (1993) pour les courbes d'impact des nouvelles.
* Hochreiter et Schmidhuber (1997), Kim et Won (2018) pour le LSTM.
* Patton (2011), Diebold et Mariano (1995) pour l'évaluation des prévisions.

La liste complète est à la fin du rapport.
