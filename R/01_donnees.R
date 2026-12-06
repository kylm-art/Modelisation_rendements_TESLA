# ============================================================================
# Module 1 : données
# ============================================================================
#
# Chargé par tesla_volatilite.qmd avec source(). Ne dépend que des modules
# de numéro inférieur et des packages chargés par R/packages.R.
# ============================================================================

# Téléchargement des prix ajustés (splits et dividendes) depuis Yahoo Finance
telecharger_yahoo <- function(ticker, date_debut, date_fin) {
  donnees <- quantmod::getSymbols(ticker, src = "yahoo", from = date_debut,
                                  to = date_fin, auto.assign = FALSE)
  prix <- quantmod::Ad(donnees)
  colnames(prix) <- "prix"
  prix
}

# Lecture robuste d'une colonne de dates (essaie plusieurs formats)
parser_dates <- function(x) {
  x <- trimws(as.character(x))
  formats <- c("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y%m%d")
  essais <- lapply(formats, function(f) as.Date(x, format = f))
  n_ok <- vapply(essais, function(d) sum(!is.na(d)), integer(1))
  if (max(n_ok) == 0) stop("Impossible de lire les dates du fichier CSV.")
  essais[[which.max(n_ok)]]
}

# Conversion robuste en numérique ("1,234.5" ou "1234,5")
parser_nombres <- function(x) {
  x <- trimws(as.character(x))
  if (any(grepl(".", x, fixed = TRUE))) x <- gsub(",", "", x, fixed = TRUE)
  else x <- gsub(",", ".", x, fixed = TRUE)
  suppressWarnings(as.numeric(x))
}

# Lecture d'un CSV de prix : détecte la colonne date et la colonne de prix
lire_csv_prix <- function(chemin) {
  if (!file.exists(chemin)) stop("Fichier CSV introuvable : ", normalizePath(chemin, mustWork = FALSE))
  brut <- utils::read.csv(chemin, stringsAsFactors = FALSE, check.names = FALSE)
  if (ncol(brut) == 1) brut <- utils::read.csv(chemin, sep = ";", stringsAsFactors = FALSE, check.names = FALSE)
  noms <- names(brut)

  col_date <- noms[tolower(noms) %in% c("date", "index", "")]
  col_date <- if (length(col_date) > 0) col_date[1] else noms[1]

  candidats <- c(grep("adj", noms, ignore.case = TRUE, value = TRUE),
                 grep("close|cl[oô]ture", noms, ignore.case = TRUE, value = TRUE),
                 grep("^(prix|price)$", noms, ignore.case = TRUE, value = TRUE))
  candidats <- setdiff(unique(candidats), col_date)
  if (length(candidats) == 0) stop("Aucune colonne de prix (Adjusted / Close) trouvée dans ", chemin)
  col_prix <- candidats[1]

  dates   <- parser_dates(brut[[col_date]])
  valeurs <- parser_nombres(brut[[col_prix]])
  ok <- !is.na(dates) & is.finite(valeurs) & valeurs > 0
  if (any(!ok)) message(sum(!ok), " ligne(s) invalide(s) ignorée(s) dans ", chemin)
  if (sum(ok) < 100) stop("Moins de 100 prix valides dans ", chemin)

  prix <- xts::xts(valeurs[ok], order.by = dates[ok])
  prix <- prix[!duplicated(zoo::index(prix))]
  colnames(prix) <- "prix"
  message("CSV lu : colonne date = '", col_date, "', colonne prix = '", col_prix, "'.")
  prix
}

# Chargement des prix selon CONFIG (Yahoo avec repli CSV, ou CSV seul)
charger_prix <- function(config) {
  periode <- paste0(config$date_debut, "/", config$date_fin)
  if (identical(config$source, "yahoo")) {
    prix <- tryCatch(
      telecharger_yahoo(config$ticker, config$date_debut, config$date_fin),
      error = function(e) {
        message("Téléchargement Yahoo impossible (", conditionMessage(e), "). Repli sur le CSV.")
        NULL
      })
    if (!is.null(prix)) {
      if (isTRUE(config$sauver_csv)) {
        dir.create(dirname(config$fichier_csv), showWarnings = FALSE, recursive = TRUE)
        utils::write.csv(data.frame(Date = zoo::index(prix), Adjusted = as.numeric(prix)),
                         config$fichier_csv, row.names = FALSE)
      }
      return(list(prix = prix[periode], source = "Yahoo Finance (quantmod)"))
    }
  }
  prix <- lire_csv_prix(config$fichier_csv)
  list(prix = prix[periode], source = paste0("fichier CSV '", config$fichier_csv, "'"))
}

# Log-rendements r_t = echelle * log(P_t / P_{t-1})
calculer_log_rendements <- function(prix, echelle = 100) {
  r <- echelle * diff(log(prix))
  r <- r[!is.na(r)]
  colnames(r) <- "rendement"
  r
}

# Découpage chronologique (jamais aléatoire pour une série temporelle)
decouper_train_test <- function(x, part_test = 0.2, date_debut_test = NULL) {
  n <- NROW(x)
  if (!is.null(date_debut_test)) {
    n_train <- sum(zoo::index(x) < as.Date(date_debut_test))
  } else {
    n_train <- floor(n * (1 - part_test))
  }
  if (n_train < 250 || n_train >= n - 20) {
    stop("Découpage incohérent : n_train = ", n_train, " sur n = ", n,
         " (il faut au moins 250 observations d'apprentissage et 20 de test).")
  }
  list(train = x[1:n_train], test = x[(n_train + 1):n], n_train = n_train, n_test = n - n_train,
       date_coupure = zoo::index(x)[n_train])
}
