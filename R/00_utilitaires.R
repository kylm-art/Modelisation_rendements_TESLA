# ============================================================================
# Module 0 : utilitaires
# ============================================================================
#
# Chargé par tesla_volatilite.qmd avec source(). Ne dépend que des modules
# de numéro inférieur et des packages chargés par R/packages.R.
# ============================================================================

# Évalue une expression en neutralisant les warnings (sans perdre le résultat).
# Attention : on ne transforme PAS un warning en échec, contrairement à
# tryCatch(..., warning = function(w) NULL) qui jetterait des estimations valides.
sans_warning <- function(expr) {
  withCallingHandlers(expr, warning = function(w) invokeRestart("muffleWarning"))
}

# Formatage d'une p-valeur pour le texte
fmt_p <- function(p, chiffres = 3) {
  vapply(p, function(x) {
    if (is.na(x)) return("NA")
    if (x < 10^(-chiffres)) return(paste0("< ", format(10^(-chiffres), scientific = FALSE)))
    formatC(x, format = "f", digits = chiffres)
  }, character(1))
}

# Formatage d'un nombre pour le texte
fmt_num <- function(x, chiffres = 3) {
  ifelse(is.na(x), "NA", formatC(x, format = "f", digits = chiffres, big.mark = " "))
}

# Phrase de conclusion d'un test selon la p-valeur
verdict <- function(p, si_rejet, si_non_rejet, alpha = CONFIG$alpha) {
  if (length(p) != 1 || is.na(p)) return("test non disponible")
  if (p < alpha) si_rejet else si_non_rejet
}

# Conclusion courte pour les tableaux
conclusion_test <- function(p, alpha = CONFIG$alpha) {
  ifelse(is.na(p), "NA", ifelse(p < alpha, "Rejet de H0", "Non-rejet de H0"))
}

# Affichage homogène des tableaux
afficher_table <- function(df, caption = NULL, chiffres = 4) {
  knitr::kable(df, caption = caption, digits = chiffres, row.names = FALSE)
}

# Variance de long terme (Newey-West, noyau de Bartlett), pour les tests HAC
variance_long_terme <- function(x, L = NULL) {
  x <- as.numeric(x) - mean(x)
  n <- length(x)
  if (is.null(L)) L <- floor(4 * (n / 100)^(2 / 9))
  v <- sum(x^2) / n
  if (L >= 1) {
    for (k in seq_len(L)) {
      w <- 1 - k / (L + 1)
      v <- v + 2 * w * sum(x[(k + 1):n] * x[1:(n - k)]) / n
    }
  }
  v
}
