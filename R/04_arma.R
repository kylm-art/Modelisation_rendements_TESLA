# ============================================================================
# Module 4 : modèle ARMA faible
# ============================================================================
#
# Chargé par tesla_volatilite.qmd avec source(). Ne dépend que des modules
# de numéro inférieur et des packages chargés par R/packages.R.
# ============================================================================

# Estimation d'un ARMA(p, q) par maximum de vraisemblance ; NULL en cas d'échec
ajuster_arma <- function(x, p, q, inclure_moyenne = TRUE) {
  tryCatch(
    sans_warning(forecast::Arima(as.numeric(x), order = c(p, 0, q),
                                 include.mean = inclure_moyenne, method = "ML")),
    error = function(e) NULL)
}

# Module minimal des racines des polynômes AR et MA (> 1 : stationnaire / inversible)
racines_arma <- function(fit) {
  cf <- stats::coef(fit)
  ar <- cf[grepl("^ar", names(cf))]
  ma <- cf[grepl("^ma", names(cf))]
  c(AR = if (length(ar)) min(Mod(polyroot(c(1, -ar)))) else Inf,
    MA = if (length(ma)) min(Mod(polyroot(c(1,  ma)))) else Inf)
}

# Grille de sélection ARMA(p, q), p <= p_max, q <= q_max
selection_arma <- function(x, p_max, q_max, retard = 10, inclure_moyenne = TRUE) {
  grille <- expand.grid(p = 0:p_max, q = 0:q_max)
  lignes <- lapply(seq_len(nrow(grille)), function(i) {
    p <- grille$p[i]; q <- grille$q[i]
    fit <- ajuster_arma(x, p, q, inclure_moyenne)
    if (is.null(fit)) return(NULL)
    rac <- racines_arma(fit)
    lb <- if (retard > p + q) stats::Box.test(stats::residuals(fit), lag = retard,
                                              type = "Ljung-Box", fitdf = p + q)$p.value else NA
    data.frame(p = p, q = q, k = length(stats::coef(fit)), LogVrais = fit$loglik,
               AIC = fit$aic, BIC = fit$bic,
               `Racines OK` = all(rac > 1.001), `LB p` = lb, check.names = FALSE)
  })
  tab <- do.call(rbind, lignes)
  if (is.null(tab)) stop("Aucun modèle ARMA n'a pu être estimé.")
  tab
}

choisir_arma <- function(tab, critere = "BIC") {
  valides <- tab[tab$`Racines OK`, , drop = FALSE]
  if (nrow(valides) == 0) valides <- tab
  valides[which.min(valides[[critere]]), c("p", "q")]
}

# Tableau des coefficients (écarts-types du MV, valables sous bruit fort)
coefficients_arma <- function(fit) {
  cf <- stats::coef(fit)
  if (length(cf) == 0) return(data.frame())
  es <- sqrt(diag(fit$var.coef))
  t  <- cf / es
  data.frame(Parametre = names(cf), Estimation = cf, `Écart-type` = es, t = t,
             p_valeur = 2 * stats::pnorm(-abs(t)), check.names = FALSE)
}
