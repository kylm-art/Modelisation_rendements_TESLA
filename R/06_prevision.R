# ============================================================================
# Module 6 : prévision et évaluation
# ============================================================================
#
# Chargé par tesla_volatilite.qmd avec source(). Ne dépend que des modules
# de numéro inférieur et des packages chargés par R/packages.R.
# ============================================================================

# Prévisions à un pas, paramètres fixés à leurs valeurs estimées sur l'apprentissage.
# ugarchfilter applique la récursion du modèle sur toute la série : sigma_t et mu_t
# n'utilisent que l'information jusqu'à t-1. n.old = n_train garantit la même
# initialisation de la récursion que lors de l'estimation.
prevision_garch_1pas <- function(mg, x_complet, n_train) {
  spec_fixe <- mg$spec
  setfixed(spec_fixe) <- as.list(rugarch::coef(mg$fit))
  filtre <- rugarch::ugarchfilter(spec_fixe, data = x_complet, n.old = n_train)
  s  <- as.numeric(rugarch::sigma(filtre))
  mu <- as.numeric(rugarch::fitted(filtre))
  # Contrôle de cohérence : sur l'apprentissage, le filtre doit reproduire l'estimation
  ecart <- max(abs(s[1:n_train] - as.numeric(rugarch::sigma(mg$fit))))
  if (ecart > 1e-6) warning(mg$nom, " : écart filtre/estimation = ", signif(ecart, 3))
  idx <- (n_train + 1):length(s)
  data.frame(date = zoo::index(x_complet)[idx], mu = mu[idx], sigma = s[idx])
}

# Prévisions à un pas de l'ARMA (paramètres fixés) : variance constante
prevision_arma_1pas <- function(fit_arma, x_complet, n_train) {
  refit <- forecast::Arima(as.numeric(x_complet), model = fit_arma)
  mu <- as.numeric(stats::fitted(refit))
  ecart <- max(abs(mu[1:n_train] - as.numeric(stats::fitted(fit_arma))))
  if (ecart > 1e-6) warning("ARMA : écart filtre/estimation = ", signif(ecart, 3))
  idx <- (n_train + 1):length(mu)
  data.frame(date = zoo::index(x_complet)[idx], mu = mu[idx], sigma = sqrt(fit_arma$sigma2))
}

# Pertes de la moyenne
pertes_moyenne <- function(prev, r_test) {
  r <- as.numeric(r_test)
  do.call(rbind, lapply(names(prev), function(n) {
    e <- r - prev[[n]]$mu
    data.frame(Modele = n, RMSE = sqrt(mean(e^2)), MAE = mean(abs(e)),
               `Direction correcte (%)` = if (all(prev[[n]]$mu == 0)) NA else
                 100 * mean(sign(prev[[n]]$mu) == sign(r)),
               check.names = FALSE)
  }))
}

# Pertes de volatilité (proxy commun : (r_t - moyenne d'apprentissage)^2)
# La MSE est robuste au bruit du proxy (Patton, 2011).
pertes_volatilite <- function(prev, r_test, mu_ref) {
  proxy <- (as.numeric(r_test) - mu_ref)^2
  series <- lapply(prev, function(p) {
    s2 <- p$sigma^2
    list(MSE = (s2 - proxy)^2)
  })
  tab <- data.frame(Modele = names(prev),
                    MSE = vapply(series, function(s) mean(s$MSE), numeric(1)),
                    `Sigma moyenne (%)` = vapply(prev, function(p) mean(p$sigma), numeric(1)),
                    check.names = FALSE)
  list(tableau = tab, series = series)
}

# Test de Diebold-Mariano (h = 1) : H0 égalité des pertes moyennes
# Statistique > 0 : le modèle 1 a une perte plus élevée que le modèle 2.
test_dm <- function(perte1, perte2) {
  d <- perte1 - perte2
  stat <- mean(d) / sqrt(variance_long_terme(d) / length(d))
  c(stat = stat, p_valeur = 2 * stats::pnorm(-abs(stat)))
}

tableau_dm <- function(series, reference, critere) {
  autres <- setdiff(names(series), reference)
  do.call(rbind, lapply(autres, function(n) {
    r <- test_dm(series[[n]][[critere]], series[[reference]][[critere]])
    data.frame(Comparaison = paste(n, "vs", reference), Perte = critere,
               `Stat DM` = r[["stat"]], p_valeur = r[["p_valeur"]],
               Lecture = ifelse(r[["p_valeur"]] >= CONFIG$alpha, "Pas de différence significative",
                                ifelse(r[["stat"]] > 0, paste(reference, "meilleur"),
                                       paste(n, "meilleur"))),
               check.names = FALSE)
  }))
}

# --- Value-at-Risk ------------------------------------------------------------
# VaR d'une position longue au niveau a : VaR_t = mu_t + sigma_t * q_a,
# où q_a est le quantile de la loi des innovations. Il y a violation si r_t < VaR_t.
calculer_var <- function(prev, quantile_fn, niveau) prev$mu + prev$sigma * quantile_fn(niveau)

resume_var <- function(prev, quantiles, r_test, niveau) {
  r <- as.numeric(r_test)
  do.call(rbind, lapply(names(prev), function(n) {
    v <- calculer_var(prev[[n]], quantiles[[n]], niveau)
    viol <- r < v
    data.frame(Modele = n,
               `Quantile q` = quantiles[[n]](niveau),
               `VaR moyenne (%)` = mean(v),
               `Violations attendues` = niveau * length(r),
               `Violations observées` = sum(viol),
               `Taux observé (%)` = 100 * mean(viol),
               `Perte moyenne si violation (%)` = if (any(viol)) mean(r[viol]) else NA,
               check.names = FALSE)
  }))
}
