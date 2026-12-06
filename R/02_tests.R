# ============================================================================
# Module 2 : tests statistiques
# ============================================================================
#
# Chargé par tesla_volatilite.qmd avec source(). Ne dépend que des modules
# de numéro inférieur et des packages chargés par R/packages.R.
# ============================================================================

# --- Statistiques descriptives ----------------------------------------------
asymetrie <- function(x) { x <- x - mean(x); mean(x^3) / mean(x^2)^1.5 }
kurtosis_exces <- function(x) { x <- x - mean(x); mean(x^4) / mean(x^2)^2 - 3 }

stats_descriptives <- function(x) {
  x <- as.numeric(x)
  q <- stats::quantile(x, c(0.25, 0.5, 0.75))
  data.frame(
    Indicateur = c("Nombre d'observations", "Moyenne", "Écart-type", "Minimum", "1er quartile",
                   "Médiane", "3e quartile", "Maximum", "Asymétrie (skewness)",
                   "Excès de kurtosis", "Volatilité annualisée (sd × √252)"),
    Valeur = c(length(x), mean(x), sd(x), min(x), q[1], q[2], q[3], max(x),
               asymetrie(x), kurtosis_exces(x), sd(x) * sqrt(252))
  )
}

# --- Normalité ---------------------------------------------------------------
tests_normalite <- function(x) {
  x <- as.numeric(x)
  jb <- tseries::jarque.bera.test(x)
  sw <- if (length(x) >= 3 && length(x) <= 5000) stats::shapiro.test(x) else NULL
  data.frame(
    Test = c("Jarque-Bera", "Shapiro-Wilk"),
    H0 = "Normalité",
    Statistique = c(unname(jb$statistic), if (is.null(sw)) NA else unname(sw$statistic)),
    p_valeur = c(jb$p.value, if (is.null(sw)) NA else sw$p.value)
  ) |> transform(Conclusion = conclusion_test(p_valeur))
}

# --- Stationnarité -----------------------------------------------------------
# type = "drift" (série sans tendance, ex. rendements) ou "trend" (ex. log-prix)
tests_stationnarite <- function(x, type = c("drift", "trend")) {
  type <- match.arg(type)
  x <- as.numeric(x)
  lmax <- floor(12 * (length(x) / 100)^0.25)                 # règle de Schwert
  adf <- urca::ur.df(x, type = type, lags = lmax, selectlags = "AIC")
  nom_tau <- if (type == "drift") "tau2" else "tau3"
  adf_stat <- adf@teststat[1, nom_tau]
  adf_crit <- adf@cval[nom_tau, "5pct"]
  pp   <- sans_warning(tseries::pp.test(x))
  kpss <- sans_warning(tseries::kpss.test(x, null = if (type == "drift") "Level" else "Trend"))
  data.frame(
    Test = c(paste0("ADF (urca, ", type, ", retards AIC)"), "Phillips-Perron", "KPSS"),
    H0 = c("Racine unitaire", "Racine unitaire", "Stationnarité"),
    Statistique = c(adf_stat, unname(pp$statistic), unname(kpss$statistic)),
    `Valeur critique 5%` = c(adf_crit, NA, NA),
    p_valeur = c(NA, pp$p.value, kpss$p.value),
    Conclusion = c(ifelse(adf_stat < adf_crit, "Rejet de H0", "Non-rejet de H0"),
                   conclusion_test(pp$p.value), conclusion_test(kpss$p.value)),
    check.names = FALSE
  )
}

# --- Portmanteaus classiques (Box-Pierce, Ljung-Box) -----------------------
tests_portmanteau <- function(x, retards, fitdf = 0) {
  x <- as.numeric(x)
  do.call(rbind, lapply(retards, function(h) {
    ddl <- h - fitdf
    if (ddl <= 0) return(data.frame(Retard = h, ddl = ddl, BP = NA, BP_p = NA, LB = NA, LB_p = NA))
    bp <- stats::Box.test(x, lag = h, type = "Box-Pierce", fitdf = fitdf)
    lb <- stats::Box.test(x, lag = h, type = "Ljung-Box",  fitdf = fitdf)
    data.frame(Retard = h, ddl = ddl, BP = unname(bp$statistic), BP_p = bp$p.value,
               LB = unname(lb$statistic), LB_p = lb$p.value)
  }))
}

# Matrice des produits croisés c_t(k) = e_t e_{t-k}, k = 1..K, t = K+1..n
produits_croises <- function(x, K) {
  e <- as.numeric(x) - mean(x)
  n <- length(e)
  if (n <= K + 20) stop("Série trop courte pour K = ", K)
  idx <- (K + 1):n
  vapply(seq_len(K), function(k) e[idx] * e[idx - k], numeric(length(idx)))
}

# --- Box-Pierce robuste (Lobato, Nankervis & Savin, 2001) -------------------
# Q* = m * g' S^{-1} g, S_ij = moyenne(e_t^2 e_{t-i} e_{t-j}) ; Q* ~ chi2(K) sous H0
# (bruit faible de type différence de martingale, GARCH compris).
test_box_pierce_robuste <- function(x, retards, fitdf = 0) {
  do.call(rbind, lapply(retards, function(K) {
    C <- produits_croises(x, K)
    m <- nrow(C)
    g <- colMeans(C)
    S <- crossprod(C) / m
    Q <- m * drop(crossprod(g, solve(S, g)))
    ddl <- K - fitdf
    data.frame(Retard = K, ddl = ddl, Q_robuste = Q,
               p_valeur = if (ddl > 0) stats::pchisq(Q, ddl, lower.tail = FALSE) else NA)
  }))
}

# --- Test auto-normalisé de Lobato (2001) -----------------------------------
# C_K = m * g' B^{-1} g, B = m^{-2} sum_t S_t S_t', S_t = sum_{j<=t} (c_j - g).
# Loi limite non standard : U_K = W(1)' [int B(r)B(r)' dr]^{-1} W(1), B pont brownien.
stat_lobato <- function(x, K) {
  C <- produits_croises(x, K)
  m <- nrow(C)
  g <- colMeans(C)
  S <- apply(sweep(C, 2, g), 2, cumsum)
  if (!is.matrix(S)) S <- matrix(S, ncol = 1)
  B <- crossprod(S) / m^2
  m * drop(crossprod(g, solve(B, g)))
}

# Simulation de la loi limite U_K (mise en cache pour ne simuler qu'une fois par K)
.cache_lobato <- new.env()
loi_lobato <- function(K, n_sim = 20000, n_grille = 1000, graine = 123) {
  cle <- paste(K, n_sim, n_grille, graine, sep = "_")
  if (!is.null(.cache_lobato[[cle]])) return(.cache_lobato[[cle]])
  ancienne_graine <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
  set.seed(graine)
  r <- seq_len(n_grille) / n_grille
  sim <- vapply(seq_len(n_sim), function(i) {
    W  <- apply(matrix(stats::rnorm(n_grille * K), n_grille, K) / sqrt(n_grille), 2, cumsum)
    if (!is.matrix(W)) W <- matrix(W, ncol = 1)
    W1 <- W[n_grille, ]
    Bb <- W - outer(r, W1)
    V  <- crossprod(Bb) / n_grille
    drop(crossprod(W1, solve(V, W1)))
  }, numeric(1))
  if (!is.null(ancienne_graine)) assign(".Random.seed", ancienne_graine, envir = globalenv())
  .cache_lobato[[cle]] <- sort(sim)
  .cache_lobato[[cle]]
}

test_lobato <- function(x, retards, n_sim = 20000) {
  do.call(rbind, lapply(retards, function(K) {
    stat <- stat_lobato(x, K)
    loi  <- loi_lobato(K, n_sim = n_sim)
    data.frame(Retard = K, Stat_Lobato = stat,
               `Valeur critique 5%` = unname(stats::quantile(loi, 0.95)),
               p_valeur = mean(loi >= stat), check.names = FALSE)
  }))
}

# --- Tableau de synthèse des tests de blancheur ------------------------------
batterie_blancheur <- function(x, retards, fitdf = 0) {
  pm  <- tests_portmanteau(x, retards, fitdf)
  rob <- test_box_pierce_robuste(x, retards, fitdf)
  data.frame(Retard = pm$Retard, ddl = pm$ddl,
             `Box-Pierce p` = pm$BP_p, `Ljung-Box p` = pm$LB_p,
             `BP robuste (LNS) p` = rob$p_valeur, check.names = FALSE)
}

# --- Test ARCH-LM d'Engle (1982) ---------------------------------------------
# Régression de e_t^2 sur ses h retards ; LM = n R^2 ~ chi2(h) sous H0 (pas d'effet ARCH)
test_arch_lm <- function(x, retards) {
  e2 <- (as.numeric(x) - mean(x))^2
  do.call(rbind, lapply(retards, function(h) {
    X <- stats::embed(e2, h + 1)
    reg <- stats::lm(X[, 1] ~ X[, -1, drop = FALSE])
    LM <- nrow(X) * summary(reg)$r.squared
    data.frame(Retard = h, LM = LM, p_valeur = stats::pchisq(LM, h, lower.tail = FALSE))
  }))
}

# --- Effet de levier : corrélation entre r_{t-k} et r_t^2 ---------------------
correlation_levier <- function(x, K = 10) {
  x <- as.numeric(x) - mean(x)
  n <- length(x)
  data.frame(k = seq_len(K),
             correlation = vapply(seq_len(K), function(k)
               stats::cor(x[1:(n - k)], x[(k + 1):n]^2), numeric(1)),
             borne = 1.96 / sqrt(n))
}

# --- Test de la moyenne nulle robuste (HAC) ----------------------------------
test_moyenne_hac <- function(x) {
  x <- as.numeric(x)
  t_stat <- mean(x) / sqrt(variance_long_terme(x) / length(x))
  data.frame(Moyenne = mean(x), `t HAC` = t_stat,
             p_valeur = 2 * stats::pnorm(-abs(t_stat)), check.names = FALSE)
}
