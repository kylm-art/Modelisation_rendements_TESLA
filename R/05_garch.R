# ============================================================================
# Module 5 : modèles GARCH, GJR-GARCH et EGARCH
# ============================================================================
#
# Chargé par tesla_volatilite.qmd avec source(). Ne dépend que des modules
# de numéro inférieur et des packages chargés par R/packages.R.
# ============================================================================

# Grille des ordres c(ordre ARCH, ordre GARCH) : ARCH de 1 à arch_max, GARCH de 0 à garch_max
grille_ordres <- function(arch_max, garch_max) {
  g <- expand.grid(arch = seq_len(arch_max), garch = 0:garch_max)
  g <- g[order(g$arch + g$garch, g$arch), ]
  lapply(seq_len(nrow(g)), function(i) c(g$arch[i], g$garch[i]))
}

# Spécification rugarch. ordre = c(ordre ARCH, ordre GARCH) ; arma = c(p, q).
# modele : "sGARCH" (Bollerslev), "gjrGARCH" (Glosten et al.), "eGARCH" (Nelson)
# fixes  : paramètres fixés (ex. list(alpha1 = 0) pour un EGARCH sans effet de signe)
spec_garch <- function(modele = c("sGARCH", "gjrGARCH", "eGARCH"), ordre = c(1, 1),
                       arma = c(0, 0), inclure_moyenne = TRUE, distribution = "std",
                       fixes = list()) {
  modele <- match.arg(modele)
  rugarch::ugarchspec(variance.model = list(model = modele, garchOrder = ordre),
                      mean.model = list(armaOrder = arma, include.mean = inclure_moyenne),
                      distribution.model = distribution, fixed.pars = fixes)
}

# Estimation : renvoie une liste (fit + description) ou NULL si non convergé
estimer_garch <- function(x, modele, ordre = c(1, 1), arma = c(0, 0),
                          inclure_moyenne = TRUE, distribution = "std",
                          fixes = list(), suffixe = "") {
  spec <- spec_garch(modele, ordre, arma, inclure_moyenne, distribution, fixes)
  fit <- tryCatch(sans_warning(rugarch::ugarchfit(spec, data = x, solver = "hybrid")),
                  error = function(e) NULL)
  if (is.null(fit) || rugarch::convergence(fit) != 0) return(NULL)
  cf <- rugarch::coef(fit)
  if (is.null(cf) || any(!is.finite(cf))) return(NULL)
  list(fit = fit, spec = spec, modele = modele, ordre = ordre, arma = arma,
       distribution = distribution, fixes = fixes,
       nom = sprintf("%s(%d,%d)-%s%s", modele, ordre[1], ordre[2], distribution, suffixe))
}

residus_standardises <- function(mg) as.numeric(rugarch::residuals(mg$fit, standardize = TRUE))

# Nombre de paramètres estimés (les paramètres fixés ne comptent pas)
n_parametres <- function(mg) length(rugarch::coef(mg$fit)) - length(mg$fixes)

# Matrice robuste des seuls paramètres estimés (les lignes fixées sont retirées)
matcoef_estimes <- function(mg) {
  rc <- mg$fit@fit$robust.matcoef
  rc[!rownames(rc) %in% names(mg$fixes), , drop = FALSE]
}

# Coefficients avec écarts-types robustes (Bollerslev-Wooldridge)
coefficients_garch <- function(mg) {
  rc <- matcoef_estimes(mg)
  data.frame(Parametre = rownames(rc), Estimation = rc[, 1], `ES robuste` = rc[, 2],
             t = rc[, 3], p_valeur = rc[, 4], check.names = FALSE)
}

# Estimation et p-valeur robuste d'un coefficient donné (NA s'il est absent)
coefficient_robuste <- function(mg, nom) {
  if (is.null(mg)) return(c(est = NA, p = NA))
  rc <- matcoef_estimes(mg)
  if (!nom %in% rownames(rc)) return(c(est = NA, p = NA))
  c(est = rc[nom, 1], p = rc[nom, 4])
}

# Nyblom : statistique jointe et valeur critique à 5 %
nyblom_joint <- function(mg) {
  nb <- tryCatch(rugarch::nyblom(mg$fit), error = function(e) NULL)
  if (is.null(nb)) return(c(stat = NA, crit5 = NA))
  crit <- nb$JointCritical
  c(stat = unname(nb$JointStat),
    crit5 = unname(if ("5%" %in% names(crit)) crit[["5%"]] else crit[2]))
}

signbias_joint <- function(mg) {
  sb <- tryCatch(rugarch::signbias(mg$fit), error = function(e) NULL)
  if (is.null(sb)) NA else sb["Joint Effect", "prob"]
}

# Une ligne de synthèse par modèle estimé
resume_garch <- function(mg, retard = 10, alpha = 0.05) {
  z  <- residus_standardises(mg)
  ic <- rugarch::infocriteria(mg$fit)
  pv <- matcoef_estimes(mg)[, 4]
  nb <- nyblom_joint(mg)
  pers <- tryCatch(rugarch::persistence(mg$fit), error = function(e) NA)
  data.frame(
    Modele = mg$nom,
    k = n_parametres(mg),
    LogVrais = rugarch::likelihood(mg$fit),
    AIC = ic[1], BIC = ic[2],
    Persistance = pers,
    `LB z p` = stats::Box.test(z, lag = retard, type = "Ljung-Box", fitdf = sum(mg$arma))$p.value,
    `LB z² p` = stats::Box.test(z^2, lag = retard, type = "Ljung-Box", fitdf = sum(mg$ordre))$p.value,
    `ARCH-LM z p` = test_arch_lm(z, retard)$p_valeur,
    `Sign bias p` = signbias_joint(mg),
    `Nyblom joint` = nb[["stat"]], `Nyblom crit 5%` = nb[["crit5"]],
    `Params signif.` = isTRUE(all(pv < alpha)),
    check.names = FALSE, row.names = NULL
  )
}

# Grille ordres x distributions ; renvoie le tableau et les modèles estimés
selection_garch <- function(x, modele, ordres, distributions, arma, inclure_moyenne,
                            retard = 10, alpha = 0.05) {
  modeles <- list()
  for (o in ordres) for (d in distributions) {
    mg <- estimer_garch(x, modele, o, arma, inclure_moyenne, d)
    if (!is.null(mg)) modeles[[mg$nom]] <- mg
  }
  if (length(modeles) == 0) stop("Aucun modèle ", modele, " n'a convergé.")
  tab <- do.call(rbind, lapply(modeles, resume_garch, retard = retard, alpha = alpha))
  list(tableau = tab[order(tab$BIC), ], modeles = modeles,
       n_essais = length(ordres) * length(distributions))
}

# Choix : BIC minimal parmi les modèles validés par les diagnostics
# (pas d'autocorrélation ni d'effet ARCH résiduels) ; sinon BIC minimal global.
choisir_garch <- function(sel, alpha = 0.05) {
  tab <- sel$tableau
  ok <- tab$`LB z p` > alpha & tab$`LB z² p` > alpha & tab$`ARCH-LM z p` > alpha
  candidats <- tab[ok, , drop = FALSE]
  if (nrow(candidats) == 0) {
    message("Aucun modèle ne passe tous les diagnostics : choix au BIC sur l'ensemble.")
    candidats <- tab
  }
  sel$modeles[[candidats$Modele[which.min(candidats$BIC)]]]
}

# Batterie de diagnostics sur les résidus standardisés
diagnostics_garch <- function(mg, retards) {
  z <- residus_standardises(mg)
  lb_z  <- tests_portmanteau(z, retards, fitdf = sum(mg$arma))
  lb_z2 <- tests_portmanteau(z^2, retards, fitdf = sum(mg$ordre))
  arch  <- test_arch_lm(z, retards)
  list(
    blancheur = data.frame(Retard = retards, `LB z p` = lb_z$LB_p, `LB z² p` = lb_z2$LB_p,
                           `ARCH-LM z p` = arch$p_valeur, check.names = FALSE),
    signbias = {
      sb <- rugarch::signbias(mg$fit)
      data.frame(Test = rownames(sb), t = sb[, "t-value"], p_valeur = sb[, "prob"])
    },
    nyblom = {
      nb <- rugarch::nyblom(mg$fit)
      ind <- nb$IndividualStat
      data.frame(Parametre = c(rownames(ind), "Jointe"),
                 Statistique = c(ind[, 1], nb$JointStat),
                 `Critique 5%` = c(rep(nb$IndividualCritical[2], nrow(ind)), nb$JointCritical[2]),
                 check.names = FALSE)
    },
    gof = {
      g <- rugarch::gof(mg$fit, groups = c(20, 30, 40, 50))
      data.frame(Groupes = g[, 1], Statistique = g[, 2], p_valeur = g[, 3])
    }
  )
}

# Test du rapport de vraisemblance entre deux modèles emboîtés
test_rv <- function(mg_restreint, mg_complet) {
  ddl  <- n_parametres(mg_complet) - n_parametres(mg_restreint)
  stat <- 2 * (rugarch::likelihood(mg_complet$fit) - rugarch::likelihood(mg_restreint$fit))
  data.frame(H0 = mg_restreint$nom, Alternative = mg_complet$nom,
             LR = stat, ddl = ddl, p_valeur = stats::pchisq(stat, ddl, lower.tail = FALSE))
}

# Quantiles théoriques de la loi d'innovation estimée (loi centrée réduite)
quantile_innovation <- function(mg, p) {
  cf <- rugarch::coef(mg$fit)
  args <- list(distribution = mg$distribution, p = p, mu = 0, sigma = 1)
  if ("shape" %in% names(cf)) args$shape <- cf[["shape"]]
  if ("skew"  %in% names(cf)) args$skew  <- cf[["skew"]]
  do.call(rugarch::qdist, args)
}

graph_diagnostics_garch <- function(mg, r, lag_max = 30) {
  z <- residus_standardises(mg)
  s <- as.numeric(rugarch::sigma(mg$fit))
  op <- par(mfrow = c(2, 2), mar = MARGES); on.exit(par(op))
  plot(zoo::index(r), abs(as.numeric(r)), type = "l", col = "grey75",
       main = paste0("|r_t| (gris) et sigma_t (rouge)\n", mg$nom), xlab = "", ylab = "%",
       cex.main = 0.95)
  lines(zoo::index(r), s, col = "firebrick", lwd = 1.5)
  qq <- quantile_innovation(mg, stats::ppoints(length(z)))
  plot(qq, sort(z), pch = 20, col = "grey40", xlab = "Quantiles théoriques (loi estimée)",
       ylab = "Quantiles empiriques", main = "QQ-plot des résidus standardisés")
  abline(0, 1, col = "firebrick", lwd = 2)
  forecast::Acf(z, lag.max = lag_max, main = "ACF de z_t")
  forecast::Acf(z^2, lag.max = lag_max, main = "ACF de z_t^2")
}

# Courbes d'impact des nouvelles : chocs de -4 à +4 écarts-types de la série
graph_impact_nouvelles <- function(liste_mg, x) {
  chocs <- seq(-4, 4, length.out = 201) * stats::sd(as.numeric(x))
  ni <- lapply(liste_mg, function(mg)
    tryCatch(rugarch::newsimpact(mg$fit, z = chocs), error = function(e) NULL))
  ni <- ni[!vapply(ni, is.null, logical(1))]
  if (length(ni) == 0) return(invisible(NULL))
  couleurs <- c("grey20", "firebrick", "steelblue", "darkgreen")[seq_along(ni)]
  yl <- range(unlist(lapply(ni, `[[`, "zy")))
  avec_legende(function() {
    plot(ni[[1]]$zx, ni[[1]]$zy, type = "l", lwd = 2, col = couleurs[1], ylim = yl,
         xlab = expression(epsilon[t - 1] ~ "(%)"), ylab = expression(sigma[t]^2),
         main = "Courbes d'impact des nouvelles (Engle et Ng, 1993)")
    for (i in seq_along(ni)[-1]) lines(ni[[i]]$zx, ni[[i]]$zy, lwd = 2, col = couleurs[i])
    abline(v = 0, lty = 3)
  }, list(legend = names(ni), col = couleurs, lwd = 2), n_col = length(ni))
}
