# ============================================================================
# Module 3 : graphiques
# ============================================================================
# Les graphiques utilisent le système de base de R. Les marges sont élargies,
# et les légendes des graphiques chargés sont placées sous le tracé, dans un
# panneau à part (fonction avec_legende), pour ne jamais masquer les courbes.
#
# Chargé par tesla_volatilite.qmd avec source(). Ne dépend que des modules
# de numéro inférieur et des packages chargés par R/packages.R.
# ============================================================================

MARGES <- c(4.5, 4.5, 3.5, 1.5)   # bas, gauche, haut, droite

# Trace `dessin()` puis place la légende dans un panneau séparé sous le graphique
avec_legende <- function(dessin, legende, n_col = 3, hauteur_legende = 1) {
  op <- par(no.readonly = TRUE)
  on.exit({ layout(1); par(op) })
  layout(matrix(1:2, ncol = 1), heights = c(5, hauteur_legende))
  par(mar = c(4.5, 4.5, 3.5, 1.5))
  dessin()
  par(mar = c(0, 0, 0, 0))
  plot.new()
  do.call(graphics::legend, c(list(x = "center", bty = "n", ncol = n_col, cex = 0.95), legende))
}

graph_prix_rendements <- function(prix, r, ticker) {
  op <- par(mfrow = c(2, 1), mar = MARGES); on.exit(par(op))
  plot(zoo::index(prix), as.numeric(prix), type = "l", log = "y", col = "grey20",
       main = paste("Prix ajusté de", ticker, "(échelle log)"), xlab = "", ylab = "Prix")
  plot(zoo::index(r), as.numeric(r), type = "l", col = "steelblue",
       main = "Log-rendements journaliers (%)", xlab = "", ylab = expression(r[t]))
  abline(h = 0, col = "grey50", lty = 2)
}

graph_distribution <- function(x) {
  x <- as.numeric(x)
  op <- par(mfrow = c(1, 2), mar = MARGES); on.exit(par(op))
  hist(x, breaks = 80, freq = FALSE, col = "grey85", border = "white",
       main = "Histogramme et densités", xlab = expression(r[t]))
  lines(stats::density(x), col = "steelblue", lwd = 2)
  curve(stats::dnorm(x, mean(x), sd(x)), add = TRUE, col = "firebrick", lwd = 2, lty = 2,
        xname = "x")
  legend("topright", c("Noyau", "Normale"), col = c("steelblue", "firebrick"),
         lty = c(1, 2), lwd = 2, bty = "n", inset = 0.02)
  stats::qqnorm(x, main = "QQ-plot normal", pch = 20, col = "grey40")
  stats::qqline(x, col = "firebrick", lwd = 2)
}

graph_acf_pacf <- function(x, titre, lag_max = 30) {
  x <- as.numeric(x)
  op <- par(mfrow = c(1, 2), mar = MARGES); on.exit(par(op))
  forecast::Acf(x, lag.max = lag_max, main = paste("ACF :", titre))
  forecast::Pacf(x, lag.max = lag_max, main = paste("PACF :", titre))
}

graph_acf_carres <- function(x, lag_max = 30) {
  x <- as.numeric(x) - mean(x)
  op <- par(mfrow = c(1, 2), mar = MARGES); on.exit(par(op))
  forecast::Acf(x^2, lag.max = lag_max, main = expression("ACF de " * r[t]^2))
  forecast::Acf(abs(x), lag.max = lag_max, main = expression("ACF de " * abs(r[t])))
}

graph_levier <- function(tab) {
  op <- par(mar = MARGES); on.exit(par(op))
  plot(tab$k, tab$correlation, type = "h", lwd = 4, col = "steelblue",
       ylim = range(c(tab$correlation, tab$borne, -tab$borne)),
       xlab = "Retard k", ylab = "Corrélation",
       main = expression("Corrélation entre " * r[t - k] * " et " * r[t]^2))
  abline(h = 0)
  abline(h = c(-1, 1) * tab$borne[1], lty = 2, col = "firebrick")
}

graph_train_test <- function(r, date_coupure) {
  avec_legende(function() {
    plot(zoo::index(r), as.numeric(r), type = "l", col = "grey40",
         main = "Découpage chronologique", xlab = "", ylab = "Rendement (%)")
    abline(v = date_coupure, col = "firebrick", lwd = 2, lty = 2)
  }, list(legend = c("Rendements", "Début de l'échantillon de test"),
          col = c("grey40", "firebrick"), lty = c(1, 2), lwd = 2), n_col = 2)
}

graph_residus_arma <- function(res, lag_max = 30) {
  res <- as.numeric(res)
  op <- par(mfrow = c(2, 2), mar = MARGES); on.exit(par(op))
  plot(res, type = "l", col = "steelblue", main = "Résidus", xlab = "t", ylab = "")
  forecast::Acf(res, lag.max = lag_max, main = "ACF des résidus")
  forecast::Acf(res^2, lag.max = lag_max, main = "ACF des résidus au carré")
  stats::qqnorm(res, pch = 20, col = "grey40", main = "QQ-plot normal des résidus")
  stats::qqline(res, col = "firebrick", lwd = 2)
}
