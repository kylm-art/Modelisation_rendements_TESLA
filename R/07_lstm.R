# ============================================================================
# Module 7 : réseau LSTM pour la volatilité
# ============================================================================
# Le LSTM peut tourner avec deux moteurs qui calculent exactement le même
# réseau :
#
# * torch (package R, sans Python), rapide, mais qui demande une installation
# en deux temps : le package, puis ses bibliothèques de calcul
# (torch::install_torch()) ;
# * un moteur R natif, écrit ici en R de base : propagation avant,
# rétropropagation dans le temps calculée à la main (vérifiée par différences
# finies) et optimiseur Adam. Il est plus lent (quelques minutes) mais ne
# demande aucune installation.
#
# Avec CONFIG$lstm_moteur = "auto", le document essaie torch, dit précisément
# ce qui manque s'il ne fonctionne pas, et passe alors au moteur R natif. Le
# LSTM s'exécute donc dans tous les cas. Le code reprend l'architecture du «
# code A » (fenêtre de 20 jours, une couche LSTM, perte de log-vraisemblance
# gaussienne, arrêt précoce, moyenne de 5 réseaux). Il est restreint aux
# rendements seuls ($r_t$ et $|r_t|$), c'est-à-dire exactement l'information
# dont dispose un GARCH.
#
# Chargé par tesla_volatilite.qmd avec source(). Ne dépend que des modules
# de numéro inférieur et des packages chargés par R/packages.R.
# ============================================================================

# Séquences d'entrée : pour prévoir le jour j, fenêtre des jours j-L à j-1.
# Variables : rendement centré réduit et sa valeur absolue (réduite), avec les
# moyennes et écarts-types de l'APPRENTISSAGE uniquement (aucune fuite d'information).
preparer_donnees_lstm <- function(x_complet, n_train, L = 20, part_validation = 0.2) {
  r <- as.numeric(x_complet)
  n <- length(r)
  if (n_train <= 5 * L) stop("Échantillon d'apprentissage trop court pour le LSTM.")
  mu <- mean(r[1:n_train]); s <- stats::sd(r[1:n_train])
  e <- (r - mu) / s                                  # cible et 1re variable
  a <- abs(e)
  a <- (a - mean(a[1:n_train])) / stats::sd(a[1:n_train])
  car <- cbind(r = e, abs_r = a)
  fenetres <- function(js) {
    arr <- array(NA_real_, dim = c(length(js), L, ncol(car)))
    for (k in seq_along(js)) arr[k, , ] <- car[(js[k] - L):(js[k] - 1), , drop = FALSE]
    arr
  }
  j_app  <- (L + 1):n_train
  j_test <- (n_train + 1):n
  n_entr <- floor((1 - part_validation) * length(j_app))   # validation = fin de l'apprentissage
  list(X_app = fenetres(j_app), y_app = e[j_app], X_test = fenetres(j_test),
       i_entr = seq_len(n_entr), i_val = (n_entr + 1):length(j_app),
       mu = mu, s = s, j_app = j_app, j_test = j_test, r_app = r[j_app],
       dates_test = zoo::index(x_complet)[j_test])
}

# --- Diagnostic de torch : dit précisément ce qui manque ---------------------
# torch demande DEUX choses : le package R (install.packages) ET ses bibliothèques
# de calcul libtorch + lantern (torch::install_torch(), environ 200 Mo).
diagnostic_torch <- function(installer_auto = FALSE) {
  if (!requireNamespace("torch", quietly = TRUE))
    return(list(ok = FALSE, raison = "le package R `torch` n'est pas installé",
                remede = "install.packages(\"torch\") ; options(timeout = 600) ; torch::install_torch() ; puis redémarrer R"))
  libs_ok <- function() isTRUE(tryCatch(torch::torch_is_installed(), error = function(e) FALSE))
  if (!libs_ok() && installer_auto) {
    message("Téléchargement des bibliothèques de torch (libtorch et lantern, environ 200 Mo)...")
    ancien <- options(timeout = max(600, getOption("timeout")))
    tryCatch(torch::install_torch(),
             error = function(e) message("Échec de torch::install_torch() : ", conditionMessage(e)))
    options(ancien)
  }
  if (!libs_ok())
    return(list(ok = FALSE,
                raison = "le package `torch` est installé, mais pas ses bibliothèques de calcul (libtorch et lantern)",
                remede = "options(timeout = 600) ; torch::install_torch() ; puis redémarrer R"))
  essai <- tryCatch({
    suppressPackageStartupMessages(library(torch))
    isTRUE(all.equal(as.numeric(torch::torch_ones(3)$sum()$item()), 3))
  }, error = function(e) conditionMessage(e))
  if (!isTRUE(essai))
    return(list(ok = FALSE, raison = paste0("torch est installé mais ne se charge pas (", essai, ")"),
                remede = "redémarrer R ; sous Windows, installer « Microsoft Visual C++ Redistributable » ; sinon réinstaller avec torch::install_torch(reinstall = TRUE)"))
  list(ok = TRUE, raison = "torch est opérationnel", remede = "")
}

# --- Moteur torch (library(torch) est chargé par diagnostic_torch) -----------
creer_reseau_lstm <- function() {
  nn_module(
    initialize = function(n_var, n_cache) {
      self$lstm   <- nn_lstm(input_size = n_var, hidden_size = n_cache, batch_first = TRUE)
      self$sortie <- nn_linear(n_cache, 1)
    },
    forward = function(x) {                         # x : (lot, L, n_var)
      h <- self$lstm(x)[[1]]                        # états cachés : (lot, L, n_cache)
      h_final <- h[, dim(h)[2], ]                   # état au dernier jour de la fenêtre
      self$sortie(h_final)$squeeze(2)               # sortie : log sigma^2 (une par séquence)
    })
}

# Perte = opposé de la log-vraisemblance gaussienne (même critère que le QMV d'un GARCH)
perte_vraisemblance <- function(log_s2, y) torch_mean(log_s2 + y^2 * torch_exp(-log_s2))

entrainer_lstm_torch <- function(donnees, graine, n_cache = 16, lr = 1e-3, taille_lot = 64,
                           n_epoques = 150, patience = 10) {
  torch_manual_seed(graine); set.seed(graine)
  reseau <- creer_reseau_lstm()
  modele <- reseau(n_var = dim(donnees$X_app)[3], n_cache = n_cache)
  opt <- optim_adam(modele$parameters, lr = lr)
  ie <- donnees$i_entr; iv <- donnees$i_val
  xe <- torch_tensor(donnees$X_app[ie, , , drop = FALSE], dtype = torch_float())
  ye <- torch_tensor(donnees$y_app[ie], dtype = torch_float())
  xv <- torch_tensor(donnees$X_app[iv, , , drop = FALSE], dtype = torch_float())
  yv <- torch_tensor(donnees$y_app[iv], dtype = torch_float())
  meilleure <- Inf; attente <- 0; meilleur_etat <- NULL
  hist <- data.frame(epoque = integer(0), perte_entr = numeric(0), perte_val = numeric(0))
  for (ep in seq_len(n_epoques)) {
    modele$train()
    lots <- split(sample(length(ie)), ceiling(seq_along(ie) / taille_lot))
    for (b in lots) {
      opt$zero_grad()
      perte <- perte_vraisemblance(modele(xe[b, , , drop = FALSE]), ye[b, drop = FALSE])
      perte$backward()
      opt$step()
    }
    modele$eval()
    pe <- with_no_grad(perte_vraisemblance(modele(xe), ye)$item())
    pv <- with_no_grad(perte_vraisemblance(modele(xv), yv)$item())
    hist[ep, ] <- c(ep, pe, pv)
    if (is.finite(pv) && pv < meilleure - 1e-6) {  # amélioration : on garde ces poids
      meilleure <- pv; attente <- 0
      meilleur_etat <- lapply(modele$state_dict(), function(t) t$clone())
    } else {                                        # sinon : arrêt précoce ?
      attente <- attente + 1
      if (attente >= patience) break
    }
  }
  if (!is.null(meilleur_etat)) modele$load_state_dict(meilleur_etat)
  modele$eval()
  list(modele = modele, historique = hist)
}

predire_lstm_torch <- function(modele, X) {
  with_no_grad(as.numeric(as_array(modele(torch_tensor(X, dtype = torch_float())))))
}
n_param_lstm_torch <- function(modele) sum(sapply(modele$parameters, function(p) p$numel()))

# --- Moteur R natif (sans torch) : même architecture, gradients calculés à la main ---
sigmoide <- function(x) 1 / (1 + exp(-x))

# Initialisation uniforme(-1/sqrt(H), 1/sqrt(H)), comme dans torch
init_lstm_r <- function(n_var, n_cache) {
  k <- 1 / sqrt(n_cache)
  u <- function(...) array(stats::runif(prod(c(...)), -k, k), dim = c(...))
  list(W = u(4 * n_cache, n_var + n_cache), b = as.numeric(u(4 * n_cache)),
       w_s = as.numeric(u(n_cache)), b_s = stats::runif(1, -k, k))
}

# Propagation avant sur un lot X (lot x L x n_var) ; renvoie log sigma^2 et les états
avant_lstm_r <- function(p, X, garder = FALSE) {
  B <- dim(X)[1]; L <- dim(X)[2]; H <- length(p$w_s)
  ig <- 1:H; fg <- H + ig; gg <- 2 * H + ig; og <- 3 * H + ig
  h <- matrix(0, B, H); cc <- matrix(0, B, H)
  etats <- if (garder) vector("list", L) else NULL
  tW <- t(p$W)
  for (t in seq_len(L)) {
    xh <- cbind(matrix(X[, t, ], nrow = B), h)
    z <- xh %*% tW + rep(p$b, each = B)
    i <- sigmoide(z[, ig, drop = FALSE]); f <- sigmoide(z[, fg, drop = FALSE])
    g <- tanh(z[, gg, drop = FALSE]);     o <- sigmoide(z[, og, drop = FALSE])
    c_prec <- cc
    cc <- f * c_prec + i * g
    tc <- tanh(cc)
    h <- o * tc
    if (garder) etats[[t]] <- list(xh = xh, i = i, f = f, g = g, o = o, c_prec = c_prec, tc = tc)
  }
  list(sortie = as.numeric(h %*% p$w_s) + p$b_s, h = h, etats = etats)
}

# Perte (log-vraisemblance gaussienne négative) et gradients par rétropropagation dans le temps
gradient_lstm_r <- function(p, X, y) {
  B <- dim(X)[1]; L <- dim(X)[2]; D <- dim(X)[3]; H <- length(p$w_s)
  av <- avant_lstm_r(p, X, garder = TRUE)
  s <- av$sortie
  perte <- mean(s + y^2 * exp(-s))
  ds <- (1 - y^2 * exp(-s)) / B
  g <- list(W = matrix(0, nrow(p$W), ncol(p$W)), b = numeric(4 * H),
            w_s = as.numeric(crossprod(av$h, ds)), b_s = sum(ds))
  dh <- outer(ds, p$w_s); dc <- matrix(0, B, H)
  for (t in L:1) {
    e <- av$etats[[t]]
    do <- dh * e$tc
    dc <- dc + dh * e$o * (1 - e$tc^2)
    dz <- cbind(dc * e$g * e$i * (1 - e$i),
                dc * e$c_prec * e$f * (1 - e$f),
                dc * e$i * (1 - e$g^2),
                do * e$o * (1 - e$o))
    g$W <- g$W + crossprod(dz, e$xh)
    g$b <- g$b + colSums(dz)
    dh <- (dz %*% p$W)[, D + seq_len(H), drop = FALSE]
    dc <- dc * e$f
  }
  list(perte = perte, grad = g)
}

perte_lstm_r <- function(p, X, y) { s <- avant_lstm_r(p, X)$sortie; mean(s + y^2 * exp(-s)) }

entrainer_lstm_r <- function(donnees, graine, n_cache = 16, lr = 1e-3, taille_lot = 64,
                             n_epoques = 150, patience = 10) {
  set.seed(graine)
  p <- init_lstm_r(dim(donnees$X_app)[3], n_cache)
  m <- lapply(p, function(a) a * 0); v <- m; pas <- 0
  b1 <- 0.9; b2 <- 0.999; eps <- 1e-8
  ie <- donnees$i_entr; iv <- donnees$i_val
  xe <- donnees$X_app[ie, , , drop = FALSE]; ye <- donnees$y_app[ie]
  xv <- donnees$X_app[iv, , , drop = FALSE]; yv <- donnees$y_app[iv]
  meilleure <- Inf; attente <- 0; meilleur <- p
  hist <- data.frame(epoque = integer(0), perte_entr = numeric(0), perte_val = numeric(0))
  for (ep in seq_len(n_epoques)) {
    lots <- split(sample(length(ie)), ceiling(seq_along(ie) / taille_lot))
    for (lot in lots) {
      gr <- gradient_lstm_r(p, xe[lot, , , drop = FALSE], ye[lot])$grad
      pas <- pas + 1
      for (nm in names(p)) {                      # Adam
        m[[nm]] <- b1 * m[[nm]] + (1 - b1) * gr[[nm]]
        v[[nm]] <- b2 * v[[nm]] + (1 - b2) * gr[[nm]]^2
        p[[nm]] <- p[[nm]] - lr * (m[[nm]] / (1 - b1^pas)) / (sqrt(v[[nm]] / (1 - b2^pas)) + eps)
      }
    }
    pe <- perte_lstm_r(p, xe, ye); pv <- perte_lstm_r(p, xv, yv)
    hist[ep, ] <- c(ep, pe, pv)
    if (is.finite(pv) && pv < meilleure - 1e-6) {
      meilleure <- pv; attente <- 0; meilleur <- p
    } else {
      attente <- attente + 1
      if (attente >= patience) break
    }
  }
  list(modele = meilleur, historique = hist)
}

predire_lstm_r <- function(modele, X) avant_lstm_r(modele, X)$sortie
n_param_lstm_r <- function(modele) sum(lengths(modele))

# Entraîne un réseau par graine et moyenne les variances prévues (« ensemble »)
executer_lstm <- function(donnees, config, moteur = c("torch", "R")) {
  moteur <- match.arg(moteur)
  entrainer <- if (moteur == "torch") entrainer_lstm_torch else entrainer_lstm_r
  predire   <- if (moteur == "torch") predire_lstm_torch   else predire_lstm_r
  compter   <- if (moteur == "torch") n_param_lstm_torch   else n_param_lstm_r
  ens <- lapply(config$lstm_graines, function(g) {
    message(sprintf("LSTM (moteur %s) : réseau de la graine %s", moteur, g))
    entrainer(donnees, graine = g, n_cache = config$lstm_neurones,
              n_epoques = config$lstm_epoques, patience = config$lstm_patience)
  })
  variance <- function(X) rowMeans(sapply(ens, function(e) exp(predire(e$modele, X)))) * donnees$s^2
  s2_test <- variance(donnees$X_test)
  s2_app  <- variance(donnees$X_app)
  if (any(!is.finite(s2_test)) || any(s2_test <= 0)) stop("variances prévues non finies")
  list(sigma_test = sqrt(s2_test), dates_test = donnees$dates_test,
       z_app = (donnees$r_app - donnees$mu) / sqrt(s2_app), r_app = donnees$r_app,
       historiques = do.call(rbind, lapply(seq_along(ens), function(i)
         cbind(graine = config$lstm_graines[i], ens[[i]]$historique))),
       n_param = compter(ens[[1]]$modele), moteur = moteur)
}

# --- Point d'entrée ------------------------------------------------------------
# Renvoie list(resultat = prévisions ou NULL, message = ce qui s'est passé et pourquoi)
obtenir_lstm <- function(donnees, config) {
  compatible <- function(res) {
    !is.null(res$sigma_test) && length(res$sigma_test) == length(donnees$j_test) &&
      all(as.character(res$dates_test) == as.character(donnees$dates_test))
  }
  lire_sauvegarde <- function() {
    if (!file.exists(config$lstm_fichier)) return(NULL)
    res <- tryCatch(readRDS(config$lstm_fichier), error = function(e) NULL)
    if (is.null(res) || !compatible(res)) return(NULL)
    res
  }
  notes <- character(0)
  if (!isTRUE(config$lstm_reentrainer)) {
    res <- lire_sauvegarde()
    if (!is.null(res)) return(list(resultat = c(res, source = "sauvegarde"),
                                   message = paste0("Prévisions relues dans `", config$lstm_fichier, "`.")))
  }
  moteur <- match.arg(config$lstm_moteur, c("auto", "torch", "R"))
  moteurs <- character(0)
  if (moteur %in% c("auto", "torch")) {
    diag <- diagnostic_torch(isTRUE(config$lstm_installer_torch))
    if (diag$ok) moteurs <- "torch"
    else notes <- c(notes, paste0("**torch indisponible** : ", diag$raison,
                                  ". Pour l'utiliser : `", diag$remede, "`."))
  }
  if (moteur %in% c("auto", "R")) moteurs <- c(moteurs, "R")
  for (m in moteurs) {
    debut <- Sys.time()
    res <- tryCatch(executer_lstm(donnees, config, m), error = function(e) {
      notes <<- c(notes, paste0("Échec de l'entraînement avec le moteur ", m, " : ",
                                conditionMessage(e), "."))
      NULL
    })
    if (!is.null(res)) {
      duree <- as.numeric(difftime(Sys.time(), debut, units = "mins"))
      tryCatch({
        dir.create(dirname(config$lstm_fichier), showWarnings = FALSE, recursive = TRUE)
        saveRDS(res, config$lstm_fichier)
      }, error = function(e) notes <<- c(notes, paste0("Sauvegarde impossible : ", conditionMessage(e), ".")))
      notes <- c(notes, sprintf("LSTM entraîné avec le **moteur %s** en %.1f min.",
                                if (m == "R") "R natif" else "torch", duree))
      return(list(resultat = c(res, source = "entraînement"), message = paste(notes, collapse = " ")))
    }
  }
  res <- lire_sauvegarde()
  if (!is.null(res)) {
    notes <- c(notes, paste0("Prévisions relues dans `", config$lstm_fichier, "`."))
    return(list(resultat = c(res, source = "sauvegarde"), message = paste(notes, collapse = " ")))
  }
  if (moteur == "torch") notes <- c(notes, "Mettez `CONFIG$lstm_moteur = \"auto\"` pour utiliser le moteur R natif à la place.")
  list(resultat = NULL, message = paste(notes, collapse = " "))
}

# Courbe d'entraînement : une courbe fine par graine, la moyenne des graines en trait épais,
# et un point à l'époque retenue par l'arrêt précoce (meilleure perte de validation).
graph_apprentissage_lstm <- function(hist) {
  graines <- unique(hist$graine)
  moy <- stats::aggregate(cbind(perte_entr, perte_val) ~ epoque, data = hist, FUN = mean)
  meilleures <- do.call(rbind, lapply(graines, function(g) {
    h <- hist[hist$graine == g, ]; h[which.min(h$perte_val), ]
  }))
  yl <- range(c(hist$perte_entr, hist$perte_val), finite = TRUE)
  avec_legende(function() {
    plot(NULL, xlim = c(1, max(hist$epoque)), ylim = yl, xlab = "Époque",
         ylab = "Log-vraisemblance négative",
         main = sprintf("Courbe d'entraînement du LSTM (%d réseaux)", length(graines)))
    for (g in graines) {
      h <- hist[hist$graine == g, ]
      lines(h$epoque, h$perte_entr, col = adjustcolor("steelblue", 0.35))
      lines(h$epoque, h$perte_val, col = adjustcolor("darkorange", 0.35))
    }
    lines(moy$epoque, moy$perte_entr, col = "steelblue", lwd = 3)
    lines(moy$epoque, moy$perte_val, col = "darkorange", lwd = 3)
    points(meilleures$epoque, meilleures$perte_val, pch = 19, col = "firebrick")
  }, list(legend = c("Entraînement (moyenne)", "Validation (moyenne)",
                     "Un réseau", "Époque retenue (arrêt précoce)"), text.width = 0.3,
          col = c("steelblue", "darkorange", "grey60", "firebrick"),
          lwd = c(3, 3, 1, NA), pch = c(NA, NA, NA, 19)), n_col = 2, hauteur_legende = 1.3)
}
