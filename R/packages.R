# ============================================================================
# Packages : vérification et chargement
# ============================================================================

# Packages requis. Installation (une seule fois) :
# install.packages(c("quantmod", "xts", "zoo", "tseries", "urca", "forecast", "rugarch", "knitr"))
# Le LSTM utilise "torch" s'il est installé, sinon un moteur R natif (voir la section LSTM).
packages_requis <- c("quantmod", "xts", "zoo", "tseries", "urca", "forecast", "rugarch", "knitr")
manquants <- packages_requis[!vapply(packages_requis, requireNamespace, logical(1), quietly = TRUE)]
if (length(manquants) > 0) {
  stop("Packages manquants : ", paste(manquants, collapse = ", "),
       "\nInstallez-les avec install.packages(c(\"", paste(manquants, collapse = "\", \""), "\"))")
}
suppressPackageStartupMessages({
  library(xts)
  library(zoo)
  library(rugarch)   # setfixed<-, ugarchfit, ugarchfilter, signbias, nyblom, ...
})
