# Run from the library folder: Rscript evaluation/fit.R [case ...]
library(lme4)
library(ordinal)

arguments <- commandArgs(trailingOnly = TRUE)
# Accept the previous optional root-directory argument, but do not require it.
if (length(arguments) > 0 && dir.exists(arguments[1])) {
  setwd(arguments[1])
  arguments <- arguments[-1]
}
cases <- arguments
if (!length(cases)) {
  cases <- list.dirs("results", recursive = FALSE, full.names = FALSE)
}

for (case in cases) {
  folder <- file.path("results", case)
  trials <- read.csv(file.path(folder, "trials.csv"))
  trials$speaker <- factor(trials$speaker)
  trials$item <- factor(trials$item)
  trials$SR <- -log1p(trials$sr_alt_cost)
  trials$combined <- trials$SR - log1p(trials$base_alt_cost)
  if (case == "english") {
    trials$y <- ordered(trials$y, levels = 1:7)
  }

  metrics <- list()
  diagnostics <- list()
  for (score in c("SR", "combined")) {
    formula <- as.formula(paste("y ~", score, "+ (1|speaker) + (1|item)"))
    if (case == "english") {
      model <- clmm(
        formula, data = trials, link = "logit", Hess = TRUE, nAGQ = 1,
        control = clmm.control(maxIter = 200, gradTol = 1e-5)
      )
      convergence <- model$optRes$convergence
      hessian <- model$Hessian
      singular <- NA  # lme4's isSingular() is not defined for clmm objects.
    } else {
      model <- glmer(
        formula, data = trials, family = binomial, nAGQ = 1,
        control = glmerControl(
          optimizer = "bobyqa", tolPwrss = 1e-12,
          optCtrl = list(rhoend = 1e-9, maxfun = 200000)
        )
      )
      convergence <- model@optinfo$conv$opt
      hessian <- model@optinfo$derivs$Hessian
      singular <- isSingular(model)
    }

    likelihood <- logLik(model)
    metrics[[score]] <- data.frame(
      model = score, df = attr(likelihood, "df"), logLik = as.numeric(likelihood),
      AIC = AIC(model), BIC = BIC(model)
    )
    diagnostics[[score]] <- data.frame(
      model = score, convergence = convergence, singular = singular,
      min_hessian = min(eigen(hessian, symmetric = TRUE)$values)
    )
    coefficients <- coef(summary(model))
    write.csv(coefficients, file.path(folder, paste0(score, "_coefficients.csv")))
    print(case)
    print(summary(model))  # Keep convergence warnings and fit summaries visible.
  }

  write.csv(do.call(rbind, metrics), file.path(folder, "metrics.csv"), row.names = FALSE)
  write.csv(do.call(rbind, diagnostics), file.path(folder, "diagnostics.csv"), row.names = FALSE)
}
capture.output(sessionInfo(), file = "results/R-session.txt")
