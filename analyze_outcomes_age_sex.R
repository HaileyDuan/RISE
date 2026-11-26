#!/usr/bin/env Rscript
# analyze_outcomes_age_sex.R
# ==========================
# Age- and sex-adjusted rerun of the PCA-octant outcome analysis
# (analyze_cvd_outcomes.R), using covariates.csv (Age, Sex for all subjects).
#
# Phenotyping is identical to analyze_cvd_outcomes.R (MeanShift majority cluster,
# PCA on the correlation scale, PCs oriented so the largest-|loading| predictor is
# positive). What changes is how PC scores are split into high / low:
#
#   split    high              low               subjects left out
#   median   > 50th pct        <= 50th pct       none
#   60_40    > 60th pct        < 40th pct        40th-60th band
#   70_30    > 70th pct        < 30th pct        30th-70th band
#
# Octant groups use the high/low split on all 3 PCs at once:
#     group = 1 + 4*PC1_high + 2*PC2_high + PC3_high
# so a subject is in an octant only when it is outside the band on every PC.
# Cut points are computed over all phenotyped subjects, before linking to outcomes.
#
# Outcomes (outcome_cvd.csv: Event 0 = censored, 1 = CVD, 2 = death; years)
#   CVD    primary event 1, death competing
#   death  primary event 2, CVD competing. outcome_cvd.csv stops follow-up at the
#          first event, so this is death before any CVD event, not all-cause mortality.
#
# For each outcome x split x apnea type:
#   * Unadjusted: Gray's test, global (8 groups) and the 28 pairwise tests.
#   * Adjusted: Fine-Gray (tidycmprsk::crr) with group + age (per 10 y) + sex.
#       global: Wald test of the 7 group terms
#       pairwise: sHR of the higher-numbered group vs the lower, one model per pair
#   * Per PC (one PC at a time): high vs low, Gray's test + unadjusted and adjusted sHR.
#   * Holm (primary) and BH adjustment within each apnea type x outcome x split family.
#
# Outputs: outcomes_age_sex/<outcome>/<split>/<type>/
#   octant_assignments.csv, percentile_cutpoints.csv
#   global_tests.csv                 Gray's (unadjusted) + Fine-Gray Wald (adjusted)
#   pairwise_comparisons.csv         28 pairs: Gray's p and adjusted sHR, each with Holm/BH
#   pc_high_vs_low.csv               per PC: Gray's p, unadjusted and adjusted sHR
#   CIF_all_groups.png               unadjusted CIF of the primary outcome by octant
# and outcomes_age_sex/summary_*.csv combining all runs.
#
# Usage (from the project folder):
#   Rscript analyze_outcomes_age_sex.R [project_dir]
# Requires: survival, tidycmprsk, ggsurvfit, ggplot2, dplyr

suppressMessages({
  library(survival)
  library(tidycmprsk)
  library(ggsurvfit)
  library(ggplot2)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)
project_dir <- if (length(args) >= 1) args[1] else "."

OUTCOME_CSV    <- file.path(project_dir, "outcome_cvd.csv")
COVARIATES_CSV <- file.path(project_dir, "covariates.csv")
FEATURE_DIR    <- file.path(project_dir, "datarunningforproject", "outputs", "pvclust_input")
MEANSHIFT_DIR  <- file.path(project_dir, "datarunningforproject", "outputs", "cluster_assignments_meanshift_pca")
MAJORITY_LABEL <- "Mixed / low-signal"
OUT_ROOT       <- file.path(project_dir, "outcomes_age_sex")
APNEA_TYPES    <- c("central_apnea", "obstructive_apnea", "hypopnea")
N_PC           <- 3
N_GROUPS       <- 2^N_PC
ALPHA          <- 0.05
STATUS_LEVELS  <- c("censored", "CVD", "death")
COVARS         <- c("age10", "sex")

SPLITS <- list(
  median = c(low = 0.50, high = 0.50),
  `60_40` = c(low = 0.40, high = 0.60),
  `70_30` = c(low = 0.30, high = 0.70)
)
OUTCOMES <- c("CVD", "death")

GROUP_COLORS <- c("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                  "#e87ba4", "#008300", "#6250d6", "#e34948")

# --------------------------------------------------------------------------------------
# Phenotyping (same as analyze_cvd_outcomes.R)
# --------------------------------------------------------------------------------------
octant_label <- function(g) {
  vapply(g, function(x) {
    bits <- c((x - 1) %/% 4, ((x - 1) %/% 2) %% 2, (x - 1) %% 2)
    paste0("PC", seq_len(N_PC), ifelse(bits == 1, "+", "-"), collapse = " ")
  }, character(1))
}

pca_scores <- function(feature_csv, keep_ids) {
  raw <- read.csv(feature_csv, check.names = FALSE)
  raw <- raw[raw[[1]] %in% keep_ids, , drop = FALSE]
  X <- as.matrix(raw[, -1, drop = FALSE])
  X <- X[, apply(X, 2, function(v) sd(v, na.rm = TRUE) > 0), drop = FALSE]
  if (anyNA(X)) stop(sprintf("%s contains missing values", feature_csv))
  pca <- prcomp(X, center = TRUE, scale. = TRUE)
  rot <- pca$rotation[, seq_len(N_PC), drop = FALSE]
  flip <- sign(apply(rot, 2, function(v) v[which.max(abs(v))]))
  scores <- sweep(pca$x[, seq_len(N_PC), drop = FALSE], 2, flip, `*`)
  data.frame(BDSPPatientID = raw[[1]], scores, row.names = NULL, check.names = FALSE)
}

# high = 1, low = 0, NA inside the band; the median split puts ties at the median in low
split_pc <- function(sc, pct) {
  cuts <- quantile(sc, c(pct[["low"]], pct[["high"]]), names = FALSE)
  if (pct[["low"]] == pct[["high"]]) return(list(tier = as.integer(sc > cuts[2]), cuts = cuts))
  list(tier = ifelse(sc > cuts[2], 1L, ifelse(sc < cuts[1], 0L, NA_integer_)), cuts = cuts)
}

# --------------------------------------------------------------------------------------
# Competing-risks helpers
# --------------------------------------------------------------------------------------
make_status <- function(event) {
  s <- STATUS_LEVELS[event + 1]
  factor(s, levels = STATUS_LEVELS[STATUS_LEVELS == "censored" | STATUS_LEVELS %in% s])
}

gray_test <- function(fit, outcome_name) {
  g <- glance(fit)
  out_cols <- grep("^outcome_", names(g), value = TRUE)
  hit <- out_cols[vapply(out_cols, function(cc) identical(as.character(g[[cc]]), outcome_name), logical(1))]
  if (length(hit) != 1) stop(sprintf("no Gray's test found for outcome '%s'", outcome_name))
  k <- sub("^outcome_", "", hit)
  c(statistic = g[[paste0("statistic_", k)]], df = g[[paste0("df_", k)]], p.value = g[[paste0("p.value_", k)]])
}

safe_gray <- function(d, outcome_name, rhs) {
  d$status <- make_status(d$Event)
  tryCatch(gray_test(cuminc(as.formula(paste("Surv(TimeToEvent, status) ~", rhs)), data = d), outcome_name),
           error = function(e) c(statistic = NA, df = NA, p.value = NA))
}

# Fine-Gray model; returns the fit or an error condition
fg <- function(d, outcome_name, terms) {
  d$status <- make_status(d$Event)
  f <- as.formula(paste("Surv(TimeToEvent, status) ~", paste(terms, collapse = " + ")))
  tryCatch(suppressWarnings(crr(f, data = d, failcode = outcome_name)), error = function(e) e)
}

# sHR row for one term, from the unrounded cmprsk coefficients (tidy() rounds p-values)
fg_term <- function(fit, term) {
  if (inherits(fit, "error")) return(data.frame(shr = NA, conf.low = NA, conf.high = NA, p_value = NA, note = conditionMessage(fit)))
  i <- match(term, names(fit$cmprsk$coef)); b <- fit$cmprsk$coef[[i]]; se <- sqrt(fit$cmprsk$var[i, i])
  data.frame(shr = exp(b), conf.low = exp(b - qnorm(0.975) * se), conf.high = exp(b + qnorm(0.975) * se),
             p_value = 2 * pnorm(-abs(b / se)), note = NA_character_)
}

# A group with zero primary events has no finite sHR (monotone likelihood): the model
# "converges" to a huge sHR with a spurious tiny p. Such fits are not run.
zero_event_fit <- function(d, code, by) {
  simpleError(sprintf("not estimable: zero events in %s", paste(names(which(tapply(d$Event == code, by, sum) == 0)), collapse = ", ")))
}
has_zero_events <- function(d, code, by) any(tapply(d$Event == code, by, sum) == 0)

# Wald test that all coefficients whose names start with `prefix` are 0
fg_wald <- function(fit, prefix) {
  if (inherits(fit, "error")) return(c(statistic = NA, df = NA, p.value = NA))
  b <- fit$cmprsk$coef; V <- fit$cmprsk$var
  idx <- which(startsWith(names(b), prefix))
  stat <- as.numeric(t(b[idx]) %*% solve(V[idx, idx, drop = FALSE]) %*% b[idx])
  c(statistic = stat, df = length(idx), p.value = pchisq(stat, length(idx), lower.tail = FALSE))
}

n_ev <- function(d, code) sum(d$Event == code)

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
outcome <- read.csv(OUTCOME_CSV)
outcome <- outcome[outcome$Event %in% 0:2 & !is.na(outcome$TimeToEvent) & outcome$TimeToEvent >= 0,
                   c("BDSPPatientID", "Event", "TimeToEvent")]
if (anyDuplicated(outcome$BDSPPatientID)) stop("outcome_cvd.csv has duplicate BDSPPatientID rows")

cov <- read.csv(COVARIATES_CSV)
if (anyDuplicated(cov$BDSPPatientID)) stop("covariates.csv has duplicate BDSPPatientID rows")
cov <- cov[!is.na(cov$Age) & cov$Sex %in% c("Female", "Male"), ]
cov <- data.frame(BDSPPatientID = cov$BDSPPatientID, age = cov$Age, age10 = cov$Age / 10,
                  sex = factor(cov$Sex, levels = c("Female", "Male")))   # female = reference
outcome <- inner_join(outcome, cov, by = "BDSPPatientID")
cat(sprintf("outcome + covariates: %d subjects (censored %d, CVD %d, death %d)\n",
            nrow(outcome), n_ev(outcome, 0), n_ev(outcome, 1), n_ev(outcome, 2)))

# --------------------------------------------------------------------------------------
# One apnea type x split x outcome
# --------------------------------------------------------------------------------------
analyze <- function(t, scores, split_name, pct, out_name) {
  comp_name <- setdiff(OUTCOMES, out_name)
  code <- match(out_name, STATUS_LEVELS) - 1
  out_dir <- file.path(OUT_ROOT, out_name, split_name, t)
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

  sp <- lapply(paste0("PC", seq_len(N_PC)), function(pc) split_pc(scores[[pc]], pct))
  tiers <- sapply(sp, `[[`, "tier"); colnames(tiers) <- paste0("PC", seq_len(N_PC), "_high")
  write.csv(data.frame(pc = paste0("PC", seq_len(N_PC)), low_pct = pct[["low"]], high_pct = pct[["high"]],
                       low_cut = sapply(sp, function(s) s$cuts[1]), high_cut = sapply(sp, function(s) s$cuts[2])),
            file.path(out_dir, "percentile_cutpoints.csv"), row.names = FALSE)

  in_oct <- complete.cases(tiers)
  assign <- data.frame(scores, tiers, check.names = FALSE)
  assign$group <- ifelse(in_oct, 1L + 4L * tiers[, 1] + 2L * tiers[, 2] + tiers[, 3], NA_integer_)
  assign$octant <- ifelse(in_oct, octant_label(pmax(assign$group, 1L, na.rm = TRUE)), NA)
  write.csv(assign, file.path(out_dir, "octant_assignments.csv"), row.names = FALSE)

  base <- inner_join(outcome, assign, by = "BDSPPatientID")
  dat <- base[!is.na(base$group), ]
  groups <- sort(unique(dat$group))
  dat$group <- factor(dat$group, levels = groups)

  # ---- global ----
  gr <- safe_gray(dat, out_name, "group")
  fit_glob <- if (has_zero_events(dat, code, dat$group)) zero_event_fit(dat, code, dat$group) else fg(dat, out_name, c("group", COVARS))
  wa <- fg_wald(fit_glob, "group")
  global <- data.frame(apnea_type = t, outcome = out_name, split = split_name, n = nrow(dat),
                       n_event = n_ev(dat, code), n_competing = n_ev(dat, 3 - code), n_groups = length(groups),
                       gray_stat = gr[["statistic"]], gray_df = gr[["df"]], gray_p = gr[["p.value"]],
                       adj_wald_stat = wa[["statistic"]], adj_wald_df = wa[["df"]], adj_wald_p = wa[["p.value"]],
                       note = if (inherits(fit_glob, "error")) conditionMessage(fit_glob) else NA_character_)
  write.csv(global, file.path(out_dir, "global_tests.csv"), row.names = FALSE)

  # ---- pairwise ----
  pairs <- combn(groups, 2)
  cmp <- bind_rows(lapply(seq_len(ncol(pairs)), function(i) {
    g1 <- pairs[1, i]; g2 <- pairs[2, i]
    d2 <- dat[dat$group %in% c(g1, g2), ]
    d2$group <- factor(d2$group, levels = c(g1, g2))
    d2$pair_g2 <- as.integer(d2$group == g2)
    r <- safe_gray(d2, out_name, "group")
    a <- fg_term(if (has_zero_events(d2, code, d2$group)) zero_event_fit(d2, code, d2$group)
                 else fg(d2, out_name, c("pair_g2", COVARS)), "pair_g2")
    data.frame(apnea_type = t, outcome = out_name, split = split_name,
               group1 = g1, octant1 = octant_label(g1), n1 = sum(d2$group == g1), event1 = n_ev(d2[d2$group == g1, ], code),
               group2 = g2, octant2 = octant_label(g2), n2 = sum(d2$group == g2), event2 = n_ev(d2[d2$group == g2, ], code),
               gray_stat = r[["statistic"]], gray_p = r[["p.value"]],
               adj_shr_g2_vs_g1 = a$shr, adj_conf.low = a$conf.low, adj_conf.high = a$conf.high, adj_p = a$p_value,
               note = a$note)
  }))
  n_cmp <- nrow(cmp)   # failed tests still count toward the family size
  cmp$gray_p_holm <- p.adjust(cmp$gray_p, "holm", n = n_cmp)
  cmp$gray_p_bh   <- p.adjust(cmp$gray_p, "BH",   n = n_cmp)
  cmp$adj_p_holm  <- p.adjust(cmp$adj_p,  "holm", n = n_cmp)
  cmp$adj_p_bh    <- p.adjust(cmp$adj_p,  "BH",   n = n_cmp)
  write.csv(cmp, file.path(out_dir, "pairwise_comparisons.csv"), row.names = FALSE)

  # ---- per PC: high vs low ----
  pcs <- bind_rows(lapply(seq_len(N_PC), function(k) {
    col <- paste0("PC", k, "_high")
    d <- base[!is.na(base[[col]]), ]
    d$pc_high <- d[[col]]
    d$tier <- factor(ifelse(d$pc_high == 1, "high", "low"), levels = c("low", "high"))
    r <- safe_gray(d, out_name, "tier")
    u <- fg_term(fg(d, out_name, "pc_high"), "pc_high")
    a <- fg_term(fg(d, out_name, c("pc_high", COVARS)), "pc_high")
    if (has_zero_events(d, code, d$tier)) u <- a <- fg_term(zero_event_fit(d, code, d$tier), "pc_high")
    data.frame(apnea_type = t, outcome = out_name, split = split_name, pc = paste0("PC", k),
               n_low = sum(d$pc_high == 0), event_low = n_ev(d[d$pc_high == 0, ], code),
               n_high = sum(d$pc_high == 1), event_high = n_ev(d[d$pc_high == 1, ], code),
               gray_stat = r[["statistic"]], gray_p = r[["p.value"]],
               unadj_shr = u$shr, unadj_conf.low = u$conf.low, unadj_conf.high = u$conf.high, unadj_p = u$p_value,
               adj_shr = a$shr, adj_conf.low = a$conf.low, adj_conf.high = a$conf.high, adj_p = a$p_value,
               note = a$note)
  }))
  pcs$gray_p_holm <- p.adjust(pcs$gray_p, "holm")
  pcs$adj_p_holm  <- p.adjust(pcs$adj_p, "holm")
  write.csv(pcs, file.path(out_dir, "pc_high_vs_low.csv"), row.names = FALSE)

  # ---- plot (unadjusted CIF by octant) ----
  dat$status <- make_status(dat$Event)
  p <- ggcuminc(cuminc(Surv(TimeToEvent, status) ~ group, data = dat), outcome = out_name) +
    scale_color_manual(values = GROUP_COLORS[as.integer(groups)],
                       labels = sprintf("%s (%s)", groups, octant_label(groups))) +
    labs(title = sprintf("%s - %s by octant [%s split]", t, out_name, split_name),
         subtitle = sprintf("Gray's p = %.3g; age/sex-adjusted Fine-Gray Wald p = %.3g (%s competing)",
                            gr[["p.value"]], wa[["p.value"]], comp_name),
         x = "Years since PSG", y = sprintf("Cumulative incidence of %s", out_name), color = "Group") +
    theme_ggsurvfit_default() +
    theme(plot.title = element_text(face = "bold"), panel.grid.minor = element_blank(), legend.position = "right")
  ggsave(file.path(out_dir, "CIF_all_groups.png"), p, width = 9, height = 6, dpi = 300, bg = "white")

  cat(sprintf("  %-6s %-6s n=%4d ev=%3d | global Gray p=%.3g, adj Wald p=%.3g | pairs Gray p<.05: %2d (Holm %d) | adj p<.05: %2d (Holm %d)\n",
              out_name, split_name, nrow(dat), n_ev(dat, code), gr[["p.value"]], wa[["p.value"]],
              sum(cmp$gray_p < ALPHA, na.rm = TRUE), sum(cmp$gray_p_holm < ALPHA, na.rm = TRUE),
              sum(cmp$adj_p < ALPHA, na.rm = TRUE), sum(cmp$adj_p_holm < ALPHA, na.rm = TRUE)))
  list(global = global, cmp = cmp, pcs = pcs)
}

# --------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------
res <- list()
for (t in APNEA_TYPES) {
  cat(sprintf("\n==== %s ====\n", t))
  ms <- read.csv(file.path(MEANSHIFT_DIR, paste0(t, ".csv")))
  ms_labels <- read.csv(file.path(MEANSHIFT_DIR, paste0(t, "_labels.csv")))
  majority <- ms_labels$cluster[ms_labels$label == MAJORITY_LABEL]
  if (length(majority) != 1) stop(sprintf("%s: expected one '%s' cluster", t, MAJORITY_LABEL))
  scores <- pca_scores(file.path(FEATURE_DIR, paste0(t, ".csv")), ms$BDSPPatientID[ms$cluster == majority])
  for (o in OUTCOMES) for (s in names(SPLITS)) res[[length(res) + 1]] <- analyze(t, scores, s, SPLITS[[s]], o)
}

write.csv(bind_rows(lapply(res, `[[`, "global")), file.path(OUT_ROOT, "summary_global_tests.csv"), row.names = FALSE)
write.csv(bind_rows(lapply(res, `[[`, "cmp")),    file.path(OUT_ROOT, "summary_pairwise_comparisons.csv"), row.names = FALSE)
write.csv(bind_rows(lapply(res, `[[`, "pcs")),    file.path(OUT_ROOT, "summary_pc_high_vs_low.csv"), row.names = FALSE)
cat(sprintf("\nwrote %s\n", OUT_ROOT))
