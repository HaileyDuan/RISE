#!/usr/bin/env Rscript
# analyze_cvd_outcomes_covariates.R
# =================================
# Same analysis as analyze_cvd_outcomes.R, except that age and sex for the adjusted
# Fine-Gray models come from covariates.csv (all subjects) instead of
# subject_demographics.csv (batch 3 only), and outputs go to cvd_outcomes_covariates/.
# Everything else (phenotyping, octants, Gray's tests, sensitivity analyses) is unchanged,
# so those outputs should reproduce cvd_outcomes/ exactly.
#
# CVD outcomes by PCA 3-PC octant phenotype, with death as a competing risk.
#
# Phenotyping (per apnea type: central_apnea, obstructive_apnea, hypopnea)
# -------------------------------------------------------------------------
# Input is the subject x predictor add-one deviance-explained matrix that
# datarunningforproject/clustering_analysis.py builds and saves for each type
# (cleaned, winsorized 1/99 pct, RobustScaler) in
# datarunningforproject/outputs/pvclust_input/<type>.csv.
# PCA is fit on the correlation scale (center + unit variance): without the
# extra scaling RxSupine (variance ~15 in central_apnea vs median ~0.8) would
# dominate PC1. Each subject is assigned to one of 8 octants by the signs of
# its PC1-PC3 scores:
#     group = 1 + 4*(PC1 > 0) + 2*(PC2 > 0) + (PC3 > 0)
# so group 1 = (PC1-, PC2-, PC3-) ... group 8 = (PC1+, PC2+, PC3+).
# PC signs are arbitrary, so each PC is oriented so its largest-|loading|
# predictor loads positively -- this makes the group IDs reproducible.
# Only the MeanShift majority cluster ("Mixed / low-signal") is phenotyped:
# MeanShift + PCA (datarunningforproject/umap_supervised_meanshift_pca.py) finds one
# large population-typical cluster plus small satellite clusters with extreme,
# history-dominated profiles; the satellites are excluded so they cannot pull the
# PCs toward themselves. The PCA uses every majority-cluster subject (phenotypes are
# defined without looking at outcomes); subjects are then linked to outcome_cvd.csv.
#
# Outcome analysis
# ----------------
# outcome_cvd.csv: Event 0 = censored, 1 = CVD (primary), 2 = death (competing
# risk); TimeToEvent in years.
#  * Per group: Aalen-Johansen cumulative incidence (tidycmprsk::cuminc) of CVD
#    and of death, plotted with 95% CI and a risk table, on axes shared across
#    the 8 groups of a type so the panels are directly comparable.
#  * Global Gray's test across all 8 groups (CVD CIF).
#  * Gray's test for each of the choose(8, 2) = 28 group pairs (CVD CIF).
#
# Sensitivity analyses
# --------------------
# Age/sex adjustment: Fine-Gray subdistribution hazard models (tidycmprsk::crr) of CVD
# with death as the competing risk, one PC at a time, adjusted for age and sex. Age and
# sex are available only for subject_demographics.csv (batch 3, n = 273), so these
# models use that subset; the unadjusted model on the same subset is reported alongside.
#
# Contrast octants: the same 8 groups, but each PC is split into high (> 60th
# percentile) and low (< 40th percentile), and subjects inside the 40th-60th band on
# any PC are left out, so the groups differ more sharply along each axis.
#
# For each of PC1-PC3, subjects with a score above the 60th percentile are compared
# with those below the 40th percentile (middle 20% left out) using Gray's test on the
# CVD CIF -- a dose-response check that does not depend on the sign cut at 0 used for
# the octants. Holm correction across the 3 PCs within each apnea type.
#
# Multiple comparisons
# --------------------
# 28 pairwise tests at alpha = 0.05 would give ~76% chance of at least one false
# positive if no groups truly differed (1 - 0.95^28), so the pairwise p-values
# are adjusted, within each apnea type (each type is its own phenotyping and its
# own family of hypotheses):
#  * p_holm (primary): Holm step-down, controls the family-wise error rate,
#    valid under any dependence between tests (the pairwise tests share groups,
#    so they are dependent) and uniformly more powerful than Bonferroni.
#  * p_bh (secondary/exploratory): Benjamini-Hochberg false discovery rate.
# The global 8-group test is reported as well; pairwise differences are best
# interpreted only when the global test is significant (gatekeeping).
# If any pairwise test fails to run, the adjustment still counts it as one of
# the 28 comparisons (conservative).
#
# Outputs (cvd_outcomes/<type>/):
#   CIF_cvd_group<ID>.png            CIF of CVD (solid) and death (dashed), one per group
#   CIF_cvd_all_groups.png           CVD CIF of all 8 groups overlaid
#   CIF_cvd_group_comparisons.csv    pairwise Gray's tests + Holm / BH adjustment
#   CIF_cvd_global_test.csv          8-group Gray's test (CVD and death)
#   CIF_cvd_group_estimates.csv      CIF (95% CI) at 5 and 10 years per group
#   octant_assignments.csv           BDSPPatientID, PC1-PC3 scores, group (majority cluster only)
#   excluded_meanshift_satellites.csv  subjects left out (MeanShift satellite clusters)
#   pca_loadings.csv                 PC1-PC3 loadings + variance explained
#   CIF_cvd_PC<k>_high_vs_low.png    sensitivity: CVD CIF, PC<k> score > 60th vs < 40th percentile
#   CIF_cvd_pc_percentile_comparisons.csv  sensitivity: Gray's test per PC (+ Holm across the 3 PCs)
#   CVD_finegray_age_sex_adjusted.csv  Fine-Gray sHR per PC (per SD; high vs low), unadjusted and
#                                    adjusted for age + sex (demographics subset only)
#   contrast_octants/                sensitivity: the same octant outputs, using only subjects outside the
#                                    40th-60th percentile band on all 3 PCs (+ percentile_cutpoints.csv)
#
# Usage (from the project folder):
#   Rscript analyze_cvd_outcomes.R [project_dir]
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
FEATURE_DIR    <- file.path(project_dir, "datarunningforproject", "outputs", "pvclust_input")
MEANSHIFT_DIR  <- file.path(project_dir, "datarunningforproject", "outputs", "cluster_assignments_meanshift_pca")
MAJORITY_LABEL <- "Mixed / low-signal"   # MeanShift's majority cluster label
OUT_ROOT       <- file.path(project_dir, "cvd_outcomes_covariates")
APNEA_TYPES    <- c("central_apnea", "obstructive_apnea", "hypopnea")
N_PC           <- 3
N_GROUPS       <- 2^N_PC
LANDMARK_YEARS <- c(5, 10)
ALPHA          <- 0.05
PCT_LOW        <- 0.40   # sensitivity analysis: low  = PC score below this percentile
PCT_HIGH       <- 0.60   # sensitivity analysis: high = PC score above this percentile
DEMOGRAPHICS_CSV <- file.path(project_dir, "covariates.csv")   # Age, Sex for all subjects
STATUS_LEVELS  <- c("censored", "CVD", "death")   # first level = censoring (tidycmprsk convention)

# categorical slots 1-8, fixed order (validated default palette)
GROUP_COLORS <- c("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                  "#e87ba4", "#008300", "#6250d6", "#e34948")

# --------------------------------------------------------------------------------------
# Phenotyping
# --------------------------------------------------------------------------------------
octant_label <- function(g) {
  vapply(g, function(x) {
    bits <- c((x - 1) %/% 4, ((x - 1) %/% 2) %% 2, (x - 1) %% 2)
    paste0("PC", seq_len(N_PC), ifelse(bits == 1, "+", "-"), collapse = " ")
  }, character(1))
}

octant_groups <- function(feature_csv, keep_ids = NULL) {
  raw <- read.csv(feature_csv, check.names = FALSE)
  if (!is.null(keep_ids)) raw <- raw[raw[[1]] %in% keep_ids, , drop = FALSE]
  ids <- raw[[1]]
  X <- as.matrix(raw[, -1, drop = FALSE])
  keep <- apply(X, 2, function(v) sd(v, na.rm = TRUE) > 0)
  if (any(!keep)) cat(sprintf("  dropping zero-variance predictors: %s\n",
                              paste(colnames(X)[!keep], collapse = ", ")))
  X <- X[, keep, drop = FALSE]
  if (anyNA(X)) stop(sprintf("%s contains missing values", feature_csv))

  pca <- prcomp(X, center = TRUE, scale. = TRUE)
  rot <- pca$rotation[, seq_len(N_PC), drop = FALSE]
  flip <- sign(apply(rot, 2, function(v) v[which.max(abs(v))]))
  rot <- sweep(rot, 2, flip, `*`)
  scores <- sweep(pca$x[, seq_len(N_PC), drop = FALSE], 2, flip, `*`)

  pos <- scores > 0
  group <- 1L + 4L * pos[, 1] + 2L * pos[, 2] + 1L * pos[, 3]

  var_exp <- pca$sdev^2 / sum(pca$sdev^2)
  loadings <- data.frame(predictor = rownames(rot), rot, row.names = NULL, check.names = FALSE)
  loadings <- rbind(
    loadings,
    data.frame(predictor = "variance_explained",
               t(setNames(var_exp[seq_len(N_PC)], colnames(rot))), check.names = FALSE)
  )

  assign <- data.frame(BDSPPatientID = ids, scores, group = group,
                       octant = octant_label(group), row.names = NULL, check.names = FALSE)
  list(assign = assign, loadings = loadings, var_exp = var_exp[seq_len(N_PC)])
}

# --------------------------------------------------------------------------------------
# Competing-risks helpers
# --------------------------------------------------------------------------------------
# Status factor with censoring first; unobserved event types are dropped so
# cuminc() never sees an empty outcome level.
make_status <- function(event) {
  s <- STATUS_LEVELS[event + 1]
  factor(s, levels = STATUS_LEVELS[STATUS_LEVELS == "censored" | STATUS_LEVELS %in% s])
}

# Gray's test statistic / df / p for one outcome from a stratified tidycuminc fit
gray_test <- function(fit, outcome_name = "CVD") {
  g <- glance(fit)
  out_cols <- grep("^outcome_", names(g), value = TRUE)
  hit <- out_cols[vapply(out_cols, function(cc) identical(as.character(g[[cc]]), outcome_name), logical(1))]
  if (length(hit) == 1) {
    k <- sub("^outcome_", "", hit)
    return(c(statistic = g[[paste0("statistic_", k)]],
             df        = g[[paste0("df_", k)]],
             p.value   = g[[paste0("p.value_", k)]]))
  }
  # fallback: cmprsk's own Tests matrix (rows = failure codes 1, 2, ...)
  tests <- fit$cmprsk$Tests
  row <- match(outcome_name, setdiff(levels(fit$data[[all.vars(fit$formula)[2]]]), "censored"))
  if (is.null(tests) || is.na(row)) stop(sprintf("no Gray's test found for outcome '%s'", outcome_name))
  c(statistic = tests[row, "stat"], df = tests[row, "df"], p.value = tests[row, "pv"])
}

count_events <- function(d) {
  c(n = nrow(d), n_cvd = sum(d$Event == 1), n_death = sum(d$Event == 2), n_censored = sum(d$Event == 0))
}

# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
plot_group_cif <- function(fit, outcomes, title, subtitle, xmax, ymax, x_breaks) {
  outcome_colors <- c(CVD = GROUP_COLORS[1], death = GROUP_COLORS[2])
  outcome_labels <- c(CVD = "CVD", death = "Death (competing)")
  ggcuminc(fit, outcome = outcomes, linetype_aes = TRUE) +
    aes(color = outcome, fill = outcome) +
    add_confidence_interval() +
    add_risktable(risktable_stats = c("n.risk", "cum.event"),
                  stats_label = c("At risk", "CVD or death")) +
    scale_color_manual(values = outcome_colors, labels = outcome_labels) +
    scale_fill_manual(values = outcome_colors, labels = outcome_labels) +
    scale_linetype_manual(values = c(CVD = "solid", death = "dashed"), labels = outcome_labels) +
    scale_x_continuous(breaks = x_breaks) +
    coord_cartesian(xlim = c(0, xmax), ylim = c(0, ymax)) +
    labs(title = title, subtitle = subtitle, x = "Years since PSG",
         y = "Cumulative incidence", color = NULL, fill = NULL, linetype = NULL) +
    theme_ggsurvfit_default() +
    theme(plot.title = element_text(face = "bold"),
          panel.grid.minor = element_blank(),
          legend.position = "top")
}

save_plot <- function(p, path, width = 7, height = 6) {
  ggsave(path, ggsurvfit_build(p), width = width, height = height, dpi = 300, bg = "white")
}

# --------------------------------------------------------------------------------------
# Per apnea type
# --------------------------------------------------------------------------------------
outcome <- read.csv(OUTCOME_CSV)
stopifnot(all(c("BDSPPatientID", "Event", "TimeToEvent") %in% names(outcome)))
bad <- !(outcome$Event %in% 0:2) | is.na(outcome$TimeToEvent) | outcome$TimeToEvent < 0
if (any(bad)) {
  warning(sprintf("dropping %d outcome rows with invalid Event/TimeToEvent", sum(bad)))
  outcome <- outcome[!bad, ]
}
if (anyDuplicated(outcome$BDSPPatientID)) stop("outcome_cvd.csv has duplicate BDSPPatientID rows")
cat(sprintf("outcome_cvd.csv: %d subjects (censored %d, CVD %d, death %d)\n",
            nrow(outcome), sum(outcome$Event == 0), sum(outcome$Event == 1), sum(outcome$Event == 2)))

# ---- demographics (age, sex) for the adjusted models ----
demo <- read.csv(DEMOGRAPHICS_CSV)
if (anyDuplicated(demo$BDSPPatientID)) stop("covariates.csv has duplicate BDSPPatientID rows")
demo$age <- demo$Age
demo$sex <- factor(c(Female = "F", Male = "M")[demo$Sex], levels = c("F", "M"))   # female = reference
demo <- demo[!is.na(demo$BDSPPatientID) & !is.na(demo$age) & !is.na(demo$sex), c("BDSPPatientID", "age", "sex")]
cat(sprintf("demographics: %d subjects with age and sex\n", nrow(demo)))

# Octant CIF analysis for one grouping: per-group CIF plots, all-groups overlay, landmark
# estimates, global + pairwise Gray's tests (Holm/BH). `assign` needs BDSPPatientID, group
# (1-8) and octant; results go to out_dir. Returns the shared plot axes.
analyze_octants <- function(assign, t, out_dir, tag = "", tag_log = "") {
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
  # ---- link to outcomes ----
  dat <- inner_join(outcome, assign[, c("BDSPPatientID", "group", "octant")], by = "BDSPPatientID")
  cat(sprintf("  %slinked to outcomes: %d of %d grouped subjects (%d without outcome data)\n",
              tag_log, nrow(dat), nrow(assign), nrow(assign) - nrow(dat)))
  groups <- sort(unique(dat$group))
  if (length(groups) < N_GROUPS) {
    warning(sprintf("%s: only %d of %d octants have linked subjects", t, length(groups), N_GROUPS))
  }
  dat$group <- factor(dat$group, levels = groups)
  dat$status <- make_status(dat$Event)

  # ---- per-group CIFs ----
  fits <- lapply(groups, function(g) {
    d <- dat[dat$group == g, ]
    d$status <- make_status(d$Event)
    cuminc(Surv(TimeToEvent, status) ~ 1, data = d)
  })
  names(fits) <- groups

  # shared axes so the 8 panels are directly comparable
  all_tidy <- bind_rows(lapply(fits, tidy), .id = "group")
  ymax <- min(1, ceiling(max(all_tidy$conf.high, na.rm = TRUE) * 20) / 20)
  xmax <- max(dat$TimeToEvent)
  x_breaks <- seq(0, floor(xmax), by = if (xmax > 8) 2 else 1)   # no break past follow-up (clips risk table)

  for (g in groups) {
    d <- dat[dat$group == g, ]
    ev <- count_events(d)
    outcomes <- intersect(c("CVD", "death"), levels(make_status(d$Event)))
    p <- plot_group_cif(
      fits[[as.character(g)]], outcomes,
      title = sprintf("%s%s - group %s (%s)", t, tag, g, octant_label(g)),
      subtitle = sprintf("n = %d; CVD = %d; death = %d; censored = %d",
                         ev["n"], ev["n_cvd"], ev["n_death"], ev["n_censored"]),
      xmax = xmax, ymax = ymax, x_breaks = x_breaks
    )
    save_plot(p, file.path(out_dir, sprintf("CIF_cvd_group%s.png", g)))
  }

  # ---- all groups overlaid (CVD only) ----
  fit_all <- cuminc(Surv(TimeToEvent, status) ~ group, data = dat)
  p_all <- ggcuminc(fit_all, outcome = "CVD") +
    # strata follow the factor levels of `group`, so colors stay tied to group IDs
    scale_color_manual(values = GROUP_COLORS[as.integer(groups)],
                       labels = sprintf("%s (%s)", groups, octant_label(groups))) +
    scale_x_continuous(breaks = x_breaks) +
    coord_cartesian(xlim = c(0, xmax)) +
    labs(title = sprintf("%s%s - CVD cumulative incidence by octant", t, tag),
         x = "Years since PSG", y = "Cumulative incidence of CVD", color = "Group") +
    theme_ggsurvfit_default() +
    theme(plot.title = element_text(face = "bold"), panel.grid.minor = element_blank(),
          legend.position = "right")
  save_plot(p_all, file.path(out_dir, "CIF_cvd_all_groups.png"), width = 9, height = 6)

  # ---- CIF estimates at landmark times ----
  est <- bind_rows(lapply(groups, function(g) {
    tidy(fits[[as.character(g)]], times = LANDMARK_YEARS) |>
      transmute(apnea_type = t, group = g, octant = octant_label(g), outcome, time,
                cif = estimate, conf.low, conf.high, n.risk)
  }))
  write.csv(est, file.path(out_dir, "CIF_cvd_group_estimates.csv"), row.names = FALSE)

  # ---- global Gray's test ----
  global <- bind_rows(lapply(c("CVD", "death"), function(o) {
    r <- tryCatch(gray_test(fit_all, o), error = function(e) c(statistic = NA, df = NA, p.value = NA))
    data.frame(apnea_type = t, outcome = o, n_groups = length(groups),
               statistic = r[["statistic"]], df = r[["df"]], p_value = r[["p.value"]])
  }))
  write.csv(global, file.path(out_dir, "CIF_cvd_global_test.csv"), row.names = FALSE)
  cvd_global_p <- global$p_value[global$outcome == "CVD"]
  cat(sprintf("  %sglobal Gray's test (CVD, %d groups): chi2 = %.2f, df = %g, p = %.3g\n",
              tag_log, length(groups), global$statistic[1], global$df[1], cvd_global_p))

  # ---- pairwise Gray's tests ----
  pairs <- combn(groups, 2)
  cmp <- bind_rows(lapply(seq_len(ncol(pairs)), function(i) {
    g1 <- pairs[1, i]; g2 <- pairs[2, i]
    d2 <- dat[dat$group %in% c(g1, g2), ]
    d2$group <- factor(d2$group, levels = c(g1, g2))
    d2$status <- make_status(d2$Event)
    e1 <- count_events(d2[d2$group == g1, ]); e2 <- count_events(d2[d2$group == g2, ])
    note <- NA_character_
    r <- tryCatch(
      gray_test(cuminc(Surv(TimeToEvent, status) ~ group, data = d2), "CVD"),
      error = function(e) { note <<- conditionMessage(e); c(statistic = NA, df = NA, p.value = NA) }
    )
    data.frame(apnea_type = t,
               group1 = g1, octant1 = octant_label(g1), n1 = e1[["n"]], cvd1 = e1[["n_cvd"]], death1 = e1[["n_death"]],
               group2 = g2, octant2 = octant_label(g2), n2 = e2[["n"]], cvd2 = e2[["n_cvd"]], death2 = e2[["n_death"]],
               gray_statistic = r[["statistic"]], df = r[["df"]], p_value = r[["p.value"]], note = note)
  }))
  n_cmp <- nrow(cmp)   # failed tests still count toward the family size
  cmp$p_holm <- p.adjust(cmp$p_value, method = "holm", n = n_cmp)
  cmp$p_bh   <- p.adjust(cmp$p_value, method = "BH",   n = n_cmp)
  cmp$significant_holm <- !is.na(cmp$p_holm) & cmp$p_holm < ALPHA
  cmp$global_p_cvd <- cvd_global_p
  write.csv(cmp, file.path(out_dir, "CIF_cvd_group_comparisons.csv"), row.names = FALSE)

  cat(sprintf("  %spairwise: %d tests; unadjusted p < %.2f: %d; Holm p < %.2f: %d; BH q < %.2f: %d\n",
              tag_log, n_cmp, ALPHA, sum(cmp$p_value < ALPHA, na.rm = TRUE), ALPHA, sum(cmp$significant_holm),
              ALPHA, sum(cmp$p_bh < ALPHA, na.rm = TRUE)))
  if (any(!is.na(cmp$note))) cat(sprintf("  %d pairwise tests failed (see 'note' column)\n", sum(!is.na(cmp$note))))
  list(xmax = xmax, ymax = ymax, x_breaks = x_breaks, cmp = cmp)
}

run_type <- function(t) {
  cat(sprintf("\n==== %s ====\n", t))
  out_dir <- file.path(OUT_ROOT, t)
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

  # ---- phenotyping ----
  # ---- MeanShift majority cluster (satellite clusters excluded) ----
  ms <- read.csv(file.path(MEANSHIFT_DIR, paste0(t, ".csv")))
  ms_labels <- read.csv(file.path(MEANSHIFT_DIR, paste0(t, "_labels.csv")))
  majority <- ms_labels$cluster[ms_labels$label == MAJORITY_LABEL]
  if (length(majority) != 1) stop(sprintf("%s: expected one '%s' cluster", t, MAJORITY_LABEL))
  blob_ids <- ms$BDSPPatientID[ms$cluster == majority]
  cat(sprintf("  MeanShift: keeping majority cluster (%d subjects); excluding %d satellite-cluster subjects\n",
              length(blob_ids), nrow(ms) - length(blob_ids)))
  write.csv(data.frame(BDSPPatientID = ms$BDSPPatientID[ms$cluster != majority],
                       meanshift_cluster = ms$cluster[ms$cluster != majority]),
            file.path(out_dir, "excluded_meanshift_satellites.csv"), row.names = FALSE)

  ph <- octant_groups(file.path(FEATURE_DIR, paste0(t, ".csv")), keep_ids = blob_ids)
  if (nrow(ph$assign) != length(blob_ids)) stop(sprintf("%s: feature matrix and MeanShift IDs disagree", t))
  cat(sprintf("  PCA: %d subjects; PC1-PC3 explain %.1f%% / %.1f%% / %.1f%% (total %.1f%%)\n",
              nrow(ph$assign), 100 * ph$var_exp[1], 100 * ph$var_exp[2], 100 * ph$var_exp[3],
              100 * sum(ph$var_exp)))
  write.csv(ph$assign, file.path(out_dir, "octant_assignments.csv"), row.names = FALSE)
  write.csv(ph$loadings, file.path(out_dir, "pca_loadings.csv"), row.names = FALSE)

  # ---- main octants: sign of PC1-PC3 ----
  ax <- analyze_octants(ph$assign, t, out_dir)
  xmax <- ax$xmax; ymax <- ax$ymax; x_breaks <- ax$x_breaks

  # ---- sensitivity: contrast octants (every PC > 60th or < 40th percentile) ----
  # Same 8 groups, but a subject is grouped only when it is outside the 40th-60th
  # percentile band on all three PCs, which sharpens the contrast along each axis.
  # Cut points are computed over all phenotyped subjects, before linking to outcomes.
  cuts <- sapply(paste0("PC", seq_len(N_PC)), function(pc) quantile(ph$assign[[pc]], c(PCT_LOW, PCT_HIGH), names = FALSE))
  in_tails <- Reduce(`&`, lapply(seq_len(N_PC), function(k) {
    sc <- ph$assign[[paste0("PC", k)]]; sc < cuts[1, k] | sc > cuts[2, k]
  }))
  ct <- ph$assign[in_tails, ]
  ct_dir <- file.path(out_dir, "contrast_octants")
  if (!dir.exists(ct_dir)) dir.create(ct_dir, recursive = TRUE)
  write.csv(ct, file.path(ct_dir, "octant_assignments.csv"), row.names = FALSE)
  write.csv(data.frame(pc = colnames(cuts), low_cut = cuts[1, ], high_cut = cuts[2, ],
                       low_pct = PCT_LOW, high_pct = PCT_HIGH),
            file.path(ct_dir, "percentile_cutpoints.csv"), row.names = FALSE)
  cat(sprintf("  contrast octants: %d of %d subjects outside the %d-%dth percentile band on all %d PCs; sizes %s\n",
              nrow(ct), nrow(ph$assign), round(100 * PCT_LOW), round(100 * PCT_HIGH), N_PC,
              paste(as.vector(table(factor(ct$group, 1:N_GROUPS))), collapse = "/")))
  analyze_octants(ct, t, ct_dir, tag = sprintf(" [contrast: <%d / >%dth pct]", round(100 * PCT_LOW), round(100 * PCT_HIGH)),
                  tag_log = "[contrast] ")

  # ---- sensitivity: high (> 60th percentile) vs low (< 40th percentile) on each PC ----
  # Percentile cut points are computed over all phenotyped subjects (not only those with
  # outcome data); the middle 20% is left out. Holm correction across the N_PC tests.
  load_mat <- ph$loadings[ph$loadings$predictor != "variance_explained", ]
  pc_sens <- bind_rows(lapply(paste0("PC", seq_len(N_PC)), function(pc) {
    sc <- ph$assign[[pc]]
    cuts <- quantile(sc, c(PCT_LOW, PCT_HIGH), names = FALSE)
    tier <- ifelse(sc > cuts[2], "high", ifelse(sc < cuts[1], "low", NA))
    d <- inner_join(outcome, data.frame(BDSPPatientID = ph$assign$BDSPPatientID, tier = tier),
                    by = "BDSPPatientID")
    d <- d[!is.na(d$tier), ]
    d$tier <- factor(d$tier, levels = c("low", "high"))
    d$status <- make_status(d$Event)
    e_lo <- count_events(d[d$tier == "low", ]); e_hi <- count_events(d[d$tier == "high", ])

    fit <- cuminc(Surv(TimeToEvent, status) ~ tier, data = d)
    note <- NA_character_
    r <- tryCatch(gray_test(fit, "CVD"),
                  error = function(e) { note <<- conditionMessage(e); c(statistic = NA, df = NA, p.value = NA) })
    est <- tidy(fit, times = LANDMARK_YEARS)
    est <- est[est$outcome == "CVD", ]
    cif_at <- function(tr, yr) est$estimate[grepl(paste0("\\b", tr, "$"), est$strata) & est$time == yr][1]

    top <- load_mat[order(-abs(load_mat[[pc]])), c("predictor", pc)][1:3, ]
    top_txt <- paste(sprintf("%s (%+.2f)", top$predictor, top[[pc]]), collapse = "; ")

    lab <- c(sprintf("Low (< %dth pct; n = %d, CVD = %d)", round(100 * PCT_LOW), e_lo[["n"]], e_lo[["n_cvd"]]),
             sprintf("High (> %dth pct; n = %d, CVD = %d)", round(100 * PCT_HIGH), e_hi[["n"]], e_hi[["n_cvd"]]))
    p_plot <- ggcuminc(fit, outcome = "CVD") +
      add_confidence_interval() +
      add_risktable(risktable_stats = c("n.risk", "cum.event"), stats_label = c("At risk", "CVD or death")) +
      scale_color_manual(values = GROUP_COLORS[1:2], labels = lab) +
      scale_fill_manual(values = GROUP_COLORS[1:2], labels = lab) +
      scale_x_continuous(breaks = x_breaks) +
      coord_cartesian(xlim = c(0, xmax), ylim = c(0, ymax)) +
      labs(title = sprintf("%s - %s: high vs low score", t, pc),
           subtitle = sprintf("Gray's test (CVD): chi2 = %.2f, p = %.3g\nTop loadings: %s",
                              r[["statistic"]], r[["p.value"]], top_txt),
           x = "Years since PSG", y = "Cumulative incidence of CVD", color = NULL, fill = NULL) +
      theme_ggsurvfit_default() +
      theme(plot.title = element_text(face = "bold"), plot.subtitle = element_text(size = 8),
            panel.grid.minor = element_blank(), legend.position = "top", legend.direction = "vertical")
    save_plot(p_plot, file.path(out_dir, sprintf("CIF_cvd_%s_high_vs_low.png", pc)))

    data.frame(apnea_type = t, pc = pc,
               low_cut = cuts[1], high_cut = cuts[2],
               n_low = e_lo[["n"]], cvd_low = e_lo[["n_cvd"]], death_low = e_lo[["n_death"]],
               n_high = e_hi[["n"]], cvd_high = e_hi[["n_cvd"]], death_high = e_hi[["n_death"]],
               cif5_low = cif_at("low", 5), cif5_high = cif_at("high", 5),
               cif10_low = cif_at("low", 10), cif10_high = cif_at("high", 10),
               gray_statistic = r[["statistic"]], df = r[["df"]], p_value = r[["p.value"]],
               top_loadings = top_txt, note = note)
  }))
  pc_sens$p_holm <- p.adjust(pc_sens$p_value, method = "holm", n = nrow(pc_sens))
  write.csv(pc_sens, file.path(out_dir, "CIF_cvd_pc_percentile_comparisons.csv"), row.names = FALSE)
  for (i in seq_len(nrow(pc_sens))) {
    cat(sprintf("  sensitivity %s high vs low: CIF10 %.2f vs %.2f, p = %.3g (Holm %.3g)\n", pc_sens$pc[i],
                pc_sens$cif10_high[i], pc_sens$cif10_low[i], pc_sens$p_value[i], pc_sens$p_holm[i]))
  }


  # ---- age- and sex-adjusted Fine-Gray models (CVD; death = competing risk) ----
  # Demographics exist only for a subset, so each PC enters as one term (too few events
  # for an adjusted 8-group model). For each PC: per-SD score and high (> 60th pct) vs low
  # (< 40th pct); unadjusted on all subjects, unadjusted on the demographics subset, and
  # adjusted for age + sex on that same subset (so adjustment and sample size are separable).
  fg_fit <- function(d, term, covars) {
    d$status <- make_status(d$Event)
    f <- as.formula(paste("Surv(TimeToEvent, status) ~", paste(c(term, covars), collapse = " + ")))
    fit <- tryCatch(crr(f, data = d, failcode = "CVD"), error = function(e) e)
    if (inherits(fit, "error")) return(data.frame(shr = NA, conf.low = NA, conf.high = NA, p_value = NA, note = conditionMessage(fit)))
    tt <- tidy(fit, exponentiate = TRUE, conf.int = TRUE)
    row <- tt[tt$term == term | startsWith(tt$term, term), ][1, ]
    data.frame(shr = row$estimate, conf.low = row$conf.low, conf.high = row$conf.high, p_value = row$p.value, note = NA_character_)
  }
  base <- inner_join(outcome, ph$assign, by = "BDSPPatientID")
  adj <- bind_rows(lapply(paste0("PC", seq_len(N_PC)), function(pc) {
    sc_all <- ph$assign[[pc]]
    cuts_pc <- quantile(sc_all, c(PCT_LOW, PCT_HIGH), names = FALSE)
    b <- base
    b$pc_sd <- b[[pc]] / sd(sc_all)                                   # per SD (over phenotyped subjects)
    b$pc_high <- ifelse(b[[pc]] > cuts_pc[2], 1, ifelse(b[[pc]] < cuts_pc[1], 0, NA))
    sub <- inner_join(b, demo, by = "BDSPPatientID")
    bind_rows(lapply(c("pc_sd", "pc_high"), function(term) {
      full_d <- b[!is.na(b[[term]]), ]; sub_d <- sub[!is.na(sub[[term]]), ]
      specs <- list(list("unadjusted, all subjects", full_d, character(0)),
                    list("unadjusted, demographics subset", sub_d, character(0)),
                    list("adjusted for age + sex, demographics subset", sub_d, c("age", "sex")))
      bind_rows(lapply(specs, function(sp) {
        r <- fg_fit(sp[[2]], term, sp[[3]])
        data.frame(apnea_type = t, pc = pc,
                   contrast = if (term == "pc_sd") "per SD of PC score" else "high (> 60th pct) vs low (< 40th pct)",
                   model = sp[[1]], n = nrow(sp[[2]]), n_cvd = sum(sp[[2]]$Event == 1), n_death = sum(sp[[2]]$Event == 2), r)
      }))
    }))
  }))
  write.csv(adj, file.path(out_dir, "CVD_finegray_age_sex_adjusted.csv"), row.names = FALSE)
  for (i in which(adj$contrast == "per SD of PC score")) {
    cat(sprintf("  Fine-Gray %s per SD, %-44s n=%4d CVD=%3d  sHR %.2f (%.2f-%.2f), p = %.3g\n", adj$pc[i], adj$model[i],
                adj$n[i], adj$n_cvd[i], adj$shr[i], adj$conf.low[i], adj$conf.high[i], adj$p_value[i]))
  }

  cat(sprintf("  wrote %s\n", out_dir))
  invisible(ax$cmp)
}

for (t in APNEA_TYPES) run_type(t)
