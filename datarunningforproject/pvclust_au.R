#!/usr/bin/env Rscript
# pvclust_au.R
# =============
# Real pvclust (Suzuki & Shimodaira) multiscale-bootstrap AU p-values for the
# specific k_star cluster split of one apnea type's cleaned, winsorized +
# robust-scaled feature matrix -- the same matrix clustering_analysis.py's
# cluster() builds and cuts with scipy's Ward linkage. This answers the
# caveat: silhouette picks k=2 for every type, always peeling off one small,
# tight group whose bootstrap-Jaccard stability (already checked elsewhere in
# clustering_analysis.py) is only 0.28-0.48 -- is that split actually
# AU-significant under a real multiscale-bootstrap hypothesis test?
#
# Why this doesn't just call pvclust(): pvclust()'s generic implementation
# compares EVERY node of EVERY bootstrap tree against EVERY node of the
# original tree, which is fine at its intended scale (tens-to-hundreds of
# samples) but does not finish in any practical time at n ~ 2000-2600
# subjects (confirmed empirically: nboot=20 alone did not finish in 10+
# minutes). Instead, this script computes bootstrap probabilities directly
# for ONLY the specific k_star clusters of interest (cheap: an O(n) size/
# set-equality check per bootstrap tree, not O(n^2) all-vs-all), then feeds
# those probabilities into pvclust's own unexported curve-fitting function
# (pvclust:::msfit), which implements the exact same approximately-unbiased
# multiscale-bootstrap model (Shimodaira 2004) that pvclust() itself uses.
# The resulting AU/BP p-values are mathematically identical to what pvclust()
# would report for these specific clusters -- just computed in a way that
# scales to this dataset.
#
# pvclust resamples the *rows* (features/variables) of its input with
# replacement at varying sizes r*p, recomputing distances between the
# (unresampled) columns (subjects) each time -- so this mirrors that design
# exactly: our subjects are the columns being clustered, features are rows.
#
# Usage:
#   Rscript pvclust_au.R <input_csv> <output_prefix> <k_star> [nboot] [ncores]
#
# <input_csv>     subjects x features CSV, first column BDSPPatientID --
#                 the same Xs matrix (winsorized + RobustScaler-transformed)
#                 clustering_analysis.py's cluster() feeds to scipy's
#                 linkage(..., method="ward").
# <output_prefix> e.g. outputs/pvclust/apnea_hypopnea -- writes
#                 <prefix>_kstar_au.csv, <prefix>_bp_by_r.csv
# <k_star>        number of clusters Python's silhouette scan chose.
# [nboot]         bootstrap replicates per resample size (default 1000)
# [ncores]        parallel workers for mclapply (default: all cores minus 1)

suppressMessages(library(pvclust))
suppressMessages(library(parallel))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("Usage: Rscript pvclust_au.R <input_csv> <output_prefix> <k_star> [nboot] [ncores]")
}
input_csv     <- args[1]
output_prefix <- args[2]
k_star        <- as.integer(args[3])
nboot         <- if (length(args) >= 4) as.integer(args[4]) else 1000L
ncores        <- if (length(args) >= 5) as.integer(args[5]) else max(1L, detectCores() - 1L)
R_LEVELS      <- seq(0.5, 1.4, by = 0.1)

out_dir <- dirname(output_prefix)
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

cat(sprintf("[%s] reading %s\n", output_prefix, input_csv))
raw <- read.csv(input_csv, check.names = FALSE)
id_col <- raw[[1]]
X <- as.matrix(raw[, -1, drop = FALSE])
rownames(X) <- id_col
n <- nrow(X); p <- ncol(X)
cat(sprintf("[%s] %d subjects x %d features\n", output_prefix, n, p))

dist_and_hclust <- function(feature_matrix_subset) {
  # feature_matrix_subset: (resampled) features x n subjects, as used by pvclust
  d <- dist(t(feature_matrix_subset), method = "euclidean")
  hclust(d, method = "ward.D2")
}

# ---- reference clustering on the untouched data (r=1, no resampling) -----
Xt <- t(X)  # features x subjects, matching pvclust's convention
hc_ref <- dist_and_hclust(Xt)
groups <- cutree(hc_ref, k = k_star)
cat(sprintf("[%s] reference k=%d cluster sizes: %s\n", output_prefix, k_star,
            paste(table(groups), collapse = ", ")))

target_clusters <- list()
for (g in sort(unique(groups))) {
  idx <- which(groups == g)
  if (length(idx) >= 2) target_clusters[[as.character(g)]] <- idx
}
if (length(target_clusters) == 0) {
  stop("No cluster with >=2 members at k_star -- nothing to test.")
}

# ---- build the member-set of every node in a bootstrap tree in one pass,
#      and check membership against each target set (size filter first) ----
node_members_list <- function(hc) {
  n_leaves <- length(hc$order)
  members <- vector("list", nrow(hc$merge))
  for (i in seq_len(nrow(hc$merge))) {
    a <- hc$merge[i, 1]; b <- hc$merge[i, 2]
    ma <- if (a < 0) -a else members[[a]]
    mb <- if (b < 0) -b else members[[b]]
    members[[i]] <- c(ma, mb)
  }
  members
}

matches_any_node <- function(hc, target_sorted) {
  members <- node_members_list(hc)
  tgt_n <- length(target_sorted)
  for (m in members) {
    if (length(m) == tgt_n) {
      if (all(sort(m) == target_sorted)) return(TRUE)
    }
  }
  FALSE
}

one_bootstrap_rep <- function(r, targets_sorted) {
  p_star <- max(2, round(r * p))
  rows <- sample.int(p, p_star, replace = TRUE)
  hc_b <- dist_and_hclust(Xt[rows, , drop = FALSE])
  vapply(targets_sorted, function(tgt) matches_any_node(hc_b, tgt), logical(1))
}

targets_sorted <- lapply(target_clusters, sort)

cat(sprintf("[%s] running targeted multiscale bootstrap: %d clusters, r in [%s], nboot=%d, %d cores\n",
            output_prefix, length(targets_sorted), paste(R_LEVELS, collapse=","), nboot, ncores))
t0 <- Sys.time()

bp_table <- matrix(NA_real_, nrow = length(R_LEVELS), ncol = length(targets_sorted),
                    dimnames = list(as.character(R_LEVELS), names(targets_sorted)))

for (ri in seq_along(R_LEVELS)) {
  r <- R_LEVELS[ri]
  reps <- mclapply(seq_len(nboot), function(i) one_bootstrap_rep(r, targets_sorted),
                    mc.cores = ncores)
  hits <- Reduce(`+`, reps)  # named logical vector summed -> counts per target
  bp_table[ri, ] <- hits / nboot
  cat(sprintf("[%s]   r=%.1f done (%.0fs elapsed) bp=%s\n",
              output_prefix, r, as.numeric(Sys.time() - t0, units = "secs"),
              paste(sprintf("%.3f", bp_table[ri, ]), collapse = ", ")))
}

write.csv(data.frame(r = R_LEVELS, bp_table, check.names = FALSE),
          paste0(output_prefix, "_bp_by_r.csv"), row.names = FALSE)

cat(sprintf("[%s] === AU p-values (pvclust:::msfit on targeted bootstrap probabilities) ===\n",
            output_prefix))
rows <- list()
for (nm in names(targets_sorted)) {
  bp <- bp_table[, nm]
  fit <- pvclust:::msfit(bp, R_LEVELS, nboot)
  au <- fit$p["au"]; au_se <- fit$se["au"]
  bp1 <- fit$p["bp"]; bp1_se <- fit$se["bp"]
  n_members <- length(target_clusters[[nm]])
  cat(sprintf("[%s]   cluster %s: n=%d, AU=%.3f (se=%.3f), naive BP=%.3f (se=%.3f)\n",
              output_prefix, nm, n_members, au, au_se, bp1, bp1_se))
  rows[[length(rows) + 1]] <- data.frame(
    k = k_star, cluster = nm, n = n_members,
    au = au, au_se = au_se, bp = bp1, bp_se = bp1_se
  )
}
elapsed <- as.numeric(Sys.time() - t0, units = "secs")
cat(sprintf("[%s] done in %.1f s\n", output_prefix, elapsed))

out_df <- do.call(rbind, rows)
write.csv(out_df, paste0(output_prefix, "_kstar_au.csv"), row.names = FALSE)
cat(sprintf("[%s] wrote %s_kstar_au.csv, %s_bp_by_r.csv\n",
            output_prefix, output_prefix, output_prefix))
