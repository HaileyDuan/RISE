#!/usr/bin/env Rscript
# make_octant_atlas.R
# Poster-style "octant atlas": one cube per apnea type. Each axis is a principal
# component named from pc_names.csv and runs from Low to High; each of the eight
# octants (G = 1 + 4*PC1high + 2*PC2high + PC3high) is a labelled marker with its
# number of subjects (median split, majority cluster).
# Reads pc_names.csv and outcomes_age_sex/CVD/median/<type>/octant_assignments.csv.
# Writes figures_deviance/fig_octant_atlas_<type>.{png,pdf} and fig_octant_atlas_all.{png,pdf}.
# Usage: Rscript make_octant_atlas.R [project_dir]
args <- commandArgs(trailingOnly = TRUE)
dir0 <- if (length(args) >= 1) args[1] else "."
INK <- "#2f2e2c"; GRID <- "#b9b7b1"
Q <- c(`--` = "#2a78d6", `-+` = "#eda100", `+-` = "#008300", `++` = "#4a3aa7")
TYPES <- c(hypopnea = "Hypopnea", obstructive_apnea = "Obstructive apnea", central_apnea = "Central apnea")
nm <- read.csv(file.path(dir0, "pc_names.csv"))

dvec <- c(0.58, 0.40)
ANG <- atan2(dvec[2], dvec[1]) * 180 / pi
P <- function(x, y, z) cbind(x + dvec[1] * z, y + dvec[2] * z)
seg3 <- function(a, b, ...) { p <- P(c(a[1], b[1]), c(a[2], b[2]), c(a[3], b[3])); segments(p[1, 1], p[1, 2], p[2, 1], p[2, 2], ...) }
lighten <- function(col, w) { c0 <- col2rgb(col) / 255; c1 <- c0 + (1 - c0) * w; rgb(c1[1], c1[2], c1[3]) }
wrap <- function(s, w = 26) paste(strwrap(s, w), collapse = "\n")

draw <- function(type, title = TRUE) {
  pcs <- nm[nm$apnea_type == type, ]
  pn <- setNames(sprintf("%s: %s", pcs$pc, pcs$name), pcs$pc)
  pn <- gsub("[Dd]eep sleep|[Ss]leep depth( \\(CAISR P\\(N3\\)\\))?", "Sleep depth (CAISR P(N3))", pn)  # SleepDepth = CAISR P(N3), not SO power
  d <- read.csv(file.path(dir0, "outcomes_age_sex", "CVD", "median", type, "octant_assignments.csv"))
  d <- d[!is.na(d$group), ]
  cnt <- tabulate(d$group, 8); pct <- round(100 * cnt / sum(cnt))

  par(mar = c(0.2, 0.2, if (title) 2.2 else 0.2, 0.2), family = "sans", xpd = NA)
  plot(NA, xlim = c(-2.1, 4.6), ylim = c(-2.05, 2.05), asp = 1, axes = FALSE, xlab = "", ylab = "")
  if (title) title(main = sprintf("%s (n = %s)", TYPES[[type]], format(sum(cnt), big.mark = ",")),
                   col.main = INK, cex.main = 1.35, font.main = 2, adj = 0, line = 0.6)

  # cube edges; hidden edges dashed
  V <- expand.grid(x = c(-1, 1), y = c(-1, 1), z = c(-1, 1))
  for (i in 1:7) for (j in (i + 1):8) {
    a <- unlist(V[i, ]); b <- unlist(V[j, ]); if (sum(a != b) != 1) next
    back <- (a[1] == -1 && b[1] == -1 && a[2] == -1 && b[2] == -1) ||
            (a[3] == 1 && b[3] == 1 && ((a[1] == -1 && b[1] == -1) || (a[2] == -1 && b[2] == -1)))
    seg3(a, b, col = if (back) GRID else INK, lty = if (back) 2 else 1, lwd = if (back) 1 else 1.6)
  }
  for (u in c(-1, 1)) for (v in c(-1, 1)) {
    seg3(c(0, u, -1), c(0, u, 1), col = GRID, lwd = 0.7); seg3(c(0, -1, v), c(0, 1, v), col = GRID, lwd = 0.7)
    seg3(c(u, 0, -1), c(u, 0, 1), col = GRID, lwd = 0.7); seg3(c(-1, 0, v), c(1, 0, v), col = GRID, lwd = 0.7)
    seg3(c(u, -1, 0), c(u, 1, 0), col = GRID, lwd = 0.7); seg3(c(-1, v, 0), c(1, v, 0), col = GRID, lwd = 0.7)
  }

  # octant markers (far layer first)
  cells <- expand.grid(p1 = 0:1, p2 = 0:1, p3 = 0:1)
  cells$g <- 1 + 4 * cells$p1 + 2 * cells$p2 + cells$p3
  cells <- cells[order(-cells$p3, cells$p2, cells$p1), ]
  for (i in seq_len(nrow(cells))) {
    cl <- cells[i, ]; far <- cl$p3 == 1
    c0 <- P(cl$p1 - 0.5, cl$p2 - 0.5, cl$p3 - 0.5)
    base <- Q[[paste0(if (cl$p1) "+" else "-", if (cl$p2) "+" else "-")]]
    r <- if (far) 0.235 else 0.27
    symbols(c0[1], c0[2], circles = r, inches = FALSE, add = TRUE,
            bg = if (far) lighten(base, 0.38) else base, fg = "white", lwd = 2.5)
    text(c0[1], c0[2] + 0.07, sprintf("G%d", cl$g), col = "white", font = 2, cex = if (far) 0.95 else 1.1)
    text(c0[1], c0[2] - 0.11, sprintf("n=%d", cnt[cl$g]), col = "white", cex = if (far) 0.55 else 0.62)
  }

  # axes: Low -> High, with the component name
  ax <- function(a, b, off) { pa <- P(a[1], a[2], a[3]) + off; pb <- P(b[1], b[2], b[3]) + off
    arrows(pa[1], pa[2], pb[1], pb[2], length = 0.08, col = INK, lwd = 1.6); list(a = pa, b = pb) }
  # PC1 (horizontal, below)
  e <- ax(c(-1, -1, -1), c(1, -1, -1), c(0, -0.22))
  text(e$a[1], e$a[2] - 0.13, "Low", col = INK, cex = 0.75, font = 2, adj = c(0, 1))
  text(e$b[1], e$b[2] - 0.13, "High", col = INK, cex = 0.75, font = 2, adj = c(1, 1))
  text(mean(c(e$a[1], e$b[1])), e$a[2] - 0.36, wrap(pn[["PC1"]], 34), col = INK, cex = 0.72, adj = c(0.5, 1))
  # PC2 (vertical, left)
  e <- ax(c(-1, -1, -1), c(-1, 1, -1), c(-0.22, 0))
  text(e$a[1] - 0.1, e$a[2], "Low", col = INK, cex = 0.75, font = 2, adj = c(1, 0))
  text(e$b[1] - 0.1, e$b[2], "High", col = INK, cex = 0.75, font = 2, adj = c(1, 1))
  text(e$a[1] - 0.42, mean(c(e$a[2], e$b[2])), wrap(pn[["PC2"]], 30), col = INK, cex = 0.72, srt = 90, adj = c(0.5, 0.5))
  # PC3 (receding, right)
  e <- ax(c(1, -1, -1), c(1, -1, 1), c(0.26, -0.1))
  text(e$a[1] - 0.06, e$a[2], "Low", col = INK, cex = 0.75, font = 2, adj = c(1, 0.5))
  text(e$b[1] + 0.08, e$b[2], "High", col = INK, cex = 0.75, font = 2, adj = c(0, 0.5))
  m <- (e$a + e$b) / 2
  text(m[1] + 0.3, m[2] - 0.36, wrap(pn[["PC3"]], 30), col = INK, cex = 0.72, srt = ANG, adj = c(0.5, 0.5))

  # key: Low/High on each component, n (%)
  x0 <- 2.55; y0 <- 1.62; dy <- 0.38
  text(x0 + 0.25, y0 + 0.36, "PC1", col = INK, cex = 0.66, font = 2, adj = c(0, 0.5))
  text(x0 + 0.70, y0 + 0.36, "PC2", col = INK, cex = 0.66, font = 2, adj = c(0, 0.5))
  text(x0 + 1.15, y0 + 0.36, "PC3", col = INK, cex = 0.66, font = 2, adj = c(0, 0.5))
  text(x0 + 1.60, y0 + 0.36, "n (%)", col = INK, cex = 0.66, font = 2, adj = c(0, 0.5))
  for (g in 1:8) {
    h <- c((g - 1) %/% 4, ((g - 1) %/% 2) %% 2, (g - 1) %% 2)
    base <- Q[[paste0(if (h[1]) "+" else "-", if (h[2]) "+" else "-")]]
    y <- y0 - (g - 1) * dy
    symbols(x0, y, circles = 0.14, inches = FALSE, add = TRUE, bg = if (h[3]) lighten(base, 0.38) else base, fg = "white", lwd = 1)
    text(x0, y, g, col = "white", cex = 0.6, font = 2)
    for (k in 1:3) text(x0 + 0.25 + 0.45 * (k - 1), y, if (h[k]) "High" else "Low", col = INK,
                        cex = 0.66, font = if (h[k]) 2 else 1, adj = c(0, 0.5))
    text(x0 + 1.60, y, sprintf("%d (%d%%)", cnt[g], pct[g]), col = INK, cex = 0.66, adj = c(0, 0.5))
  }
}

out <- file.path(dir0, "figures_deviance", "fig_octant_atlas_")
for (t in names(TYPES)) {
  png(paste0(out, t, ".png"), width = 7.5, height = 4.7, units = "in", res = 300, bg = "white"); draw(t); invisible(dev.off())
  pdf(paste0(out, t, ".pdf"), width = 7.5, height = 4.7, bg = "white"); draw(t); invisible(dev.off())
}
png(paste0(out, "all.png"), width = 7.5, height = 14.1, units = "in", res = 300, bg = "white")
par(mfrow = c(3, 1)); for (t in names(TYPES)) draw(t); invisible(dev.off())
pdf(paste0(out, "all.pdf"), width = 7.5, height = 14.1, bg = "white")
par(mfrow = c(3, 1)); for (t in names(TYPES)) draw(t); invisible(dev.off())
cat("wrote", out, "<type>/all .png/.pdf\n")
