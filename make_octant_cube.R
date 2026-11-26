#!/usr/bin/env Rscript
# make_octant_cube.R
# Schematic of the eight principal-component octants: a wireframe cube split at the
# cut point of each PC, with one labelled marker at the centre of each octant.
# Group number G = 1 + 4*PC1high + 2*PC2high + PC3high (as in analyze_outcomes_age_sex.R).
# Colors match make_pca_octant_figure.R (one hue per PC1 x PC2 quadrant).
# Writes figures_deviance/fig_octant_cube.{png,pdf}.
# Usage: Rscript make_octant_cube.R [project_dir]
args <- commandArgs(trailingOnly = TRUE)
dir0 <- if (length(args) >= 1) args[1] else "."
INK <- "#3d3c3a"; GRID <- "#b9b7b1"
Q <- c(`--` = "#2a78d6", `-+` = "#eda100", `+-` = "#008300", `++` = "#4a3aa7")
MINUS <- "−"

dvec <- c(0.58, 0.40)                         # oblique projection: PC3 recedes to the upper right
P <- function(x, y, z) cbind(x + dvec[1] * z, y + dvec[2] * z)
seg3 <- function(a, b, ...) { p <- P(c(a[1], b[1]), c(a[2], b[2]), c(a[3], b[3])); segments(p[1, 1], p[1, 2], p[2, 1], p[2, 2], ...) }
lighten <- function(col, w) { c0 <- col2rgb(col) / 255; c1 <- c0 + (1 - c0) * w; rgb(c1[1], c1[2], c1[3]) }

draw <- function() {
  par(mar = c(0.3, 0.3, 0.3, 0.3), family = "sans")
  plot(NA, xlim = c(-1.85, 4.15), ylim = c(-1.75, 1.95), asp = 1, axes = FALSE, xlab = "", ylab = "")

  # cube edges (cube spans -1..1 on each PC; cut point at 0)
  V <- expand.grid(x = c(-1, 1), y = c(-1, 1), z = c(-1, 1))
  hidden <- function(a, b) (a[1] == -1 && b[1] == -1 || a[2] == -1 && b[2] == -1) && a[3] == 1 && b[3] == 1 ||
                           all(c(a[1], b[1]) == -1) && all(c(a[2], b[2]) == -1)
  for (i in 1:7) for (j in (i + 1):8) {
    a <- unlist(V[i, ]); b <- unlist(V[j, ])
    if (sum(a != b) != 1) next
    back <- hidden(a, b)
    seg3(a, b, col = if (back) GRID else INK, lty = if (back) 2 else 1, lwd = if (back) 0.9 else 1.4)
  }
  # cut planes at 0 (faint)
  for (u in c(-1, 1)) for (v in c(-1, 1)) {
    seg3(c(0, u, -1), c(0, u, 1), col = GRID, lwd = 0.7); seg3(c(0, -1, v), c(0, 1, v), col = GRID, lwd = 0.7)
    seg3(c(u, 0, -1), c(u, 0, 1), col = GRID, lwd = 0.7); seg3(c(-1, 0, v), c(1, 0, v), col = GRID, lwd = 0.7)
    seg3(c(u, -1, 0), c(u, 1, 0), col = GRID, lwd = 0.7); seg3(c(-1, v, 0), c(1, v, 0), col = GRID, lwd = 0.7)
  }

  # octant markers: far layer (PC3 high) first so near layer sits on top
  cells <- expand.grid(p1 = 0:1, p2 = 0:1, p3 = 0:1)
  cells$g <- 1 + 4 * cells$p1 + 2 * cells$p2 + cells$p3
  cells <- cells[order(-cells$p3, cells$p2, cells$p1), ]
  for (i in seq_len(nrow(cells))) {
    cl <- cells[i, ]
    c0 <- P(cl$p1 - 0.5, cl$p2 - 0.5, cl$p3 - 0.5)
    base <- Q[[paste0(if (cl$p1) "+" else "-", if (cl$p2) "+" else "-")]]
    far <- cl$p3 == 1
    symbols(c0[1], c0[2], circles = if (far) 0.19 else 0.23, inches = FALSE, add = TRUE,
            bg = if (far) lighten(base, 0.35) else base, fg = "white", lwd = 2)
    text(c0[1], c0[2], sprintf("G%d", cl$g), col = "white", font = 2, cex = if (far) 0.85 else 1.0)
  }

  # axis labels at the + and - ends of each PC
  # axis arrows just outside the cube: low end (-) to high end (+), name at the middle
  axis3 <- function(a, b, off, name, nameoff, minus = TRUE) {
    pa <- P(a[1], a[2], a[3]) + off; pb <- P(b[1], b[2], b[3]) + off
    arrows(pa[1], pa[2], pb[1], pb[2], length = 0.07, col = INK, lwd = 1.2)
    if (minus) text(pa[1], pa[2], MINUS, col = INK, cex = 0.95, font = 2, pos = NULL, adj = c(1.6, 0.5))
    text(pb[1], pb[2], "+", col = INK, cex = 0.95, font = 2, adj = c(-0.6, 0.5))
    m <- (pa + pb) / 2 + nameoff
    text(m[1], m[2], name, col = INK, cex = 0.75, font = 2)
  }
  axis3(c(-1, -1, -1), c(1, -1, -1), c(0, -0.2), "PC1", c(0, -0.17))
  axis3(c(-1, -1, -1), c(-1, 1, -1), c(-0.2, 0), "PC2", c(-0.25, 0))
  axis3(c(1, -1, -1), c(1, -1, 1), c(0.25, -0.08), "PC3", c(0.22, -0.13), minus = FALSE)

  # key
  x0 <- 2.45; y0 <- 1.55; dy <- 0.36
  text(x0 - 0.15, y0 + 0.32, "Octant", adj = c(0, 0.5), col = INK, font = 2, cex = 0.75)
  for (g in 1:8) {
    h <- c((g - 1) %/% 4, ((g - 1) %/% 2) %% 2, (g - 1) %% 2)
    base <- Q[[paste0(if (h[1]) "+" else "-", if (h[2]) "+" else "-")]]
    y <- y0 - (g - 1) * dy
    symbols(x0, y, circles = 0.12, inches = FALSE, add = TRUE,
            bg = if (h[3]) lighten(base, 0.35) else base, fg = "white", lwd = 1)
    s <- function(k) if (k) "+" else MINUS
    text(x0 + 0.2, y, sprintf("G%d   PC1%s  PC2%s  PC3%s", g, s(h[1]), s(h[2]), s(h[3])),
         adj = c(0, 0.5), col = INK, cex = 0.68)
  }
}

out <- file.path(dir0, "figures_deviance", "fig_octant_cube")
png(paste0(out, ".png"), width = 6.5, height = 3.9, units = "in", res = 300, bg = "white"); draw(); invisible(dev.off())
pdf(paste0(out, ".pdf"), width = 6.5, height = 3.9, bg = "white"); draw(); invisible(dev.off())
cat("wrote", out, ".png/.pdf\n")
