#!/usr/bin/env Rscript
# make_pca_octant_figure.R
# PCA scores by octant: PC1 x PC2, split into PC3 low / PC3 high panels, plus a bar
# plot of subjects per octant. Group numbers as in analyze_outcomes_age_sex.R.
# Reads outcomes_age_sex/CVD/<split>/<type>/ and pc_names.csv;
# writes figures_deviance/fig_pca_octants_<split>.{png,pdf}.
# Usage: Rscript make_pca_octant_figure.R [project_dir] [median|60_40|70_30]
suppressMessages({library(ggplot2); library(dplyr); library(patchwork)})
args <- commandArgs(trailingOnly = TRUE)
dir0 <- if (length(args) >= 1) args[1] else "."
split <- if (length(args) >= 2) args[2] else "median"
TYPES <- c(central_apnea = "Central apnea", obstructive_apnea = "Obstructive apnea", hypopnea = "Hypopnea")
# within a panel: one hue per PC1 x PC2 quadrant; groups are also labelled directly
INK <- "#52514e"
Q <- c(`--` = "#2a78d6", `-+` = "#eda100", `+-` = "#008300", `++` = "#4a3aa7")
nm <- read.csv(file.path(dir0, "pc_names.csv"))
th <- theme_minimal(base_size = 9) +
  theme(text = element_text(colour = INK), axis.text = element_text(colour = INK),
        plot.title = element_text(face = "bold", size = 9, colour = "black"),
        panel.grid.minor = element_blank(), panel.grid.major = element_line(colour = "#e6e5e1", linewidth = 0.3),
        legend.position = "none")
rows <- lapply(names(TYPES), function(t) {
  p <- file.path(dir0, "outcomes_age_sex", "CVD", split, t)
  d <- read.csv(file.path(p, "octant_assignments.csv")); cut <- read.csv(file.path(p, "percentile_cutpoints.csv"))
  total <- nrow(d); d <- d[!is.na(d$group), ]
  d$q <- paste0(ifelse(d$PC1_high == 1, "+", "-"), ifelse(d$PC2_high == 1, "+", "-"))
  n <- d |> count(group, octant, q, PC1_high, PC2_high, PC3_high)
  stopifnot(nrow(n) == 8, all(n$group == 1 + 4*n$PC1_high + 2*n$PC2_high + n$PC3_high), sum(n$n) == nrow(d))
  xl <- quantile(d$PC1, c(.01, .99)); yl <- quantile(d$PC2, c(.01, .99))
  out <- sum(d$PC1 < xl[1] | d$PC1 > xl[2] | d$PC2 < yl[1] | d$PC2 > yl[2])
  cat(sprintf("%s: phenotyped %d, in octants %d, outside plotted range %d, sizes %s\n", t, total, nrow(d), out, paste(n$n, collapse = "/")))
  v <- setNames(nm$variance_explained_pct[nm$apnea_type == t], nm$pc[nm$apnea_type == t])
  scat <- function(h) {
    dd <- d[d$PC3_high == h, ]; l <- n[n$PC3_high == h, ]
    l$x <- ifelse(l$PC1_high == 1, xl[2], xl[1]); l$y <- ifelse(l$PC2_high == 1, yl[2], yl[1])
    ggplot(dd, aes(PC1, PC2, colour = q)) + geom_point(size = 0.7, alpha = 0.55, stroke = 0) +
      geom_vline(xintercept = unique(c(cut$low_cut[1], cut$high_cut[1])), colour = INK, linewidth = 0.35, linetype = 2) +
      geom_hline(yintercept = unique(c(cut$low_cut[2], cut$high_cut[2])), colour = INK, linewidth = 0.35, linetype = 2) +
      geom_label(data = l, aes(x, y, label = sprintf("G%d (n=%d)", group, n), hjust = PC1_high, vjust = PC2_high),
                 inherit.aes = FALSE, size = 2.7, colour = "black", fill = "white", linewidth = 0) +
      scale_colour_manual(values = Q) + coord_cartesian(xlim = xl, ylim = yl) +
      labs(title = sprintf("%s: PC3 %s", TYPES[[t]], if (h) "high" else "low"),
           x = sprintf("PC1 (%.1f%%)", v["PC1"]), y = sprintf("PC2 (%.1f%%)", v["PC2"])) + th
  }
  n$lab <- factor(sprintf("G%d  %s", n$group, gsub("-", "−", n$octant)), levels = rev(sprintf("G%d  %s", n$group, gsub("-", "−", n$octant))))
  bar <- ggplot(n, aes(n, lab, fill = q)) + geom_col(width = 0.65) +
    geom_text(aes(label = sprintf("%d (%.0f%%)", n, 100*n/sum(n))), hjust = -0.1, size = 2.7, colour = INK) +
    scale_fill_manual(values = Q) + scale_x_continuous(expand = expansion(c(0, .35))) +
    labs(title = sprintf("Octant size (n = %s)", format(nrow(d), big.mark = ",")), x = "Subjects", y = NULL) + th + theme(panel.grid.major.y = element_blank())
  scat(0) + scat(1) + bar + plot_layout(widths = c(1, 1, 1.05))
})
sp <- c(median = "median split", `60_40` = "high > 60th, low < 40th percentile", `70_30` = "high > 70th, low < 30th percentile")[[split]]
fig <- wrap_plots(rows, ncol = 1)  # no embedded title: the manuscript caption carries it
f <- file.path(dir0, "figures_deviance", paste0("fig_pca_octants_", split))
ggsave(paste0(f, ".png"), fig, width = 11, height = 10, dpi = 300, bg = "white")
ggsave(paste0(f, ".pdf"), fig, width = 11, height = 10, bg = "white")
