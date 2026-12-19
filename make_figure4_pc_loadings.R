#!/usr/bin/env Rscript
# make_figure4_pc_loadings.R (Figure 4 version of make_pc_loadings_figure.R: panel letters, no embedded title)
# =========================
# PC1-PC3 loadings per apnea type as horizontal bar plots (replaces the PC table in the
# paper). One panel per apnea type x PC. All bars share one colour (no top-3 highlight);
# within each panel predictors are sorted by loading, most positive at the top to most
# negative at the bottom, so each panel has its own predictor order.
#
# Reads cvd_outcomes/<type>/pca_loadings.csv and pc_names.csv;
# writes figures_deviance/fig4_pc_loadings.{png,pdf}.
#
# Usage (from the project folder):
#   Rscript make_pc_loadings_figure.R [project_dir]

suppressMessages({
  library(ggplot2)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)
project_dir <- if (length(args) >= 1) args[1] else "."

APNEA_TYPES <- c(central_apnea = "Central apnea", obstructive_apnea = "Obstructive apnea", hypopnea = "Hypopnea")
OUT_DIR <- file.path(project_dir, "figures_deviance")
ACCENT <- "#2a78d6"   # categorical slot 1
MUTED  <- "#c3c2bd"
INK    <- "#52514e"

# display order (top to bottom) and labels
PREDICTORS <- c(
  N1 = "Stage N1", N2 = "Stage N2", N3 = "Stage N3", R = "Stage REM",
  Supine = "Supine", RxSupine = "REM × supine", TimeOfDayRadian = "Time of night",
  SleepDepth = "Sleep depth (CAISR P(N3))", HeartRate = "Heart rate", HRV_SDNN = "HRV (SDNN)", SpO2 = "SpO2",
  Hist_obstructive_apnea_short = "Obstr. apnea hist. (short)", Hist_obstructive_apnea_long = "Obstr. apnea hist. (long)",
  Hist_central_apnea_short = "Central apnea hist. (short)", Hist_central_apnea_long = "Central apnea hist. (long)",
  Hist_hypopnea_short = "Hypopnea hist. (short)", Hist_hypopnea_long = "Hypopnea hist. (long)",
  Hist_arousal_short = "Arousal hist. (short)", Hist_arousal_long = "Arousal hist. (long)",
  Hist_spindle_short = "Spindle hist. (short)", Hist_spindle_long = "Spindle hist. (long)"
)

names_tbl <- read.csv(file.path(project_dir, "pc_names.csv"))

d <- bind_rows(lapply(names(APNEA_TYPES), function(t) {
  l <- read.csv(file.path(project_dir, "cvd_outcomes", t, "pca_loadings.csv"))
  ve <- l[l$predictor == "variance_explained", ]
  l <- l[l$predictor != "variance_explained", ]
  bind_rows(lapply(paste0("PC", 1:3), function(pc) {
    nm <- names_tbl$name[names_tbl$apnea_type == t & names_tbl$pc == pc]
    data.frame(apnea_type = t, pc = pc, predictor = l$predictor, loading = l[[pc]],
               panel = sprintf("%s · %s (%.1f%%)\n%s", APNEA_TYPES[[t]], pc, 100 * ve[[pc]], paste(strwrap(nm, 34), collapse = "\n")))
  }))
}))
missing <- setdiff(unique(d$predictor), names(PREDICTORS))
if (length(missing)) stop("no display label for: ", paste(missing, collapse = ", "))

d <- d |>
  mutate(panel = paste0(letters[match(panel, unique(panel))], ". ", panel),
         panel = factor(panel, levels = unique(panel)),
         # one y key per panel so each panel can have its own sort order
         ykey = paste(panel, predictor, sep = "___"))
# ggplot draws the first factor level at the bottom, so order keys by ascending loading
# (most negative at the bottom, most positive at the top) within each panel
d$ykey <- factor(d$ykey, levels = d$ykey[order(d$panel, d$loading)])
strip_key <- function(k) unname(PREDICTORS[sub(".*___", "", k)])

lim <- ceiling(max(abs(d$loading)) * 10) / 10

p <- ggplot(d, aes(x = loading, y = ykey)) +
  geom_vline(xintercept = 0, colour = INK, linewidth = 0.4) +
  geom_col(width = 0.72, fill = ACCENT) +
  facet_wrap(~ panel, ncol = 3, scales = "free_y") +
  scale_y_discrete(labels = strip_key) +
  scale_x_continuous(limits = c(-lim - 0.12, lim + 0.12), breaks = round(seq(-lim, lim, by = 0.2), 1), labels = function(x) sprintf("%.1f", x)) +
  labs(x = "Loading", y = NULL) +
  theme_minimal(base_size = 9) +
  theme(plot.title = element_text(face = "bold", size = 11, colour = "black"),
        plot.subtitle = element_text(colour = INK),
        strip.text = element_text(face = "bold", hjust = 0, size = 8.5, colour = "black"),
        axis.text = element_text(colour = INK),
        axis.title.x = element_text(colour = INK),
        panel.grid.major.y = element_blank(),
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_line(colour = "#e6e5e1", linewidth = 0.3),
        panel.spacing.x = unit(1.2, "lines"),
        panel.spacing.y = unit(1.0, "lines"),
        plot.background = element_rect(fill = "white", colour = NA))

if (!dir.exists(OUT_DIR)) dir.create(OUT_DIR, recursive = TRUE)
ggsave(file.path(OUT_DIR, "fig4_pc_loadings.png"), p, width = 13, height = 12, dpi = 300, bg = "white")
ggsave(file.path(OUT_DIR, "fig4_pc_loadings.pdf"), p, width = 13, height = 12, bg = "white")
cat("wrote", file.path(OUT_DIR, "fig4_pc_loadings.{png,pdf}"), "\n")
