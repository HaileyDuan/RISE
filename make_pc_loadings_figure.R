#!/usr/bin/env Rscript
# make_pc_loadings_figure.R
# =========================
# PC1-PC3 loadings per apnea type as horizontal bar plots (replaces the PC table in the
# paper). One panel per apnea type x PC; predictors in the same order in every panel.
# The three largest |loadings| -- the ones the PC is named from (pc_names.csv) -- are
# drawn in the accent colour and labelled; the rest are grey.
#
# Reads cvd_outcomes/<type>/pca_loadings.csv and pc_names.csv;
# writes figures_deviance/fig_pc_loadings.{png,pdf}.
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
               panel = sprintf("%s · %s (%.1f%%)\n%s", APNEA_TYPES[[t]], pc, 100 * ve[[pc]], paste(strwrap(nm, 42), collapse = "\n")))
  }))
}))
missing <- setdiff(unique(d$predictor), names(PREDICTORS))
if (length(missing)) stop("no display label for: ", paste(missing, collapse = ", "))

d <- d |>
  group_by(apnea_type, pc) |>
  mutate(top3 = rank(-abs(loading), ties.method = "first") <= 3) |>
  ungroup() |>
  mutate(label = factor(PREDICTORS[predictor], levels = rev(PREDICTORS)),
         panel = factor(panel, levels = unique(panel)))

lim <- ceiling(max(abs(d$loading)) * 10) / 10

p <- ggplot(d, aes(x = loading, y = label, fill = top3)) +
  geom_vline(xintercept = 0, colour = INK, linewidth = 0.4) +
  geom_col(width = 0.72) +
  geom_text(data = filter(d, top3), aes(label = sprintf("%+.2f", loading),
                                         hjust = ifelse(loading > 0, -0.15, 1.15)),
            size = 2.6, colour = INK) +
  facet_wrap(~ panel, ncol = 3) +
  scale_fill_manual(values = c(`TRUE` = ACCENT, `FALSE` = MUTED), guide = "none") +
  scale_x_continuous(limits = c(-lim - 0.12, lim + 0.12), breaks = round(seq(-lim, lim, by = 0.2), 1), labels = function(x) sprintf("%.1f", x)) +
  labs(x = "Loading", y = NULL,
       title = "Principal-component loadings of the add-one deviance-explained profiles",
       subtitle = "Blue: the three largest loadings, used to name each component. Percent = variance explained.") +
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
ggsave(file.path(OUT_DIR, "fig_pc_loadings.png"), p, width = 10, height = 11, dpi = 300, bg = "white")
ggsave(file.path(OUT_DIR, "fig_pc_loadings.pdf"), p, width = 10, height = 11, bg = "white")
cat("wrote", file.path(OUT_DIR, "fig_pc_loadings.{png,pdf}"), "\n")
