# RISE: micRostructure Inference from Sleep stagEs

Code and summary results for "Predicting Onset of Sleep Apnea Using a Poisson Generalized Linear Model".

**No patient-level data are included.** Per-subject files (deviance results, covariates, CVD outcomes,
IoU per subject, cluster/octant assignments) are excluded under the Human Sleep Project / BDSP data use
agreement and are available to authorized collaborators separately.

## Where the paper's numbers come from
| Paper item | Code | Summary results here |
|---|---|---|
| Table 2; Figs. 2, 3, S3 (deviance explained) | Per-subject model fits: script to be added (the fits were run separately and saved as per-subject results, which are not included). Figures and summaries: `predictors.py` (predictor definitions), `make_deviance_figures.py` | `figures_deviance/fig2_*`, `fig3_*`, `figS3_*` |
| Table 3 (event prediction, IoU) | `analysis_iou_new.py` | `iou_new_summary.csv` |
| Tables S1, S2 (clustering) | `datarunningforproject/` (`clustering_analysis.py`, `alt_clustering_tuned.py`, `meanshift_pca_signed_log1p.py`, `pvclust_au.R`) | `datarunningforproject/outputs/` |
| Fig. S2 (correlation) | `datarunningforproject/make_figS2_correlation.py` | `datarunningforproject/outputs/figS2_correlation/` |
| Table S3 (sign-split octants, unadjusted CVD) | `analyze_cvd_outcomes.R` | `cvd_outcomes/` |
| Table 4 and single-PC results (age/sex-adjusted) | `analyze_outcomes_age_sex.R` | `outcomes_age_sex/summary_*.csv` |
| PC names, Fig. 4, Fig. S4 (octant atlas) | `make_figure4_pc_loadings.R`, `make_octant_atlas.R` | `pc_names.csv`, `figures_deviance/fig4_pc_loadings.png`, `figures_deviance/fig_octant_atlas_all.png` |
| Fig. 1 | `make_figure1_schematic.py` | `figures_deviance/fig1_schematic.png` |

`cvd_outcomes_covariates/` is an earlier version of the adjusted analysis, superseded by `outcomes_age_sex/`.

## Environment
Python 3.11 (pandas, numpy, scipy, scikit-learn, statsmodels, matplotlib, mne, neurokit2, umap-learn, hdbscan, firthmodels);
R (survival, tidycmprsk, pvclust, ggplot2, patchwork). Scripts expect the data files in the project folder.
