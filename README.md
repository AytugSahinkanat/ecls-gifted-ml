# ECLS-K:2011 – Predicting gifted program participation with ML/DL and auditing fairness

This repository contains the machine learning and deep learning analyses that predict
gifted program participation from early-grade data, using the ECLS-K:2011 (NCES)
public-use file. Findings are compiled into Word reports in English and Turkish; writing the paper is out
of scope for this repository.

## Research questions

1. How well do kindergarten–grade 2 data predict gifted program participation in grade 5?
   (logistic regression baseline, tree-based ML, longitudinal DL)
2. Are these models fair across race, poverty and sex groups?
   (group-wise TPR/FPR, selection rate, calibration)
3. Which variables drive the predictions? (SHAP)
4. Can a different decision rule close the gaps, and at what cost? (mitigation)
5. How do the results relate to the classical regression approach of earlier ECLS-K studies?

## Data

- Source: ECLS-K:2011 Kindergarten–Fifth Grade Public-Use File (NCES 2019-050)
- Download: https://nces.ed.gov/ecls/dataproducts.asp
- Raw and derived data are **not** committed (`data/` is git-ignored). The scripts
  download the data from NCES and rebuild everything.

## Setup

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

## Pipeline

```bash
.venv/bin/python src/01_parse_layout.py   # download data, parse the record layout
.venv/bin/python src/02_prepare_data.py   # build the modeling dataset
.venv/bin/python src/03_train_models.py   # baseline + ML models, school-grouped 5-fold CV
.venv/bin/python src/04_train_gru.py      # longitudinal GRU over the K–grade 2 waves
.venv/bin/python src/05_fairness_audit.py  # group TPR/FPR/selection gaps, models without race/sex
.venv/bin/python src/06_shap_analysis.py   # out-of-fold SHAP importance (gradient boosting)
.venv/bin/python src/07_fairness_mitigation.py  # group thresholds / context norms vs. one cut-off

# Robustness checks
.venv/bin/python src/08_survey_weights.py   # survey-weighted accuracy and fairness (design-based CIs)
.venv/bin/python src/09_sensitivity.py      # seat-share sensitivity, race x poverty cells
.venv/bin/python src/10_tuning.py           # nested hyperparameter tuning (~3 min)
.venv/bin/python src/11_alternative_label.py  # achievement-based label, "missed talent"

# Comparison with the classical approach
.venv/bin/python src/13_classical_comparison.py  # survey-weighted logistic replication, out-of-sample comparison

# Findings report (English and Turkish)
.venv/bin/python src/14_report_figures.py   # figures in report/figures/en and report/figures/tr
.venv/bin/python src/15_build_report.py     # report/ECLS-K_gifted_ML_findings_{EN,TR}.docx
```

The reports and their figures are written to `report/`, which is not committed: run
steps 14–15 to build them. Every number in the reports is read from `results/*.csv`;
rerun steps 14–15 after any change to the analysis. Word asks to update fields when a
report is opened: accept it to fill in the table of contents. Labels, number formats and translations for the two
languages live in `src/report_i18n.py`.

Shared feature lists, preprocessing, folds and metrics live in `src/modeling.py`, so
every step uses identical school-grouped folds.

## Layout

```
src/        analysis scripts
docs/       variable lists and notes
results/    tables and figures (small outputs)
report/     Word reports (EN, TR) and their figures (generated, git-ignored)
data/       raw and processed data (git-ignored)
```
