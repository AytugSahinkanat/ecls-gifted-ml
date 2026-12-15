"""Train baseline and ML models that predict grade-5 gifted participation.

Models
  lr_simple : logistic regression on a small, literature-style feature set
              (grade-2 reading/math scores, demographics, SES), similar to
              Grissom & Redding (2016)
  lr_full   : L2-regularized logistic regression on all features
  rf        : random forest
  hgb       : histogram gradient boosting (scikit-learn's LightGBM-style model)
  mlp       : multilayer perceptron

Validation
  5-fold StratifiedGroupKFold grouped by grade-5 school (S9_ID), so children from
  the same school never appear in both the training and the test fold.
  All preprocessing (imputation, scaling, one-hot encoding) is fit inside each
  training fold only.

Outputs
  results/03_model_comparison.csv   mean and SD of each metric across folds
  results/03_fold_metrics.csv       metrics per model and fold
  results/03_roc_pr.png             pooled out-of-fold ROC and PR curves
  data/processed/oof_predictions.csv  out-of-fold probabilities (used later for fairness)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

import config as C
from modeling import (GROUP, N_FOLDS, TARGET, evaluate, feature_lists, format_summary,
                      make_folds, plot_curves, preprocessor, summarize)

# Literature-style baseline: latest pre-target achievement plus demographics and SES.
SIMPLE_NUMERIC = ["X6RTHETK5", "X6MTHETK5", "X12SESL"]
SIMPLE_CATEGORICAL = ["X_CHSEX_R", "X_RACETH_R", "X2POVTY"]


def build_models(numeric, categorical):
    seed = C.RANDOM_SEED
    return {
        "lr_simple": (SIMPLE_NUMERIC + SIMPLE_CATEGORICAL, Pipeline([
            ("prep", preprocessor(SIMPLE_NUMERIC, SIMPLE_CATEGORICAL, scale=True)),
            ("model", LogisticRegression(max_iter=2000)),
        ])),
        "lr_full": (numeric + categorical, Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=True)),
            ("model", LogisticRegression(C=0.1, max_iter=5000)),
        ])),
        "rf": (numeric + categorical, Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=False)),
            ("model", RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                             n_jobs=-1, random_state=seed)),
        ])),
        "hgb": (numeric + categorical, Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=False)),
            ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500,
                                                     early_stopping=True,
                                                     validation_fraction=0.15,
                                                     l2_regularization=1.0,
                                                     random_state=seed)),
        ])),
        "mlp": (numeric + categorical, Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=True)),
            ("model", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                    early_stopping=True, validation_fraction=0.15,
                                    max_iter=500, random_state=seed)),
        ])),
    }


def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy()
    numeric, categorical = feature_lists()
    models = build_models(numeric, categorical)
    print(f"{len(df)} children, {y.sum()} gifted ({y.mean():.1%}), "
          f"{len(numeric)} numeric + {len(categorical)} categorical features, "
          f"{df[GROUP].nunique()} schools")

    folds = make_folds(df)
    oof = {name: np.full(len(df), np.nan) for name in models}
    fold_ids = np.full(len(df), -1)
    rows = []
    for fold, (train, test) in enumerate(folds):
        fold_ids[test] = fold
        for name, (columns, pipeline) in models.items():
            pipeline.fit(df.iloc[train][columns], y[train])
            p = pipeline.predict_proba(df.iloc[test][columns])[:, 1]
            assert np.isfinite(p).all(), f"non-finite predictions from {name}"
            oof[name][test] = p
            rows.append({"model": name, "fold": fold, **evaluate(y[test], p)})
        print(f"fold {fold + 1}/{N_FOLDS} done (test n={len(test)}, gifted={y[test].sum()})")

    fold_metrics = pd.DataFrame(rows)
    summary = summarize(fold_metrics)
    # Rounded so parallel floating-point noise does not show up as diffs between runs.
    fold_metrics.round(6).to_csv(C.RESULTS / "03_fold_metrics.csv", index=False)
    summary.round(4).to_csv(C.RESULTS / "03_model_comparison.csv")
    plot_curves(y, oof, C.RESULTS / "03_roc_pr.png")

    predictions = df[["CHILDID", GROUP, TARGET]].copy()
    predictions["fold"] = fold_ids
    for name, p in oof.items():
        predictions[f"p_{name}"] = p
    predictions.to_csv(C.DATA_PROCESSED / "oof_predictions.csv", index=False)

    print("\nModel comparison (mean ± SD over folds):")
    print(format_summary(summary).to_string())
    print(f"\nbase rate (PR-AUC of a random model): {y.mean():.3f}")


if __name__ == "__main__":
    main()
