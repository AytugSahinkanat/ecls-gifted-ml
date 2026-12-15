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
import warnings

import matplotlib

# NumPy 2.0 with Apple's Accelerate BLAS emits spurious "divide by zero / overflow /
# invalid value encountered in matmul" warnings even for plain random matrices on
# macOS. Results are unaffected (all predictions are checked to be finite below).
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C

TARGET = "gifted_g5"
GROUP = "S9_ID"
N_FOLDS = 5
TOP_SHARE = 0.10  # share of children flagged as highest risk for top-k metrics

CATEGORICAL = ["X_CHSEX_R", "X_RACETH_R", "X2POVTY", "X12PAR1ED_I", "X12LANGST",
               "X1PUBPRI", "X1LOCALE", "X2DISABL"]

# Literature-style baseline: latest pre-target achievement plus demographics and SES.
SIMPLE_NUMERIC = ["X6RTHETK5", "X6MTHETK5", "X12SESL"]
SIMPLE_CATEGORICAL = ["X_CHSEX_R", "X_RACETH_R", "X2POVTY"]


def feature_lists():
    dictionary = pd.read_csv(C.DOCS / "feature_dictionary.csv")
    categorical = [v for v in dictionary["variable"] if v in CATEGORICAL]
    numeric = [v for v in dictionary["variable"] if v not in CATEGORICAL]
    return numeric, categorical


def preprocessor(numeric, categorical, scale):
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value=-1)),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric),
        ("cat", Pipeline(categorical_steps), categorical),
    ])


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


def top_k_metrics(y, p, share=TOP_SHARE):
    """Recall and precision when the top `share` of children by score are flagged."""
    k = int(np.ceil(share * len(y)))
    flagged = np.argsort(-p)[:k]
    hits = y[flagged].sum()
    return hits / y.sum(), hits / k


def evaluate(y, p):
    recall_top, precision_top = top_k_metrics(y, p)
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "recall_top10": recall_top,
        "precision_top10": precision_top,
    }


def plot_curves(y, oof, path):
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in oof.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        ax_pr.plot(rec, prec, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    ax_roc.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    ax_pr.axhline(y.mean(), color="grey", linestyle="--", linewidth=1,
                  label=f"base rate {y.mean():.3f}")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (out-of-fold)")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (out-of-fold)")
    for ax in (ax_roc, ax_pr):
        ax.legend(fontsize=8, loc="lower right" if ax is ax_roc else "upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy()
    groups = df[GROUP].to_numpy()
    numeric, categorical = feature_lists()
    models = build_models(numeric, categorical)
    print(f"{len(df)} children, {y.sum()} gifted ({y.mean():.1%}), "
          f"{len(numeric)} numeric + {len(categorical)} categorical features, "
          f"{len(np.unique(groups))} schools")

    folds = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                      random_state=C.RANDOM_SEED).split(df, y, groups))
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
    summary = fold_metrics.drop(columns="fold").groupby("model", sort=False).agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    fold_metrics.to_csv(C.RESULTS / "03_fold_metrics.csv", index=False)
    summary.round(4).to_csv(C.RESULTS / "03_model_comparison.csv")
    plot_curves(y, oof, C.RESULTS / "03_roc_pr.png")

    predictions = df[["CHILDID", GROUP, TARGET]].copy()
    predictions["fold"] = fold_ids
    for name, p in oof.items():
        predictions[f"p_{name}"] = p
    predictions.to_csv(C.DATA_PROCESSED / "oof_predictions.csv", index=False)

    display = pd.DataFrame({
        metric: summary[f"{metric}_mean"].map("{:.3f}".format) + " ± "
        + summary[f"{metric}_std"].map("{:.3f}".format)
        for metric in ["roc_auc", "pr_auc", "brier", "recall_top10", "precision_top10"]
    })
    print("\nModel comparison (mean ± SD over folds):")
    print(display.to_string())
    print(f"\nbase rate (PR-AUC of a random model): {y.mean():.3f}")


if __name__ == "__main__":
    main()
