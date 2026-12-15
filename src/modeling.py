"""Shared modeling utilities: feature lists, preprocessing, folds, metrics, plots."""
import warnings

import matplotlib

# NumPy 2.0 with Apple's Accelerate BLAS emits spurious "divide by zero / overflow /
# invalid value encountered in matmul" warnings even for plain random matrices on
# macOS. Results are unaffected (scripts assert that all predictions are finite).
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C

TARGET = "gifted_g5"
GROUP = "S9_ID"
N_FOLDS = 5
TOP_SHARE = 0.10  # share of children flagged as highest risk for top-k metrics
METRICS = ["roc_auc", "pr_auc", "brier", "recall_top10", "precision_top10"]

CATEGORICAL = ["X_CHSEX_R", "X_RACETH_R", "X2POVTY", "X12PAR1ED_I", "X12LANGST",
               "X1PUBPRI", "X1LOCALE", "X2DISABL"]


def feature_lists():
    """Numeric and categorical feature names from docs/feature_dictionary.csv."""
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


def make_folds(df):
    """School-grouped, stratified folds. Same seed everywhere, so every script uses identical folds."""
    y = df[TARGET].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=C.RANDOM_SEED)
    return list(splitter.split(df, y, df[GROUP].to_numpy()))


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


def summarize(fold_metrics):
    """Mean and SD of each metric across folds, one row per model."""
    summary = fold_metrics.drop(columns="fold").groupby("model", sort=False).agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary


def format_summary(summary):
    return pd.DataFrame({
        m: summary[f"{m}_mean"].map("{:.3f}".format) + " ± " + summary[f"{m}_std"].map("{:.3f}".format)
        for m in METRICS
    })


def plot_curves(y, predictions, path):
    """Pooled out-of-fold ROC and precision-recall curves for several models."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in predictions.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        ax_pr.plot(rec, prec, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    ax_roc.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    ax_pr.axhline(y.mean(), color="grey", linestyle="--", linewidth=1,
                  label=f"base rate {y.mean():.3f}")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (out-of-fold)")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (out-of-fold)")
    ax_roc.legend(fontsize=8, loc="lower right")
    ax_pr.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
