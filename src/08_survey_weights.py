"""Survey-weighted estimates: do the findings hold for the US population of children?

ECLS-K:2011 is a complex sample. Unweighted results describe the sample; weighted
results estimate the national population (children in schools with a gifted
program). The grade-5 child weight W9C19P_9T90 is positive for children with
complete grade-5 child, parent and teacher data (5,764 of 8,416 here); the others
get weight 0 and drop out of weighted estimates.

What is weighted
  1. Evaluation: ROC-AUC, PR-AUC, Brier and top-10% metrics of the existing
     out-of-fold predictions, with sample weights.
  2. Fairness: weighted group TPR and selection rate under the one-cut-off and the
     equal-TPR-by-poverty rules from step 07.
  3. Training (sensitivity): lr_full and hgb refit with sample weights on the same
     folds, to see whether weighting the loss changes accuracy.

Uncertainty
  Weighted gaps get 95% CIs from a design-based (Rao-Wu rescaling) bootstrap over
  the Taylor-series strata (W9C19P_9T9STR) and PSUs (W9C19P_9T9PSU).

Outputs
  results/08_weighted_performance.csv   unweighted vs. weighted accuracy
  results/08_weighted_fairness.csv      weighted group TPR / selection rate
  results/08_weighted_gaps.csv          weighted TPR gaps with design-based 95% CIs
"""
import importlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

import config as C
from modeling import TARGET, TOP_SHARE, feature_lists, make_folds, preprocessor

audit = importlib.import_module("05_fairness_audit")
mitigation = importlib.import_module("07_fairness_mitigation")

WEIGHT, STRATUM, PSU = "W9C19P_9T90", "W9C19P_9T9STR", "W9C19P_9T9PSU"
N_BOOTSTRAP = 500
GAP_GROUPS = {"poverty": ["Below poverty", "100-199% poverty"], "race": ["Black", "Hispanic", "Asian"]}


# ---------------------------------------------------------------------------
# Weighted metrics
# ---------------------------------------------------------------------------
def weighted_top_k(y, p, w, share=TOP_SHARE):
    """Recall and precision when the top `share` of the weighted population is flagged."""
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(w[order]) / w.sum()
    flagged = order[: np.searchsorted(cum, share) + 1]
    hits = (w[flagged] * y[flagged]).sum()
    return hits / (w * y).sum(), hits / w[flagged].sum()


def weighted_evaluate(y, p, w):
    recall_top, precision_top = weighted_top_k(y, p, w)
    return {
        "roc_auc": roc_auc_score(y, p, sample_weight=w),
        "pr_auc": average_precision_score(y, p, sample_weight=w),
        "brier": brier_score_loss(y, p, sample_weight=w),
        "recall_top10": recall_top,
        "precision_top10": precision_top,
    }


def weighted_rates(y, flags, w):
    gifted = y == 1
    return {"selection_rate": np.average(flags, weights=w),
            "tpr": np.average(flags[gifted], weights=w[gifted])}


def weighted_gaps(y, flags, w, labels):
    out = {}
    for attribute, groups in GAP_GROUPS.items():
        reference = audit.ATTRIBUTES[attribute][2]
        lab = labels[attribute]
        ref = weighted_rates(y[lab == reference], flags[lab == reference], w[lab == reference])
        for g in groups:
            m = lab == g
            out[(attribute, g)] = weighted_rates(y[m], flags[m], w[m])["tpr"] - ref["tpr"]
    return out


def rao_wu_weights(w, strata, psus, rng):
    """One set of Rao-Wu rescaling bootstrap weights (n_h - 1 PSUs drawn per stratum)."""
    new = np.zeros_like(w)
    for h in np.unique(strata):
        in_h = strata == h
        units = np.unique(psus[in_h])
        n_h = len(units)
        if n_h < 2:
            new[in_h] = w[in_h]
            continue
        counts = pd.Series(rng.choice(units, size=n_h - 1, replace=True)).value_counts()
        for u in units:
            m = in_h & (psus == u)
            new[m] = w[m] * counts.get(u, 0) * n_h / (n_h - 1)
    return new


# ---------------------------------------------------------------------------
# Weighted training (sensitivity)
# ---------------------------------------------------------------------------
def weighted_training(df, y, w):
    numeric, categorical = feature_lists()
    columns = numeric + categorical
    models = {
        "lr_full_weighted_fit": lambda: Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=True)),
            ("model", LogisticRegression(C=0.1, max_iter=5000))]),
        "hgb_weighted_fit": lambda: Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=False)),
            ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500,
                                                     early_stopping=True,
                                                     validation_fraction=0.15,
                                                     l2_regularization=1.0,
                                                     random_state=C.RANDOM_SEED))]),
    }
    oof = {name: np.full(len(df), np.nan) for name in models}
    for train, test in make_folds(df):
        train = train[w[train] > 0]
        for name, build in models.items():
            model = build()
            model.fit(df.iloc[train][columns], y[train], model__sample_weight=w[train])
            oof[name][test] = model.predict_proba(df.iloc[test][columns])[:, 1]
    return oof


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy()
    w_all = df[WEIGHT].to_numpy()
    folds = make_folds(df)
    labels_all = audit.group_labels(df)
    context = mitigation.school_context(df)
    share = y.mean()

    step3 = pd.read_csv(C.DATA_PROCESSED / "oof_predictions.csv")
    step4 = pd.read_csv(C.DATA_PROCESSED / "oof_predictions_dl.csv")
    predictions = {"lr_simple": step3["p_lr_simple"].to_numpy(),
                   "lr_full": step3["p_lr_full"].to_numpy(),
                   "rf": step3["p_rf"].to_numpy(),
                   "hgb": step3["p_hgb"].to_numpy(),
                   "gru_static": step4["p_gru_static"].to_numpy()}
    print("refitting lr_full and hgb with sample weights ...")
    predictions.update(weighted_training(df, y, w_all))

    pos = w_all > 0
    yw, ww = y[pos], w_all[pos]
    print(f"children with a positive weight: {pos.sum()} of {len(df)}; "
          f"unweighted gifted rate {yw.mean():.3f}, weighted {np.average(yw, weights=ww):.3f}")

    perf_rows = []
    for name, p in predictions.items():
        ones = np.ones(pos.sum())
        perf_rows.append({"model": name, "estimate": "unweighted, weight>0 subsample",
                          **weighted_evaluate(yw, p[pos], ones)})
        perf_rows.append({"model": name, "estimate": "weighted (population)",
                          **weighted_evaluate(yw, p[pos], ww)})
    performance = pd.DataFrame(perf_rows)
    performance.round(4).to_csv(C.RESULTS / "08_weighted_performance.csv", index=False)

    strata = df.loc[pos, STRATUM].to_numpy()
    psus = df.loc[pos, PSU].to_numpy()
    labels = {a: lab[pos] for a, lab in labels_all.items()}
    fair_rows, gap_rows = [], []
    for name in ["lr_full", "gru_static"]:
        decisions = mitigation.make_decisions(predictions[name], y, labels_all, folds, context, share)
        for strategy in ["single_threshold", "equal_tpr_poverty"]:
            flags = decisions[strategy][pos]
            for attribute in ["poverty", "race", "sex"]:
                for g in audit.GROUP_ORDER[attribute]:
                    m = labels[attribute] == g
                    if m.sum() == 0 or g == "Missing":
                        continue
                    fair_rows.append({"model": name, "strategy": strategy, "attribute": attribute,
                                      "group": g, "n": int(m.sum()),
                                      "weighted_observed_rate": np.average(yw[m], weights=ww[m]),
                                      **weighted_rates(yw[m], flags[m], ww[m])})
            point = weighted_gaps(yw, flags, ww, labels)
            rng = np.random.default_rng(C.RANDOM_SEED)
            draws = pd.DataFrame([weighted_gaps(yw, flags, rao_wu_weights(ww, strata, psus, rng),
                                                labels) for _ in range(N_BOOTSTRAP)])
            for key, value in point.items():
                low, high = np.nanpercentile(draws[key], [2.5, 97.5])
                gap_rows.append({"model": name, "strategy": strategy, "attribute": key[0],
                                 "group": key[1], "reference": audit.ATTRIBUTES[key[0]][2],
                                 "weighted_tpr_gap": value, "ci_low": low, "ci_high": high})
        print(f"weighted fairness for {name} done")

    fairness = pd.DataFrame(fair_rows)
    gaps = pd.DataFrame(gap_rows)
    fairness.round(4).to_csv(C.RESULTS / "08_weighted_fairness.csv", index=False)
    gaps.round(4).to_csv(C.RESULTS / "08_weighted_gaps.csv", index=False)

    print("\nAccuracy on the weight>0 subsample, unweighted vs. weighted:")
    print(performance.pivot(index="model", columns="estimate", values=["roc_auc", "pr_auc"])
          .round(3).to_string())
    print("\nWeighted TPR gaps (design-based 95% CI):")
    for _, r in gaps.iterrows():
        print(f"  {r['model']:10s} {r['strategy']:18s} {r['group']:17s} "
              f"{r['weighted_tpr_gap']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")


if __name__ == "__main__":
    main()
