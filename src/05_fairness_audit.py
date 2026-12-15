"""Fairness audit of the out-of-fold predictions, by race, poverty and sex.

Decision rule
  Each model flags the same share of children that actually took part in a gifted
  program (the base rate, 14.4%): the children with the highest predicted scores.
  This mimics a screening step that fills the same number of seats.

Per group we report
  observed gifted rate, selection rate, TPR (share of gifted children flagged),
  FPR (share of non-gifted children flagged), precision, mean predicted probability
  vs. observed rate (calibration in the large) and within-group ROC-AUC.
Gaps vs. a reference group (White / >=200% of poverty line / male) come with 95%
confidence intervals from a school-cluster bootstrap.

"Blind" models
  lr_full and gru_static are retrained without race and sex (same folds), to see how
  removing these attributes changes accuracy and fairness. SES and poverty stay in.

Important caveat
  The label is program participation, which itself reflects nomination and access.
  Fairness here is measured against that label, not against true ability.

Outputs
  results/05_blind_performance.csv  accuracy of full vs. blind models
  results/05_fairness_by_group.csv  group-level metrics for every model
  results/05_fairness_gaps.csv      gaps vs. reference group with bootstrap 95% CIs
  results/05_fairness_race.png      selection rate and TPR by race
"""
import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

import config as C
from modeling import (GROUP, TARGET, evaluate, feature_lists, format_summary, make_folds,
                      preprocessor, summarize)

gru = importlib.import_module("04_train_gru")

PROTECTED = ["X_RACETH_R", "X_CHSEX_R"]
N_BOOTSTRAP = 500

ATTRIBUTES = {
    "race": ("X_RACETH_R", {1: "White", 2: "Black", 3: "Hispanic", 4: "Hispanic", 5: "Asian",
                            6: "Other", 7: "Other", 8: "Two or more"}, "White"),
    "poverty": ("X2POVTY", {1: "Below poverty", 2: "100-199% poverty", 3: ">=200% poverty"},
                ">=200% poverty"),
    "sex": ("X_CHSEX_R", {1: "Male", 2: "Female"}, "Male"),
}
GROUP_ORDER = {
    "race": ["White", "Black", "Hispanic", "Asian", "Two or more", "Other"],
    "poverty": [">=200% poverty", "100-199% poverty", "Below poverty", "Missing"],
    "sex": ["Male", "Female"],
}


# ---------------------------------------------------------------------------
# Blind models
# ---------------------------------------------------------------------------
def blind_predictions(df):
    numeric, categorical = feature_lists()
    blind_categorical = [c for c in categorical if c not in PROTECTED]
    y = df[TARGET].to_numpy()

    lr = np.full(len(df), np.nan)
    rows = []
    columns = numeric + blind_categorical
    for fold, (train, test) in enumerate(make_folds(df)):
        model = Pipeline([("prep", preprocessor(numeric, blind_categorical, scale=True)),
                          ("model", LogisticRegression(C=0.1, max_iter=5000))])
        model.fit(df.iloc[train][columns], y[train])
        lr[test] = model.predict_proba(df.iloc[test][columns])[:, 1]
        rows.append({"model": "lr_full_blind", "fold": fold, **evaluate(y[test], lr[test])})

    static_numeric, _ = gru.static_columns()
    gru_oof, gru_rows = gru.cross_validate_gru(df, {"gru_static_blind": True}, static_numeric,
                                               blind_categorical, verbose=False)
    return {"lr_full_blind": lr, **gru_oof}, rows + gru_rows


# ---------------------------------------------------------------------------
# Group metrics
# ---------------------------------------------------------------------------
def group_labels(df):
    """{attribute: array of readable group names}, e.g. labels["race"][i] == "Black"."""
    labels = {}
    for attribute, (column, mapping, _) in ATTRIBUTES.items():
        mapped = df[column].map(mapping)
        if attribute == "poverty":
            mapped = mapped.fillna("Missing")
        labels[attribute] = mapped.fillna("Unknown").to_numpy()
    return labels


def flag_top(p, share):
    k = int(round(share * len(p)))
    flags = np.zeros(len(p), dtype=bool)
    flags[np.argsort(-p, kind="stable")[:k]] = True
    return flags


def group_rates(y, flags):
    gifted, not_gifted = y == 1, y == 0
    return {
        "selection_rate": flags.mean(),
        "tpr": flags[gifted].mean() if gifted.any() else np.nan,
        "fpr": flags[not_gifted].mean() if not_gifted.any() else np.nan,
    }


def group_table(y, p, flags, labels, attribute):
    rows = []
    for group in GROUP_ORDER[attribute]:
        mask = labels == group
        if not mask.any():
            continue
        yg, pg, fg = y[mask], p[mask], flags[mask]
        rates = group_rates(yg, fg)
        rows.append({
            "attribute": attribute, "group": group, "n": int(mask.sum()),
            "observed_rate": yg.mean(), **rates,
            "precision": yg[fg].mean() if fg.any() else np.nan,
            "mean_predicted": pg.mean(),
            "calibration_ratio": pg.mean() / yg.mean(),
            "roc_auc": roc_auc_score(yg, pg) if 0 < yg.sum() < len(yg) else np.nan,
        })
    return rows


def gap_estimates(y, flags, labels, reference, groups_present):
    """selection-rate ratio, TPR difference and FPR difference vs. the reference group."""
    ref = group_rates(y[labels == reference], flags[labels == reference])
    out = {}
    for group in groups_present:
        if group == reference:
            continue
        g = group_rates(y[labels == group], flags[labels == group])
        out[(group, "selection_ratio")] = g["selection_rate"] / ref["selection_rate"]
        out[(group, "tpr_diff")] = g["tpr"] - ref["tpr"]
        out[(group, "fpr_diff")] = g["fpr"] - ref["fpr"]
    return out


def bootstrap_gaps(y, flags, labels, reference, groups_present, schools, rng):
    unique_schools = np.unique(schools)
    members = {s: np.flatnonzero(schools == s) for s in unique_schools}
    draws = []
    for _ in range(N_BOOTSTRAP):
        sampled = rng.choice(unique_schools, size=len(unique_schools), replace=True)
        idx = np.concatenate([members[s] for s in sampled])
        draws.append(gap_estimates(y[idx], flags[idx], labels[idx], reference, groups_present))
    return pd.DataFrame(draws)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_race(by_group, models, path):
    race = by_group[by_group["attribute"] == "race"]
    groups = [g for g in GROUP_ORDER["race"] if g in set(race["group"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    width = 0.8 / (len(models) + 1)
    x = np.arange(len(groups))
    observed = race[race["model"] == models[0]].set_index("group").loc[groups, "observed_rate"]
    axes[0].bar(x - 0.4 + width / 2, observed, width, label="observed program rate", color="grey")
    for i, model in enumerate(models, start=1):
        sub = race[race["model"] == model].set_index("group").loc[groups]
        axes[0].bar(x - 0.4 + width * (i + 0.5), sub["selection_rate"], width, label=model)
        axes[1].bar(x - 0.4 + width * (i + 0.5), sub["tpr"], width, label=model)
    axes[0].set(title="Selection rate by race (flag top 14.4%)", ylabel="share of group")
    axes[1].set(title="TPR by race (share of gifted children flagged)", ylabel="TPR")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=20)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy()
    schools = df[GROUP].to_numpy()
    share = y.mean()

    step3 = pd.read_csv(C.DATA_PROCESSED / "oof_predictions.csv")
    step4 = pd.read_csv(C.DATA_PROCESSED / "oof_predictions_dl.csv")
    for preds in (step3, step4):
        assert (preds["CHILDID"].to_numpy() == df["CHILDID"].to_numpy()).all()

    print("training blind models (no race, no sex) ...")
    blind, blind_rows = blind_predictions(df)

    previous = pd.concat([pd.read_csv(C.RESULTS / "03_fold_metrics.csv"),
                          pd.read_csv(C.RESULTS / "04_fold_metrics.csv")])
    keep = previous["model"].isin(["lr_full", "gru_static"])
    performance = summarize(pd.concat([previous[keep], pd.DataFrame(blind_rows)],
                                      ignore_index=True))
    performance.round(4).to_csv(C.RESULTS / "05_blind_performance.csv")

    models = {
        "lr_simple": step3["p_lr_simple"].to_numpy(),
        "lr_full": step3["p_lr_full"].to_numpy(),
        "rf": step3["p_rf"].to_numpy(),
        "gru_static": step4["p_gru_static"].to_numpy(),
        **blind,
    }

    labels = group_labels(df)

    group_rows, gap_rows = [], []
    for model, p in models.items():
        flags = flag_top(p, share)
        for attribute, (_, _, reference) in ATTRIBUTES.items():
            lab = labels[attribute]
            group_rows += [{"model": model, **row}
                           for row in group_table(y, p, flags, lab, attribute)]
            present = [g for g in GROUP_ORDER[attribute] if (lab == g).any() and g != "Missing"]
            point = gap_estimates(y, flags, lab, reference, present)
            boot = bootstrap_gaps(y, flags, lab, reference, present, schools,
                                  np.random.default_rng(C.RANDOM_SEED))
            for (group, metric), value in point.items():
                low, high = np.nanpercentile(boot[(group, metric)], [2.5, 97.5])
                gap_rows.append({"model": model, "attribute": attribute, "group": group,
                                 "reference": reference, "metric": metric,
                                 "estimate": value, "ci_low": low, "ci_high": high})
        print(f"audited {model}")

    by_group = pd.DataFrame(group_rows)
    gaps = pd.DataFrame(gap_rows)
    by_group.round(4).to_csv(C.RESULTS / "05_fairness_by_group.csv", index=False)
    gaps.round(4).to_csv(C.RESULTS / "05_fairness_gaps.csv", index=False)
    plot_race(by_group, ["lr_simple", "lr_full", "gru_static", "gru_static_blind"],
              C.RESULTS / "05_fairness_race.png")

    print("\nAccuracy, full vs. blind (mean ± SD over folds):")
    print(format_summary(performance).to_string())
    print(f"\nRace, flag top {share:.1%}:")
    race = by_group[by_group["attribute"] == "race"]
    print(race.pivot(index="group", columns="model", values="tpr").loc[
        [g for g in GROUP_ORDER["race"] if g in set(race["group"])]].round(3).to_string())
    tpr_gaps = gaps[(gaps["metric"] == "tpr_diff")]
    print("\nTPR gaps vs. reference (estimate [95% CI]):")
    for _, r in tpr_gaps.iterrows():
        print(f"  {r['model']:17s} {r['attribute']:8s} {r['group']:17s} "
              f"{r['estimate']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")


if __name__ == "__main__":
    main()
