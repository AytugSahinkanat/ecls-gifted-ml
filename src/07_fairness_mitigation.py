"""Fairness mitigation: can a different decision rule close the gaps, and at what cost?

All strategies flag the same number of children (the base rate, 14.4%), so they
compete for the same "seats" and differ only in who gets them.

Strategies (applied to the out-of-fold scores of lr_full and gru_static)
  single_threshold   one cut-off for everybody (the step-05 setting)
  equal_tpr_poverty  a separate cut-off per poverty group, chosen so every group
                     has the same TPR ("equal opportunity", Hardt et al. 2016)
  equal_tpr_race     the same, per race/ethnicity group
  context_norms      "local norms": flag the top 14.4% within each quartile of the
                     school's free-lunch share, so children are compared with
                     children in similar schools. True within-school norms are not
                     possible here: the sample has a median of 1 child per school.

Honest estimation
  Group cut-offs need labels, so they are learned on the four other folds and only
  then applied to the held-out fold (cross-fitting). The held-out labels are never
  used to set its own cut-offs. context_norms uses no labels.

Caveat for the report
  equal_tpr_race uses race at decision time; in the US this is legally contested
  (disparate treatment). Poverty-based rules and context norms are the practical
  options; race-based thresholds are reported as a benchmark.

Outputs
  results/07_mitigation_summary.csv    overall TPR/precision and key gaps per strategy
  results/07_mitigation_by_group.csv   group-level selection rate and TPR per strategy
  results/07_mitigation_gaps.csv       gaps vs. reference groups with bootstrap 95% CIs
  results/07_mitigation_tpr.png        TPR by poverty and race group, gru_static
"""
import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from modeling import GROUP, TARGET, make_folds

audit = importlib.import_module("05_fairness_audit")

MODELS = {"lr_full": "oof_predictions.csv", "gru_static": "oof_predictions_dl.csv"}
STRATEGIES = ["single_threshold", "equal_tpr_poverty", "equal_tpr_race", "context_norms"]


# ---------------------------------------------------------------------------
# Decision rules
# ---------------------------------------------------------------------------
def equal_tpr_cutoffs(p, y, groups, share):
    """Per-group cut-offs that give every group the same TPR while flagging `share` overall.

    For a common target TPR t, group g's cut-off is the (1 - t) quantile of the scores
    of its gifted children. t is found by bisection so that the overall selection
    share matches `share`.
    """
    names = np.unique(groups)
    gifted_scores = {g: p[(groups == g) & (y == 1)] for g in names}

    def cutoffs(t):
        return {g: np.quantile(s, 1 - t) if len(s) else np.inf for g, s in gifted_scores.items()}

    def selected(t):
        c = cutoffs(t)
        return np.mean(p >= np.array([c[g] for g in groups]))

    low, high = 0.0, 1.0
    for _ in range(50):
        mid = (low + high) / 2
        if selected(mid) < share:
            low = mid
        else:
            high = mid
    return cutoffs((low + high) / 2)


def cross_fitted_equal_tpr(p, y, groups, folds, share):
    """Learn cut-offs on the other folds, apply them to each held-out fold."""
    flags = np.zeros(len(p), dtype=bool)
    for train, test in folds:
        cut = equal_tpr_cutoffs(p[train], y[train], groups[train], share)
        fallback = np.quantile(p[train], 1 - share)
        flags[test] = p[test] >= np.array([cut.get(g, fallback) for g in groups[test]])
    return flags


def context_norm_flags(p, context, share):
    """Flag the top `share` within each school-context stratum."""
    flags = np.zeros(len(p), dtype=bool)
    for stratum in np.unique(context):
        idx = np.flatnonzero(context == stratum)
        flags[idx[audit.flag_top(p[idx], share)]] = True
    return flags


def make_decisions(p, y, labels, folds, context, share):
    """{strategy: boolean flags} for every strategy, flagging about `share` of children."""
    return {
        "single_threshold": audit.flag_top(p, share),
        "equal_tpr_poverty": cross_fitted_equal_tpr(p, y, labels["poverty"], folds, share),
        "equal_tpr_race": cross_fitted_equal_tpr(p, y, labels["race"], folds, share),
        "context_norms": context_norm_flags(p, context, share),
    }


def school_context(df):
    quartile = pd.qcut(df["X2FLCH2_I"], 4, labels=["Q1 (low FRL)", "Q2", "Q3", "Q4 (high FRL)"])
    return quartile.astype(str).replace("nan", "Missing").to_numpy()


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_tpr(by_group, model, path):
    sub = by_group[by_group["model"] == model]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, attribute in zip(axes, ["poverty", "race"]):
        groups = [g for g in audit.GROUP_ORDER[attribute]
                  if g in set(sub.loc[sub["attribute"] == attribute, "group"]) and g != "Missing"]
        x = np.arange(len(groups))
        width = 0.8 / len(STRATEGIES)
        for i, strategy in enumerate(STRATEGIES):
            rows = sub[(sub["attribute"] == attribute) & (sub["strategy"] == strategy)]
            tpr = rows.set_index("group").loc[groups, "tpr"]
            ax.bar(x - 0.4 + width * (i + 0.5), tpr, width, label=strategy)
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=15)
        ax.set(title=f"TPR by {attribute} ({model}, flag top 14.4%)", ylabel="TPR", ylim=(0, 0.85))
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
    folds = make_folds(df)
    labels = audit.group_labels(df)
    context = school_context(df)

    summary_rows, group_rows, gap_rows = [], [], []
    for model, file in MODELS.items():
        preds = pd.read_csv(C.DATA_PROCESSED / file)
        assert (preds["CHILDID"].to_numpy() == df["CHILDID"].to_numpy()).all()
        p = preds[f"p_{model}"].to_numpy()

        decisions = make_decisions(p, y, labels, folds, context, share)
        for strategy, flags in decisions.items():
            row = {"model": model, "strategy": strategy, "selected_share": flags.mean(),
                   "gifted_found": int(y[flags].sum()), "tpr": flags[y == 1].mean(),
                   "precision": y[flags].mean()}
            for attribute, (_, _, reference) in audit.ATTRIBUTES.items():
                lab = labels[attribute]
                group_rows += [{"model": model, "strategy": strategy, **r}
                               for r in audit.group_table(y, p, flags, lab, attribute)]
                present = [g for g in audit.GROUP_ORDER[attribute]
                           if (lab == g).any() and g != "Missing"]
                point = audit.gap_estimates(y, flags, lab, reference, present)
                boot = audit.bootstrap_gaps(y, flags, lab, reference, present, schools,
                                            np.random.default_rng(C.RANDOM_SEED))
                for (group, metric), value in point.items():
                    low, high = np.nanpercentile(boot[(group, metric)], [2.5, 97.5])
                    gap_rows.append({"model": model, "strategy": strategy,
                                     "attribute": attribute, "group": group,
                                     "reference": reference, "metric": metric,
                                     "estimate": value, "ci_low": low, "ci_high": high})
            row["tpr_gap_below_poverty"] = point_gap(gap_rows, model, strategy, "Below poverty")
            row["tpr_gap_black"] = point_gap(gap_rows, model, strategy, "Black")
            row["tpr_gap_hispanic"] = point_gap(gap_rows, model, strategy, "Hispanic")
            summary_rows.append(row)
        print(f"evaluated {model}")

    summary = pd.DataFrame(summary_rows)
    by_group = pd.DataFrame(group_rows)
    gaps = pd.DataFrame(gap_rows)
    summary.round(4).to_csv(C.RESULTS / "07_mitigation_summary.csv", index=False)
    by_group.round(4).to_csv(C.RESULTS / "07_mitigation_by_group.csv", index=False)
    gaps.round(4).to_csv(C.RESULTS / "07_mitigation_gaps.csv", index=False)
    plot_tpr(by_group, "gru_static", C.RESULTS / "07_mitigation_tpr.png")

    print("\nSame number of seats (14.4%); TPR gaps vs. White / >=200% poverty:")
    print(summary.round(3).to_string(index=False))
    tpr = gaps[gaps["metric"] == "tpr_diff"]
    print("\nTPR gaps with 95% CI:")
    for _, r in tpr[tpr["group"].isin(["Below poverty", "Black", "Hispanic", "Asian"])].iterrows():
        print(f"  {r['model']:10s} {r['strategy']:18s} {r['group']:14s} "
              f"{r['estimate']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")


def point_gap(gap_rows, model, strategy, group):
    for r in gap_rows:
        if (r["model"], r["strategy"], r["group"], r["metric"]) == (model, strategy, group,
                                                                    "tpr_diff"):
            return r["estimate"]
    return np.nan


if __name__ == "__main__":
    main()
