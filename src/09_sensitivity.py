"""Sensitivity checks for the fairness findings.

1. Seat share: steps 05/07 flag 14.4% of children (the base rate). Here the share
   is varied (5%, 10%, 14.4%, 20%, 30%) for the one-cut-off and equal-TPR rules.
2. Intersectional groups: race x poverty cells (White, Black, Hispanic, Asian x
   three poverty levels). Does the poverty-based rule also help, e.g., poor
   Hispanic children? Cells with fewer than 20 gifted children are marked as
   unreliable.

Outputs
  results/09_share_sensitivity.csv   overall TPR/precision and gaps per share and rule
  results/09_intersectional.csv      TPR per race x poverty cell with 95% CIs
  results/09_share_sensitivity.png   poverty and race TPR gaps vs. share
"""
import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from modeling import GROUP, TARGET, make_folds

audit = importlib.import_module("05_fairness_audit")
mitigation = importlib.import_module("07_fairness_mitigation")

SHARES = [0.05, 0.10, None, 0.20, 0.30]  # None = base rate
MODELS = {"lr_full": ("oof_predictions.csv", "p_lr_full"),
          "gru_static": ("oof_predictions_dl.csv", "p_gru_static")}
RULES = ["single_threshold", "equal_tpr_poverty", "equal_tpr_race"]
RACES = ["White", "Black", "Hispanic", "Asian"]
POVERTY = [">=200% poverty", "100-199% poverty", "Below poverty"]
MIN_GIFTED = 20
N_BOOTSTRAP = 500


def tpr(y, flags):
    return flags[y == 1].mean()


def tpr_gap(y, flags, lab, group, reference):
    return tpr(y[lab == group], flags[lab == group]) - tpr(y[lab == reference], flags[lab == reference])


def cluster_bootstrap_tpr(y, flags, mask, schools, rng):
    """95% CI of TPR within `mask`, resampling schools."""
    unique = np.unique(schools[mask])
    members = {s: np.flatnonzero(mask & (schools == s)) for s in unique}
    draws = []
    for _ in range(N_BOOTSTRAP):
        idx = np.concatenate([members[s] for s in rng.choice(unique, len(unique), replace=True)])
        if y[idx].sum() > 0:
            draws.append(tpr(y[idx], flags[idx]))
    return np.percentile(draws, [2.5, 97.5])


def plot_shares(table, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, column, title in zip(axes, ["gap_below_poverty", "gap_black", "gap_hispanic"],
                                 ["Below poverty vs. >=200%", "Black vs. White",
                                  "Hispanic vs. White"]):
        for rule in RULES:
            sub = table[(table["model"] == "gru_static") & (table["rule"] == rule)]
            ax.plot(sub["share"], sub[column], marker="o", label=rule)
        ax.axhline(0, color="grey", linewidth=1)
        ax.set(title=f"TPR gap: {title}", xlabel="share of children flagged")
    axes[0].set_ylabel("TPR difference (gru_static)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy()
    schools = df[GROUP].to_numpy()
    folds = make_folds(df)
    labels = audit.group_labels(df)
    context = mitigation.school_context(df)
    base = y.mean()

    share_rows, cell_rows = [], []
    for model, (file, column) in MODELS.items():
        p = pd.read_csv(C.DATA_PROCESSED / file)[column].to_numpy()
        for share in SHARES:
            s = base if share is None else share
            decisions = mitigation.make_decisions(p, y, labels, folds, context, s)
            for rule in RULES:
                flags = decisions[rule]
                share_rows.append({
                    "model": model, "share": round(s, 3), "rule": rule,
                    "selected_share": flags.mean(), "gifted_found": int(y[flags].sum()),
                    "tpr": tpr(y, flags), "precision": y[flags].mean(),
                    "gap_below_poverty": tpr_gap(y, flags, labels["poverty"], "Below poverty",
                                                 ">=200% poverty"),
                    "gap_black": tpr_gap(y, flags, labels["race"], "Black", "White"),
                    "gap_hispanic": tpr_gap(y, flags, labels["race"], "Hispanic", "White"),
                })
                if share is None and model == "gru_static":
                    rng = np.random.default_rng(C.RANDOM_SEED)
                    for race in RACES:
                        for pov in POVERTY:
                            m = (labels["race"] == race) & (labels["poverty"] == pov)
                            n_gifted = int(y[m].sum())
                            low, high = cluster_bootstrap_tpr(y, flags, m, schools, rng)
                            cell_rows.append({"model": model, "rule": rule, "race": race,
                                              "poverty": pov, "n": int(m.sum()),
                                              "gifted": n_gifted, "tpr": tpr(y[m], flags[m]),
                                              "ci_low": low, "ci_high": high,
                                              "reliable": n_gifted >= MIN_GIFTED})
        print(f"{model} done")

    shares = pd.DataFrame(share_rows)
    cells = pd.DataFrame(cell_rows)
    shares.round(4).to_csv(C.RESULTS / "09_share_sensitivity.csv", index=False)
    cells.round(4).to_csv(C.RESULTS / "09_intersectional.csv", index=False)
    plot_shares(shares, C.RESULTS / "09_share_sensitivity.png")

    print("\nShare sensitivity (gru_static):")
    print(shares[shares["model"] == "gru_static"].drop(columns="model").round(3).to_string(index=False))
    print("\nIntersectional TPR (gru_static, base share):")
    print(cells.pivot_table(index=["race", "poverty"], columns="rule", values="tpr", sort=False)
          .join(cells[cells["rule"] == RULES[0]].set_index(["race", "poverty"])[["n", "gifted"]])
          .round(3).to_string())


if __name__ == "__main__":
    main()
