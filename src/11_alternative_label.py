"""Alternative label: who is "missed talent", and does the label drive the bias?

The main target is gifted-program participation, which depends on nomination and
access. As an alternative, achievement-based definition we use high grade-5
achievement: the top 14.4% (the same number of children as the program) on the
average of standardized grade-5 reading and math scores.

Part A  missed talent: among high achievers, who is NOT in a gifted program,
        by poverty and race?
Part B  label choice: the same features (K–grade 2) and the same folds, but the
        model is trained on the achievement label instead of participation. Both
        models flag 14.4%; we compare who they select and how many high
        achievers outside the program they reach.

Caveats for the report
  - Grade-5 achievement also reflects opportunity, and program participation in
    grades 3–5 may itself raise grade-5 scores, so it is not "true ability".
  - Children without grade-5 scores (about 1%) are left out of this step.

Outputs
  results/11_missed_talent.csv       high achievers and their program rate by group
  results/11_label_comparison.csv    selection rate and TPRs by group, per label
  results/11_label_comparison.png    selection rate by group, participation- vs.
                                     achievement-trained model
"""
import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config as C
from modeling import TARGET, evaluate, feature_lists, make_folds, preprocessor

audit = importlib.import_module("05_fairness_audit")

GRADE5 = ["X9RTHETK5", "X9MTHETK5"]
ALT = "high_achiever_g5"


def achievement_label(df, share):
    z = (df[GRADE5] - df[GRADE5].mean()) / df[GRADE5].std()
    composite = z.mean(axis=1, skipna=False)
    cutoff = composite.quantile(1 - share)
    return (composite >= cutoff).astype(float).where(composite.notna())


def build_models(numeric, categorical):
    return {
        "lr_full": lambda: Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=True)),
            ("model", LogisticRegression(C=0.1, max_iter=5000))]),
        "hgb": lambda: Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=False)),
            ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500,
                                                     early_stopping=True,
                                                     validation_fraction=0.15,
                                                     l2_regularization=1.0,
                                                     random_state=C.RANDOM_SEED))]),
    }


def plot_selection(table, path):
    sub = table[table["model"] == "lr_full"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, attribute in zip(axes, ["poverty", "race"]):
        rows = sub[sub["attribute"] == attribute]
        groups = [g for g in audit.GROUP_ORDER[attribute] if g in set(rows["group"])]
        x = np.arange(len(groups))
        bars = [("program rate (observed)", "participation", "observed_participation"),
                ("high-achiever rate (observed)", "participation", "observed_high_achiever"),
                ("flagged: participation model", "participation", "selection_rate"),
                ("flagged: achievement model", "achievement", "selection_rate")]
        width = 0.8 / len(bars)
        for i, (label, trained_on, column) in enumerate(bars):
            values = rows[rows["trained_on"] == trained_on].set_index("group").loc[groups, column]
            ax.bar(x - 0.4 + width * (i + 0.5), values, width, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=15)
        ax.set(title=f"Share of group, by {attribute} (lr_full, flag 14.4%)", ylabel="share")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = pd.read_csv(C.MODEL_DATA)
    share = df[TARGET].mean()
    df[ALT] = achievement_label(df, share)
    has = df[ALT].notna().to_numpy()
    print(f"grade-5 scores available for {has.sum()} of {len(df)} children")

    folds = [(tr[has[tr]], te[has[te]]) for tr, te in make_folds(df)]
    keep = np.flatnonzero(has)
    labels_all = audit.group_labels(df)
    part = df[TARGET].to_numpy()
    alt = df[ALT].to_numpy()

    # ---------------- Part A: missed talent ----------------
    a_rows = []
    hi = has & (alt == 1)
    print(f"high achievers: {hi.sum()}; of them in a gifted program: {part[hi].mean():.1%}; "
          f"program participants who are high achievers: {alt[has & (part == 1)].mean():.1%}")
    for attribute in ["poverty", "race", "sex"]:
        lab = labels_all[attribute]
        for g in audit.GROUP_ORDER[attribute]:
            m = hi & (lab == g)
            if m.sum() == 0:
                continue
            a_rows.append({"attribute": attribute, "group": g,
                           "children": int((has & (lab == g)).sum()),
                           "high_achievers": int(m.sum()),
                           "high_achiever_rate": alt[has & (lab == g)].mean(),
                           "in_program_share": part[m].mean(),
                           "missed_share": 1 - part[m].mean()})
    missed = pd.DataFrame(a_rows)
    missed.round(4).to_csv(C.RESULTS / "11_missed_talent.csv", index=False)

    # ---------------- Part B: label choice ----------------
    numeric, categorical = feature_lists()
    columns = numeric + categorical
    models = build_models(numeric, categorical)
    scores = {}
    for name, build in models.items():
        for trained_on, target in [("participation", part), ("achievement", alt)]:
            p = np.full(len(df), np.nan)
            for train, test in folds:
                model = build()
                model.fit(df.iloc[train][columns], target[train])
                p[test] = model.predict_proba(df.iloc[test][columns])[:, 1]
            scores[(name, trained_on)] = p
            print(f"{name} trained on {trained_on}: ROC-AUC for its own label "
                  f"{evaluate(target[keep], p[keep])['roc_auc']:.3f}")

    b_rows = []
    for (name, trained_on), p in scores.items():
        flags = np.zeros(len(df), dtype=bool)
        flags[keep] = audit.flag_top(p[keep], share)
        missed_talent = has & (alt == 1) & (part == 0)
        for attribute in ["all", "poverty", "race"]:
            groups = ["All"] if attribute == "all" else audit.GROUP_ORDER[attribute]
            for g in groups:
                m = has.copy() if attribute == "all" else has & (labels_all[attribute] == g)
                if m.sum() == 0 or g == "Missing":
                    continue
                b_rows.append({
                    "model": name, "trained_on": trained_on, "attribute": attribute, "group": g,
                    "n": int(m.sum()),
                    "observed_participation": part[m].mean(),
                    "observed_high_achiever": alt[m].mean(),
                    "selection_rate": flags[m].mean(),
                    "tpr_participation": flags[m & (part == 1)].mean(),
                    "tpr_high_achiever": flags[m & (alt == 1)].mean(),
                    "missed_talent_reached": flags[m & missed_talent].mean()
                    if (m & missed_talent).any() else np.nan,
                })
    comparison = pd.DataFrame(b_rows)
    comparison.round(4).to_csv(C.RESULTS / "11_label_comparison.csv", index=False)
    plot_selection(comparison, C.RESULTS / "11_label_comparison.png")

    print("\nMissed talent (high achievers not in a gifted program):")
    print(missed[["attribute", "group", "high_achievers", "high_achiever_rate", "missed_share"]]
          .round(3).to_string(index=False))
    print("\nParticipation- vs. achievement-trained model (flag 14.4%):")
    cols = ["model", "trained_on", "group", "observed_participation", "observed_high_achiever",
            "selection_rate", "tpr_participation", "tpr_high_achiever", "missed_talent_reached"]
    print(comparison[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
