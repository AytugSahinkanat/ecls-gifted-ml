"""Classical approach on the same data, and how it compares with our approach.

Prior ECLS-K studies of gifted participation (e.g., Grissom & Redding 2016;
Grissom, Redding & Bleiberg 2019; Jolly & Barnard-Brak 2024) use explanatory
regression: survey-weighted logistic or linear probability models, nested sets of
controls, and coefficients/odds ratios estimated in-sample. They do not report
out-of-sample predictive accuracy or audit a decision rule.

Part A  replication: survey-weighted logistic regressions with school-clustered
        robust standard errors, in the classical nested form
          M1 demographics (race, sex, poverty)
          M2 + grade-2 reading and math (standardized)
          M3 + family SES and school context (free lunch %, non-white %,
               locale, public/private)
        on complete cases with a positive grade-5 weight. Reports odds ratios.
Part B  the same three specifications used as predictors, out of sample on the
        shared school-grouped folds (unweighted, all children, imputation as in
        step 03), next to our models and our decision rule.

Outputs
  results/13_classical_odds_ratios.csv
  results/13_classical_vs_ours.csv
"""
import importlib
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config as C
from modeling import GROUP, TARGET, evaluate, make_folds, preprocessor

audit = importlib.import_module("05_fairness_audit")
mitigation = importlib.import_module("07_fairness_mitigation")

# statsmodels warns that clustered covariances are "not fully supported" with weights.
# For this model the clustered sandwich was checked against a manual computation
# (sum of weighted score contributions by school) and matches to 3 decimals.
warnings.filterwarnings("ignore", message="cov_type not fully supported")

WEIGHT = "W9C19P_9T90"
SPECS = {
    "M1_demographics": (["X_RACETH_R", "X_CHSEX_R", "X2POVTY"], []),
    "M2_plus_achievement": (["X_RACETH_R", "X_CHSEX_R", "X2POVTY"], ["X6RTHETK5", "X6MTHETK5"]),
    "M3_plus_ses_school": (["X_RACETH_R", "X_CHSEX_R", "X2POVTY", "X1LOCALE", "X1PUBPRI"],
                           ["X6RTHETK5", "X6MTHETK5", "X12SESL", "X2FLCH2_I", "X2KRCETH"]),
}
TERMS = {  # reported odds ratios: (design column, readable name)
    "race_Black": "Black (vs. White)", "race_Hispanic": "Hispanic (vs. White)",
    "race_Asian": "Asian (vs. White)", "female": "Female (vs. male)",
    "pov_Below poverty": "Below poverty (vs. >=200%)",
    "pov_100-199% poverty": "100-199% poverty (vs. >=200%)",
    "z_X6RTHETK5": "Grade-2 reading (+1 SD)", "z_X6MTHETK5": "Grade-2 math (+1 SD)",
    "z_X12SESL": "Family SES (+1 SD)", "z_X2FLCH2_I": "School % free lunch (+1 SD)",
    "z_X2KRCETH": "School % non-white (+1 SD)", "private": "Private school",
}


# ---------------------------------------------------------------------------
# Part A: classical explanatory models
# ---------------------------------------------------------------------------
def design(df, labels, categorical, numeric):
    X = pd.DataFrame(index=df.index)
    race = pd.Series(labels["race"], index=df.index)
    for g in ["Black", "Hispanic", "Asian", "Two or more", "Other"]:
        X[f"race_{g}"] = (race == g).astype(float)
    X["female"] = (df["X_CHSEX_R"] == 2).astype(float)
    pov = pd.Series(labels["poverty"], index=df.index)
    for g in ["Below poverty", "100-199% poverty", "Missing"]:
        X[f"pov_{g}"] = (pov == g).astype(float)
    if "X1LOCALE" in categorical:
        for code, name in [(2, "suburb"), (3, "town"), (4, "rural")]:
            X[f"locale_{name}"] = (df["X1LOCALE"] == code).astype(float)
        X["private"] = (df["X1PUBPRI"] == 2).astype(float)
    for v in numeric:
        X[f"z_{v}"] = (df[v] - df[v].mean()) / df[v].std()
    return sm.add_constant(X)


def odds_ratios(df):
    labels = audit.group_labels(df)
    needed = ["X_RACETH_R", "X_CHSEX_R", "X1LOCALE", "X1PUBPRI", "X6RTHETK5", "X6MTHETK5",
              "X12SESL", "X2FLCH2_I", "X2KRCETH"]
    sample = (df[WEIGHT] > 0) & df[needed].notna().all(axis=1)
    sub = df[sample]
    lab = {a: v[sample.to_numpy()] for a, v in labels.items()}
    w = sub[WEIGHT] / sub[WEIGHT].mean()
    rows = []
    for name, (categorical, numeric) in SPECS.items():
        X = design(sub, lab, categorical, numeric)
        fit = sm.GLM(sub[TARGET], X, family=sm.families.Binomial(), freq_weights=w).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(sub[GROUP])[0]})
        ci = fit.conf_int()
        for term, readable in TERMS.items():
            if term in fit.params:
                rows.append({"model": name, "term": readable, "odds_ratio": np.exp(fit.params[term]),
                             "ci_low": np.exp(ci.loc[term, 0]), "ci_high": np.exp(ci.loc[term, 1]),
                             "p_value": fit.pvalues[term], "n": int(len(sub))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part B: the same specifications as out-of-sample predictors
# ---------------------------------------------------------------------------
def classical_predictions(df):
    y = df[TARGET].to_numpy()
    out = {}
    for name, (categorical, numeric) in SPECS.items():
        p = np.full(len(df), np.nan)
        columns = numeric + categorical
        for train, test in make_folds(df):
            model = Pipeline([("prep", preprocessor(numeric, categorical, scale=True)),
                              ("model", LogisticRegression(penalty=None, max_iter=5000))])
            model.fit(df.iloc[train][columns], y[train])
            p[test] = model.predict_proba(df.iloc[test][columns])[:, 1]
        out[name] = p
    return out


def decision_summary(y, flags, labels):
    gap = lambda att, g, ref: (flags[(labels[att] == g) & (y == 1)].mean()
                               - flags[(labels[att] == ref) & (y == 1)].mean())
    return {"tpr_at_base_rate": flags[y == 1].mean(),
            "tpr_gap_below_poverty": gap("poverty", "Below poverty", ">=200% poverty"),
            "tpr_gap_black": gap("race", "Black", "White"),
            "tpr_gap_hispanic": gap("race", "Hispanic", "White")}


def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy()
    share = y.mean()
    labels = audit.group_labels(df)
    folds = make_folds(df)
    context = mitigation.school_context(df)

    ors = odds_ratios(df)
    ors.round(4).to_csv(C.RESULTS / "13_classical_odds_ratios.csv", index=False)

    preds = classical_predictions(df)
    step3 = pd.read_csv(C.DATA_PROCESSED / "oof_predictions.csv")
    step4 = pd.read_csv(C.DATA_PROCESSED / "oof_predictions_dl.csv")
    tuned = pd.read_csv(C.DATA_PROCESSED / "oof_predictions_tuned.csv")
    candidates = {
        "classical M1 (demographics)": ("classical", preds["M1_demographics"], "single_threshold"),
        "classical M2 (+ achievement)": ("classical", preds["M2_plus_achievement"], "single_threshold"),
        "classical M3 (+ SES, school)": ("classical", preds["M3_plus_ses_school"], "single_threshold"),
        "lr_full (65 features)": ("ours", step3["p_lr_full"].to_numpy(), "single_threshold"),
        "hgb tuned": ("ours", tuned["p_hgb_tuned"].to_numpy(), "single_threshold"),
        "gru_static": ("ours", step4["p_gru_static"].to_numpy(), "single_threshold"),
        "gru_static + equal-TPR-by-poverty rule": ("ours", step4["p_gru_static"].to_numpy(),
                                                   "equal_tpr_poverty"),
    }
    rows = []
    for name, (family, p, rule) in candidates.items():
        flags = mitigation.make_decisions(p, y, labels, folds, context, share)[rule]
        fold_metrics = pd.DataFrame([evaluate(y[te], p[te]) for _, te in folds])
        rows.append({"approach": name, "family": family,
                     "roc_auc": fold_metrics["roc_auc"].mean(),
                     "roc_auc_sd": fold_metrics["roc_auc"].std(),
                     "pr_auc": fold_metrics["pr_auc"].mean(),
                     "recall_top10": fold_metrics["recall_top10"].mean(),
                     **decision_summary(y, flags, labels)})
    comparison = pd.DataFrame(rows)
    comparison.round(4).to_csv(C.RESULTS / "13_classical_vs_ours.csv", index=False)

    print(f"Part A: survey-weighted logistic regression, n = {ors['n'].iloc[0]}")
    print(ors.pivot(index="term", columns="model", values="odds_ratio")
          .reindex(list(TERMS.values())).round(2).to_string())
    print("\nPart B: out-of-sample, same folds")
    print(comparison.drop(columns="family").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
