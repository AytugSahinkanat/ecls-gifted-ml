"""SHAP explanations: which variables drive the predictions?

The gradient boosting model (hgb) from step 03 is used because SHAP's TreeExplainer
gives exact, fast attributions for it. It is fit on all children with the same
preprocessing as in step 03; SHAP values are computed out of fold (each child is
explained by the model that did not see it), so the explanations match the
cross-validated predictions.

One-hot columns and missing-value indicators are summed back to their source
variable, so every row of the output is one ECLS-K variable.

Outputs
  results/06_shap_importance.csv   mean |SHAP| per variable and per variable group
  results/06_shap_bar.png          top 20 variables
  results/06_shap_groups.png       share of total |SHAP| by variable group
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

import config as C
from modeling import TARGET, feature_lists, make_folds, preprocessor

TOP_N = 20

STATIC_NAMES = {
    "X1KAGE_R": "age at K entry (months)", "X12SESL": "family SES",
    "X2FLCH2_I": "school % free lunch", "X2KRCETH": "school % non-white",
    "X1DCCSTOT": "card sort @fall K", "X2DCCSTOT": "card sort @spring K",
    "X4DCCSTOT": "card sort @grade 1",
    "X_CHSEX_R": "sex", "X_RACETH_R": "race/ethnicity", "X2POVTY": "poverty level",
    "X12PAR1ED_I": "parent education", "X12LANGST": "home language",
    "X1PUBPRI": "public/private school", "X1LOCALE": "school locale",
    "X2DISABL": "disability (parent report)",
}
WAVE_NAMES = {"1": "fall K", "2": "spring K", "4": "grade 1", "6": "grade 2"}

VARIABLE_GROUPS = {
    "achievement scores": ["reading_theta", "math_theta", "science_theta"],
    "executive function": ["working_memory", "card sort"],
    "teacher ratings": ["teacher_"],
    "parent ratings": ["parent_"],
    "demographics (race, sex)": ["race/ethnicity", "sex"],
    "family SES & home": ["family SES", "poverty level", "parent education", "home language",
                          "disability"],
    "school context": ["school"],
    "child age": ["age at K"],
}


def readable_names():
    dictionary = pd.read_csv(C.DOCS / "feature_dictionary.csv")
    names = dict(STATIC_NAMES)
    for _, row in dictionary.dropna(subset=["measure"]).iterrows():
        measure, wave = row["measure"].split("@wave")
        names[row["variable"]] = f"{measure} @{WAVE_NAMES[wave]}"
    return names


def source_variable(transformed_name, variables):
    """Map a ColumnTransformer output column back to its ECLS-K variable."""
    name = transformed_name.split("__", 1)[1]
    name = name.removeprefix("missingindicator_")
    for v in sorted(variables, key=len, reverse=True):
        if name == v or name.startswith(v + "_"):
            return v
    raise KeyError(transformed_name)


def variable_group(label):
    for group, keys in VARIABLE_GROUPS.items():
        if any(k in label for k in keys):
            return group
    return "other"


def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy()
    numeric, categorical = feature_lists()
    columns = numeric + categorical
    names = readable_names()

    shap_frames = []
    for fold, (train, test) in enumerate(make_folds(df)):
        model = Pipeline([
            ("prep", preprocessor(numeric, categorical, scale=False)),
            ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500,
                                                     early_stopping=True,
                                                     validation_fraction=0.15,
                                                     l2_regularization=1.0,
                                                     random_state=C.RANDOM_SEED)),
        ])
        model.fit(df.iloc[train][columns], y[train])
        prep = model.named_steps["prep"]
        X_test = prep.transform(df.iloc[test][columns])
        X_test = X_test.toarray() if hasattr(X_test, "toarray") else X_test
        explainer = shap.TreeExplainer(model.named_steps["model"])
        values = explainer.shap_values(X_test)
        frame = pd.DataFrame(values, columns=prep.get_feature_names_out(), index=test)
        # Sum one-hot and missing-indicator columns back to their source variable.
        mapping = {c: source_variable(c, columns) for c in frame.columns}
        shap_frames.append(frame.T.groupby(mapping).sum().T)
        print(f"fold {fold + 1}: SHAP for {len(test)} children")

    contributions = pd.concat(shap_frames).sort_index()
    assert len(contributions) == len(df)

    importance = contributions.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")
    table = importance.to_frame()
    table["label"] = [names.get(v, v) for v in table.index]
    table["group"] = table["label"].map(variable_group)
    table["share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    table.index.name = "variable"
    table.round(5).to_csv(C.RESULTS / "06_shap_importance.csv")

    groups = table.groupby("group")["share"].sum().sort_values()

    top = table.head(TOP_N).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top["label"], top["mean_abs_shap"])
    ax.set(xlabel="mean |SHAP| (log-odds)", title=f"Top {TOP_N} variables (hgb, out-of-fold SHAP)")
    fig.tight_layout()
    fig.savefig(C.RESULTS / "06_shap_bar.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(groups.index, groups.values)
    for i, v in enumerate(groups.values):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=8)
    ax.set(xlabel="share of total mean |SHAP|", title="Importance by variable group")
    ax.set_xlim(0, groups.max() * 1.2)
    fig.tight_layout()
    fig.savefig(C.RESULTS / "06_shap_groups.png", dpi=150)
    plt.close(fig)

    print(f"\nTop {TOP_N} variables (mean |SHAP|, share of total):")
    for v, row in table.head(TOP_N).iterrows():
        print(f"  {row['label']:45s} {row['mean_abs_shap']:.4f}  {row['share']:.1%}")
    print("\nBy variable group:")
    print(groups.sort_values(ascending=False).map("{:.1%}".format).to_string())


if __name__ == "__main__":
    main()
