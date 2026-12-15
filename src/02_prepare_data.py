"""Build the modeling dataset.

Target : participation in any gifted program in grade 5 (spring 2016)
         (reading G9GFTRD, math M9GFTMTH or no specific focus G9GFTNOF; 1 = yes).
Sample : children with a grade-5 label whose school offers a gifted program
         (S9GIFNOG == 0). Children in schools without a program are dropped.
Features: kindergarten through grade 2 only (waves 1, 2, 4, 6) plus time-invariant
         information. Nothing measured in the target period is used as a feature.

Outputs:
  data/processed/model_data.csv
  docs/feature_dictionary.csv
  results/01_sample_flow.csv
  results/01_missingness.csv
"""
import csv
import subprocess

import numpy as np
import pandas as pd

import config as C

# ---------------------------------------------------------------------------
# Variable selection
# ---------------------------------------------------------------------------
IDS = ["CHILDID", "S2_ID", "S9_ID"]
# Grade-5 child weight plus its Taylor-series stratum and PSU (for weighted estimates).
WEIGHTS = ["W9C19P_9T90", "W9C19P_9T9STR", "W9C19P_9T9PSU"]

TARGET_SOURCES = ["G9GFTRD", "M9GFTMTH", "G9GFTNOF"]
SCHOOL_PROGRAM = ["S9GIFNOG"]  # 1 = school does not offer a gifted program

# Gifted status in earlier grades: NOT a feature, kept only for supplementary analyses.
PRIOR_LABELS = ["T4GFTRD", "T4GFTMTH", "T6GFTRD", "T6GFTMTH"]

# Grade-5 achievement: NOT a feature (measured at the same time as the target);
# used only for the alternative-label ("missed talent") analysis in step 11.
GRADE5_SCORES = ["X9RTHETK5", "X9MTHETK5", "X9STHETK5"]

# Time-invariant or kindergarten-period information
STATIC_NUMERIC = ["X1KAGE_R", "X12SESL", "X2FLCH2_I", "X2KRCETH"]
STATIC_CATEGORICAL = ["X_CHSEX_R", "X_RACETH_R", "X2POVTY", "X12PAR1ED_I", "X12LANGST",
                      "X1PUBPRI", "X1LOCALE", "X2DISABL"]
# X1REGION is fully suppressed (-2) in the public-use file, so it is not used.

# Waves: 1 = fall K, 2 = spring K, 4 = spring grade 1, 6 = spring grade 2
WAVES = [1, 2, 4, 6]
# Measure name -> variable name per wave (None if not measured in that wave)
TIME_VARYING = {
    "reading_theta":            {1: "X1RTHETK5", 2: "X2RTHETK5", 4: "X4RTHETK5", 6: "X6RTHETK5"},
    "math_theta":               {1: "X1MTHETK5", 2: "X2MTHETK5", 4: "X4MTHETK5", 6: "X6MTHETK5"},
    "science_theta":            {1: None,        2: "X2STHETK5", 4: "X4STHETK5", 6: "X6STHETK5"},
    "working_memory":           {1: "X1NRWABL",  2: "X2NRWABL",  4: "X4NRWABL",  6: "X6NRWABL"},
    "teacher_approaches_to_learning": {1: "X1TCHAPP", 2: "X2TCHAPP", 4: "X4TCHAPP", 6: "X6TCHAPP"},
    "teacher_self_control":     {1: "X1TCHCON", 2: "X2TCHCON", 4: "X4TCHCON", 6: "X6TCHCON"},
    "teacher_interpersonal":    {1: "X1TCHPER", 2: "X2TCHPER", 4: "X4TCHPER", 6: "X6TCHPER"},
    "teacher_externalizing":    {1: "X1TCHEXT", 2: "X2TCHEXT", 4: "X4TCHEXT", 6: "X6TCHEXT"},
    "teacher_internalizing":    {1: "X1TCHINT", 2: "X2TCHINT", 4: "X4TCHINT", 6: "X6TCHINT"},
    "teacher_attentional_focus": {1: "X1ATTNFS", 2: "X2ATTNFS", 4: "X4ATTNFS", 6: None},
    "teacher_inhibitory_control": {1: "X1INBCNT", 2: "X2INBCNT", 4: "X4INBCNT", 6: None},
    "parent_approaches_to_learning": {1: "X1PRNAPP", 2: "X2PRNAPP", 4: "X4PRNAPP", 6: None},
    "parent_self_control":      {1: "X1PRNCON", 2: "X2PRNCON", 4: "X4PRNCON", 6: None},
    "parent_social_interaction": {1: "X1PRNSOC", 2: "X2PRNSOC", 4: "X4PRNSOC", 6: None},
}
# The card sort (DCCS) is scored on a different scale in grade 2 (X6DCCSSCR), so it is
# not comparable across waves; only the K and grade-1 combined scores are used.
EXTRA_NUMERIC = ["X1DCCSTOT", "X2DCCSTOT", "X4DCCSTOT"]

# NCES missing-value codes (user's manual, Exhibit 7-3). Blank fields are missing too.
MISSING_CODES = [-1, -2, -4, -5, -7, -8, -9]


def selected_variables():
    time_varying = [v for d in TIME_VARYING.values() for v in d.values() if v]
    return (IDS + WEIGHTS + TARGET_SOURCES + SCHOOL_PROGRAM + PRIOR_LABELS + GRADE5_SCORES
            + STATIC_NUMERIC + STATIC_CATEGORICAL + time_varying + EXTRA_NUMERIC)


def read_raw(variables):
    layout = {r["name"]: (int(r["line"]), int(r["start"]), int(r["end"]))
              for r in csv.DictReader(open(C.LAYOUT_CSV))}
    missing = [v for v in variables if v not in layout]
    assert not missing, f"not in the record layout: {missing}"
    positions = [layout[v] for v in variables]

    # The NCES zip uses Deflate64, which Python's zipfile cannot read,
    # so the file is streamed through the system unzip.
    records, buffer = [], []
    with subprocess.Popen(["unzip", "-p", str(C.DATA_ZIP), C.DATA_MEMBER],
                          stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            buffer.append(line.rstrip(b"\r\n").decode("latin-1"))
            if len(buffer) == C.LINES_PER_RECORD:
                records.append([buffer[ln - 1][start - 1:end].strip()
                                for ln, start, end in positions])
                buffer = []
    assert not buffer and len(records) == C.TOTAL_CHILDREN, "unexpected number of records"
    return pd.DataFrame(records, columns=variables)


def clean_missing(df, columns):
    """Replace NCES missing-value codes with NaN.

    In integer fields every code ("-1", "-9", ...) means missing. Decimal fields
    ("-9.0000", "-9.00") only use -9; values such as "-1.00" are real scores
    (e.g. 28 children have an X12SESL score of exactly -1.00).
    """
    for col in columns:
        text = df[col]
        value = pd.to_numeric(text.replace("", np.nan), errors="coerce")
        is_decimal = text.str.contains(".", regex=False)
        is_missing = (is_decimal & (value == -9)) | (~is_decimal & value.isin(MISSING_CODES))
        df[col] = value.where(~is_missing)
    return df


def build_target(df):
    sources = df[TARGET_SOURCES]
    target = pd.Series(np.nan, index=df.index)
    target[(sources == 2).any(axis=1)] = 0
    target[(sources == 1).any(axis=1)] = 1
    return target


def main():
    variables = selected_variables()
    raw = read_raw(variables)
    print(f"raw data: {len(raw)} children, {len(variables)} variables")

    df = clean_missing(raw.copy(), [v for v in variables if v not in IDS])
    df["gifted_g5"] = build_target(df)

    flow = [("All children", len(df))]
    df = df[df["gifted_g5"].notna()]
    flow.append(("Grade-5 gifted label observed", len(df)))
    no_program = df["S9GIFNOG"] == 1
    flow.append(("  - school has no program (dropped)", int(no_program.sum())))
    flow.append(("    of which flagged gifted", int((no_program & (df["gifted_g5"] == 1)).sum())))
    df = df[df["S9GIFNOG"] == 0]
    flow.append(("School offers a program (S9GIFNOG = 0)", len(df)))
    flow.append(("  - gifted", int(df["gifted_g5"].sum())))
    flow.append(("  - not gifted", int((df["gifted_g5"] == 0).sum())))
    flow.append(("Number of schools (grade 5)", df["S9_ID"].nunique()))

    df["gifted_g5"] = df["gifted_g5"].astype(int)
    df = df.drop(columns=TARGET_SOURCES + SCHOOL_PROGRAM)

    # Feature dictionary
    labels = {r["name"]: r["label"] for r in csv.DictReader(open(C.LAYOUT_CSV))}
    dictionary = []
    for v in STATIC_NUMERIC + EXTRA_NUMERIC:
        dictionary.append((v, "static_numeric", "", labels[v]))
    for v in STATIC_CATEGORICAL:
        dictionary.append((v, "static_categorical", "", labels[v]))
    for measure, per_wave in TIME_VARYING.items():
        for wave, v in per_wave.items():
            if v:
                dictionary.append((v, "time_varying", f"{measure}@wave{wave}", labels[v]))
    pd.DataFrame(dictionary, columns=["variable", "type", "measure", "nces_label"]).to_csv(
        C.DOCS / "feature_dictionary.csv", index=False)

    # Missingness per feature
    features = [d[0] for d in dictionary]
    missingness = df[features].isna().mean().sort_values(ascending=False)

    pd.DataFrame(flow, columns=["step", "n"]).to_csv(C.RESULTS / "01_sample_flow.csv", index=False)
    missingness.rename("missing_share").to_csv(C.RESULTS / "01_missingness.csv")
    df.to_csv(C.MODEL_DATA, index=False)

    print("\nSample flow:")
    for step, n in flow:
        print(f"  {step:45s} {n:>6}")
    print(f"\nNumber of features: {len(features)}")
    print("Top 8 features by missingness:")
    print(missingness.head(8).map("{:.1%}".format).to_string())
    print(f"\n-> {C.MODEL_DATA.relative_to(C.ROOT)}  ({df.shape[0]} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
