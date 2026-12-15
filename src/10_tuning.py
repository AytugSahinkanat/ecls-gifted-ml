"""Nested hyperparameter tuning: were the step-03/04 models under-tuned?

Outer loop: the same 5 school-grouped folds as every other step (test folds are
never used for tuning). Inner loop, inside each outer training fold:
  lr_full, rf, hgb, mlp : randomized/grid search with 3-fold StratifiedGroupKFold
                          (grouped by school), scored by PR-AUC (average precision)
  gru_static            : grid over hidden size, dropout and weight decay, chosen by
                          loss on the inner validation schools (seed 0); the chosen
                          setting is then trained with 3 seeds and averaged, as in 04

Outputs
  results/10_tuned_comparison.csv     default vs. tuned, mean and SD over folds
  results/10_tuned_fold_metrics.csv   metrics per model and fold
  results/10_best_params.csv          chosen hyperparameters per outer fold
  data/processed/oof_predictions_tuned.csv
"""
import importlib
import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

import config as C
from modeling import (GROUP, TARGET, evaluate, feature_lists, format_summary, make_folds,
                      preprocessor, summarize)

gru = importlib.import_module("04_train_gru")

INNER_FOLDS = 3
SEED = C.RANDOM_SEED

SEARCHES = {
    "lr_full": dict(
        scale=True, kind="grid",
        model=LogisticRegression(max_iter=5000),
        space={"model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]}),
    "rf": dict(
        scale=False, kind="random", n_iter=12,
        model=RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        space={"model__max_features": ["sqrt", 0.2, 0.35, 0.5],
               "model__min_samples_leaf": [1, 3, 5, 10, 20],
               "model__max_depth": [None, 8, 16]}),
    "hgb": dict(
        scale=False, kind="random", n_iter=16,
        model=HistGradientBoostingClassifier(max_iter=500, early_stopping=True,
                                             validation_fraction=0.15, random_state=SEED),
        space={"model__learning_rate": [0.02, 0.05, 0.1],
               "model__max_leaf_nodes": [7, 15, 31, 63],
               "model__min_samples_leaf": [20, 50, 100],
               "model__l2_regularization": [0.0, 1.0, 5.0]}),
    "mlp": dict(
        scale=True, kind="random", n_iter=12,
        model=MLPClassifier(early_stopping=True, validation_fraction=0.15, max_iter=500,
                            random_state=SEED),
        space={"model__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
               "model__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
               "model__learning_rate_init": [1e-3, 3e-3]}),
}
GRU_GRID = {"hidden": [16, 32, 64], "dropout": [0.1, 0.3, 0.5], "weight_decay": [1e-4, 1e-3]}


def tune_sklearn(name, df, y, groups, train, test, numeric, categorical):
    spec = SEARCHES[name]
    pipeline = Pipeline([("prep", preprocessor(numeric, categorical, scale=spec["scale"])),
                         ("model", spec["model"])])
    inner = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    common = dict(scoring="average_precision", cv=inner, refit=True)
    if spec["kind"] == "grid":
        search = GridSearchCV(pipeline, spec["space"], **common)
    else:
        search = RandomizedSearchCV(pipeline, spec["space"], n_iter=spec["n_iter"],
                                    random_state=SEED, **common)
    columns = numeric + categorical
    search.fit(df.iloc[train][columns], y[train], groups=groups[train])
    p = search.predict_proba(df.iloc[test][columns])[:, 1]
    params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    return p, params


def tune_gru(df, y, groups, raw_sequence, fold, train, test, static_numeric, categorical):
    fit, val, (seq_fit, st_fit), (seq_val, st_val), (seq_test, st_test) = gru.fold_data(
        df, raw_sequence, groups, fold, train, test, static_numeric, categorical)
    yf = y.astype(np.float32)
    best = None
    for hidden, dropout, weight_decay in itertools.product(*GRU_GRID.values()):
        _, _, loss = gru.train_one(seq_fit, st_fit, yf[fit], seq_val, st_val, yf[val], True, 0,
                                   hidden, dropout, weight_decay)
        if best is None or loss < best[0]:
            best = (loss, dict(hidden=hidden, dropout=dropout, weight_decay=weight_decay))
    params = best[1]
    probabilities = []
    for seed in gru.SEEDS:
        model, _, _ = gru.train_one(seq_fit, st_fit, yf[fit], seq_val, st_val, yf[val], True,
                                    seed, **params)
        probabilities.append(gru.predict(model, seq_test, st_test))
    return np.mean(probabilities, axis=0), params


def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy()
    groups = df[GROUP].to_numpy()
    numeric, categorical = feature_lists()
    static_numeric, _ = gru.static_columns()
    raw_sequence = gru.sequence_array(df)

    names = list(SEARCHES) + ["gru_static"]
    oof = {n: np.full(len(df), np.nan) for n in names}
    rows, param_rows = [], []
    for fold, (train, test) in enumerate(make_folds(df)):
        for name in names:
            start = time.time()
            if name == "gru_static":
                p, params = tune_gru(df, y, groups, raw_sequence, fold, train, test,
                                     static_numeric, categorical)
            else:
                p, params = tune_sklearn(name, df, y, groups, train, test, numeric, categorical)
            assert np.isfinite(p).all()
            oof[name][test] = p
            rows.append({"model": f"{name}_tuned", "fold": fold, **evaluate(y[test], p)})
            param_rows.append({"model": name, "fold": fold, "params": json.dumps(params, default=str)})
            print(f"fold {fold + 1} {name:10s} {time.time() - start:5.0f}s  "
                  f"roc_auc={rows[-1]['roc_auc']:.3f}  {params}", flush=True)

    tuned = pd.DataFrame(rows)
    tuned.round(6).to_csv(C.RESULTS / "10_tuned_fold_metrics.csv", index=False)
    pd.DataFrame(param_rows).to_csv(C.RESULTS / "10_best_params.csv", index=False)

    default = pd.concat([pd.read_csv(C.RESULTS / "03_fold_metrics.csv"),
                         pd.read_csv(C.RESULTS / "04_fold_metrics.csv")])
    default = default[default["model"].isin(names)]
    order = [m for n in names for m in (n, f"{n}_tuned")]
    combined = summarize(pd.concat([default, tuned], ignore_index=True)).loc[order]
    combined.round(4).to_csv(C.RESULTS / "10_tuned_comparison.csv")

    predictions = df[["CHILDID", GROUP, TARGET]].copy()
    for name, p in oof.items():
        predictions[f"p_{name}_tuned"] = p
    predictions.to_csv(C.DATA_PROCESSED / "oof_predictions_tuned.csv", index=False)

    print("\nDefault vs. tuned (mean ± SD over the same 5 folds):")
    print(format_summary(combined).to_string())


if __name__ == "__main__":
    main()
