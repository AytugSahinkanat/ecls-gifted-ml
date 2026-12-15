"""Longitudinal deep learning: a GRU over the four K–grade 2 waves.

Each child is a sequence of 4 time steps (fall K, spring K, spring grade 1,
spring grade 2). At each step the input holds the 14 time-varying measures
(scores, executive function, teacher and parent ratings) plus a 0/1 mask per
measure that marks whether it was observed. Time-invariant information
(demographics, SES, school) enters through a separate dense branch.

Models
  gru_static : GRU over the sequence + dense branch for static features
  gru_seq    : GRU over the sequence only (ablation: what does the sequence alone carry?)

Validation
  Exactly the same school-grouped folds as step 03 (modeling.make_folds).
  Inside each training fold, 15% of schools are held out for early stopping.
  Scaling and imputation statistics come from the training fold only.
  Each model is trained with 3 seeds and the predicted probabilities are averaged.

Outputs
  results/04_fold_metrics.csv        metrics per model and fold
  results/04_model_comparison.csv    GRU models next to the step-03 models
  results/04_roc_pr.png              ROC/PR curves: GRU vs. best step-03 models
  data/processed/oof_predictions_dl.csv  out-of-fold probabilities
"""
import importlib

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

import config as C
from modeling import (GROUP, N_FOLDS, TARGET, evaluate, feature_lists, format_summary,
                      make_folds, plot_curves, preprocessor, summarize)

prepare = importlib.import_module("02_prepare_data")

WAVES = prepare.WAVES
MEASURES = list(prepare.TIME_VARYING)

SEEDS = [0, 1, 2]
HIDDEN = 32
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 150
PATIENCE = 12
VALIDATION_SHARE = 0.15

torch.set_num_threads(4)
DEVICE = torch.device("cpu")  # small data: CPU is fast enough and deterministic


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def sequence_array(df):
    """Raw values as an array of shape (children, waves, measures); NaN where missing."""
    out = np.full((len(df), len(WAVES), len(MEASURES)), np.nan)
    for m, measure in enumerate(MEASURES):
        for t, wave in enumerate(WAVES):
            variable = prepare.TIME_VARYING[measure][wave]
            if variable:
                out[:, t, m] = df[variable].to_numpy()
    return out


class SequenceScaler:
    """Per-measure standardization pooled over waves (keeps growth across waves visible),
    zero-fill after scaling, and an observed/missing mask channel."""

    def fit(self, values):
        flat = values.reshape(-1, values.shape[2])
        self.mean = np.nanmean(flat, axis=0)
        self.std = np.nanstd(flat, axis=0) + 1e-8
        return self

    def transform(self, values):
        observed = ~np.isnan(values)
        scaled = np.where(observed, (values - self.mean) / self.std, 0.0)
        return np.concatenate([scaled, observed.astype(float)], axis=2).astype(np.float32)


def static_columns():
    numeric, categorical = feature_lists()
    time_varying = {v for d in prepare.TIME_VARYING.values() for v in d.values() if v}
    return [v for v in numeric if v not in time_varying], categorical


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class GRUClassifier(nn.Module):
    def __init__(self, sequence_dim, static_dim, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.gru = nn.GRU(sequence_dim, hidden, batch_first=True)
        self.use_static = static_dim > 0
        head_in = hidden
        if self.use_static:
            self.static_net = nn.Sequential(nn.Linear(static_dim, hidden), nn.ReLU(),
                                            nn.Dropout(dropout))
            head_in += hidden
        self.head = nn.Sequential(nn.Linear(head_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, sequence, static):
        _, last_hidden = self.gru(sequence)
        parts = [last_hidden[-1]]
        if self.use_static:
            parts.append(self.static_net(static))
        return self.head(torch.cat(parts, dim=1)).squeeze(1)


def to_tensors(*arrays):
    return [torch.as_tensor(a, dtype=torch.float32, device=DEVICE) for a in arrays]


def train_one(seq_tr, st_tr, y_tr, seq_va, st_va, y_va, use_static, seed,
              hidden=HIDDEN, dropout=DROPOUT, weight_decay=WEIGHT_DECAY):
    """Train one GRU with early stopping; returns (model, epochs, best validation loss)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GRUClassifier(seq_tr.shape[2], st_tr.shape[1] if use_static else 0,
                          hidden, dropout).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    seq_tr, st_tr, y_tr, seq_va, st_va, y_va = to_tensors(seq_tr, st_tr, y_tr, seq_va, st_va, y_va)

    best_loss, best_state, epochs_without_gain = np.inf, None, 0
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(y_tr), generator=generator)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = loss_fn(model(seq_tr[batch], st_tr[batch]), y_tr[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(seq_va, st_va), y_va).item()
        if val_loss < best_loss - 1e-4:
            best_loss, epochs_without_gain = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, epoch + 1, best_loss


def predict(model, sequence, static):
    sequence, static = to_tensors(sequence, static)
    with torch.no_grad():
        return torch.sigmoid(model(sequence, static)).cpu().numpy()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy().astype(np.float32)
    raw_sequence = sequence_array(df)
    static_numeric, categorical = static_columns()
    print(f"{len(df)} children; sequence {raw_sequence.shape[1]} waves x {len(MEASURES)} measures "
          f"(+ masks); static: {len(static_numeric)} numeric + {len(categorical)} categorical")

    oof, rows = cross_validate_gru(df, {"gru_static": True, "gru_seq": False},
                                   static_numeric, categorical)

    fold_metrics = pd.DataFrame(rows)
    fold_metrics.round(6).to_csv(C.RESULTS / "04_fold_metrics.csv", index=False)

    previous = pd.read_csv(C.RESULTS / "03_fold_metrics.csv")
    combined = summarize(pd.concat([previous, fold_metrics], ignore_index=True))
    combined.round(4).to_csv(C.RESULTS / "04_model_comparison.csv")

    predictions = df[["CHILDID", GROUP, TARGET]].copy()
    for name, p in oof.items():
        predictions[f"p_{name}"] = p
    predictions.to_csv(C.DATA_PROCESSED / "oof_predictions_dl.csv", index=False)

    step3 = pd.read_csv(C.DATA_PROCESSED / "oof_predictions.csv")
    assert (step3["CHILDID"].to_numpy() == df["CHILDID"].to_numpy()).all()
    curves = {"lr_simple": step3["p_lr_simple"].to_numpy(),
              "lr_full": step3["p_lr_full"].to_numpy(),
              "rf": step3["p_rf"].to_numpy(), **oof}
    plot_curves(y, curves, C.RESULTS / "04_roc_pr.png")

    print("\nAll models (mean ± SD over the same 5 school-grouped folds):")
    print(format_summary(combined).to_string())


def fold_data(df, raw_sequence, groups, fold, train, test, static_numeric, categorical):
    """Split a training fold into fit/validation schools and build model-ready arrays.

    Returns (fit, val, fit arrays, val arrays, test arrays); each arrays item is
    (sequence, static). Scaling and imputation are fit on the fit part only.
    """
    inner = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_SHARE,
                              random_state=C.RANDOM_SEED + fold)
    fit_idx, val_idx = next(inner.split(train, groups=groups[train]))
    fit, val = train[fit_idx], train[val_idx]

    scaler = SequenceScaler().fit(raw_sequence[fit])
    static_prep = preprocessor(static_numeric, categorical, scale=True)
    static_prep.fit(df.iloc[fit][static_numeric + categorical])

    def arrays(idx):
        st = static_prep.transform(df.iloc[idx][static_numeric + categorical])
        st = st.toarray() if hasattr(st, "toarray") else st
        return scaler.transform(raw_sequence[idx]), st.astype(np.float32)

    return fit, val, arrays(fit), arrays(val), arrays(test)


def cross_validate_gru(df, variants, static_numeric, categorical, verbose=True):
    """Out-of-fold GRU predictions on the shared school-grouped folds.

    variants: {model name: use static branch (bool)}
    Returns ({name: out-of-fold probabilities}, list of per-fold metric rows).
    """
    y = df[TARGET].to_numpy().astype(np.float32)
    groups = df[GROUP].to_numpy()
    raw_sequence = sequence_array(df)
    oof = {name: np.full(len(df), np.nan) for name in variants}
    rows = []
    for fold, (train, test) in enumerate(make_folds(df)):
        fit, val, (seq_fit, st_fit), (seq_val, st_val), (seq_test, st_test) = fold_data(
            df, raw_sequence, groups, fold, train, test, static_numeric, categorical)

        for name, use_static in variants.items():
            probabilities, epochs = [], []
            for seed in SEEDS:
                model, n_epochs, _ = train_one(seq_fit, st_fit, y[fit], seq_val, st_val, y[val],
                                               use_static, seed)
                probabilities.append(predict(model, seq_test, st_test))
                epochs.append(n_epochs)
            p = np.mean(probabilities, axis=0)
            assert np.isfinite(p).all(), f"non-finite predictions from {name}"
            oof[name][test] = p
            rows.append({"model": name, "fold": fold, **evaluate(y[test], p)})
            if verbose:
                print(f"fold {fold + 1}/{N_FOLDS} {name:16s} epochs={epochs} "
                      f"roc_auc={rows[-1]['roc_auc']:.3f}")
    return oof, rows


if __name__ == "__main__":
    main()
