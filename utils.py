"""Shared protocol pieces: label order, data loading, scoring, threshold selection, bootstrap."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Label order = MultiLabelBinarizer(classes=KEEP_LABELS) of the preprocessing step; every *.npy uses it.
LABELS = ['Fear', 'Awe', 'Hope', 'Determination', 'Anger at Injustice', 'Gratitude', 'Sadness', 'Comfort',
          'Repentance', 'Patience', 'Love of Allah', 'Joy', 'Humility', 'Compassion', 'Brotherhood']
EXCLUDE_12LABEL = {"Joy", "Humility", "Brotherhood"}            # 12-label view used in the paper
KEEP_IDX_12 = [i for i, l in enumerate(LABELS) if l not in EXCLUDE_12LABEL]
THRESHOLD_GRID = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
HERE = Path(__file__).resolve().parent


def load_split(data_dir):
    """data_dir as written by build_split.py: {train,val,test}.csv + Y_{train,val,test}.npy."""
    d = Path(data_dir)
    dfs = {k: pd.read_csv(d / f"{k}.csv") for k in ("train", "val", "test")}
    Ys = {k: np.load(d / f"Y_{k}.npy") for k in ("train", "val", "test")}
    return dfs, Ys


def load_corpus(data_dir):
    """Full 6,218-verse corpus in canonical (Surah, Ayah) order (used by the 5-fold CV)."""
    dfs, Ys = load_split(data_dir)
    df = pd.concat([dfs[k] for k in ("train", "val", "test")], ignore_index=True)
    Y = np.vstack([Ys[k] for k in ("train", "val", "test")])
    order = np.lexsort((df["Ayah"].to_numpy(), df["Surah"].to_numpy()))
    return df.iloc[order].reset_index(drop=True), Y[order]


def pos_weight_array(Y_train, cap=50.0):
    """w_c = min(N_c^- / N_c^+, cap); the 1e-6 epsilon is the one used in the original code."""
    pos = Y_train.sum(axis=0).astype(np.float64)
    w = (len(Y_train) - pos) / (pos + 1e-6)
    return np.minimum(w, cap) if cap is not None else w


def scores(Y, P):
    from sklearn.metrics import f1_score
    k = KEEP_IDX_12
    return {"macro_f1_15": round(float(f1_score(Y, P, average="macro", zero_division=0)), 4),
            "weighted_f1_15": round(float(f1_score(Y, P, average="weighted", zero_division=0)), 4),
            "macro_f1_12": round(float(f1_score(Y[:, k], P[:, k], average="macro", zero_division=0)), 4),
            "weighted_f1_12": round(float(f1_score(Y[:, k], P[:, k], average="weighted", zero_division=0)), 4)}


def per_label(Y, P):
    from sklearn.metrics import f1_score
    return {l: round(float(v), 4) for l, v in zip(LABELS, f1_score(Y, P, average=None, zero_division=0))}


def find_best_threshold(probs, Y_true, grid=None):
    """Global threshold on VALIDATION: ascending grid, strict '>' (first maximum wins), start (0.5, 0.0)."""
    from sklearn.metrics import f1_score
    best_t, best_f1 = 0.5, 0.0
    for t in (grid or THRESHOLD_GRID):
        f1 = f1_score(Y_true, (probs > t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


# ------------------------------------------------------------------ bootstrap
def bootstrap_weights(n, B, seed):
    """B x n multiplicity matrix of a standard nonparametric bootstrap (rows with replacement),
    from numpy.random.default_rng(seed)."""
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    flat = (idx + np.arange(B)[:, None] * n).ravel()
    return np.bincount(flat, minlength=B * n).reshape(B, n).astype(np.float64)


def f1_batch(W, Y, P):
    """Vectorised F1 on every resample (rows of W); equals sklearn f1_score(zero_division=0)."""
    Y, P = Y.astype(np.float64), P.astype(np.float64)
    tp, fp, fn = W @ (Y * P), W @ ((1 - Y) * P), W @ (Y * (1 - P))
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    support = tp + fn
    tot = support.sum(axis=1)
    wf = np.divide((f1 * support).sum(axis=1), tot, out=np.zeros_like(tot), where=tot > 0)
    return {"macro_f1_15": f1.mean(axis=1), "macro_f1_12": f1[:, KEEP_IDX_12].mean(axis=1), "weighted_f1_15": wf}


def bootstrap_ci(Y, P, W):
    one, out = np.ones((1, len(Y))), {}
    pt, bs = f1_batch(one, Y, P), f1_batch(W, Y, P)
    for m in ("macro_f1_15", "macro_f1_12", "weighted_f1_15"):
        lo, hi = np.percentile(bs[m], [2.5, 97.5])
        out[m] = {"point": round(float(pt[m][0]), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
    return out


def paired_bootstrap(Y, PA, PB, W):
    """Two-sided paired test, Delta = A - B on identical resamples; p = (1 + #{|d*-d| >= |d|}) / (B + 1)."""
    one, out = np.ones((1, len(Y))), {}
    a, b, a1, b1 = f1_batch(W, Y, PA), f1_batch(W, Y, PB), f1_batch(one, Y, PA), f1_batch(one, Y, PB)
    for m in ("macro_f1_15", "macro_f1_12"):
        d_pt, d = float(a1[m][0] - b1[m][0]), a[m] - b[m]
        p = (1 + np.sum(np.abs(d - d_pt) >= abs(d_pt))) / (len(d) + 1)
        out[m] = {"A": round(float(a1[m][0]), 4), "B": round(float(b1[m][0]), 4), "delta": round(d_pt, 4),
                  "delta_ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                  "p_two_sided": float(f"{p:.6f}")}
    return out


def holm(pvals):
    ps, running = np.asarray(pvals, dtype=float), 0.0
    adj = np.empty_like(ps)
    for rank, i in enumerate(np.argsort(ps)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return [float(f"{x:.6f}") for x in adj]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
