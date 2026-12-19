"""Recreate and verify the 5-fold iterative multi-label stratified CV folds (cv_folds.json).

    python make_cv_folds.py --data-dir data            # verifies against cv_folds.json

Corpus: all 6,218 verses (train+val+test of the frozen split) in canonical (Surah, Ayah) order.
Outer:  MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42)   (iterative-stratification)
Inner:  MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42) on the outer 80%
        -> fold-train / fold-val (early stopping + threshold); the outer 20% is the fold-test set.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold, MultilabelStratifiedShuffleSplit

from utils import HERE, load_corpus


def make_folds(Y, seed=42):
    folds = []
    for k, (trval, test) in enumerate(MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                                      .split(np.zeros(len(Y)), Y), 1):
        tr, va = next(MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
                      .split(np.zeros(len(trval)), Y[trval]))
        folds.append({"fold": k, "train": sorted(trval[tr].tolist()), "val": sorted(trval[va].tolist()),
                      "test": sorted(test.tolist())})
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--folds-file", default=str(HERE / "cv_folds.json"))
    a = ap.parse_args()
    df, Y = load_corpus(a.data_dir)
    folds = make_folds(Y)
    ref = json.loads(Path(a.folds_file).read_text(encoding="utf-8"))
    assert df[["Surah", "Ayah"]].astype(int).values.tolist() == ref["surah_ayah_by_index"], "corpus order differs"
    for f, r in zip(folds, ref["folds"]):
        for p in ("train", "val", "test"):
            assert f[p] == r[p], f"fold {f['fold']} {p} differs"
    print("OK: recomputed folds match cv_folds.json; fold sizes (train/val/test): "
          + "; ".join(f"F{f['fold']} {len(f['train'])}/{len(f['val'])}/{len(f['test'])}" for f in folds))


if __name__ == "__main__":
    main()
