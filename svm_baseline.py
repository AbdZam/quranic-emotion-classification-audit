"""TF-IDF character n-gram + linear SVM baseline (paper's SVM / SVM-dediac rows).

    python svm_baseline.py                 # SVM (diacritized text)
    python svm_baseline.py --dediac        # SVM-dediac
    python svm_baseline.py --dediac --fold 2

TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=50000, sublinear_tf=True) +
OneVsRestClassifier(LinearSVC(C=1.0, max_iter=2000, random_state=42)), fit on the training split;
predictions = svm.predict() (decision value > 0), so no threshold is involved.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from dediacritize import dediacritize
from train import get_data
from utils import HERE, per_label, scores, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dediac", action="store_true")
    ap.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5], default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--folds-file", default=str(HERE / "cv_folds.json"))
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    texts, Ys = get_data(a.data_dir, a.fold, a.folds_file)
    prep = dediacritize if a.dediac else str
    tx = {k: [prep(t) for t in v] for k, v in texts.items()}
    tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=50000, sublinear_tf=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        svm = OneVsRestClassifier(LinearSVC(C=1.0, max_iter=2000, random_state=42)).fit(tfidf.fit_transform(tx["train"]), Ys["train"])
    run = Path(a.out) / (f"svm_{'dediac' if a.dediac else 'diac'}" + (f"_fold{a.fold}" if a.fold else ""))
    run.mkdir(parents=True, exist_ok=True)
    res = {}
    for k in ("val", "test"):
        p = svm.predict(tfidf.transform(tx[k]))
        np.save(run / f"{k}_preds.npy", p)
        res[k] = scores(Ys[k], p)
        if k == "test":
            res["test_per_label_f1"] = per_label(Ys[k], p)
    write_json(run / "result.json", res)
    print(f"{run.name}: test Macro-F1 {res['test']['macro_f1_15']:.4f}, Weighted-F1 {res['test']['weighted_f1_15']:.4f}, "
          f"12-label {res['test']['macro_f1_12']:.4f}")


if __name__ == "__main__":
    main()
