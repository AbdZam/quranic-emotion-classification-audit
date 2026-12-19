"""Bootstrap 95% CIs and two-sided paired bootstrap tests on Macro-F1 (paper, Section 4 / Table 5).

A system is given either as probabilities or as binary predictions:
  --a-test r1/test_probs.npy [r2/test_probs.npy ...] --a-val r1/val_probs.npy [...]
        probabilities are averaged (soft voting); the global threshold is selected on VALIDATION over
        [0.20..0.50] (or fixed with --a-threshold) and applied once to test
  --a-preds runs/svm_dediac/test_preds.npy      binary predictions (e.g. SVM), no threshold
System B (--b-*) is optional; when given, a paired test A - B is run on identical resamples.

    python eval_bootstrap.py --a-test runs/arabert_bce_s42/test_probs.npy --a-val runs/arabert_bce_s42/val_probs.npy
    python eval_bootstrap.py --a-test runs/arabert_wbce_focal_g2_s4{2,3,4,5}/test_probs.npy \
                             --a-val  runs/arabert_wbce_focal_g2_s4{2,3,4,5}/val_probs.npy \
                             --b-preds runs/svm_dediac/test_preds.npy
    python eval_bootstrap.py ... --subset llm200      # restrict test rows to the 200-verse LLM subset

Method: standard nonparametric bootstrap over verses (rows with replacement), numpy default_rng(seed).
CIs: B = 2,000, 95% percentile. Paired test: B = 10,000, Delta = A - B on the same resamples,
p = (1 + #{|d* - d| >= |d|}) / (B + 1). F1 with zero_division=0 in every resample. Seeds: 42.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from utils import HERE, bootstrap_ci, bootstrap_weights, find_best_threshold, load_split, paired_bootstrap, scores, write_json


def system_preds(test, val, preds, threshold, Y_val):
    if preds:
        return np.load(preds).astype(int), None
    tp = np.mean([np.load(p) for p in test], axis=0)
    if threshold is None:
        if not val:
            raise SystemExit("probabilities need --*-val files (threshold selection) or a fixed --*-threshold")
        threshold, _ = find_best_threshold(np.mean([np.load(p) for p in val], axis=0), Y_val)
    return (tp > threshold).astype(int), threshold


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for s in ("a", "b"):
        ap.add_argument(f"--{s}-test", nargs="+", default=[])
        ap.add_argument(f"--{s}-val", nargs="+", default=[])
        ap.add_argument(f"--{s}-preds", default=None)
        ap.add_argument(f"--{s}-threshold", type=float, default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--subset", choices=["llm200", "shap100"], default=None)
    ap.add_argument("--indices", default=str(HERE / "frozen_split_indices.json"))
    ap.add_argument("--B-ci", type=int, default=2000)
    ap.add_argument("--B-test", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="optional JSON output path")
    a = ap.parse_args()

    _, Ys = load_split(a.data_dir)
    Y = Ys["test"]
    PA, tA = system_preds(a.a_test, a.a_val, a.a_preds, a.a_threshold, Ys["val"])
    PB, tB = (system_preds(a.b_test, a.b_val, a.b_preds, a.b_threshold, Ys["val"])
              if (a.b_test or a.b_preds) else (None, None))
    rows = None
    if a.subset:
        rows = json.loads(Path(a.indices).read_text(encoding="utf-8"))["subsets"][a.subset]["test_positions"]
        Y, PA = Y[rows], PA[rows]
        PB = PB[rows] if PB is not None else None
        if PA.shape[0] != Y.shape[0]:
            raise SystemExit("prediction rows do not match the test split")

    W_ci = bootstrap_weights(len(Y), a.B_ci, a.seed)
    out = {"n_test_rows": int(len(Y)), "subset": a.subset, "B_ci": a.B_ci, "seed": a.seed,
           "A": {"threshold": tA, "scores": scores(Y, PA), "ci": bootstrap_ci(Y, PA, W_ci)}}
    if PB is not None:
        out["B"] = {"threshold": tB, "scores": scores(Y, PB), "ci": bootstrap_ci(Y, PB, W_ci)}
        out["paired_test_A_minus_B"] = paired_bootstrap(Y, PA, PB, bootstrap_weights(len(Y), a.B_test, a.seed))
        out["B_test"] = a.B_test
    for s in ("A", "B"):
        if s in out:
            c = out[s]["ci"]
            print(f"{s}: t={out[s]['threshold']}  " + "  ".join(
                f"{m} {c[m]['point']:.4f} [{c[m]['ci95'][0]:.4f}, {c[m]['ci95'][1]:.4f}]" for m in c))
    if "paired_test_A_minus_B" in out:
        for m, r in out["paired_test_A_minus_B"].items():
            print(f"A - B {m}: {r['delta']:+.4f} [{r['delta_ci95'][0]:+.4f}, {r['delta_ci95'][1]:+.4f}]  p = {r['p_two_sided']}")
    if a.out:
        write_json(a.out, out)


if __name__ == "__main__":
    main()
