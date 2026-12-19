"""SHAP explanations + quantitative faithfulness check (deletion / insertion AOPC vs random words).

    python b2_shap_faithfulness.py --checkpoint runs/arabert_bce_s42/best.pt --data-dir data --out shap_out

Model    AraBERTv02-dediac, seed 42, BCE ([CLS] head, as trained by train.py --backbone arabert --seed 42).
Verses   random.seed(42); sample_idx = sorted(random.sample(range(len(test_df)), 100)) over the 933 test
         verses: uniform, without replacement, no filtering. (= the first 100 draws of the seed-42
         200-verse LLM subset.) Text = dediacritize(Arabic).
SHAP     shap.maskers.Text(tokenizer, mask_token="[MASK]", collapse_mask_token=True) + shap.Explainer
         (Partition), sigmoid outputs; subword values summed into whitespace words via offset mapping.
Global   per label: per-verse word-keyed sums, mean over verses, words seen in >= 2 verses, ranked by
tables   mean |SHAP| -> top-20 (the global summary tables of the paper).
Faithful for Fear, Hope, Awe, Determination: words ranked by attribution (descending). k in {10,20,30,50}%,
-ness    n_k = ceil(k * n_words). Deletion: top-n_k words -> [MASK] (consecutive masks collapsed); drop =
         p(x) - p(x~). Insertion: start from "[MASK]", reveal top-n_k words; gain = p(x~) - p([MASK]).
         Random baseline: uniformly random word order, seeds 42..46 (one default_rng stream per seed,
         verses in order), averaged. AOPC = mean over k in {0,10,20,30,50} (k=0 term = 0).
Stats    paired Wilcoxon signed-rank (two-sided, and one-sided SHAP > random) over verses; paired
         bootstrap 95% CI of the mean AOPC difference (B = 10,000, default_rng(42)); Holm over 8 tests.
Outputs  shap_word_attributions.json, global_top20.json, faithfulness_results.json, faithfulness_raw.npz,
         fig_shap_faithfulness.png/.pdf, fig_shap_faithfulness_per_label.png.
"""
import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from torch import nn

from dediacritize import dediacritize
from utils import LABELS, holm, load_split, write_json

MODEL_NAME, MAX_LEN = "aubmindlab/bert-base-arabertv02", 128
TARGETS = ["Fear", "Hope", "Awe", "Determination"]
KS = [10, 20, 30, 50]
RAND_SEEDS = [42, 43, 44, 45, 46]
B_BOOT = 10000


class ClsPoolClassifier(nn.Module):
    def __init__(self, model_name, num_labels, dropout=0.3):
        from transformers import AutoModel
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        pooled = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(pooled))


def sample_verses(n_test, n=100):
    random.seed(42)
    return sorted(random.sample(range(n_test), n))


def render(words, masked):
    out = []
    for w, m in zip(words, masked):
        if m:
            if not out or out[-1] != "[MASK]":
                out.append("[MASK]")
        else:
            out.append(w)
    return " ".join(out)


def n_k(k, W):
    return min(W, math.ceil(k / 100 * W))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="shap_out")
    ap.add_argument("--max-verses", type=int, default=100, help="use only the first N sampled verses (smoke test)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    import shap
    from transformers import AutoTokenizer
    dfs, Ys = load_split(a.data_dir)
    test_df = dfs["test"]
    sample_idx = sample_verses(len(test_df))[:a.max_verses]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = ClsPoolClassifier(MODEL_NAME, len(LABELS)).to(device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device))
    model.eval()

    def predict_proba(texts, batch_size=8):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(list(texts[i:i + batch_size]), max_length=MAX_LEN, padding=True, truncation=True,
                            return_tensors="pt").to(device)
            with torch.no_grad():
                out.append(torch.sigmoid(model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])).cpu().numpy())
        return np.vstack(out)

    def word_attributions(text, sv_tokens, sv_values):
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
        special = set(tokenizer.all_special_ids)
        offs = [o for tid, o in zip(enc["input_ids"], enc["offset_mapping"]) if tid not in special and o != (0, 0)]
        words, spans, cursor = [], [], 0
        for w in text.split():
            s = text.index(w, cursor)
            words.append(w)
            spans.append((s, s + len(w)))
            cursor = s + len(w)
        valid = [(t, v) for t, v in zip(sv_tokens, sv_values) if t not in ["[PAD]", "[CLS]", "[SEP]", ""]]
        attrib = np.zeros(len(words))
        for i in range(min(len(valid), len(offs))):
            for wi, (ws, we) in enumerate(spans):
                if ws <= offs[i][0] < we:
                    attrib[wi] += float(valid[i][1])
                    break
        return words, attrib

    # ---------------- SHAP
    masker = shap.maskers.Text(tokenizer, mask_token="[MASK]", collapse_mask_token=True)
    explainer = shap.Explainer(predict_proba, masker, output_names=LABELS)
    cache = {}
    for n, idx in enumerate(sample_idx):
        text = dediacritize(test_df["Arabic"].iloc[idx])
        sv = explainer([text])
        entry = {"words": None, "attrib": {}}
        for lab in LABELS:                                     # all 15 labels (global tables use 4)
            words, att = word_attributions(text, sv.data[0], sv.values[0, :, LABELS.index(lab)])
            entry["words"], entry["attrib"][lab] = words, [float(x) for x in att]
        cache[str(idx)] = entry
        if (n + 1) % 20 == 0:
            print(f"SHAP {n + 1}/{len(sample_idx)} ({time.time() - t0:.0f}s)")
    write_json(out_dir / "shap_word_attributions.json", {"test_positions": sample_idx, "verses": cache})

    # ---------------- global top-20 tables
    glob = {}
    for lab in TARGETS:
        acc = defaultdict(list)
        for idx in sample_idx:
            per_word = defaultdict(float)
            for w, v in zip(cache[str(idx)]["words"], cache[str(idx)]["attrib"][lab]):
                per_word[w] += v
            for w, v in per_word.items():
                acc[w].append(v)
        rows = sorted(((w, float(np.mean(v)), float(np.mean(np.abs(v))), len(v)) for w, v in acc.items() if len(v) >= 2),
                      key=lambda r: -r[2])[:20]
        glob[lab] = [{"word": w, "mean_shap": round(m, 4), "mean_abs_shap": round(ma, 4), "n_verses": c} for w, m, ma, c in rows]
    write_json(out_dir / "global_top20.json", glob)

    # ---------------- perturbations
    plan = {}
    for idx in sample_idx:
        words = cache[str(idx)]["words"]
        W = len(words)
        plan[(idx, "orig")] = " ".join(words)
        for lab in TARGETS:
            order = np.argsort(-np.array(cache[str(idx)]["attrib"][lab]), kind="stable")
            for k in KS:
                top = set(order[:n_k(k, W)].tolist())
                plan[(idx, "del", ("shap", lab), k)] = render(words, [i in top for i in range(W)])
                plan[(idx, "ins", ("shap", lab), k)] = render(words, [i not in top for i in range(W)])
    for s in RAND_SEEDS:
        rng = np.random.default_rng(s)
        for idx in sample_idx:
            words = cache[str(idx)]["words"]
            W = len(words)
            order = rng.permutation(W)
            for k in KS:
                top = set(order[:n_k(k, W)].tolist())
                plan[(idx, "del", ("rand", s), k)] = render(words, [i in top for i in range(W)])
                plan[(idx, "ins", ("rand", s), k)] = render(words, [i not in top for i in range(W)])
    plan["empty"] = "[MASK]"
    uniq = sorted(set(plan.values()))
    P = predict_proba(uniq, batch_size=64)
    prob = {t: P[i] for i, t in enumerate(uniq)}
    p_empty = prob["[MASK]"]

    nV, nL, nK, nS = len(sample_idx), len(TARGETS), len(KS), len(RAND_SEEDS)
    lab_ix = [LABELS.index(l) for l in TARGETS]
    p0 = np.array([prob[plan[(i, "orig")]] for i in sample_idx])[:, lab_ix]
    drop_shap, gain_shap = np.zeros((nV, nL, nK)), np.zeros((nV, nL, nK))
    drop_rand, gain_rand = np.zeros((nV, nL, nK, nS)), np.zeros((nV, nL, nK, nS))
    for v, idx in enumerate(sample_idx):
        for li, lab in enumerate(TARGETS):
            c = lab_ix[li]
            for ki, k in enumerate(KS):
                drop_shap[v, li, ki] = p0[v, li] - prob[plan[(idx, "del", ("shap", lab), k)]][c]
                gain_shap[v, li, ki] = prob[plan[(idx, "ins", ("shap", lab), k)]][c] - p_empty[c]
                for si, s in enumerate(RAND_SEEDS):
                    drop_rand[v, li, ki, si] = p0[v, li] - prob[plan[(idx, "del", ("rand", s), k)]][c]
                    gain_rand[v, li, ki, si] = prob[plan[(idx, "ins", ("rand", s), k)]][c] - p_empty[c]
    drop_rand_m, gain_rand_m = drop_rand.mean(-1), gain_rand.mean(-1)
    aopc = lambda x: x.sum(-1) / (nK + 1)
    A = {"del_shap": aopc(drop_shap), "del_rand": aopc(drop_rand_m), "ins_shap": aopc(gain_shap), "ins_rand": aopc(gain_rand_m)}
    BIDX = np.random.default_rng(42).integers(0, nV, size=(B_BOOT, nV))

    def compare(xs, xr, mask=None):
        if mask is not None:
            xs, xr = xs[mask], xr[mask]
        d, n = xs - xr, len(xs)
        if n < 2:
            return {"n": int(n)}
        bidx = BIDX if n == nV else np.random.default_rng(42).integers(0, n, size=(B_BOOT, n))
        bm = d[bidx].mean(axis=1)
        return {"n": int(n), "aopc_shap": round(float(xs.mean()), 4), "aopc_random": round(float(xr.mean()), 4),
                "diff": round(float(d.mean()), 4),
                "diff_ci95": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)],
                "frac_verses_shap_gt_random": round(float((d > 0).mean()), 4),
                "wilcoxon_p_two_sided": float(f"{wilcoxon(xs, xr).pvalue:.3e}"),
                "wilcoxon_p_one_sided_greater": float(f"{wilcoxon(xs, xr, alternative='greater').pvalue:.3e}")}

    res = {"per_label": {}, "pooled": {}, "predicted_positive_only": {}}
    for curve in ("del", "ins"):
        for li, lab in enumerate(TARGETS):
            res["per_label"][f"{curve}_{lab}"] = compare(A[f"{curve}_shap"][:, li], A[f"{curve}_rand"][:, li])
            res["predicted_positive_only"][f"{curve}_{lab}"] = compare(A[f"{curve}_shap"][:, li], A[f"{curve}_rand"][:, li],
                                                                       p0[:, li] > 0.5)
        res["pooled"][curve] = compare(A[f"{curve}_shap"].mean(1), A[f"{curve}_rand"].mean(1))
    keys = list(res["per_label"])
    for k, p in zip(keys, holm([res["per_label"][k]["wilcoxon_p_two_sided"] for k in keys])):
        res["per_label"][k]["wilcoxon_p_holm_8tests"] = p
    res["p_empty"] = {lab: round(float(p_empty[LABELS.index(lab)]), 4) for lab in TARGETS}
    res["n_verses"], res["test_positions"] = nV, sample_idx
    res["wall_clock_seconds"] = round(time.time() - t0, 1)
    write_json(out_dir / "faithfulness_results.json", res)
    np.savez_compressed(out_dir / "faithfulness_raw.npz", sample_idx=np.array(sample_idx), p0=p0, p_empty=p_empty[lab_ix],
                        drop_shap=drop_shap, gain_shap=gain_shap, drop_rand=drop_rand, gain_rand=gain_rand,
                        labels=np.array(TARGETS), ks=np.array(KS))
    for c in ("del", "ins"):
        r = res["pooled"][c]
        print(f"{'Deletion' if c == 'del' else 'Insertion'} AOPC: SHAP {r['aopc_shap']:.4f} vs random {r['aopc_random']:.4f} "
              f"(diff {r['diff']:+.4f} {r['diff_ci95']}, Wilcoxon p = {r['wilcoxon_p_two_sided']:.1e})")
    if not a.no_figures:
        make_figures(out_dir, drop_shap, gain_shap, drop_rand_m, gain_rand_m, res, BIDX)


def make_figures(out_dir, drop_shap, gain_shap, drop_rand_m, gain_rand_m, res, BIDX):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_SHAP, C_RAND, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.linewidth": 0.8})
    XK = [0] + KS

    def curve_with_ci(pv):
        pv = np.concatenate([np.zeros((pv.shape[0], 1)), pv], axis=1)
        bm = pv[BIDX].mean(axis=1)
        return pv.mean(0), np.percentile(bm, 2.5, axis=0), np.percentile(bm, 97.5, axis=0)

    def draw(ax, s_pv, r_pv, title, ylabel, legend=False):
        for pv, col, mk, name in ((s_pv, C_SHAP, "o", "SHAP order"), (r_pv, C_RAND, "s", "Random order (5 seeds)")):
            m, lo, hi = curve_with_ci(pv)
            ax.fill_between(XK, lo, hi, color=col, alpha=0.15, linewidth=0)
            ax.plot(XK, m, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=name)
            ax.annotate(f"{m[-1]:.3f}", (XK[-1], m[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xticks(XK)
        ax.set_xticklabels([f"{k}%" for k in XK])
        ax.set_xlim(-2, 57)
        ax.set_xlabel("Words perturbed (top-k%)")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.axhline(0, color=INK2, lw=0.8)
        if legend:
            ax.legend(frameon=False, loc="upper left", fontsize=8, labelcolor=INK)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=300)
    pdl, pin = res["pooled"]["del"], res["pooled"]["ins"]
    draw(axes[0], drop_shap.mean(1), drop_rand_m.mean(1), f"(a) Deletion  —  AOPC {pdl['aopc_shap']:.3f} vs {pdl['aopc_random']:.3f}",
         "Mean probability drop  p(x) − p(x̃)", legend=True)
    draw(axes[1], gain_shap.mean(1), gain_rand_m.mean(1), f"(b) Insertion  —  AOPC {pin['aopc_shap']:.3f} vs {pin['aopc_random']:.3f}",
         "Mean probability gain  p(x̃) − p([MASK])")
    fig.text(0.01, 0.005, f"AraBERTv02-dediac (seed 42, BCE); {drop_shap.shape[0]} test verses × {{Fear, Hope, Awe, Determination}}. "
             "Bands: 95% bootstrap CI over verses.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "fig_shap_faithfulness.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig_shap_faithfulness.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), dpi=200, sharey="row")
    for li, lab in enumerate(TARGETS):
        draw(axes[0, li], drop_shap[:, li], drop_rand_m[:, li], f"{lab} — deletion", "Mean drop" if li == 0 else "", legend=(li == 0))
        draw(axes[1, li], gain_shap[:, li], gain_rand_m[:, li], f"{lab} — insertion", "Mean gain" if li == 0 else "")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_shap_faithfulness_per_label.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
