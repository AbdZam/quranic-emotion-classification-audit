# Multi-Label Emotion Classification of Quranic Arabic Text: Tokenizer Orthographic Compatibility, Imbalance Mitigation, and SHAP Interpretability

Code for the experiments of Multi-Label Emotion Classification of Quranic Arabic Text: Tokenizer Orthographic Compatibility, Imbalance Mitigation, and SHAP Interpretability. The 15-label task covers the 6,218 verses of
the Quranic emotion corpus that keep at least one label after rare labels (< 15 verses) are removed.

**No dataset text is included.** The split is distributed as row indices (`frozen_split_indices.json`).
You download the corpus from Kaggle and rebuild the exact split locally.

## Contents

| File | Purpose |
|---|---|
| `build_split.py` | Rebuilds `data/` (train/val/test CSVs, label matrices) from the Kaggle CSV and verifies every row against the frozen indices |
| `frozen_split_indices.json` | Frozen 70/15/15 split: filtered-corpus positions, raw-CSV rows and (Surah, Ayah) keys; label counts; SHA-256 of the source CSV; the 200-verse LLM and 100-verse SHAP subsets |
| `cv_folds.json`, `make_cv_folds.py` | 5-fold iterative multi-label stratified CV folds (seed 42), and the script that recreates and checks them |
| `dediacritize.py` | The exact Unicode ranges removed before AraBERTv02 / CAMeLBERT-CA tokenization |
| `train.py` | `[CLS]`-head fine-tuning (AraBERTv02, CAMeLBERT-CA, MARBERTv2; BCE or weighted focal loss), frozen split or one CV fold |
| `svm_baseline.py` | TF-IDF character n-gram + linear SVM baseline (diacritized or dediacritized) |
| `eval_bootstrap.py` | Soft-voting ensembles, bootstrap 95% CIs and paired bootstrap significance tests |
| `audit_tokenizers.py` | `[UNK]` rates and tokens/word on diacritized vs dediacritized text for the three tokenizers |
| `b2_shap_faithfulness.py` | SHAP explanations, global top-20 word tables, deletion/insertion AOPC faithfulness check vs a random-word baseline |
| `utils.py` | Label order, scoring, threshold selection, bootstrap helpers |

## 1. Setup

```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install iterative-stratification==0.1.9 --no-deps
```

## 2. Data

1. Download `Complete_Quran_data.csv` from Kaggle: https://www.kaggle.com/datasets/nabeelqureshitiii/quranic-thematic-and-emotional-annotation-dataset
   It has 6,236 rows. Its SHA-256 is recorded in `frozen_split_indices.json` → `source_file.sha256`.
2. Rebuild the split:

```bash
python build_split.py --csv path/to/Complete_Quran_data.csv --out data
```

The script applies the paper's preprocessing:
- drop the `Urdu` column;
- remove the 7 labels with fewer than 15 verses, then remove verses left without a label (6,218 remain);
- split with `train_test_split` twice, both with `random_state=42`, giving 4,352 / 933 / 933. This split is not stratified.

The script stops if any row position, raw-CSV row, (Surah, Ayah) key or label count differs from
`frozen_split_indices.json`. If only the SHA-256 differs (for example, a re-saved file), it warns, and the
row-level checks decide.

## 3. Reproducing the results

All transformer runs use the following settings:
- **Model:** `[CLS]` → Dropout(0.3) → Linear(768→15).
- **Optimizer:** AdamW, lr 2e-5, weight decay 0.01; batch 32; max_len 128; 15 epochs; 10% linear warmup; gradient clip 1.0.
- **Loss weights:** `pos_weight` = min(N⁻/N⁺, 50), computed on the training split.
- **Model selection:** after each epoch, the global decision threshold is chosen on **validation** over {0.20, 0.25, …, 0.50}. The best-validation-Macro-F1 epoch is kept, and the test set is scored once.
- **Macro-F1 (12)** excludes Joy, Humility and Brotherhood.

```bash
# Baselines and single models (frozen split)
python svm_baseline.py --dediac
python train.py --backbone arabert   --loss bce --seed 42        # AraBERTv02-dediac
python train.py --backbone camelbert --loss bce --seed 42        # CAMeLBERT-CA-dediac
python train.py --backbone marbertv2 --loss bce --seed 42        # MARBERTv2-CLS (controlled comparison)

# Final Ensemble = soft voting of 4 focal-loss seeds; threshold selected on validation
for s in 42 43 44 45; do python train.py --backbone arabert --loss wbce_focal_g2 --seed $s; done
python eval_bootstrap.py \
  --a-test runs/arabert_wbce_focal_g2_s4{2,3,4,5}/test_probs.npy \
  --a-val  runs/arabert_wbce_focal_g2_s4{2,3,4,5}/val_probs.npy \
  --b-preds runs/svm_dediac/test_preds.npy                       # CIs + paired test vs SVM-dediac

# pos_weight cap sensitivity
python train.py --backbone arabert --seed 42 --cap 10            # --cap 0 = uncapped

# 5-fold stratified cross-validation
for f in 1 2 3 4 5; do
  python svm_baseline.py --dediac --fold $f
  python train.py --backbone arabert --loss bce --fold $f --no-checkpoint
done

# Tokenizer audit and SHAP faithfulness
python audit_tokenizers.py --data-dir data
python b2_shap_faithfulness.py --checkpoint runs/arabert_bce_s42/best.pt --out shap_out
```

`eval_bootstrap.py` uses these settings:
- standard nonparametric bootstrap over verses with `numpy.random.default_rng(42)`;
- CIs: B = 2,000, 95% percentile intervals;
- paired tests: B = 10,000 on identical resamples, two-sided p = (1 + #{|Δ* − Δ| ≥ |Δ|}) / (B + 1);
- F1 always uses `zero_division=0`.

`--subset llm200` restricts the test set to the 200 verses used for the zero-shot LLM comparison.

## 4. Determinism

With the versions in `requirements.txt` on the original GPU (RTX 5070 Ti, CUDA 13.0), re-running a seed
reproduced the published probabilities bit-for-bit. On other GPUs or library versions, expect small
run-to-run differences. As a scale for comparison: across 4 seeds the paper reports a test Macro-F1 SD of
about 0.01–0.02, and across the 5 CV folds about 0.03–0.04.

## 5. Not included

- Zero-shot LLM inference (Qwen2.5-7B/32B).
- The phase-1 MARBERTv2 mean-pool models.
- The back-translation augmentation.

These are described in the paper. Their outputs are evaluated with the same `eval_bootstrap.py`
procedure.

## Citation

@article{zamrik2026quranic,
  author  = {Zamrik, Abdul Rahman and Kahraman, Sevcan},
  title   = {Multi-Label Emotion Classification of Quranic Arabic Text: Tokenizer Orthographic Compatibility, Imbalance Mitigation, and {SHAP} Interpretability},
  journal = {Electronics},
  year    = {2026},
  note    = {Under review}
}
