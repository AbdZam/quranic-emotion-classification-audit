"""Fine-tune a [CLS]-head Arabic BERT for 15-label multi-label emotion classification.

    python train.py --backbone arabert   --loss bce           --seed 42      # AraBERTv02-dediac (BCE)
    python train.py --backbone arabert   --loss wbce_focal_g2 --seed 43      # one Final-Ensemble member
    python train.py --backbone camelbert --loss bce           --seed 42
    python train.py --backbone marbertv2 --loss bce           --seed 42      # controlled MARBERTv2-CLS
    python train.py --backbone arabert   --loss bce --fold 3                 # 5-fold CV (cv_folds.json)

Protocol (paper, Section 3):
  text      dediacritize(Arabic)  (no-op for MARBERTv2, whose tokenizer strips diacritics itself)
  model     encoder -> last_hidden_state[:, 0] -> Dropout(0.3) -> Linear(hidden, 15)
  loss      BCEWithLogitsLoss(pos_weight) or weighted focal loss (gamma 2) with the same pos_weight;
            pos_weight_c = min(N_c^- / N_c^+, 50) on the training split
  optimiser AdamW(lr 2e-5, weight_decay 0.01), linear schedule with 10% warmup, grad-clip 1.0
  batches   32, max_len 128, 15 epochs; torch.manual_seed(seed) immediately before model init
  selection after each epoch: global threshold on [0.20..0.50] chosen on VALIDATION; the epoch with the
            best validation Macro-F1 is kept; the test split is scored once with that epoch + threshold.
Outputs in --out/<run>/: val_probs.npy, test_probs.npy, result.json, best.pt (unless --no-checkpoint).
With --fold k: fold-train/fold-val/fold-test come from cv_folds.json (iterative stratification, seed 42).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from dediacritize import dediacritize
from utils import HERE, LABELS, find_best_threshold, load_corpus, load_split, per_label, pos_weight_array, scores, write_json

HF_IDS = {"arabert": "aubmindlab/bert-base-arabertv02",
          "camelbert": "CAMeL-Lab/bert-base-arabic-camelbert-ca",
          "marbertv2": "UBC-NLP/MARBERTv2"}
MAX_LEN, BATCH_SIZE, LR, WEIGHT_DECAY, DROPOUT, CLIP, WARMUP = 128, 32, 2e-5, 0.01, 0.3, 1.0, 0.1


class QuranicDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts, self.labels, self.tokenizer, self.max_len = texts, labels, tokenizer, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(str(self.texts[idx]), max_length=self.max_len, padding='max_length',
                             truncation=True, return_tensors='pt')
        return {'input_ids': enc['input_ids'].squeeze(), 'attention_mask': enc['attention_mask'].squeeze(),
                'labels': torch.tensor(self.labels[idx], dtype=torch.float)}


class ClsPoolClassifier(nn.Module):
    def __init__(self, model_name, num_labels, dropout=DROPOUT):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        pooled = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(pooled))


class WeightedFocalLoss(nn.Module):
    """'wbce_focal_g2': per-element pos_weighted BCE x (1 - p_t)^gamma, averaged."""
    def __init__(self, pos_weight, gamma=2.0):
        super().__init__()
        self.pos_weight, self.gamma = pos_weight, gamma

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight, reduction='none')
        p = torch.sigmoid(logits)
        p_t = targets * p + (1 - targets) * (1 - p)
        return ((1 - p_t) ** self.gamma * bce).mean()


def get_probs(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for b in loader:
            out.append(torch.sigmoid(model(b['input_ids'].to(device), b['attention_mask'].to(device))).cpu().numpy())
    return np.vstack(out)


def get_data(data_dir, fold, folds_file):
    if fold is None:
        dfs, Ys = load_split(data_dir)
        return {k: dfs[k]["Arabic"].tolist() for k in Ys}, Ys
    df, Y = load_corpus(data_dir)
    cv = json.loads(Path(folds_file).read_text(encoding="utf-8"))
    assert df[["Surah", "Ayah"]].astype(int).values.tolist() == cv["surah_ayah_by_index"], "corpus order mismatch"
    f = cv["folds"][fold - 1]
    text = df["Arabic"].tolist()
    return {p: [text[i] for i in f[p]] for p in ("train", "val", "test")}, {p: Y[f[p]] for p in ("train", "val", "test")}


def train_run(texts, Ys, backbone, loss_name, seed, cap, epochs, run_dir, save_checkpoint=True, log=print):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_id = HF_IDS[backbone]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tx = {k: [dediacritize(t) for t in v] for k, v in texts.items()}
    tok = AutoTokenizer.from_pretrained(hf_id)
    loaders = {k: DataLoader(QuranicDataset(tx[k], Ys[k], tok, MAX_LEN), batch_size=BATCH_SIZE, shuffle=(k == "train"))
               for k in tx}
    pw = pos_weight_array(Ys["train"], cap=cap)
    pos_weight = torch.tensor(pw, dtype=torch.float).to(device)

    torch.manual_seed(seed)
    model = ClsPoolClassifier(hf_id, len(LABELS)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) if loss_name == "bce" else WeightedFocalLoss(pos_weight, 2.0)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total = len(loaders["train"]) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(WARMUP * total), num_training_steps=total)

    best_val, best_epoch, best_t, best_state, history = 0.0, 0, 0.5, None, []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for b in loaders["train"]:
            optimizer.zero_grad()
            batch_loss = criterion(model(b['input_ids'].to(device), b['attention_mask'].to(device)), b['labels'].to(device))
            batch_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()
            scheduler.step()
            total_loss += batch_loss.item()
        t, vm = find_best_threshold(get_probs(model, loaders["val"], device), Ys["val"])
        improved = vm > best_val
        history.append({"epoch": epoch + 1, "loss": round(total_loss / len(loaders["train"]), 4), "threshold": t,
                        "val_macro_f1": round(float(vm), 4)})
        log(f"epoch {epoch + 1:>2}/{epochs} | loss {history[-1]['loss']:.4f} | t={t} | val Macro-F1 {vm:.4f}"
            f"{'  *best*' if improved else ''} | {time.time() - t0:.0f}s")
        if improved:
            best_val, best_epoch, best_t = vm, epoch + 1, t
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    vp, tp = get_probs(model, loaders["val"], device), get_probs(model, loaders["test"], device)
    np.save(run_dir / "val_probs.npy", vp)
    np.save(run_dir / "test_probs.npy", tp)
    pred = (tp > best_t).astype(int)
    res = {"backbone": backbone, "hf_id": hf_id, "loss": loss_name, "seed": seed, "pos_weight_cap": cap,
           "epochs": epochs, "best_epoch": best_epoch, "threshold": best_t,
           "val": scores(Ys["val"], (vp > best_t).astype(int)), "test": scores(Ys["test"], pred),
           "test_per_label_f1": per_label(Ys["test"], pred), "history": history,
           "torch": torch.__version__, "wall_clock_seconds": round(time.time() - t0, 1)}
    if save_checkpoint:
        torch.save(best_state, run_dir / "best.pt")
    write_json(run_dir / "result.json", res)
    log(f"best epoch {best_epoch}, t={best_t}: val {res['val']['macro_f1_15']:.4f} | test Macro-F1 "
        f"{res['test']['macro_f1_15']:.4f}, Weighted-F1 {res['test']['weighted_f1_15']:.4f}, 12-label {res['test']['macro_f1_12']:.4f}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", choices=sorted(HF_IDS), required=True)
    ap.add_argument("--loss", choices=["bce", "wbce_focal_g2"], default="bce")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cap", type=float, default=50.0, help="pos_weight cap; <= 0 means uncapped")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5], default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--folds-file", default=str(HERE / "cv_folds.json"))
    ap.add_argument("--out", default="runs")
    ap.add_argument("--no-checkpoint", action="store_true")
    a = ap.parse_args()
    cap = a.cap if a.cap > 0 else None
    name = f"{a.backbone}_{a.loss}_s{a.seed}" + (f"_cap{a.cap:g}" if a.cap != 50 else "") + (f"_fold{a.fold}" if a.fold else "")
    texts, Ys = get_data(a.data_dir, a.fold, a.folds_file)
    train_run(texts, Ys, a.backbone, a.loss, a.seed, cap, a.epochs, Path(a.out) / name, not a.no_checkpoint)


if __name__ == "__main__":
    main()
