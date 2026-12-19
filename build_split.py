"""Rebuild the frozen 70/15/15 split from the Kaggle CSV and verify it against frozen_split_indices.json.

    python build_split.py --csv path/to/Complete_Quran_data.csv --out data

Preprocessing = the paper's (verbatim logic):
  * drop the 'Urdu' column; strip column names; Emotion -> comma-split, stripped list
  * keep the 15 labels with >= 15 verses (7 labels dropped); drop verses left with no label -> 6,218 verses
  * Y = MultiLabelBinarizer(classes=LABELS)
  * train_idx, temp_idx = train_test_split(arange(n), test_size=0.30, random_state=42)
    val_idx,  test_idx  = train_test_split(temp_idx,  test_size=0.50, random_state=42)   (not stratified)
Outputs in --out: {train,val,test}.csv, Y_{train,val,test}.npy, mlb.pkl.
The split is accepted only if every row matches frozen_split_indices.json (positions AND Surah/Ayah keys).
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from utils import HERE, LABELS

SEED = 42


def preprocess(csv_path):
    df = pd.read_csv(csv_path)
    n_raw = len(df)
    df = df.drop(columns=['Urdu'])
    df.columns = df.columns.str.strip()
    df['Emotion_list'] = df['Emotion'].str.split(',').apply(lambda x: [e.strip() for e in x])
    df['Emotion_filtered'] = df['Emotion_list'].apply(lambda ls: [l for l in ls if l in LABELS])
    keep = df['Emotion_filtered'].apply(len) > 0
    csv_row = np.flatnonzero(keep.to_numpy())                 # row number in the raw CSV (0-based, header excluded)
    df = df[keep].reset_index(drop=True)
    mlb = MultiLabelBinarizer(classes=LABELS)
    Y = mlb.fit_transform(df['Emotion_filtered'])
    return df, Y, mlb, csv_row, n_raw


def split_positions(n):
    indices = np.arange(n)
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=SEED)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=SEED)
    return {"train": train_idx, "val": val_idx, "test": test_idx}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Complete_Quran_data.csv downloaded from Kaggle")
    ap.add_argument("--out", default="data")
    ap.add_argument("--indices", default=str(HERE / "frozen_split_indices.json"))
    a = ap.parse_args()

    ref = json.loads(Path(a.indices).read_text(encoding="utf-8"))
    digest = sha256(a.csv)
    if digest != ref["source_file"]["sha256"]:
        print(f"WARNING: CSV sha256 {digest[:12]}... differs from the paper's file "
              f"({ref['source_file']['sha256'][:12]}...). Continuing; rows are verified individually below.")

    df, Y, mlb, csv_row, n_raw = preprocess(a.csv)
    assert n_raw == ref["source_file"]["n_rows"], f"raw CSV has {n_raw} rows, expected {ref['source_file']['n_rows']}"
    assert len(df) == ref["n_verses_after_filtering"], f"{len(df)} verses after filtering, expected {ref['n_verses_after_filtering']}"
    pos = split_positions(len(df))
    keys = df[["Surah", "Ayah"]].astype(int).values
    for k in ("train", "val", "test"):
        s = ref["splits"][k]
        assert pos[k].tolist() == s["filtered_position"], f"{k}: recomputed positions differ from the frozen split"
        assert csv_row[pos[k]].tolist() == s["csv_row"], f"{k}: raw-CSV rows differ"
        assert keys[pos[k]].tolist() == s["surah_ayah"], f"{k}: Surah/Ayah keys differ (different CSV version?)"
        assert Y[pos[k]].sum(0).tolist() == s["label_counts"], f"{k}: label counts differ"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in ("train", "val", "test"):
        df.iloc[pos[k]].reset_index(drop=True).to_csv(out / f"{k}.csv", index=False)
        np.save(out / f"Y_{k}.npy", Y[pos[k]])
    with open(out / "mlb.pkl", "wb") as f:
        pickle.dump(mlb, f)
    print(f"OK: split verified against {Path(a.indices).name}; wrote {out}/ "
          f"(train {len(pos['train'])}, val {len(pos['val'])}, test {len(pos['test'])}).")


if __name__ == "__main__":
    main()
