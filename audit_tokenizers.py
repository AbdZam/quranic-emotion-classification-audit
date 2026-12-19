"""Tokenizer audit: [UNK] rates on diacritized vs dediacritized Quranic text (paper, Section 3.2).

    python audit_tokenizers.py --data-dir data --out tokenizer_audit.json

For each tokenizer (AraBERTv02, CAMeLBERT-CA, MARBERTv2) and each text condition (raw 'Arabic' column;
dediacritize(Arabic)), over train / val / test and the full corpus:
  words           = whitespace tokens, text.split()
  total_tokens    = tokenizer(verse, add_special_tokens=False) lengths, summed over verses
  unk_tokens      = number of [UNK] ids among those tokens
  words_with_unk  = words whose own tokenization (add_special_tokens=False) contains [UNK]
  tokens_per_word = total_tokens / words
Plus, per tokenizer, the number of verses whose input_ids are IDENTICAL for raw and dediacritized text
(with special tokens, as fed to the model). For MARBERTv2 all verses are identical: its BertNormalizer
(lowercase=True -> NFD + removal of combining marks) strips the diacritics itself, so dediacritization
is a no-op for that backbone.
"""
import argparse

from transformers import AutoTokenizer

from dediacritize import dediacritize
from utils import load_split, write_json

TOKENIZERS = {"AraBERT": "aubmindlab/bert-base-arabertv02", "CAMeLBERT-CA": "CAMeL-Lab/bert-base-arabic-camelbert-ca",
              "MARBERTv2": "UBC-NLP/MARBERTv2"}


def stats(tok, verses):
    unk = tok.unk_token_id
    ids = tok(verses, add_special_tokens=False)["input_ids"]
    words = [w for v in verses for w in v.split()]
    wids = tok(words, add_special_tokens=False)["input_ids"] if words else []
    n_tok = sum(map(len, ids))
    n_unk = sum(x.count(unk) for x in ids)
    w_unk = sum(unk in x for x in wids)
    return {"n_verses": len(verses), "total_words": len(words), "total_tokens": n_tok, "unk_tokens": n_unk,
            "unk_rate_pct_of_tokens": round(100 * n_unk / n_tok, 4) if n_tok else 0.0,
            "words_with_unk": w_unk, "unk_rate_pct_of_words": round(100 * w_unk / len(words), 4) if words else 0.0,
            "tokens_per_word": round(n_tok / len(words), 4) if words else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="tokenizer_audit.json")
    a = ap.parse_args()
    dfs, _ = load_split(a.data_dir)
    raw = {k: [str(t) for t in dfs[k]["Arabic"].tolist()] for k in ("train", "val", "test")}
    raw["all"] = raw["train"] + raw["val"] + raw["test"]
    ded = {k: [dediacritize(t) for t in v] for k, v in raw.items()}
    out = {}
    for name, hf in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(hf)
        r_ids, d_ids = tok(raw["all"])["input_ids"], tok(ded["all"])["input_ids"]
        out[name] = {"hf_id": hf,
                     "raw": {k: stats(tok, v) for k, v in raw.items()},
                     "dediacritized": {k: stats(tok, v) for k, v in ded.items()},
                     "verses_with_identical_input_ids_raw_vs_dediac": sum(x == y for x, y in zip(r_ids, d_ids)),
                     "n_verses": len(r_ids)}
        r, d = out[name]["raw"]["all"], out[name]["dediacritized"]["all"]
        print(f"{name:<13} raw: UNK {r['unk_rate_pct_of_tokens']:.2f}% of tokens, {r['unk_rate_pct_of_words']:.2f}% of words, "
              f"{r['tokens_per_word']:.2f} tok/word | dediac: UNK {d['unk_rate_pct_of_tokens']:.2f}% / "
              f"{d['unk_rate_pct_of_words']:.2f}%, {d['tokens_per_word']:.2f} tok/word | identical ids "
              f"{out[name]['verses_with_identical_input_ids_raw_vs_dediac']}/{out[name]['n_verses']}")
    write_json(a.out, out)


if __name__ == "__main__":
    main()
