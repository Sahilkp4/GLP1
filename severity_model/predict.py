"""Score symptom mentions with a trained checkpoint.

    python predict.py --checkpoint runs/silver_roberta --input ../symptoms_extracted.csv \
        --output runs/silver_roberta/predictions.csv

Adds: pred_score (rubric scale), expected_score, p_score_<k>, p_<outcome> for every outcome
(incl. p_severe), and top_tokens (the context words the mention-query attention weighted most).
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import MentionDataset, prepare_frame
from engine import infer, load_checkpoint, predictions_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--keep-body", action="store_true", help="keep the (large) body column")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, cfg = load_checkpoint(a.checkpoint, device)
    df = prepare_frame(pd.read_csv(a.input))
    ds = MentionDataset(df, tok, cfg["max_len"], cfg.get("struct_vocab"))
    res = infer(model, DataLoader(ds, batch_size=a.batch_size, collate_fn=ds.collate),
                device, a.amp, tokenizer=tok, topk=5)
    p = predictions_frame(res, cfg)
    base = df if a.keep_body else df.drop(columns=["body"])
    base.join(p).to_csv(a.output, index=False)
    print(f"wrote {len(p)} rows -> {a.output}")
    if "pred_score" in p:
        print("pred_score:", p.pred_score.value_counts().sort_index().to_dict())
    if "p_severe" in p:
        print(f"p_severe > 0.5: {(p.p_severe > 0.5).sum()} rows")


if __name__ == "__main__":
    main()
