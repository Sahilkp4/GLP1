"""Train the mention-level severity model (CORN rubric head + outcome head).

Examples (run from severity_model/):
    # silver labels, pretrained encoder
    python weak_labels.py ../symptoms_extracted.csv data/silver_labels.csv
    python train.py --data data/silver_labels.csv --out runs/silver_roberta

    # annotated rubric file, warm-started from the silver run, 5-fold grouped CV
    python train.py --data annotated_500.csv --score-col rubric_score \
        --outcome-cols outcome_er,outcome_hospitalized,... --init-from runs/silver_roberta --folds 5

    # from-scratch transformer (sinusoidal PE + self-attention), no pretrained weights
    python train.py --data data/silver_labels.csv --backbone scratch --lr 5e-4 --out runs/silver_scratch

Splits are grouped by post (``id``), so mentions from one post never sit on both sides.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from data import (DEFAULT_SERIOUS, STRUCT_FEATURES, MentionDataset, build_struct_vocab,
                  load_tokenizer, prepare_frame, resolve_outcome_cols, score_labels)
from engine import (all_metrics, autocast, build_model, compute_loss, forward, infer,
                    load_matching, predictions_frame, save_checkpoint, summarize, to_device)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = ap.add_argument_group("data / labels")
    d.add_argument("--data", required=True, help="CSV in the pipeline's format plus label columns")
    d.add_argument("--score-col", default="rubric_score", help="ordinal rubric column ('' = no CORN head)")
    d.add_argument("--score-min", type=int, help="lowest rubric value (default: min in data)")
    d.add_argument("--num-classes", type=int, help="number of rubric levels (default: from data)")
    d.add_argument("--outcome-cols", help="comma list of 0/1 columns (default: every outcome_* column)")
    d.add_argument("--serious-cols", default=",".join(DEFAULT_SERIOUS),
                   help="outcomes that make 'severe' when no severe column is given")
    d.add_argument("--no-severe", action="store_true", help="don't add the any-serious-outcome target")
    d.add_argument("--max-len", type=int, default=256)
    d.add_argument("--no-struct", action="store_true", help="text only; skip SOC/PT/link/experiencer features")
    d.add_argument("--struct-features", default=",".join(STRUCT_FEATURES))
    d.add_argument("--limit", type=int, help="use only the first N labeled rows (debugging)")

    m = ap.add_argument_group("model")
    m.add_argument("--backbone", choices=["hf", "scratch"], default="hf")
    m.add_argument("--pretrained", default="roberta-base",
                   help="HF model (hf backbone) or tokenizer source (scratch backbone)")
    m.add_argument("--d-model", type=int, default=256, help="scratch backbone width")
    m.add_argument("--layers", type=int, default=4, help="scratch backbone depth")
    m.add_argument("--heads", type=int, default=8)
    m.add_argument("--ff-dim", type=int, default=1024)
    m.add_argument("--hidden", type=int, default=256, help="trunk / head width")
    m.add_argument("--dropout", type=float, default=0.1)
    m.add_argument("--no-cascade", action="store_true", help="CORN head does not see outcome probabilities")
    m.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less GPU memory)")
    m.add_argument("--init-from", help="checkpoint dir to warm-start from (matching tensors only)")

    t = ap.add_argument_group("training")
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--grad-accum", type=int, default=1)
    t.add_argument("--lr", type=float, default=2e-5, help="encoder learning rate")
    t.add_argument("--head-lr", type=float, default=1e-4,
                   help="pooler / trunk / head learning rate (1e-3 diverged with roberta-base)")
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--warmup", type=float, default=0.1, help="fraction of steps")
    t.add_argument("--corn-weight", type=float, default=1.0)
    t.add_argument("--outcome-weight", type=float, default=1.0)
    t.add_argument("--pos-weight-max", type=float, default=20.0, help="cap on BCE pos_weight for rare outcomes")
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--select", choices=["combo", "loss", "qwk", "severe_auprc"], default="combo",
                   help="early-stopping target; combo = mean of QWK and severe AUPRC (whichever exist). "
                        "Val loss rises while both improve (pos_weight makes the BCE overconfident)")
    t.add_argument("--val-frac", type=float, default=0.2, help="0 = train on everything, no validation")
    t.add_argument("--folds", type=int, default=0, help=">1: grouped stratified K-fold CV")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    t.add_argument("--out", default="runs/latest")
    t.add_argument("--save-folds", action="store_true", help="save a checkpoint for each CV fold")
    return ap.parse_args(argv)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def make_splits(df, strat, val_frac, folds, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    groups = df["id"].astype(str).to_numpy() if "id" in df else np.arange(len(df))
    n = folds if folds > 1 else max(2, round(1 / val_frac))
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    splits = list(sgkf.split(np.zeros(len(df)), strat, groups))
    return splits if folds > 1 else splits[:1]


def select_value(m, how):
    """Lower is better."""
    if how == "loss":
        return m["loss"]
    qwk = m.get("score", {}).get("qwk", float("nan"))
    sev = m.get("outcomes", {}).get("per_outcome", {}).get("severe", {}).get("auprc", float("nan"))
    if how == "qwk":
        return -qwk
    if how == "severe_auprc":
        return -sev
    vals = [v for v in (qwk, sev) if not math.isnan(v)]
    return -float(np.mean(vals)) if vals else m["loss"]


def train_once(args, cfg, ds, tokenizer, scores, outcomes, tr_idx, va_idx, device, init_state=None):
    set_seed(args.seed)
    model = build_model(cfg, tokenizer).to(device)
    if init_state is not None:
        k, n = load_matching(model, init_state)
        print(f"  warm start: {k}/{n} tensors copied")

    Y = outcomes[tr_idx]
    pos_weight = None
    if Y.shape[1]:
        pos = np.nansum(Y, 0)
        neg = np.sum(~np.isnan(Y), 0) - pos
        pos_weight = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, args.pos_weight_max),
                                  dtype=torch.float32, device=device)

    tr_loader = DataLoader(Subset(ds, tr_idx), batch_size=args.batch_size, shuffle=True,
                           collate_fn=ds.collate, drop_last=len(tr_idx) > args.batch_size)
    va_loader = DataLoader(Subset(ds, va_idx), batch_size=args.batch_size * 2,
                           collate_fn=ds.collate) if len(va_idx) else None

    enc_lr = args.lr if cfg["backbone"] == "hf" else args.head_lr
    no_decay = lambda n: n.endswith("bias") or "norm" in n.lower() or "LayerNorm" in n
    groups = []
    for name_filter, lr in ((lambda n: n.startswith("encoder."), enc_lr),
                            (lambda n: not n.startswith("encoder."), args.head_lr)):
        ps = [(n, p) for n, p in model.named_parameters() if p.requires_grad and name_filter(n)]
        groups.append({"params": [p for n, p in ps if not no_decay(n)], "lr": lr,
                       "weight_decay": args.weight_decay})
        groups.append({"params": [p for n, p in ps if no_decay(n)], "lr": lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW([g for g in groups if g["params"]])
    steps = max(1, math.ceil(len(tr_loader) / args.grad_accum) * args.epochs)
    warm = int(args.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16" and device.type == "cuda"))

    best, best_val, best_state, bad, log = None, float("inf"), None, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(tr_loader):
            batch = to_device(batch, device)
            with autocast(device, args.amp):
                out = forward(model, batch)
            loss, _ = compute_loss(out, batch, cfg, pos_weight)
            scaler.scale(loss / args.grad_accum).backward()
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(tr_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            tot += loss.item()
            nb += 1
        row = {"epoch": ep, "train_loss": tot / max(nb, 1), "sec": round(time.time() - t0, 1)}
        if va_loader is not None:
            res = infer(model, va_loader, device, args.amp, cfg=cfg, pos_weight=pos_weight)
            m = all_metrics(res, scores, outcomes, cfg)
            row.update(val_loss=m["loss"], qwk=m.get("score", {}).get("qwk"),
                       severe_auprc=m.get("outcomes", {}).get("per_outcome", {}).get("severe", {}).get("auprc"))
            print(f"  epoch {ep:2d}  train {row['train_loss']:.4f} | val {summarize(m)}  ({row['sec']}s)")
            v = select_value(m, args.select)
            if not math.isnan(v) and v < best_val - 1e-4:
                best_val, best, bad = v, m, 0
                best_state = copy.deepcopy({k: t.detach().cpu() for k, t in model.state_dict().items()})
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"  early stop (no {args.select} gain for {args.patience} epochs)")
                    log.append(row)
                    break
        else:
            print(f"  epoch {ep:2d}  train {row['train_loss']:.4f}  ({row['sec']}s)")
        log.append(row)
    if best_state is not None:
        model.load_state_dict(best_state)
    if torch.cuda.is_available():
        print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return model, best, log, pos_weight


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    df = prepare_frame(pd.read_csv(args.data))
    outcome_cols = args.outcome_cols.split(",") if args.outcome_cols else None
    df, outcome_names = resolve_outcome_cols(df, outcome_cols, args.serious_cols.split(","),
                                             add_severe=not args.no_severe)

    init_state, init_cfg = None, None
    if args.init_from:
        init_cfg = json.loads((Path(args.init_from) / "config.json").read_text())
        init_state = torch.load(Path(args.init_from) / "model.pt", map_location="cpu", weights_only=True)
        for k in ("backbone", "pretrained", "d_model", "layers", "heads", "ff_dim", "hidden"):
            setattr(args, k.replace("-", "_"), init_cfg[k])     # architecture must match
        if args.score_min is None and init_cfg.get("score_col") == args.score_col:
            args.score_min, args.num_classes = init_cfg["score_min"], init_cfg["num_classes"]

    scores, score_min, K = score_labels(df, args.score_col, args.score_min, args.num_classes)
    outcomes = (df[outcome_names].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
                if outcome_names else np.zeros((len(df), 0), np.float32))
    labeled = (scores >= 0) | (~np.isnan(outcomes)).any(1)
    df, scores, outcomes = df[labeled].reset_index(drop=True), scores[labeled], outcomes[labeled]
    if args.limit:
        df, scores, outcomes = df.iloc[: args.limit], scores[: args.limit], outcomes[: args.limit]
    if K < 2 and not outcome_names:
        raise SystemExit("no labels found: need --score-col and/or outcome columns")
    print(f"labeled rows: {len(df)}  posts: {df['id'].nunique() if 'id' in df else '?'}")
    if K >= 2:
        vals, cnt = np.unique(scores[scores >= 0] + score_min, return_counts=True)
        print(f"rubric '{args.score_col}': {K} levels from {score_min}; counts {dict(zip(vals.tolist(), cnt.tolist()))}")
    if outcome_names:
        print("outcomes:", {n: int(np.nansum(outcomes[:, j])) for j, n in enumerate(outcome_names)})

    tok_src = str(Path(args.init_from) / "tokenizer") if args.init_from else args.pretrained
    tokenizer = load_tokenizer(tok_src)
    if init_cfg is not None:
        struct_vocab = init_cfg.get("struct_vocab")   # same feature ids as the warm-start model
    else:
        struct_vocab = None if args.no_struct else build_struct_vocab(df, args.struct_features.split(","))

    cfg = {
        "backbone": args.backbone, "pretrained": args.pretrained, "max_len": args.max_len,
        "d_model": args.d_model, "layers": args.layers, "heads": args.heads, "ff_dim": args.ff_dim,
        "hidden": args.hidden, "dropout": args.dropout, "cascade": not args.no_cascade,
        "grad_ckpt": args.grad_ckpt, "struct_vocab": struct_vocab,
        "score_col": args.score_col if K >= 2 else "", "score_min": score_min,
        "num_classes": K if K >= 2 else 0, "outcome_names": outcome_names,
        "corn_weight": args.corn_weight, "outcome_weight": args.outcome_weight,
        "train_data": str(args.data), "init_from": args.init_from,
    }

    t0 = time.time()
    ds = MentionDataset(df, tokenizer, args.max_len, struct_vocab, scores, outcomes)
    print(f"tokenized in {time.time() - t0:.1f}s; mention located by text in {ds.n_found}/{len(ds)} rows")

    strat = scores if K >= 2 else (outcomes[:, -1] if outcome_names else np.zeros(len(df)))
    strat = np.nan_to_num(strat, nan=-1).astype(int)
    if args.val_frac <= 0 and args.folds <= 1:
        splits = [(np.arange(len(df)), np.array([], dtype=int))]
    else:
        splits = make_splits(df, strat, args.val_frac, args.folds, args.seed)

    fold_metrics, preds = [], []
    for f, (tr, va) in enumerate(splits):
        tag = f"fold {f + 1}/{len(splits)}" if len(splits) > 1 else "run"
        print(f"\n== {tag}: train {len(tr)}  val {len(va)}")
        model, best, log, pw = train_once(args, cfg, ds, tokenizer, scores, outcomes, tr, va, device, init_state)
        sub = out / f"fold{f + 1}" if len(splits) > 1 else out
        sub.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(log).to_csv(sub / "train_log.csv", index=False)
        if len(splits) == 1 or args.save_folds:
            save_checkpoint(sub, model, tokenizer, cfg)
        if len(va):
            res = infer(model, DataLoader(Subset(ds, va), batch_size=args.batch_size * 2, collate_fn=ds.collate),
                        device, args.amp, tokenizer=tokenizer, topk=5, cfg=cfg, pos_weight=pw)
            m = all_metrics(res, scores, outcomes, cfg)
            fold_metrics.append(m)
            (sub / "metrics.json").write_text(json.dumps(m, indent=2))
            p = predictions_frame(res, cfg)
            keep = [c for c in ("id", "symptom_text", "pt_name", "sentence") if c in df]
            p = df.loc[p.index, keep].join(p)
            if K >= 2:
                p.insert(len(keep), "true_score", scores[p.index] + score_min)
            for j, n in enumerate(outcome_names):
                p[f"true_{n}"] = outcomes[p.index, j]
            p["fold"] = f + 1
            preds.append(p)
            print(f"  best val: {summarize(m)}")
        del model
        torch.cuda.empty_cache()

    if preds:
        pd.concat(preds).to_csv(out / "val_predictions.csv", index=False)
    if len(fold_metrics) > 1:
        summary = {}
        for key, get in {
            "qwk": lambda m: m.get("score", {}).get("qwk"),
            "mae": lambda m: m.get("score", {}).get("mae"),
            "severe_auroc": lambda m: m.get("outcomes", {}).get("per_outcome", {}).get("severe", {}).get("auroc"),
            "severe_auprc": lambda m: m.get("outcomes", {}).get("per_outcome", {}).get("severe", {}).get("auprc"),
            "macro_auprc": lambda m: m.get("outcomes", {}).get("macro_auprc"),
        }.items():
            v = [x for x in map(get, fold_metrics) if x is not None and not math.isnan(x)]
            if v:
                summary[key] = {"mean": float(np.mean(v)), "sd": float(np.std(v)), "folds": len(v)}
        (out / "cv_summary.json").write_text(json.dumps(summary, indent=2))
        print("\nCV summary:", json.dumps(summary, indent=2))
    print(f"\noutputs in {out}")


if __name__ == "__main__":
    main()
