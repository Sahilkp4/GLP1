"""Classical baselines (elastic net, random forest, XGBoost) vs the CORN transformer.

Same rows, same split, same targets as train.py:
  - the split is rebuilt with train.make_splits (same --val-frac / --folds / --seed), and the
    transformer run's val_predictions.csv is checked to hold the same posts in each fold;
  - the rubric score uses the same CORN decomposition: K-1 binary models, model k trained on
    rows with y > k-1 to answer "y > k?", P(y > k) = running product, so only the learner differs;
  - each outcome (and `severe`) gets its own binary model, with the same capped pos_weight.

Features (fit on the training fold only): TF-IDF word 1-2 grams of the mention's sentence and
of a local window (the sentence ± 250 chars), TF-IDF words of the whole post, and one-hot SOC /
HLGT / PT / match_type / link / experiencer / drug. Hyperparameters are fixed defaults, not
tuned ("mock" baselines).

Metrics are computed the same way for every model from its prediction frame, with 95%
bootstrap intervals that resample posts, and paired differences vs the transformer.

    python baselines.py --data data/silver_labels.csv --transformer-run runs/silver_roberta
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from data import (DEFAULT_SERIOUS, STRUCT_FEATURES, locate, prepare_frame, resolve_outcome_cols,
                  score_labels)
from train import make_splits

MODEL_NAMES = {"enet": "Elastic net (logistic)", "rf": "Random forest", "xgb": "XGBoost",
               "majority": "Majority / prevalence"}


# ---------------------------------------------------------------- features
def local_context(df, width=250):
    """The mention's sentence plus ``width`` chars either side (the transformer's window
    is centred on the mention too; whole-post bag-of-words can't tell which mention a cue is near)."""
    out = []
    for r in df.itertuples(index=False):
        _, _, s0, s1, _ = locate(r.body, r.sentence, r.symptom_text,
                                 getattr(r, "start_char", None), getattr(r, "end_char", None))
        out.append(r.body[max(0, s0 - width): s1 + width])
    return out


def build_features(df_tr, df_va):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import OneHotEncoder
    sent = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    near = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    body = TfidfVectorizer(min_df=3, max_features=20000, sublinear_tf=True)
    cols = [c for c in STRUCT_FEATURES if c in df_tr]
    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=2)
    st = lambda d: d[cols].fillna("").astype(str)
    Xtr = hstack([sent.fit_transform(df_tr.sentence), near.fit_transform(local_context(df_tr)),
                  body.fit_transform(df_tr.body), ohe.fit_transform(st(df_tr))]).tocsr()
    Xva = hstack([sent.transform(df_va.sentence), near.transform(local_context(df_va)),
                  body.transform(df_va.body), ohe.transform(st(df_va))]).tocsr()
    return Xtr.astype(np.float32), Xva.astype(np.float32)


# ---------------------------------------------------------------- learners
def make_model(kind, pos_weight, seed):
    """Binary classifier; pos_weight up-weights positives (1.0 = unweighted)."""
    if kind == "enet":
        # Elastic-net logistic regression (l1_ratio 0.5; sklearn >= 1.8 has no penalty= arg).
        # tol 1e-2: at 1e-3 / C=2, saga ran 3000 iterations (~2.5 min) without converging; at
        # 1e-2 / C=1 it fits in ~1 s with calibrated output (mean p = base rate).
        # SGDClassifier(average=True) was tried and is broken here: averaged weights never go
        # sparse and mean p was 0.70 against a 0.17 base rate.
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(l1_ratio=0.5, solver="saga", C=1.0, max_iter=1000, tol=1e-2,
                                  class_weight={0: 1.0, 1: pos_weight}, random_state=seed)
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=1,
                                      class_weight={0: 1.0, 1: pos_weight}, n_jobs=-1, random_state=seed)
    if kind == "xgb":
        import torch
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.5, tree_method="hist", scale_pos_weight=pos_weight,
                             device="cuda" if torch.cuda.is_available() else "cpu",
                             eval_metric="logloss", random_state=seed, verbosity=0)
    raise ValueError(kind)


def fit_predict_binary(kind, X, y, Xva, pos_weight, seed):
    """P(y=1) on Xva; constant when the training target has one class."""
    if kind == "majority" or len(np.unique(y)) < 2:
        return np.full(Xva.shape[0], float(np.mean(y)) if len(y) else 0.0)
    m = make_model(kind, pos_weight, seed)
    m.fit(X, y)
    return m.predict_proba(Xva)[:, 1]


def run_model(kind, Xtr, Xva, s_tr, o_tr, K, outcome_names, pos_cap, seed):
    eps = 1e-6
    res = {}
    if K >= 2:
        cond = np.zeros((Xva.shape[0], K - 1))
        for k in range(K - 1):                      # CORN: task k on y > k-1, target y > k
            m = s_tr > k - 1
            cond[:, k] = fit_predict_binary(kind, Xtr[m], (s_tr[m] > k).astype(int), Xva, 1.0, seed)
        gt = np.cumprod(np.clip(cond, eps, 1 - eps), axis=1)          # P(y > k)
        res["pred"] = (gt > 0.5).sum(1)
        res["expected"] = gt.sum(1)
        ge = np.hstack([np.ones((len(gt), 1)), gt])
        res["class_probs"] = np.clip(ge - np.hstack([gt, np.zeros((len(gt), 1))]), 0, 1)
    probs = []
    for j, _ in enumerate(outcome_names):
        y = o_tr[:, j]
        m = ~np.isnan(y)
        y = y[m].astype(int)
        pw = float(np.clip((len(y) - y.sum()) / max(y.sum(), 1), 1.0, pos_cap))
        probs.append(fit_predict_binary(kind, Xtr[m], y, Xva, pw, seed))
    res["outcome_probs"] = np.stack(probs, 1) if probs else np.zeros((Xva.shape[0], 0))
    return res


# ---------------------------------------------------------------- metrics on prediction frames
def qwk(y, p, lo, K):
    y, p = np.asarray(y, int) - lo, np.asarray(p, int) - lo
    O = np.zeros((K, K))
    np.add.at(O, (y, p), 1)
    W = (np.subtract.outer(np.arange(K), np.arange(K)) ** 2) / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def frame_metrics(p, outcome_names, lo, K, full=True):
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {}
    if K >= 2 and "true_score" in p:
        y, yh = p.true_score.to_numpy(int), p.pred_score.to_numpy(int)
        out["qwk"] = qwk(y, yh, lo, K)
        out["mae"] = float(np.abs(y - yh).mean())
        if full:
            out["acc"] = float((y == yh).mean())
            out["acc_within1"] = float((np.abs(y - yh) <= 1).mean())
            e = p.expected_score.to_numpy(float)
            out["spearman"] = float(spearmanr(e, y).statistic) if np.std(e) > 0 else float("nan")
    aurocs, auprcs = [], []
    for n in outcome_names:
        yt, pr = p[f"true_{n}"].to_numpy(float), p[f"p_{n}"].to_numpy(float)
        m = ~np.isnan(yt)
        yt, pr = yt[m], pr[m]
        if 0 < yt.sum() < len(yt):
            au = float(roc_auc_score(yt, pr)) if np.std(pr) > 0 else 0.5
            ap = float(average_precision_score(yt, pr))
            aurocs.append(au)
            auprcs.append(ap)
            if n == "severe" or full:
                out[f"{n}_auroc"], out[f"{n}_auprc"] = au, ap
    out["macro_auroc"] = float(np.mean(aurocs)) if aurocs else float("nan")
    out["macro_auprc"] = float(np.mean(auprcs)) if auprcs else float("nan")
    return out


BOOT_KEYS = ["qwk", "mae", "severe_auroc", "severe_auprc", "macro_auprc"]


def bootstrap(frames: dict, ref: str, outcome_names, lo, K, B, seed):
    """Post-level bootstrap: CI per model and paired difference vs ``ref``."""
    rng = np.random.default_rng(seed)
    posts = frames[ref].id.astype(str).to_numpy()
    uniq = np.unique(posts)
    rows_of = {u: np.flatnonzero(posts == u) for u in uniq}
    draws = {n: {k: [] for k in BOOT_KEYS} for n in frames}
    for _ in range(B):
        idx = np.concatenate([rows_of[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        for n, f in frames.items():
            m = frame_metrics(f.iloc[idx], outcome_names, lo, K, full=False)
            for k in BOOT_KEYS:
                draws[n][k].append(m.get(k, float("nan")))
    ci, diff = {}, {}
    for n in frames:
        ci[n], diff[n] = {}, {}
        for k in BOOT_KEYS:
            a = np.array(draws[n][k], float)
            r = np.array(draws[ref][k], float)
            if np.isnan(a).all():
                continue
            ci[n][k] = [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
            if n != ref:
                d = r - a          # > 0: transformer higher
                diff[n][k] = {"mean": float(np.nanmean(d)),
                              "ci": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}
    return ci, diff


def to_frame(res, df_va, s_va, o_va, outcome_names, lo):
    p = df_va[[c for c in ("id", "symptom_text", "pt_name", "sentence") if c in df_va]].copy()
    if "pred" in res:
        p["true_score"] = s_va + lo
        p["pred_score"] = res["pred"] + lo
        p["expected_score"] = res["expected"] + lo
        for k in range(res["class_probs"].shape[1]):
            p[f"p_score_{k + lo}"] = res["class_probs"][:, k]
    for j, n in enumerate(outcome_names):
        p[f"p_{n}"] = res["outcome_probs"][:, j]
        p[f"true_{n}"] = o_va[:, j]
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--transformer-run", help="train.py --out dir with val_predictions.csv (same split args)")
    ap.add_argument("--score-col", default="rubric_score")
    ap.add_argument("--score-min", type=int)
    ap.add_argument("--num-classes", type=int)
    ap.add_argument("--outcome-cols")
    ap.add_argument("--serious-cols", default=",".join(DEFAULT_SERIOUS))
    ap.add_argument("--models", default="enet,rf,xgb,majority")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pos-weight-max", type=float, default=20.0)
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples (0 = none)")
    ap.add_argument("--out", default="runs/baselines")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # identical row set / labels / split to train.py
    df = prepare_frame(pd.read_csv(a.data))
    df, outcome_names = resolve_outcome_cols(df, a.outcome_cols.split(",") if a.outcome_cols else None,
                                             a.serious_cols.split(","))
    scores, lo, K = score_labels(df, a.score_col, a.score_min, a.num_classes)
    outcomes = (df[outcome_names].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
                if outcome_names else np.zeros((len(df), 0), np.float32))
    labeled = (scores >= 0) | (~np.isnan(outcomes)).any(1)
    df, scores, outcomes = df[labeled].reset_index(drop=True), scores[labeled], outcomes[labeled]
    strat = scores if K >= 2 else (outcomes[:, -1] if outcome_names else np.zeros(len(df)))
    splits = make_splits(df, np.nan_to_num(strat, nan=-1).astype(int), a.val_frac, a.folds, a.seed)

    tf = None
    if a.transformer_run:
        tf = pd.read_csv(Path(a.transformer_run) / "val_predictions.csv")
        for f, (_, va) in enumerate(splits):
            want = set(df.id.iloc[va].astype(str))
            got = set(tf.loc[tf.fold == f + 1, "id"].astype(str))
            if want != got or (tf.fold == f + 1).sum() != len(va):
                raise SystemExit(f"fold {f + 1}: transformer run has a different validation split; "
                                 "use the same --val-frac/--folds/--seed and data as train.py")
        print(f"transformer run {a.transformer_run}: validation split matches ({len(tf)} rows)")

    kinds = [k for k in a.models.split(",") if k]
    frames = {k: [] for k in kinds}
    timing = {k: 0.0 for k in kinds}
    for f, (tr, va) in enumerate(splits):
        print(f"\n== fold {f + 1}/{len(splits)}: train {len(tr)}  val {len(va)}")
        t0 = time.time()
        Xtr, Xva = build_features(df.iloc[tr], df.iloc[va])
        print(f"  features: {Xtr.shape[1]} columns ({time.time() - t0:.1f}s)")
        for k in kinds:
            t0 = time.time()
            res = run_model(k, Xtr, Xva, scores[tr], outcomes[tr], K, outcome_names, a.pos_weight_max, a.seed)
            timing[k] += time.time() - t0
            p = to_frame(res, df.iloc[va], scores[va], outcomes[va], outcome_names, lo)
            p["fold"] = f + 1
            frames[k].append(p)
            m = frame_metrics(p, outcome_names, lo, K)
            print(f"  {MODEL_NAMES[k]:24s} QWK {m.get('qwk', float('nan')):.3f}  "
                  f"severe AUPRC {m.get('severe_auprc', float('nan')):.3f}  ({time.time() - t0:.0f}s)")
    frames = {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
    for k, p in frames.items():
        p.to_csv(out / f"val_predictions_{k}.csv", index=False)

    if tf is not None:  # same row order as ours: fold by fold, validation rows in split order
        frames = {"transformer": tf.reset_index(drop=True), **frames}
        MODEL_NAMES["transformer"] = "CORN transformer"
        timing["transformer"] = float("nan")
        mine = next(iter(v for k, v in frames.items() if k != "transformer"))
        if not (mine.true_score.to_numpy() == tf.true_score.to_numpy()).all():
            raise SystemExit("row order differs from the transformer run")

    metrics = {k: frame_metrics(p, outcome_names, lo, K) for k, p in frames.items()}
    ref = "transformer" if tf is not None else kinds[0]
    ci, diff = (bootstrap(frames, ref, outcome_names, lo, K, a.boot, a.seed) if a.boot else ({}, {}))
    (out / "comparison.json").write_text(json.dumps(
        {"metrics": metrics, "ci95": ci, "diff_vs_" + ref: diff, "fit_seconds": timing,
         "n_val": len(frames[ref]), "data": a.data}, indent=2))

    def cell(k, key, digits=3):
        v = metrics[k].get(key, float("nan"))
        if isinstance(v, float) and math.isnan(v):
            return "–"
        c = ci.get(k, {}).get(key)
        return f"{v:.{digits}f}" + (f" ({c[0]:.2f}–{c[1]:.2f})" if c else "")

    cols = [("QWK", "qwk"), ("MAE", "mae"), ("Acc", "acc"), ("±1 acc", "acc_within1"),
            ("Spearman", "spearman"), ("Severe AUROC", "severe_auroc"), ("Severe AUPRC", "severe_auprc"),
            ("Outcome macro-AUPRC", "macro_auprc")]
    lines = ["| Model | " + " | ".join(c for c, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k in frames:
        lines.append(f"| {MODEL_NAMES[k]} | " + " | ".join(cell(k, key) for _, key in cols) + " |")
    table = "\n".join(lines)
    per = ["| Outcome | " + " | ".join(MODEL_NAMES[k] for k in frames) + " |", "|---" * (len(frames) + 1) + "|"]
    for n in outcome_names:
        pos = int(np.nansum(frames[ref][f"true_{n}"]))
        per.append(f"| {n} ({pos} pos) | " + " | ".join(
            f"{metrics[k].get(n + '_auroc', float('nan')):.3f} / {metrics[k].get(n + '_auprc', float('nan')):.3f}"
            for k in frames) + " |")
    dl = []
    for k, d in diff.items():
        for key in ("qwk", "severe_auprc", "macro_auprc"):
            if key in d:
                dl.append(f"- {MODEL_NAMES[ref]} − {MODEL_NAMES[k]}, {key}: {d[key]['mean']:+.3f} "
                          f"(95% CI {d[key]['ci'][0]:+.3f} to {d[key]['ci'][1]:+.3f})")
    md = (f"# Baseline comparison\n\nData: `{a.data}`; {len(frames[ref])} validation mentions; "
          f"95% CIs from {a.boot} post-level bootstrap resamples.\n\n{table}\n\n"
          f"## Per outcome (AUROC / AUPRC)\n\n" + "\n".join(per) +
          ("\n\n## Paired differences\n\n" + "\n".join(dl) if dl else "") + "\n")
    (out / "comparison.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
