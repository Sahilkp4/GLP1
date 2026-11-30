"""Shared pieces for train.py / predict.py: build, save, load, loss, inference, metrics."""
from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from corn import corn_class_probs, corn_expected, corn_loss, corn_predict
from data import MENTION_END, MENTION_START, load_tokenizer
from model import HFEncoder, ScratchEncoder, SeverityModel


# ---------------------------------------------------------------- build / save / load
def build_model(cfg: dict, tokenizer, pretrained: bool = True) -> SeverityModel:
    vocab_size = len(tokenizer)
    if cfg["backbone"] == "hf":
        enc = HFEncoder(cfg["pretrained"], vocab_size, pretrained=pretrained,
                        gradient_checkpointing=cfg.get("grad_ckpt", False))
    elif cfg["backbone"] == "scratch":
        enc = ScratchEncoder(vocab_size, tokenizer.pad_token_id or 0, cfg["d_model"], cfg["layers"],
                             cfg["heads"], cfg["ff_dim"], cfg["dropout"])
    else:
        raise ValueError(cfg["backbone"])
    cards = [len(v) + 1 for v in cfg["struct_vocab"].values()] if cfg.get("struct_vocab") else None
    return SeverityModel(enc, cfg["num_classes"], len(cfg["outcome_names"]), cards,
                         hidden=cfg["hidden"], n_heads=cfg["heads"], dropout=cfg["dropout"],
                         cascade=cfg["cascade"])


def save_checkpoint(out_dir: Path, model, tokenizer, cfg: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / "model.pt")
    tokenizer.save_pretrained(out_dir / "tokenizer")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))


def load_checkpoint(path, device="cpu"):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    tok = load_tokenizer(str(path / "tokenizer"))
    model = build_model(cfg, tok, pretrained=False)
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), tok, cfg


def load_matching(model, state: dict):
    """Warm start: copy every tensor whose name and shape match (heads may differ)."""
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    return len(keep), len(own)


def autocast(device, amp: str):
    if device.type != "cuda" or amp == "none":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def forward(model, batch):
    return model(batch["input_ids"], batch["attention_mask"], batch["rel_pos"],
                 batch["segment_ids"], batch["mention_mask"], batch.get("struct"))


# ---------------------------------------------------------------- loss
def compute_loss(out, batch, cfg, pos_weight=None):
    total = torch.zeros((), device=batch["input_ids"].device)
    parts = {}
    if "corn_logits" in out:
        y = batch["score"]
        l = corn_loss(out["corn_logits"], y.clamp_min(0), y >= 0)
        parts["corn"] = l.item()
        total = total + cfg["corn_weight"] * l
    if "outcome_logits" in out:
        y = batch["outcomes"]
        m = ~torch.isnan(y)
        bce = F.binary_cross_entropy_with_logits(out["outcome_logits"].float(), torch.nan_to_num(y),
                                                 pos_weight=pos_weight, reduction="none")
        l = (bce * m).sum() / m.sum().clamp_min(1)
        parts["outcome"] = l.item()
        total = total + cfg["outcome_weight"] * l
    return total, parts


# ---------------------------------------------------------------- inference
@torch.no_grad()
def infer(model, loader, device, amp="bf16", tokenizer=None, topk=0, cfg=None, pos_weight=None):
    """Run the model; returns numpy arrays keyed by name (and mean loss if cfg is given)."""
    model.eval()
    res = {"index": [], "corn_logits": [], "outcome_logits": [], "top_tokens": []}
    losses, n = 0.0, 0
    special = set()
    if tokenizer is not None:
        special = set(tokenizer.all_special_ids) | set(tokenizer.convert_tokens_to_ids([MENTION_START, MENTION_END]))
    for batch in loader:
        batch = to_device(batch, device)
        with autocast(device, amp):
            out = forward(model, batch)
        if cfg is not None:
            l, _ = compute_loss(out, batch, cfg, pos_weight)
            losses += l.item() * len(batch["index"])
            n += len(batch["index"])
        res["index"].append(batch["index"].cpu())
        if "corn_logits" in out:
            res["corn_logits"].append(out["corn_logits"].float().cpu())
        if "outcome_logits" in out:
            res["outcome_logits"].append(out["outcome_logits"].float().cpu())
        if topk and tokenizer is not None:
            w = out["attn"].float().masked_fill(batch["attention_mask"] == 0, -1)
            ids = batch["input_ids"]
            for j in range(ids.shape[0]):
                order = torch.argsort(w[j], descending=True).tolist()
                toks = []
                for p in order:
                    t = ids[j, p].item()
                    if w[j, p] < 0 or t in special:
                        continue
                    s = tokenizer.decode([t]).strip()
                    if s and s not in toks:
                        toks.append(s)
                    if len(toks) == topk:
                        break
                res["top_tokens"].append(" ".join(toks))
    out = {k: torch.cat(v).numpy() for k, v in res.items() if v and k != "top_tokens"}
    if res["top_tokens"]:
        out["top_tokens"] = np.array(res["top_tokens"], dtype=object)
    if cfg is not None:
        out["loss"] = losses / max(n, 1)
    return out


# ---------------------------------------------------------------- metrics
def score_metrics(y: np.ndarray, logits: np.ndarray, K: int) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    m = y >= 0
    if m.sum() == 0:
        return {}
    y, lg = y[m], torch.from_numpy(logits[m])
    pred = corn_predict(lg).numpy()
    exp = corn_expected(lg).numpy()
    rho = spearmanr(exp, y).statistic if len(np.unique(y)) > 1 else float("nan")
    return {
        "n": int(m.sum()),
        "mae": float(np.abs(pred - y).mean()),
        "acc": float((pred == y).mean()),
        "acc_within1": float((np.abs(pred - y) <= 1).mean()),
        "qwk": float(cohen_kappa_score(y, pred, labels=list(range(K)), weights="quadratic"))
        if len(np.unique(np.r_[y, pred])) > 1 else float("nan"),
        "spearman": float(rho),
        "confusion": confusion_matrix(y, pred, labels=list(range(K))).tolist(),
    }


def outcome_metrics(Y: np.ndarray, logits: np.ndarray, names: list[str]) -> dict:
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    p = 1 / (1 + np.exp(-logits))
    per, aurocs, auprcs = {}, [], []
    for j, name in enumerate(names):
        m = ~np.isnan(Y[:, j])
        yt, pj = Y[m, j], p[m, j]
        d = {"n": int(m.sum()), "positives": int(yt.sum())}
        if 0 < yt.sum() < len(yt):
            d["auroc"] = float(roc_auc_score(yt, pj))
            d["auprc"] = float(average_precision_score(yt, pj))
            d["f1@0.5"] = float(f1_score(yt, pj > 0.5, zero_division=0))
            aurocs.append(d["auroc"])
            auprcs.append(d["auprc"])
        per[name] = d
    return {"per_outcome": per,
            "macro_auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
            "macro_auprc": float(np.mean(auprcs)) if auprcs else float("nan")}


def all_metrics(res: dict, scores: np.ndarray, outcomes: np.ndarray, cfg: dict) -> dict:
    idx = res["index"]
    out = {}
    if "corn_logits" in res:
        out["score"] = score_metrics(scores[idx], res["corn_logits"], cfg["num_classes"])
    if "outcome_logits" in res:
        out["outcomes"] = outcome_metrics(outcomes[idx], res["outcome_logits"], cfg["outcome_names"])
    if "loss" in res:
        out["loss"] = res["loss"]
    return out


def predictions_frame(res: dict, cfg: dict):
    """Columns: pred_score (rubric scale), expected_score, p_score_<k>, p_<outcome>, top_tokens."""
    import pandas as pd
    cols = {}
    if "corn_logits" in res:
        lg = torch.from_numpy(res["corn_logits"])
        s0 = cfg["score_min"]
        cols["pred_score"] = corn_predict(lg).numpy() + s0
        cols["expected_score"] = corn_expected(lg).numpy() + s0
        probs = corn_class_probs(lg).numpy()
        for k in range(probs.shape[1]):
            cols[f"p_score_{k + s0}"] = probs[:, k]
    if "outcome_logits" in res:
        p = 1 / (1 + np.exp(-res["outcome_logits"]))
        for j, name in enumerate(cfg["outcome_names"]):
            cols[f"p_{name}"] = p[:, j]
    if "top_tokens" in res:
        cols["top_tokens"] = res["top_tokens"]
    return pd.DataFrame(cols, index=res["index"])


def summarize(m: dict) -> str:
    bits = []
    if "loss" in m:
        bits.append(f"loss {m['loss']:.4f}")
    s = m.get("score") or {}
    if s:
        bits.append(f"QWK {s['qwk']:.3f} MAE {s['mae']:.3f} acc {s['acc']:.3f}")
    o = m.get("outcomes") or {}
    if o:
        sev = o["per_outcome"].get("severe", {})
        if "auprc" in sev:
            bits.append(f"severe AUROC {sev['auroc']:.3f} AUPRC {sev['auprc']:.3f}")
        if not math.isnan(o["macro_auprc"]):
            bits.append(f"outcome macro-AUPRC {o['macro_auprc']:.3f}")
    return " | ".join(bits)
