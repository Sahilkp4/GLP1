"""Turn symptom-mention rows (the pipeline's CSV format) into model inputs.

One row = one symptom mention. Input text is the post body with the mention wrapped in
[SYM] ... [/SYM]; when the post is longer than ``max_len`` tokens, a window centred on the
mention is kept. Per token we also build:
  - rel_pos:     signed token distance to the symptom span (0 inside it)
  - segment_ids: 0 = other context, 1 = the symptom's sentence, 2 = the symptom span
  - mention_mask
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MENTION_START, MENTION_END = "[SYM]", "[/SYM]"
POSTER_WORDS = {"i", "my", "me", "myself", "mine", "we", "us", "our"}
STRUCT_FEATURES = ["soc_abbrev", "hlgt_name", "pt_name", "match_type", "link_method",
                   "dep_relation", "experiencer_group", "drug_name"]
DEFAULT_SERIOUS = ["outcome_er", "outcome_hospitalized", "outcome_intervention",
                   "outcome_disability", "outcome_life_threatening"]


def experiencer_group(x) -> str:
    if not isinstance(x, str) or not x.strip():
        return "implicit"
    x = x.strip().lower()
    if x in POSTER_WORDS:
        return "poster"
    if x in {"implicit", "drug", "drug-caused"}:
        return x
    return "other"


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("body", "sentence", "symptom_text"):
        if col not in df:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    df.loc[df.body == "", "body"] = df.sentence
    df["experiencer_group"] = df.get("experiencer", pd.Series("", index=df.index)).map(experiencer_group)
    return df


def _int_or_none(v):
    try:
        f = float(v)
        return None if math.isnan(f) else int(f)
    except (TypeError, ValueError):
        return None


def locate(body: str, sentence: str, symptom: str, start=None, end=None):
    """Char spans (mention_start, mention_end, sent_start, sent_end, found) in ``body``."""
    start, end = _int_or_none(start), _int_or_none(end)
    s0 = body.find(sentence) if sentence else -1
    if start is not None and end is not None and 0 <= start < end <= len(body):
        m0, m1 = start, end
        if s0 < 0 or not (s0 <= m0 < s0 + len(sentence)):  # find the occurrence that holds it
            s0 = body.rfind(sentence, 0, m0 + 1) if sentence else -1
        found = True
    else:
        m0 = -1
        if s0 >= 0 and symptom:
            i = sentence.lower().find(symptom.lower())
            m0 = s0 + i if i >= 0 else -1
        if m0 < 0 and symptom:
            m0 = body.lower().find(symptom.lower())
        found = m0 >= 0
        if not found:  # fall back to the whole sentence (or the start of the post)
            m0, m1 = (s0, s0 + len(sentence)) if s0 >= 0 else (0, min(len(body), 1))
        else:
            m1 = m0 + len(symptom)
    if s0 < 0 or s0 > m0 or s0 + len(sentence) < m1:
        s0, s1 = m0, m1
    else:
        s1 = s0 + len(sentence)
    return m0, m1, s0, s1, found


def mark(body: str, m0: int, m1: int, s0: int, s1: int):
    """Insert the markers; return the marked text and the mention / sentence spans in it."""
    a, b = f" {MENTION_START} ", f" {MENTION_END} "
    text = body[:m0] + a + body[m0:m1] + b + body[m1:]
    mention = (m0, m1 + len(a) + len(b))
    sent = (s0, s1 + len(a) + len(b))
    return text, mention, sent


def encode_example(tokenizer, text, mention, sent, max_len, enc=None):
    """Token window around the mention + CLS/SEP, with rel_pos / segments / mention mask."""
    if enc is None:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    seg = []
    for a, b in offs:
        if a < mention[1] and b > mention[0]:
            seg.append(2)
        elif a < sent[1] and b > sent[0]:
            seg.append(1)
        else:
            seg.append(0)
    span = [i for i, s in enumerate(seg) if s == 2] or [0]
    ma, mb = span[0], span[-1]
    W = max_len - 2
    if len(ids) > W:
        mid_len = mb - ma + 1
        st = ma - max(0, (W - mid_len) // 2) if mid_len < W else ma
        st = max(0, min(st, len(ids) - W))
        ids, seg = ids[st:st + W], seg[st:st + W]
        ma, mb = ma - st, min(mb - st, W - 1)
    ids = [tokenizer.cls_token_id] + list(ids) + [tokenizer.sep_token_id]
    seg = [0] + seg + [0]
    ma, mb = ma + 1, mb + 1
    rel = [(i - ma) if i < ma else (i - mb) if i > mb else 0 for i in range(len(ids))]
    mmask = [1 if ma <= i <= mb else 0 for i in range(len(ids))]
    return {"input_ids": ids, "segment_ids": seg, "rel_pos": rel, "mention_mask": mmask}


# ---------------------------------------------------------------- structured features
def build_struct_vocab(df: pd.DataFrame, features=STRUCT_FEATURES, min_freq: int = 2) -> dict:
    vocab = {}
    for f in features:
        if f not in df:
            continue
        counts = df[f].fillna("").astype(str).value_counts()
        vals = [v for v, c in counts.items() if c >= min_freq and v != ""]
        vocab[f] = {v: i + 1 for i, v in enumerate(sorted(vals))}  # 0 = unknown / missing
    return vocab


def encode_struct(df: pd.DataFrame, vocab: dict) -> np.ndarray:
    cols = []
    for f, mapping in vocab.items():
        s = df[f].fillna("").astype(str) if f in df else pd.Series("", index=df.index)
        cols.append(s.map(mapping).fillna(0).astype(np.int64).to_numpy())
    return np.stack(cols, axis=1) if cols else np.zeros((len(df), 0), dtype=np.int64)


# ---------------------------------------------------------------- labels
def resolve_outcome_cols(df: pd.DataFrame, outcome_cols, serious_cols, add_severe=True):
    """Pick outcome columns; derive ``severe`` (any serious outcome) when it isn't given."""
    if outcome_cols is None:
        outcome_cols = [c for c in df.columns if c.startswith("outcome_")]
    outcome_cols = [c for c in outcome_cols if c in df]
    if add_severe and "severe" not in outcome_cols:
        if "severe" in df:
            outcome_cols.append("severe")
        else:
            ser = [c for c in (serious_cols or DEFAULT_SERIOUS) if c in df]
            if ser:
                vals = df[ser].apply(pd.to_numeric, errors="coerce")
                sev = vals.max(axis=1)                       # NaN only when all are missing
                df["severe"] = sev
                outcome_cols.append("severe")
    return df, outcome_cols


def score_labels(df, score_col, score_min=None, num_classes=None):
    """Map the rubric column to 0..K-1. Missing -> -1. Returns (labels, score_min, K)."""
    s = pd.to_numeric(df[score_col], errors="coerce") if score_col and score_col in df else None
    if s is None or s.notna().sum() == 0:
        return np.full(len(df), -1, dtype=np.int64), score_min or 0, num_classes or 0
    if score_min is None:
        score_min = int(s.min())
    if num_classes is None:
        num_classes = int(s.max()) - score_min + 1
    y = (s - score_min).round()
    bad = (y < 0) | (y >= num_classes)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} {score_col} values outside "
                         f"[{score_min}, {score_min + num_classes - 1}]")
    return y.fillna(-1).astype(np.int64).to_numpy(), score_min, num_classes


# ---------------------------------------------------------------- dataset
class MentionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, struct_vocab: dict | None,
                 scores: np.ndarray | None = None, outcomes: np.ndarray | None = None):
        df = prepare_frame(df)
        texts, spans = [], []
        self.n_found = 0
        has_off = "start_char" in df and "end_char" in df
        for r in df.itertuples(index=False):
            m0, m1, s0, s1, ok = locate(r.body, r.sentence, r.symptom_text,
                                        getattr(r, "start_char", None) if has_off else None,
                                        getattr(r, "end_char", None) if has_off else None)
            self.n_found += ok
            text, mention, sent = mark(r.body, m0, m1, s0, s1)
            texts.append(text)
            spans.append((mention, sent))
        encs = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
        self.items = []
        for i, (mention, sent) in enumerate(spans):
            enc = {"input_ids": encs["input_ids"][i], "offset_mapping": encs["offset_mapping"][i]}
            self.items.append(encode_example(tokenizer, texts[i], mention, sent, max_len, enc))
        self.struct = encode_struct(df, struct_vocab) if struct_vocab else None
        n = len(df)
        self.scores = scores if scores is not None else np.full(n, -1, dtype=np.int64)
        self.outcomes = outcomes if outcomes is not None else np.zeros((n, 0), dtype=np.float32)
        self.pad_id = tokenizer.pad_token_id

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = dict(self.items[i])
        it["score"] = int(self.scores[i])
        it["outcomes"] = self.outcomes[i]
        if self.struct is not None:
            it["struct"] = self.struct[i]
        it["index"] = i
        return it

    def collate(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        B = len(batch)

        def pad(key, val=0):
            out = torch.full((B, L), val, dtype=torch.long)
            for j, b in enumerate(batch):
                out[j, : len(b[key])] = torch.tensor(b[key])
            return out

        out = {
            "input_ids": pad("input_ids", self.pad_id or 0),
            "segment_ids": pad("segment_ids"),
            "rel_pos": pad("rel_pos"),
            "mention_mask": pad("mention_mask"),
            "score": torch.tensor([b["score"] for b in batch], dtype=torch.long),
            "outcomes": torch.tensor(np.stack([b["outcomes"] for b in batch]), dtype=torch.float32),
            "index": torch.tensor([b["index"] for b in batch], dtype=torch.long),
        }
        # attention mask from lengths, not from pad id (pad can equal a real token id)
        am = torch.zeros((B, L), dtype=torch.long)
        for j, b in enumerate(batch):
            am[j, : len(b["input_ids"])] = 1
        out["attention_mask"] = am
        if "struct" in batch[0]:
            out["struct"] = torch.tensor(np.stack([b["struct"] for b in batch]), dtype=torch.long)
        return out


def load_tokenizer(name_or_path: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if MENTION_START not in tok.get_vocab():
        tok.add_tokens([MENTION_START, MENTION_END], special_tokens=True)
    if tok.cls_token_id is None or tok.sep_token_id is None:
        raise ValueError(f"tokenizer {name_or_path} needs CLS/SEP (or BOS/EOS) tokens")
    return tok
