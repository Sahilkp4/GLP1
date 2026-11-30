"""Mention-level severity model.

    tokens ──► encoder ──────────────► mention-relative positional encoding + segment embedding
               (pretrained HF model,     ──► mention-aware self-attention layer
                or from-scratch:         ──► attention pooling, query = the symptom span
                embedding + sinusoidal   ──► [CLS ; mention ; attended context ; structured feats]
                PE + TransformerEncoder)  ──► shared FFN trunk
                                              ├──► outcome head (multi-label: ER, hospital, …, severe)
                                              └──► CORN FFN head (rubric score, K-1 logits),
                                                   fed the trunk + outcome probabilities
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoid(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal encoding (Vaswani et al. 2017) of integer or signed positions: (...,) -> (..., dim).

    sin is odd, so a signed distance keeps its sign (before vs after the symptom).
    """
    pos = positions.float().unsqueeze(-1)
    idx = torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32)
    angles = pos * torch.exp(-math.log(10000.0) * idx / dim)
    pe = torch.zeros(*positions.shape, dim, device=positions.device)
    pe[..., 0::2] = torch.sin(angles)
    pe[..., 1::2] = torch.cos(angles[..., : dim // 2])
    return pe


class ScratchEncoder(nn.Module):
    """Token embedding + absolute sinusoidal positional encoding + pre-LN Transformer encoder."""

    def __init__(self, vocab_size: int, pad_id: int, d_model: int = 256, n_layers: int = 4,
                 n_heads: int = 8, ff_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = d_model
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.tok.weight, std=d_model ** -0.5)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        L = input_ids.shape[1]
        pos = sinusoid(torch.arange(L, device=input_ids.device), self.hidden_size)
        x = self.tok(input_ids) * math.sqrt(self.hidden_size) + pos.unsqueeze(0)
        x = self.encoder(self.drop(x), src_key_padding_mask=~attention_mask.bool())
        return self.norm(x)


class HFEncoder(nn.Module):
    """A pretrained Hugging Face encoder (its own learned positions + self-attention)."""

    def __init__(self, name: str, vocab_size: int, pretrained: bool = True,
                 gradient_checkpointing: bool = False):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        def make(**kw):
            if pretrained:
                return AutoModel.from_pretrained(name, **kw)
            # weights come from our checkpoint; only the architecture is needed
            return AutoModel.from_config(AutoConfig.from_pretrained(name), **kw)
        try:  # BERT-style models: drop the unused [CLS] pooler
            self.model = make(add_pooling_layer=False)
        except TypeError:
            self.model = make()
        self.model.resize_token_embeddings(vocab_size)  # new [SYM] rows start at the mean embedding
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.hidden_size = self.model.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


class MentionPooler(nn.Module):
    """Makes every token aware of where the symptom is, then pools around it.

    1. Adds a sinusoidal encoding of each token's signed distance to the symptom span
       (0 inside it) and a segment embedding (0 = other context, 1 = symptom's sentence,
       2 = the symptom span itself).
    2. Runs one more self-attention layer over that.
    3. Attention pooling with the symptom span as the query: which context words matter
       for *this* mention ("ended up in the ER", "mild", "had to stop").
    Returns [CLS ; mean of span ; attended context] and the pooling weights (for explanations).
    """

    def __init__(self, d: int, n_heads: int, dropout: float, max_rel: int = 256):
        super().__init__()
        self.max_rel = max_rel
        self.rel_proj = nn.Linear(d, d, bias=False)
        self.seg = nn.Embedding(3, d)
        nn.init.zeros_(self.seg.weight)
        self.in_norm = nn.LayerNorm(d)
        self.self_attn = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, activation="gelu",
                                                    batch_first=True, norm_first=True)
        self.query = nn.Linear(d, d)
        self.pool_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.out_dim = 3 * d

    def forward(self, h, attention_mask, rel_pos, segment_ids, mention_mask):
        d = h.shape[-1]
        rel = sinusoid(rel_pos.clamp(-self.max_rel, self.max_rel), d).to(h.dtype)
        h = self.in_norm(h + self.rel_proj(rel) + self.seg(segment_ids))
        pad = ~attention_mask.bool()
        h = self.self_attn(h, src_key_padding_mask=pad)

        m = mention_mask.unsqueeze(-1).to(h.dtype)
        mention_vec = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        q = self.query(mention_vec).unsqueeze(1)
        ctx, weights = self.pool_attn(q, h, h, key_padding_mask=pad, need_weights=True)
        pooled = torch.cat([h[:, 0], mention_vec, ctx.squeeze(1)], dim=-1)
        return pooled, weights.squeeze(1)


class StructEncoder(nn.Module):
    """Embeddings for the pipeline's categorical columns (SOC, PT, match type, link, experiencer…)."""

    def __init__(self, cardinalities: list[int], dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n, dim) for n in cardinalities])
        self.drop = nn.Dropout(dropout)
        self.out_dim = dim * len(cardinalities)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.drop(torch.cat([emb(feats[:, i]) for i, emb in enumerate(self.embs)], dim=-1))


def ffn(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))


class SeverityModel(nn.Module):
    def __init__(self, encoder: nn.Module, num_classes: int, num_outcomes: int,
                 struct_cardinalities: list[int] | None = None, hidden: int = 256,
                 n_heads: int = 8, dropout: float = 0.1, cascade: bool = True):
        super().__init__()
        d = encoder.hidden_size
        self.encoder = encoder
        self.pooler = MentionPooler(d, n_heads, dropout)
        self.struct = StructEncoder(struct_cardinalities, dropout=dropout) if struct_cardinalities else None
        in_dim = self.pooler.out_dim + (self.struct.out_dim if self.struct else 0)
        self.trunk = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(dropout),
                                   nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.num_outcomes = num_outcomes
        self.cascade = cascade and num_outcomes > 0
        self.outcome_head = ffn(hidden, hidden // 2, num_outcomes, dropout) if num_outcomes else None
        self.num_classes = num_classes
        corn_in = hidden + (num_outcomes if self.cascade else 0)
        self.corn_head = ffn(corn_in, hidden // 2, num_classes - 1, dropout) if num_classes > 1 else None

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]

    def forward(self, input_ids, attention_mask, rel_pos, segment_ids, mention_mask, struct=None):
        h = self.encoder(input_ids, attention_mask)
        pooled, attn = self.pooler(h, attention_mask, rel_pos, segment_ids, mention_mask)
        if self.struct is not None and struct is not None:
            pooled = torch.cat([pooled, self.struct(struct).to(pooled.dtype)], dim=-1)
        z = self.trunk(pooled)
        out = {"attn": attn}
        if self.outcome_head is not None:
            out["outcome_logits"] = self.outcome_head(z)
        if self.corn_head is not None:
            zin = torch.cat([z, torch.sigmoid(out["outcome_logits"])], dim=-1) if self.cascade else z
            out["corn_logits"] = self.corn_head(zin)
        return out
