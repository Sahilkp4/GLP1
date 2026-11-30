"""CORN: Conditional Ordinal Regression for Neural networks (Shi, Cao & Raschka, 2021).

A K-class ordinal label y in {0, ..., K-1} is learned as K-1 binary tasks. Task k answers
"is y > k?", and is trained only on examples that already passed task k-1 (y > k-1). The
unconditional probability P(y > k) is then the running product of the task sigmoids, which
makes the predicted ranks consistent (P(y > 0) >= P(y > 1) >= ...) without any weight sharing.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def corn_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """logits: (N, K-1) task logits. y: (N,) ints in [0, K-1]. mask: (N,) bool, False = no label.

    Same value as ``coral_pytorch.losses.corn_loss``: summed BCE over every (example, task)
    pair inside the task's conditional subset, divided by the number of such pairs.
    """
    n_tasks = logits.shape[1]
    y = y.long()
    ks = torch.arange(n_tasks, device=logits.device).unsqueeze(0)          # (1, K-1)
    in_subset = y.unsqueeze(1) > ks - 1                                     # y > k-1
    if mask is not None:
        in_subset = in_subset & mask.bool().unsqueeze(1)
    target = (y.unsqueeze(1) > ks).to(logits.dtype)                         # y > k
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    n = in_subset.sum()
    if n == 0:
        return logits.sum() * 0.0
    return (bce * in_subset).sum() / n


def corn_cum_probs(logits: torch.Tensor) -> torch.Tensor:
    """P(y > k) for k = 0..K-2, shape (N, K-1)."""
    return torch.cumprod(torch.sigmoid(logits.float()), dim=1)


def corn_class_probs(logits: torch.Tensor) -> torch.Tensor:
    """P(y = k) for k = 0..K-1, shape (N, K)."""
    gt = corn_cum_probs(logits)
    ones = torch.ones_like(gt[:, :1])
    ge = torch.cat([ones, gt], dim=1)                     # P(y >= k) = P(y > k-1)
    gt_full = torch.cat([gt, torch.zeros_like(ones)], dim=1)
    return (ge - gt_full).clamp_min(0.0)


def corn_predict(logits: torch.Tensor) -> torch.Tensor:
    """Predicted rank: number of thresholds passed with P(y > k) > 0.5."""
    return (corn_cum_probs(logits) > 0.5).sum(dim=1)


def corn_expected(logits: torch.Tensor) -> torch.Tensor:
    """Expected rank E[y] = sum_k P(y > k); a smooth score for ranking / AUROC."""
    return corn_cum_probs(logits).sum(dim=1)


if __name__ == "__main__":  # quick self-check
    torch.manual_seed(0)
    K, N = 5, 64
    y = torch.randint(0, K, (N,))
    # Perfect logits should give near-zero loss and exact predictions.
    perfect = torch.where(y.unsqueeze(1) > torch.arange(K - 1), 20.0, -20.0)
    assert corn_loss(perfect, y) < 1e-6
    assert torch.equal(corn_predict(perfect), y)
    p = corn_class_probs(torch.randn(N, K - 1))
    assert torch.allclose(p.sum(1), torch.ones(N), atol=1e-5)
    # Masked rows contribute nothing.
    m = torch.zeros(N, dtype=torch.bool)
    assert corn_loss(torch.randn(N, K - 1), y, m) == 0
    print("corn.py self-check passed")
