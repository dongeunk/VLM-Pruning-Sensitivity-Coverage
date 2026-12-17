# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Zoom Communications, Inc. (MMTok reference; author Sixun Dong).
# Local changes: vision-only softmax coverage, chunked gains and sensitivity-weighted selection.
# See THIRD_PARTY_NOTICES.md for the pinned reference.

"""Vision–Vision softmax coverage on canonical token rows."""
import math

import torch


def softmax_coverage(cosine, tau):
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau_v must be finite and positive")
    # Store each candidate column contiguously for a fixed reduction axis/stride.
    return torch.softmax(cosine / tau, dim=1).T.contiguous().T


def coverage_objective(q, selected):
    if not len(selected):
        return q.new_zeros(())
    return q.index_select(1, torch.as_tensor(selected, device=q.device)).amax(dim=1).mean()


def marginal_gain(q, best, chunk):
    if chunk < 1:
        raise ValueError("Candidate chunk must be positive")
    columns = q.T.contiguous()
    return torch.cat([(block - best[None, :]).clamp_min_(0).mean(dim=1)
                      for block in columns.split(chunk, dim=0)])


def greedy_coverage(q, k, chunk, weights=None, first=None):
    n = q.shape[1]
    if k == n:
        return torch.arange(n, device=q.device)
    best = torch.zeros(q.shape[0], dtype=q.dtype, device=q.device)
    masked = torch.zeros(n, dtype=torch.bool, device=q.device)
    selected = torch.empty(k, dtype=torch.long, device=q.device)
    for i in range(k):
        if i == 0 and first is not None:
            choice = first
        else:
            gain = marginal_gain(q, best, chunk)
            score = gain if weights is None else gain * weights
            choice = score.masked_fill(masked, -torch.inf).argmax()
        selected[i] = choice
        col = choice.view(1)
        masked.scatter_(0, col, True)
        torch.maximum(best, q.index_select(1, col).squeeze(1), out=best)
    return selected

