# SPDX-License-Identifier: Apache-2.0
# Copyright 2023 Haotian Liu (ZOO-Prune LLaVA reference).
# Local changes: shared CPU directions, batched FP32 central differences and normalization guards.
# See THIRD_PARTY_NOTICES.md for the pinned reference.

"""Shared-direction, centered zeroth-order projector sensitivity."""
import hashlib
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch


def directions(m, width, seed, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.randn((m, width), generator=g, dtype=torch.float32)
    return (u / torch.linalg.vector_norm(u, dim=-1, keepdim=True)).to(device)


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def sensitivity(projector, x, u, h, direction_chunk, token_chunk, rounding=False):
    if x.ndim != 2 or u.ndim != 2 or x.shape[1] != u.shape[1] or len(x) == 0 or len(u) == 0:
        raise ValueError("Expected nonempty token and direction matrices with matching hidden width")
    if h <= 0 or min(direction_chunk, token_chunk) < 1:
        raise ValueError("h and both chunk sizes must be positive")
    dtype = x.dtype if x.dtype == torch.float64 else torch.float32
    responses = torch.empty((len(u), len(x)), dtype=dtype, device=x.device)
    counts = torch.zeros(3, device=x.device, dtype=torch.int64)
    output_width = 0
    steps = (u * h).to(x.dtype)
    for start in range(0, len(x), token_chunk):
        base = x[start:start + token_chunk]
        for j in range(0, len(u), direction_chunk):
            step = steps[j:j + direction_chunk, None]
            plus, minus = base[None] + step, base[None] - step
            y_plus, y_minus = projector(plus), projector(minus)
            output_width = y_plus.shape[-1]
            delta = (y_plus.to(dtype) - y_minus.to(dtype)) / (2*h)
            responses[j:j + len(step), start:start + len(base)] = torch.linalg.vector_norm(delta, dim=-1)
            if rounding:
                counts += torch.stack(((plus == base).count_nonzero(), (minus == base).count_nonzero(),
                                       (y_plus == y_minus).count_nonzero()))
    result = responses.mean(0)
    info = None
    if rounding:
        a, b, c = counts.tolist()
        n = len(x)*len(u)
        info = dict(plus_equal_x=a/(n*x.shape[-1]), minus_equal_x=b/(n*x.shape[-1]), output_difference_zero=c/(n*output_width))
    return result, info


def normalize(raw, abs_epsilon, rel_epsilon):
    finite = torch.isfinite(raw)
    if not bool(finite.all()):
        raise ValueError("NaN/Inf in sensitivity; no ranking defined")
    lo, hi = raw.min(), raw.max()
    width = hi - lo
    threshold = max(abs_epsilon, rel_epsilon * max(float(hi.abs()), float(lo.abs())))
    degenerate = float(width) <= threshold
    result = torch.zeros_like(raw) if degenerate else (raw-lo)/width
    return result, dict(degenerate=degenerate, ranking_valid=not degenerate, threshold=threshold)


def stats(raw):
    std = float(raw.std(unbiased=False))
    mean = float(raw.mean())
    return dict(min=float(raw.min()),max=float(raw.max()),mean=mean,std=std, span=float(raw.max()-raw.min()),
                cv=std/abs(mean) if mean else None,nan=int(torch.isnan(raw).sum()),inf=int(torch.isinf(raw).sum()))


def compare(ref, alt):
    a = ref.detach().double().cpu().numpy()
    b = alt.detach().double().cpu().numpy()
    diff = np.abs(a-b)
    denominator = float(np.abs(a).mean())
    out = dict(mae=float(diff.mean()), max_abs=float(diff.max()),
               relative_mae=float(diff.mean())/denominator if denominator else None,
               pearson=None,spearman=None,top_k_overlap={})
    if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0:
        out.update(pearson=float(pearsonr(a,b).statistic),spearman=float(spearmanr(a,b).statistic))
        ix = np.arange(len(a))
        ar = np.lexsort((ix,-a))
        br = np.lexsort((ix,-b))
        for k in {1, max(1,len(a)//9), max(1,2*len(a)//9)}:
            out["top_k_overlap"][str(k)] = len(set(ar[:k]) & set(br[:k])) / k
    return out


@torch.inference_mode()
def reference(projector, x, u, h):
    values = []
    for token in x:
        norms = [torch.linalg.vector_norm((projector(token + h*d)-projector(token - h*d))/(2*h)) for d in u]
        values.append(torch.stack(norms).mean())
    return torch.stack(values)

