# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Zoom Communications, Inc. (MMTok reference; author Sixun Dong).
# Local changes: isolated vision-only parity test with PyTorch fixture normalization.
# See THIRD_PARTY_NOTICES.md for the pinned reference.

"""Coverage objective and the isolated official Vision–Vision operation order."""
import unittest
import torch

from src.pruning.coverage import coverage_objective, greedy_coverage, marginal_gain, softmax_coverage

ATOL=RTOL=2e-6


def official_control():
    x=torch.tensor([[1.,.2],[.1,1.],[-1.,.4],[.8,.7],[.1,-1.]])
    official_x=x/x.norm(dim=-1,keepdim=True).clamp(min=1e-8)
    official=torch.softmax((official_x@official_x.T)*(1/.2),dim=1)/len(x)
    u=torch.nn.functional.normalize(x, dim=1, eps=1e-8)
    ours=softmax_coverage(u@u.T,.2)
    chosen=[]
    reference_gains=[]
    best=torch.zeros(len(x))
    for _ in range(4):
        score=(official-best[:,None]).clamp_min(0).sum(0)
        if chosen:
            score[chosen]=-torch.inf
        idx=int(score.argmax())
        reference_gains.append(float(score[idx]))
        chosen.append(idx)
        best=torch.maximum(best,official[:,idx])
    observed=greedy_coverage(ours,4,2).tolist()
    gains=[float(coverage_objective(ours,observed[:i+1])-coverage_objective(ours,observed[:i])) for i in range(4)]
    error=max(abs(a-b) for a,b in zip(reference_gains,gains))
    matrix_error=float((official-ours/len(x)).abs().max())
    return dict(passed=observed==chosen and error<=ATOL and matrix_error<=ATOL, selected_ours=observed,
                selected_official_vision_only=chosen, maximum_matrix_error=matrix_error,
                maximum_marginal_error=error, rtol=RTOL,atol=ATOL,
                source="MMTok semantic_selector.py rows 104–118 and 54–65, independent operation-order re-expression; alpha=1, no P")


class Coverage(unittest.TestCase):
    def test_axes_diagonal_and_hand_objective(self):
        s=torch.tensor([[1.,.8,0.],[.8,1.,.3],[0.,.3,1.]])
        q=softmax_coverage(s,.2)
        torch.testing.assert_close(q.sum(1),torch.ones(3),atol=ATOL,rtol=RTOL)
        self.assertFalse(torch.allclose(q.sum(0),torch.ones(3)))
        self.assertTrue((q.diag()>0).all())
        p=torch.tensor([[.6,.3,.1],[.2,.5,.3],[.1,.2,.7]])
        self.assertEqual(float(coverage_objective(p,[])),0.)
        torch.testing.assert_close(coverage_objective(p,[0,2]),torch.tensor(1.6/3))
        torch.testing.assert_close(marginal_gain(p,p[:,0],1),torch.tensor([0.,.4/3,.7/3]))

    def test_incremental_reference_all_and_weighted(self):
        q=torch.tensor([[.6,.3,.1],[.2,.5,.3],[.1,.2,.7]])
        for weights,first in ((None,None),(torch.tensor([.2,.9,.4]),1),(torch.ones(3),1)):
            choices=[] if first is None else [first]
            while len(choices)<2:
                baseline=coverage_objective(q,choices)
                scores={k:float(coverage_objective(q,choices+[k])-baseline) for k in range(3) if k not in choices}
                assert all(v>=-ATOL for v in scores.values())
                choices.append(max(scores,key=lambda k:scores[k]*(1 if weights is None else float(weights[k]))))
            for c in (1,2,3):
                found=greedy_coverage(q,2,c,weights, None if first is None else torch.tensor(first)).tolist()
                self.assertEqual(found,choices)
                self.assertGreaterEqual(float(coverage_objective(q,found)),float(coverage_objective(q,found[:1])))
        self.assertEqual(greedy_coverage(q,2,1).tolist(),[2,0])
        self.assertEqual(greedy_coverage(q,2,3,torch.ones(3),torch.tensor(1)).tolist(),[1,2])
        self.assertEqual(greedy_coverage(torch.full((3,3),1/3),2,2).tolist(),[0,1])

    def test_column_chunk_keeps_canonical_trace(self):
        gen=torch.Generator().manual_seed(92)
        u=torch.nn.functional.normalize(torch.randn((73,11), generator=gen), dim=1, eps=1e-8)
        q=softmax_coverage(u@u.T,.2)
        best=q[:,11]
        one=marginal_gain(q,best,1)
        for chunk in (7,32,73):
            torch.testing.assert_close(one,marginal_gain(q,best,chunk),atol=ATOL,rtol=RTOL)
            self.assertEqual(greedy_coverage(q,17,1).tolist(),greedy_coverage(q,17,chunk).tolist())

    def test_official(self):
        self.assertTrue(official_control()["passed"])

