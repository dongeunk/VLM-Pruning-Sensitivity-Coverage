"""CPU tests of the paper estimator. No models, datasets, or GPU calls."""
from pathlib import Path
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pruning.sensitivity import directions, normalize, reference, sensitivity


class SensitivityTests(unittest.TestCase):
    def test_linear_control_and_degeneracy(self):
        x = torch.tensor([[-2.,1.,0.],[1.,3.,-2.],[4.,2.,6.]])
        layer = torch.nn.Linear(3,2)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[1.,2.,3.],[.3,.2,-.5]]))
            layer.bias.copy_(torch.tensor([.2,-.4]))
        u = directions(8,3,42,"cpu")
        exact = torch.linalg.vector_norm(u @ layer.weight.T,dim=-1).mean()
        got,_ = sensitivity(layer,x,u,.01,4,2)
        torch.testing.assert_close(got,exact.expand_as(got),atol=2e-4,rtol=3e-4)
        normalized,diagnostic=normalize(got,2e-5,1e-4)
        self.assertTrue(diagnostic["degenerate"])
        self.assertFalse(normalized.any().item())
        normalized,diagnostic=normalize(torch.ones(4),2e-5,1e-4)
        self.assertTrue(diagnostic["degenerate"])
        self.assertFalse(normalized.any().item())

    def test_nonlinear_analytic_and_chunk(self):
        x = torch.tensor([[.1,.2],[.9,.8],[1.9,1.2]],dtype=torch.float64)
        u = directions(8,2,42,"cpu").double()
        h=.01
        exact=torch.linalg.vector_norm(3*x.square()[None]*u[:,None]+h*h*u[:,None].pow(3),dim=-1).mean(0)
        cube=lambda v: v**3
        for chunk in (1,4,8):
            got,_=sensitivity(cube,x,u,h,chunk,2)
            torch.testing.assert_close(got,exact,atol=1e-10,rtol=1e-10)
            torch.testing.assert_close(got,reference(cube,x,u,h),atol=1e-10,rtol=1e-10)
        normalized,diagnostic=normalize(got,2e-5,1e-4)
        self.assertFalse(diagnostic["degenerate"])
        self.assertEqual(normalized.tolist()[0],0.)
        self.assertEqual(normalized.tolist()[-1],1.)

    def test_directions(self):
        a=directions(64,4,42,"cpu")
        torch.testing.assert_close(a,directions(64,4,42,"cpu"),atol=0,rtol=0)
        torch.testing.assert_close(torch.linalg.vector_norm(a,dim=-1),torch.ones(64),atol=3e-7,rtol=0)
        self.assertFalse(torch.equal(a,directions(64,4,43,"cpu")))

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            normalize(torch.tensor([1.,float("nan")]),2e-5,1e-4)


if __name__=="__main__":
    unittest.main()

