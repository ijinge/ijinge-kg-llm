import torch, unittest
from kgqa.model import Reasoner, loss_term


class Network(unittest.TestCase):
    def test_fork_gradient(self):
        net = Reasoner(8, 7)
        q = torch.randn(8)
        h = net.start(q, q)
        delta, pi, g = net(
            q,
            h,
            torch.randn(4, 8),
            torch.randn(2, 8),
            torch.ones(2),
            torch.ones(1, 2, dtype=torch.bool),
            torch.rand(3),
        )
        self.assertAlmostEqual(pi.sum().item(), 1.0, 5)
        loss_term(delta, pi, 0, None).backward()
        self.assertIsNone(net.match.weight.grad)
        self.assertIsNone(net.gate.weight.grad)
        self.assertGreater(net.end.weight.grad.norm().item(), 0)
        self.assertGreater(net.init.weight.grad.norm().item(), 0)

    def test_counts(self):
        net = Reasoner(8, 7)
        q = torch.randn(8)
        a = [q, net.start(q, q), torch.randn(4, 8), torch.randn(2, 8), torch.ones(2)]
        mask = torch.tensor([[True, False], [True, True]])
        v = torch.zeros(3)
        z = net(*a, mask, v, weights=[2, 1])
        y = net(*a, mask[[0, 0, 1]], v)
        for i, j in zip(z, y):
            torch.testing.assert_close(i, j)
        self.assertEqual(net(*a, mask & False, v)[2].item(), 0)
        self.assertTrue(torch.isfinite(net(*a, mask & False, v)[1]).all())
