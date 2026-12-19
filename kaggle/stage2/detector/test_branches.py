"""Colab-only tests for parallel final-sentence proposals."""
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

if not Path("/content").is_dir():
    if __name__ != "__main__":
        raise unittest.SkipTest("Requires a hosted Colab runtime")
    raise SystemExit("Run tests in Colab")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import runtime
from continuous import layout
from branches import States, choose, sizes, regenerate, run, expand
from parallel import fixed_noise


class ProposalTests(unittest.TestCase):
    def test_lengths(self):
        inputs = torch.tensor([[11, 11, 9], [6, 5, 10]])
        scores = torch.zeros((2, 23))
        scores[:, 11] = 30.
        result = sizes(inputs, scores)
        self.assertTrue(torch.equal(result[:, :2], inputs[:, :2].repeat_interleave(3, 0)))
        self.assertTrue((result.sum(1) <= 31).all())
        self.assertEqual(result[3:, -1].tolist(), [11, 11, 11])
        self.assertEqual(result[:3, -1].tolist(), sorted(result[:3, -1].tolist()))

    def test_keep_old_on_tie(self):
        base = torch.tensor([1., 5., 2.])
        self.assertEqual(choose(base, torch.tensor([5., 3.])), (1, 1))
        self.assertEqual(choose(base, torch.tensor([1., 6.])), (1, 4))
        with self.assertRaises(ValueError):
            choose(base, torch.tensor([float("nan")]))

    def test_signature(self):
        self.assertEqual(list(inspect.signature(run).parameters), ["pipe", "detector", "prompt", "seed", "draws"])
        self.assertEqual(list(inspect.signature(expand).parameters), ["pipe", "detector", "batch", "seed", "baseline_logits"])

    def test_input_restrictions(self):
        x = torch.full((4, 32), 101)
        lengths = torch.tensor([[6, 7, 8]]).repeat(4, 1)
        states = torch.randn((4, 32, 8))
        snapshot = States(x, states, lengths)
        snapshot.check()
        x[3, 2] = 111
        with self.assertRaises(AssertionError):
            snapshot.check()
        x[3, 2] = 101
        lengths[0] = 11
        with self.assertRaises(AssertionError):
            snapshot.check()

    @torch.inference_mode()
    def test_only_soft_tail_replaced(self):
        torch.manual_seed(974)
        vocab, width = 1200, 10
        embed = torch.nn.Embedding(vocab, width)
        net = SimpleNamespace(config=SimpleNamespace(vocab_size=vocab), cls=torch.nn.Linear(width, vocab))
        model = SimpleNamespace(embed=embed, net=net, features=lambda x, state, active, code: state)
        x = torch.ones((4, 32), dtype=torch.long)
        lengths = torch.tensor([[11, 11, 9], [5, 6, 7], [7, 6, 5], [5, 5, 11]])
        active, stop, code = layout(lengths, 32)
        prefix = active & (code <= 6)
        states = torch.randn((4, 32, width))
        indices = torch.randint(vocab, (4, 32, 8))
        prob = torch.randn((4, 32, 8)).softmax(-1)
        noise = fixed_noise(5335, 0, 1, 4, "cpu")

        def sample(vals, ids, mass):
            return regenerate(model, x, vals, lengths, (ids.clone(), mass.clone()), noise)

        joined = sample(states, indices, prob)
        self.assertTrue(torch.equal(joined[prefix], states[prefix]))
        self.assertTrue(torch.equal(joined[stop], embed(torch.full((4,), 102))))
        self.assertTrue(torch.equal(joined[code == 9], embed(torch.full((4,), 1012))))
        altered = states.clone()
        altered[~prefix] = 99.
        indices[~prefix] = 1144
        prob[~prefix] = .25
        self.assertTrue(torch.equal(sample(altered, indices, prob), joined))
        self.assertTrue(torch.isfinite(joined).all())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
