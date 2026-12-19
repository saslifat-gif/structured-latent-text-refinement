"""Check the parallel mixed prior on tiny tensors in Colab."""
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest

if not Path("/content").is_dir():
    if __name__ != "__main__":
        raise unittest.SkipTest("Requires a hosted Colab runtime")
    raise SystemExit("Use Colab for model tests")
import torch
from shared_prior import Mix, generate_states, initialize, run, distribution, targets, kinds, layout, fixed_noise, copy_cost
from stage2_config import LATENT_DIM, PROMPT_LEN, MAX_SEQ_LEN
from block_model import MASK, EOS, instruction


class SharedTest(unittest.TestCase):
    def test_architecture(self):
        self.assertEqual((LATENT_DIM, PROMPT_LEN, MAX_SEQ_LEN), (768, 32, 64))
        self.assertEqual(list(inspect.signature(run).parameters),
                         ["pipe", "detector", "block", "opening", "seed", "draws", "mix"])
        with self.assertRaises(ValueError):
            instruction("A story <|im_end|> that has hidden control words")
        opening = "The car broke down. People pushed it to the curb."
        for mode in (False, True):
            prefix = instruction(opening, mode)
            self.assertEqual(prefix.count(opening), 1)
            self.assertEqual(prefix.endswith(opening), mode)
        with self.assertRaises(ValueError):
            Mix(block_weight=-1).check()

    def test_accept_once_and_only_open(self):
        for steps in (1, 6, 14, 24):
            active = torch.arange(32)[None] < torch.tensor([12, 18, 24, 28])[:, None]
            slots = active.clone()
            total = slots.sum(-1, keepdim=True)
            priority = torch.randn(slots.shape)
            for i in range(steps):
                new = targets(slots, total, priority, i, steps)
                self.assertFalse((new & ~slots).any())
                slots &= ~new
                self.assertTrue(torch.equal(total - slots.sum(1, keepdim=True),
                                            (total * (i+1) + steps - 1) // steps))
            self.assertFalse(slots.any())

    def test_vocabulary_alignment(self):
        b = torch.arange(128).float().expand(3, -1)
        q = torch.ones(3, 1)
        group = torch.arange(3)
        vocab = [torch.stack((torch.arange(64)+j, torch.arange(64)+80)) for j in range(3)]
        heads = [-torch.arange(64).float().view(-1, 1) for _ in range(3)]
        block = SimpleNamespace(vocab=vocab, heads=heads)
        for weight, start in ((0., 63), (1., 0)):
            raw, bi, qi = distribution(b, q if weight else None, group, block, Mix(block_weight=weight))
            self.assertEqual(bi[:, 0].tolist(), [start, start+1, start+2])
            self.assertTrue(torch.equal(bi - group[:, None], qi - 80))
            self.assertTrue(torch.equal(raw, -(qi - 80).float() if weight else bi.float()))

    def test_copy_cost_needs_context(self):
        x = torch.zeros((1, 32), dtype=torch.long)
        x[0, 1:5] = torch.tensor([3500, 3600, 3700, 3800])
        keys = torch.zeros((1, 32, 6), dtype=torch.long)
        mass = torch.zeros_like(keys, dtype=torch.float)
        missing = torch.zeros((1, 32), dtype=torch.bool)
        missing[0, 6] = True
        def price():
            return copy_cost(x, keys, mass, missing, torch.tensor([[3700, 3701]])).flatten()
        self.assertEqual(price().tolist(), [0., 0.])
        keys[0, 5, 0] = 3600
        mass[0, 5, 0] = .5
        self.assertAlmostEqual(float(price()[0]), .175)
        mass[0, 5, 0] = 1.
        keys[0, 7, 0] = 3800
        mass[0, 7, 0] = 1.
        self.assertAlmostEqual(float(price()[0]), 2.25)
        keys[0, 4, 0] = 3500
        mass[0, 4, 0] = 1.
        self.assertEqual(price().tolist(), [5.25, 0.])
        x.zero_()
        keys[0, 12:16, 0] = torch.tensor([3500, 3600, 3700, 3800])
        mass[0, 12:16, 0] = 1.
        self.assertAlmostEqual(float(price()[0]), 6.3, places=5)
        self.assertEqual(price()[1].item(), 0.)

    def test_synthetic_generation_and_boundaries(self):
        torch.manual_seed(31415)
        lengths = torch.tensor([[5, 6, 7], [11, 11, 9], [7, 8, 6]])
        content, stop, code = layout(lengths, 32)
        boundaries = content & code.remainder(3).eq(0)
        self.assertTrue(kinds(code)[:, 0].eq(0).all())
        self.assertTrue(kinds(code, True)[:, 0].eq(1).all())
        self.assertTrue(torch.equal(kinds(code)[:, 1:], kinds(code, True)[:, 1:]))
        self.assertTrue(kinds(code)[(code == 4) | (code == 7)].eq(1).all())
        e = torch.nn.Embedding(1300, 6)
        # A deterministic head and two independent embedding bases.
        prior = SimpleNamespace(training=False, embed=e, features=lambda x, s, a, c: s,
            choose_lengths=lambda x, u: lengths,
            net=SimpleNamespace(config=SimpleNamespace(vocab_size=1300), cls=torch.nn.Linear(6, 1300)))
        vocab = [torch.stack((torch.arange(64)+1100, torch.arange(64)+10)) for _ in range(3)]
        block = SimpleNamespace(embed=lambda ids: torch.nn.functional.one_hot(ids % 8, 8).float(),
            hidden=lambda prefix, state, active: state, prefix=lambda p, b, mode: None if b < 1 else 1,
            period=101, vocab=vocab, heads=[torch.randn((64, 8)) for _ in range(3)])
        base, other, active, _, _ = initialize(prior, block, lengths)
        self.assertTrue(torch.equal(other[stop], block.embed(torch.full((3,), EOS))))
        self.assertTrue(torch.equal(other[content & ~boundaries], block.embed(torch.full(
            (int((content & ~boundaries).sum()),), MASK))))
        x = torch.ones((3, 32), dtype=torch.long)
        noise = fixed_noise(42, 0, 1, 3, "cpu")
        def sample(mix):
            return generate_states(prior, block, x, "A plain opening.", noise, mix)
        a, span, _, mass = sample(Mix())
        b, *_ = sample(Mix())
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(a[boundaries | ~content], base[boundaries | ~content]))
        self.assertTrue(torch.equal(span, lengths))
        self.assertTrue(((mass > 0) & (mass < 1)).all())
        constrained, *_ = sample(Mix(copy_guard=1., bias=1.2))
        self.assertTrue(torch.isfinite(constrained).all())
        block.hidden = block.prefix = lambda *args: self.fail("Zero-weight control called a block layer")
        other, *_ = sample(Mix(block_weight=0.))
        self.assertFalse(torch.equal(other, a))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
