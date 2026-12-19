"""Light contract tests for use on Colab, including the new soft decision boundary."""
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if not Path("/content").is_dir():
    if __name__ != "__main__":
        raise unittest.SkipTest("Requires a hosted Colab runtime")
    raise SystemExit("Run tests in Colab")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import runtime
from continuous import layout
from revision import decide, locations, propose, run, check
from token_detector import penalty


class Contracts(unittest.TestCase):
    def test_input_boundary(self):
        self.assertEqual(list(inspect.signature(run).parameters), ["pipe", "detector", "prompt", "seed", "draws"])

    def test_suspicious_positions(self):
        lengths = torch.tensor([[5, 6, 7], [4, 5, 6]])
        risk = torch.zeros(2, 32)
        risk[0, [4, 10, 17, 18, 20]] = 1.
        risk[0, [2, 3, 7]] = torch.tensor([.95, .96, .51])
        risk[1, :] = .24
        self.assertEqual(locations(risk, lengths).nonzero().tolist(), [[0, 3], [0, 7]])

    def test_decision_gates(self):
        base = torch.tensor([.5, .1, .2, .6])
        old = torch.tensor([.2, .4, .3, .3])
        scores = torch.tensor([.45, .1, .4, .8])
        revised = torch.tensor([3., .52, .7, 2.])
        winners, accept, _ = decide(base, old, scores, revised, torch.tensor([True, True, True, False]))
        self.assertEqual(accept.tolist(), [False, False, True, False])
        self.assertEqual(winners, dict(original=3, detected=1, revision=2))
        revised[0] = float("nan")
        self.assertRaises(ValueError, decide, base, old, scores, revised, accept)

    def test_only_selected_states_change(self):
        torch.manual_seed(417)
        x = torch.zeros(3, 32, dtype=torch.long)
        states = torch.randn(3, 32, 12)
        lengths = torch.tensor([[5, 6, 7], [6, 4, 5], [8, 4, 4]])
        prior = SimpleNamespace(embed=torch.nn.Embedding(1300, 12),
                                net=SimpleNamespace(cls=torch.nn.Linear(12, 1300)),
                                features=lambda x, state, active, code: state)
        logits = torch.randn(3, 32, 1300)
        chosen = locations(torch.rand(3, 32), lengths)
        updated = propose(prior, x, states, lengths, chosen, logits)
        self.assertTrue(torch.equal(states[~chosen], updated[~chosen]))
        self.assertTrue((updated[chosen] != states[chosen]).any(dim=-1).all())
        self.assertIs(propose(prior, x, states, lengths, torch.zeros_like(chosen), logits), states)

    def test_padding_does_not_change_score(self):
        active = layout(torch.tensor([[4, 5, 6], [6, 6, 6]]), 32)[0]
        z = torch.randn(2, 32)
        self.assertTrue(torch.equal(penalty(z, active), penalty(z.masked_fill(~active, 1.e5), active)))

    def test_identical_draws_for_no_flags(self):
        tok = SimpleNamespace(encode=lambda *a, **k: [1078], decode=lambda nums, **k: str(nums))
        pipe = SimpleNamespace(tok=tok, adapted=True)
        lengths = torch.tensor([[5, 5, 5], [5, 5, 5]])
        x = torch.ones((2, 32), dtype=torch.long)
        logits = torch.randn(2, 32, 1200)
        batch = SimpleNamespace(prompt_ids=x, lengths=lengths, vectors=torch.randn(2, 32, 8),
                                logits=lambda strength: logits)
        decision = (torch.tensor([2., 1.]), torch.tensor([.2, .9]), torch.zeros_like(x).float())
        with patch("revision.project", return_value=batch), patch("revision.assess", return_value=decision):
            row = run(pipe, SimpleNamespace(training=False), "A test.", 42, draws=2)
        check(row, "A test.", 42, draws=2)
        self.assertEqual(row["proposal_pool"], row["original_pool"])
        self.assertEqual(row["indices"], dict(original=0, detected=1, revision=1))
        row["accepted"][0] = True
        self.assertRaises(AssertionError, check, row, "A test.", 42, 2)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
