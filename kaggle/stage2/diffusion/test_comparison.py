"""Lightweight tests for draw matching, scorer isolation and masked grade joins."""
from copy import deepcopy
import sys
import unittest
import comparison as study

from tally import join_grades, mask, project_votes


def record():
    scores = [float(i) for i in range(8)]
    return dict(prompt="A short opening.", seed=41, pool=[f"Word {i}" for i in range(8)],
                scores=dict(joint=scores, detected=scores[::-1]), indices=dict(joint=7, detected=0),
                lengths=[[7, 8, 9] for _ in scores], seconds=1., mass=[.95]*8, confidence=[-.5]*8)


class Comparison(unittest.TestCase):
    def setUp(self):
        self.row = dict(combined=record(), limited=record())
        self.prompt = "A short opening."
        self.original = dict(prompt=self.prompt, seed=41, lengths=[[7, 8, 9] for _ in range(32)],
                             original_pool=[f"Word {i}" for i in range(32)],
                             scores={"original": list(range(32))})
        rank = dict(scores=list(range(8)), index=7, pool=record()["pool"])
        self.ranked = dict(prompt=self.prompt, first8=rank, combined=deepcopy(rank), seconds=1.)

    def test_records(self):
        self.assertFalse(set(sys.modules) & {"torch", "transformers", "datasets"})
        study.check_case(self.row, self.original, self.prompt, 41)
        study.check_ranked(self.ranked, self.prompt, self.original, self.row)
        picked = study.selections(self.original, self.row, self.ranked)
        self.assertEqual(set(picked), set(study.ADDED))
        self.assertEqual(picked["first8"], "Word 7")
        self.assertEqual(picked["combined_detector"], "Word 0")
        with self.assertRaises(AssertionError):
            study.check_case(self.row, self.original, self.prompt, 42)
        self.row["limited"]["lengths"][0][0] = 6
        with self.assertRaises(AssertionError):
            study.check_case(self.row, self.original, self.prompt, 41)

    def test_rewards(self):
        self.ranked["combined"]["scores"][3] = .5
        with self.assertRaises(AssertionError):
            study.check_ranked(self.ranked, self.prompt, self.original, self.row)
        self.ranked["combined"]["scores"][3] = float("nan")
        with self.assertRaises(ValueError):
            study.check_ranked(self.ranked, self.prompt, self.original, self.row)

    def test_join_no_new_ratings_for_identical_texts(self):
        base = ["original", "assisted64", "reference"]
        config = dict(methods=base + study.ADDED, order=study.ORDER)
        rows = []
        for i in range(20):
            row = dict(prompt=f"Opening {i}", original="Shared.", assisted64="Other.", reference="Other.")
            for j, arm in enumerate(study.ADDED):
                row[arm] = "SHARED." if j % 2 else f"Variant {j}."
            rows.append(row)
        prior, _ = mask(rows, base, 391)
        full, index = study.extend(rows, prior, config)
        self.assertTrue(all(len(r["endings"]) == 5 for r in full))
        source = [dict(number=str(r["number"]), grades="02312") for r in full]
        results = join_grades(full, index, source)
        self.assertTrue(all(r["ratings"]["original"] == r["ratings"]["limited"] for r in results))
        original = project_votes(full, prior, results)
        self.assertTrue(all(len(g) == 2 for g in original))
        self.assertEqual(study.extend(rows, prior, config), (full, index))

    def test_editor_guard(self):
        if str(study.ROOT) != "/content/df19/repo":
            for command in (study.generate, study.rank):
                with self.assertRaises(RuntimeError):
                    command()
        self.assertFalse(set(sys.modules) & {"torch", "transformers", "datasets"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
