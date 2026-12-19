"""Tiny offline tests of record alignment and parity with the experiment source."""
import ast
import contextlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import collect
import tally
import facts_tally
import states


def definitions(path):
    result = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef):
            node.body = [s for s in node.body if not isinstance(s, ast.ImportFrom)]
            result[node.name] = ast.dump(node)
        if (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "RUBRIC"
                and isinstance(node.value, ast.Dict)):
            result["RUBRIC"] = ast.literal_eval(node.value)
    return result


class OfflineReport(unittest.TestCase):
    def test_original_formulas(self):
        local = definitions(Path(tally.__file__))
        for filename, names in [("evaluate.py", ("clean", "grams", "structure")),
                                ("diagnostics.py", ("pairs",)),
                                ("detector/readings.py", ("mask",)),
                                ("blind_review.py", ("RUBRIC",))]:
            original = definitions(tally.STAGE / filename)
            for key in names:
                self.assertEqual(local[key], original[key], key)
        plan = definitions(tally.STAGE / "grounding.py")
        self.assertEqual(facts_tally.RUBRIC, plan["RUBRIC"])
        self.assertEqual(definitions(Path(facts_tally.__file__))["packet"], plan["packet"])
        self.assertFalse(set(sys.modules) & {"torch", "transformers", "datasets"})

    def test_binary_pairs(self):
        r = tally.pairs([True, True, False, True], [False, True, False, False])
        self.assertEqual([r[k] for k in ("only_first", "only_second", "both", "neither")], [2, 0, 1, 1])
        self.assertEqual(r["exact_two_sided"], .5)
        self.assertEqual(r["difference"], .5)
        r = tally.pairs([True, False], [True, False])
        self.assertEqual(r["exact_two_sided"], 1.)
        self.assertEqual(r["paired_bootstrap_95"], [0., 0.])

    def test_unique_and_ordered(self):
        example = dict(prompt="A vine grew.", x="It didn ’ t die.", y="it didn't die.", z="It grew.")
        hidden, order = tally.mask([example], ["x", "y", "z"], 192)
        self.assertEqual(len(hidden[0]["endings"]), 2)
        grades = tally.join_grades(hidden, order, [dict(number="1", grades="32")])[0]["ratings"]
        self.assertEqual(grades["x"], grades["y"])
        self.assertNotEqual(grades["x"], grades["z"])
        for vote in [[], [dict(number="2", grades="32")], [dict(number="1", grades="2")],
                     [dict(number="1", grades="24")], [dict(number="1", grades="31")] * 2]:
            with self.assertRaises(ValueError):
                tally.join_grades(hidden, order, vote)

    def test_projection_survives_random_insertion_and_duplicates(self):
        original = dict(methods=["a", "b"], order=37)
        plan = dict(methods=["a", "b", "branches"], order=221)
        rows = [dict(prompt=f"Story {i}", a="Left", b="Right",
                     branches="Third" if i % 2 == 0 else "LEFT") for i in range(14)]
        packet, mapping = tally.insert_branches(rows, plan, original)
        self.assertEqual(sum(len(r["endings"]) for r in packet), 35)
        grades = {"left": "2", "right": "3", "third": "1"}
        votes = [dict(number=str(r["number"]), grades="".join(grades[t] for t in r["endings"])) for r in packet]
        read = tally.join_grades(packet, mapping, votes)
        prior, order = tally.mask(rows, original["methods"], original["order"])
        subset = tally.project_votes(packet, prior, read)
        library = tally.join_grades(prior, order, [dict(number=str(i), grades=g) for i, g in enumerate(subset, 1)])
        self.assertTrue(all(r["ratings"] == {"a": 2, "b": 3} for r in library))
        self.assertEqual({r["ratings"]["branches"] for r in read}, {1, 2})
        top = dict(methods=plan["methods"] + ["emphasis"], order=222)
        for i, row in enumerate(rows):
            row["emphasis"] = ("Third", "Right", "Fourth")[i % 3]
        grades["fourth"] = "0"
        joint, order2 = tally.add_option(rows, top, packet, "emphasis")
        votes2 = [dict(number=str(r["number"]), grades="".join(grades[t] for t in r["endings"])) for r in joint]
        full = tally.join_grades(joint, order2, votes2)
        shared = tally.project_votes(joint, packet, full)
        self.assertEqual(shared, [row["grades"] for row in votes])
        self.assertEqual(tally.project_votes(joint, prior, full), subset)
        extra = dict(methods=top["methods"] + ["assisted64"], order=627511)
        for i, row in enumerate(rows):
            row["assisted64"] = ("RIGHT", "Fifth")[i % 2]
        grades["fifth"] = "3"
        packet3, order3 = tally.add_option(rows, extra, joint, "assisted64")
        votes3 = [dict(number=str(r["number"]), grades="".join(grades[t] for t in r["endings"])) for r in packet3]
        final = tally.join_grades(packet3, order3, votes3)
        self.assertEqual(tally.project_votes(packet3, joint, final), [r["grades"] for r in votes2])
        self.assertEqual(tally.project_votes(packet3, prior, final), subset)
        self.assertTrue(all(r["ratings"]["assisted64"] == 3 for r in final))
        prior[1]["endings"].reverse()
        with self.assertRaises(AssertionError):
            tally.project_votes(packet, prior, read)

    def test_assisted_replay_rejects_drift_and_local_models(self):
        import assisted64
        rows = [dict.fromkeys(assisted64.REPLAY, "one"), dict.fromkeys(assisted64.REPLAY, "two")]
        old = assisted64.fingerprints(rows)
        rows[0]["d03_w64_draft_context"] = "three"
        new = assisted64.fingerprints(rows)
        self.assertEqual([k for k in old if old[k] != new[k]], ["d03_w64_draft_context"])
        with patch.object(assisted64, "ROOT", Path("/local")):
            with self.assertRaises(RuntimeError):
                assisted64.checkpoints()
        self.assertFalse(set(sys.modules) & {"torch", "transformers", "datasets"})

    def test_frozen_control_recovers_known_scores(self):
        from weight_control import infer
        joint = [0.] * 32
        text = [x * .35 for x in range(32)]
        frozen = [3. if i == 9 else 0. for i in range(32)]
        adapted = [3. if i == 5 else 0. for i in range(32)]
        def mix(values):
            return [a + .45 * b + .60 * c for a,b,c in zip(text, joint, values, strict=True)]
        sample = dict(story=7, prompt="Story", candidates=[str(i) for i in range(32)])
        scores = dict(joint=joint, skywork=text, mix=mix(adapted), base_mix=mix(frozen),
                      detected=[v*.90 for v in adapted])
        pick = dict(story=7, prompt="Story", scores=scores, indices={"detected": 5}, joint="0", detected="5")
        self.assertEqual(infer(sample, pick)["untrained"], "9")
        frozen[8] = 3.0000001
        scores["base_mix"] = mix(frozen)
        with self.assertRaises(ArithmeticError):
            infer(sample, pick)

    def test_report_requires_exact_match(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(StringIO()):
            folder = Path(tmp)
            rows = [dict(prompt="It was cold.", x="He shivered.", y="He froze.")]
            hidden, index = tally.mask(rows, ["x", "y"], 213)
            tally.freeze(folder / "masked.json", hidden)
            (folder / "grades.csv").write_text("number,grades\n1,31\n")
            plan = dict(methods=["x", "y"], contrasts=[("x", "y")], order=213)
            tally.score(folder, rows, plan)
            outcome = tally.read(folder / "report.json")
            self.assertEqual(outcome["items"][0]["order"], index[0])
            self.assertEqual(outcome["contrasts"]["x_vs_y"]["changed"], 1)
            rows[0]["prompt"] = "It was sunny."
            with self.assertRaises(ValueError):
                tally.score(folder, rows, plan)

    def test_state_bytes_match_design_and_refuse_other_results(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(StringIO()):
            root = Path(tmp).resolve()
            data, inputs, loaded = root / "study", root / "cache", root / "restored"
            (data / "cases").mkdir(parents=True)
            inputs.mkdir()
            (data / "design.json").write_text('{"seed":10}')
            case = data / "cases/000.json"
            case.write_text('{"seed":10}')
            # Opaque dummy bytes. The editor never imports a model library.
            raw = b"x" * 1_000_000
            (inputs / "000.pt").write_bytes(raw)
            with patch.multiple(states, ROOT=root/"repo", REMOTE=root, STUDY=data, CACHE=inputs):
                states.pack(0, 1)
                path = root / "inputs-000-001.zip"
                want = states.digest(path.read_bytes())
                states.verify(path, want)
                with self.assertRaises(ValueError):
                    states.verify(path, "0"*64)
                with patch.object(states, "CACHE", loaded):
                    states.verify(path, want, True)
                    self.assertEqual((loaded / "000.pt").read_bytes(), raw)
                    (loaded / "000.pt").write_bytes(b"other")
                    with self.assertRaises(FileExistsError):
                        states.verify(path, want, True)
                    self.assertEqual((loaded / "000.pt").read_bytes(), b"other")
                case.write_text('{"seed":10,"extra":true}')
                with self.assertRaises(ValueError):
                    states.verify(path, want)
                for span in ((0, 0), (4, 3), (-1, 1), (95, 97), (0, 17)):
                    with self.assertRaises(ValueError):
                        states.check_range(*span)

    def test_refuse_archive_conflict_before_any_write(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(collect, "ROOT", Path(tmp).resolve()):
            root = Path(tmp).resolve()
            folder = root / collect.FOLDERS["fresh"]
            folder.mkdir(parents=True)
            (folder / "b.json").write_text("[]")
            archive = root / "records.zip"
            with ZipFile(archive, "w") as z:
                files = {}
                for key in ["a", "b"]:
                    rel = (folder / (key + ".json")).relative_to(root).as_posix()
                    files[rel] = collect.sha(b"{}")
                    z.writestr(rel, b"{}")
                z.writestr("manifest.json", json.dumps(files))
            with self.assertRaises(FileExistsError):
                collect.install("fresh", archive, collect.sha(archive.read_bytes()))
            self.assertFalse((folder / "a.json").exists())
            self.assertEqual((folder / "b.json").read_text(), "[]")


if __name__ == "__main__":
    unittest.main()
