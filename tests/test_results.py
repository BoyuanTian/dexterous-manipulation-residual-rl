"""Regression checks against the archived development and held-out tables."""

import json
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean

from evaluation.compare import METHODS, SEEDS, development, heldout, load_rows, paired


class ResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = load_rows("development")
        cls.test_rows = load_rows("heldout")
        cls.runs = development(cls.dev)
        cls.policies = heldout(cls.test_rows, cls.runs)

    def test_validation_curves_and_selection(self):
        expected = (
            (0.5703125, (65536, 8192, 24576), 37, 25, 0),
            (0.58984375, (16384, 65536, 8192), 39, 34, 1),
            (0.62890625, (8192, 24576, 40960), 46, 20, 3),
        )
        for method, (auc, steps, selected, last, hits) in zip(METHODS, expected):
            runs = [self.runs[method, seed] for seed in SEEDS]
            self.assertEqual(mean(r.auc for r in runs), auc)
            self.assertEqual(tuple(r.selected for r in runs), steps)
            self.assertEqual(sum(max(r.counts) for r in runs), selected)
            self.assertEqual(sum(r.counts[-1] for r in runs), last)
            self.assertEqual(sum(r.first_hit is not None for r in runs), hits)
        next_scores = [self.runs["failure_aware_curriculum", seed].next_count for seed in SEEDS]
        self.assertEqual(next_scores, [14, 8, 10])

    def test_selection_matches_checkpoint_index(self):
        index = Path(__file__).resolve().parents[1] / "checkpoints" / "index.json"
        records = json.loads(index.read_text(encoding="utf-8"))["checkpoints"]
        frozen = {(r["method"], str(r["learner_seed"])): r for r in records}
        self.assertEqual(frozen.keys(), self.runs.keys())
        for key, run in self.runs.items():
            self.assertEqual(frozen[key]["training_steps"], run.selected)
            self.assertEqual(frozen[key]["successes"], max(run.counts))
            self.assertEqual(frozen[key]["final_budget_successes"], run.counts[-1])

    def test_outcomes_and_pairs(self):
        outcomes = (
            (171, 14, 3, 12), (494, 33, 8, 65), (538, 14, 17, 31), (514, 5, 27, 54)
        )
        pairs = ((0, 0), (44, 63), (41, 16), (56, 55))
        for method, counts, wins_losses in zip(("scripted", *METHODS), outcomes, pairs):
            rows = [r for r in self.test_rows if r["method"] == method]
            observed = Counter(r["outcome"] for r in rows)
            labels = ("success", "drop", "hold_failure", "insufficient_rotation")
            self.assertEqual(tuple(observed[k] for k in labels), counts)
            self.assertEqual(paired(rows, self.policies["scripted", ""]), wins_losses)

    def test_rejects_mismatched_checkpoint(self):
        modified = [dict(row) for row in self.test_rows]
        next(r for r in modified if r["learner_seed"])["training_steps"] = "0"
        with self.assertRaisesRegex(ValueError, "frozen policy"):
            heldout(modified, self.runs)

    def test_rejects_duplicate_or_unpaired_starts(self):
        with self.assertRaisesRegex(ValueError, "condition–seed"):
            heldout([self.test_rows[1], *self.test_rows[1:]], self.runs)
        changed = dict(self.test_rows[0], start_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "Unmatched physical start"):
            heldout([changed, *self.test_rows[1:]], self.runs)
