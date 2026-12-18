"""High-degree review and scoring tests using synthetic annotations only."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from exp_four_plus import compare, counts, plan, summarize
from exp_four_plus_errors import diagnose
from exp_temporal import targets_for
from interior import CHALLENGE, FOUR_PLUS, Review, prepare, reviewed


def points(*rows):
    return pd.DataFrame(rows, columns=["y", "x", "degree"], dtype=float)


class FourPlusReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch("interior.ROOT", Path(tmp)))

    def test_queues_do_not_overlap_or_load_cellpose(self):
        with patch("interior.models.CellposeModel") as model:
            prepare(FOUR_PLUS + CHALLENGE)
            model.assert_not_called()
        old = [
            (vid, t)
            for split in ("dev", "eval")
            for vid, times in targets_for(split, True).items()
            for t in times
        ]
        self.assertEqual(len({t.video for t in FOUR_PLUS}), 4)
        for t in FOUR_PLUS + CHALLENGE:
            self.assertTrue(t.four_plus)
            self.assertEqual(t.status(), "ready")
            if t in FOUR_PLUS:
                self.assertNotIn(t.video, {v for v, _ in old})
            for vid, frame in old:
                if t.video == vid:
                    self.assertGreater(abs(t.frame - frame), 6)
            old.append((t.video, t.frame))

    def test_draft_resume_and_no_suggestions(self):
        t = FOUR_PLUS[0]
        r = Review.open(t)
        self.assertIsNone(r.labels)
        self.assertEqual(r.stage, "four_plus")
        r.points = np.array([[5, 5, 4], [16, 22, 5]], float)
        r.save()
        with self.assertRaisesRegex(ValueError, "Finish"):
            reviewed(t, (32, 32), four_plus=True)
        r = Review.open(t)
        r.advance((32, 32))
        self.assertFalse(t.seed.exists())
        with self.assertRaisesRegex(ValueError, "coverage"):
            reviewed(t, (32, 32))
        mask, v = reviewed(t, (32, 32), four_plus=True)
        self.assertIsNone(mask)
        self.assertEqual(v.degree.tolist(), [4, 5])
        with np.load(t.path) as saved:
            self.assertEqual(str(saved["coverage"]), "4+")
            self.assertNotIn("blind", saved)

    def test_reject_invalid_marks_and_accept_reviewed_empty_frame(self):
        t = CHALLENGE[0]
        r = Review.open(t)
        for invalid in (
            [[1, 12, 4]],
            [[12, 29, 5]],
            [[4, 4, 3]],
            [[5, 8, 4], [5, 8, 5]],
        ):
            r.points = np.array(invalid)
            with self.assertRaises(ValueError):
                r.advance((32, 32))
            self.assertFalse(t.path.exists())
        Review.open(t).advance((32, 32))
        self.assertTrue(reviewed(t, (32, 32), four_plus=True)[1].empty)

    def test_pooled_dev_excludes_challenge_and_requires_all_new_reviews(self):
        def keys(batch):
            return {(vid, t) for vid, times in plan(batch).items() for t in times}

        self.assertEqual(len(keys("baseline")), 8)
        for t in CHALLENGE:
            Review.open(t).advance((32, 32))
        with self.assertRaisesRegex(ValueError, "--four-plus"):
            plan("dev")
        for t in FOUR_PLUS:
            Review.open(t).advance((32, 32))
        self.assertEqual(len(keys("dev")), 12)
        self.assertTrue(keys("baseline") < keys("dev"))
        self.assertTrue(keys("challenge").isdisjoint(keys("dev")))
        self.assertEqual(len(keys("challenge")), 4)


class FourPlusScores(unittest.TestCase):
    def test_degree_swaps_are_detections_and_three_way_cannot_steal_match(self):
        gt = points((5, 5, 4), (23, 23, 5))
        pred = points((5, 5, 3), (5, 10, 6), (23, 23, 4))
        row = counts(gt, pred, complete=False)
        result = summarize(pd.DataFrame([row]))
        self.assertEqual((result["4_to_5+"], result["5+_to_4"]), (1, 1))
        self.assertEqual(result["recall_4+"], 1)
        self.assertEqual(result["precision_4+"], 1)
        self.assertEqual(result["recall_4"], 0)
        self.assertEqual(result["recall_5+"], 0)
        self.assertNotIn("recall_3", result)

    def test_duplicates_count_once_and_missed_truth_counts_as_fn(self):
        gt = points((8, 8, 4), (20, 20, 4))
        pred = points((8, 8, 4), (9, 8, 4), (20, 26, 5))
        row = counts(gt, pred, complete=False)
        result = summarize(pd.DataFrame([row]))
        self.assertEqual((result["tp_4+"], result["fp_4+"], result["fn_4+"]), (1, 2, 1))
        self.assertAlmostEqual(result["f2_4+"], 5 / 11)
        self.assertTrue(np.isnan(result["recall_5+"]))

    def test_pool_raw_counts_including_empty_frames_but_protect_3_way_scores(self):
        gt = points((8, 8, 3), (16, 16, 4))
        full = counts(gt, gt, complete=True)
        empty = counts(points(), points((4, 4, 3), (12, 15, 5)), complete=False)
        missed = counts(points((20, 10, 4), (5, 6, 5)), points(), complete=False)
        self.assertTrue(np.isnan(summarize(pd.DataFrame([empty]))["recall_4+"]))
        result = summarize(pd.DataFrame([full, empty, missed]))
        self.assertEqual((result["frames"], result["frames_3"]), (3, 1))
        self.assertEqual((result["precision_3"], result["recall_3"]), (1, 1))
        self.assertEqual(result["recall_4+"], 1 / 3)
        self.assertEqual(result["precision_4+"], 1 / 2)
        self.assertEqual(result["false_alarms_per_frame"], 1 / 3)

    def test_compare_includes_both_coverages_without_looking_up_missing_masks(self):
        labels = np.ones((32, 32), int)
        full = points((6, 6, 4), (22, 22, 3))
        t = FOUR_PLUS[0]
        variants = {"temporal": (labels, full)}
        windows = [(i, None, variants, {}) for i in (0, t.frame)]
        with (
            patch("exp_four_plus.match_videos"),
            patch(
                "exp_four_plus.load_stack", return_value=(np.zeros((10, 32, 32)), {})
            ),
            patch(
                "exp_four_plus.annotations", return_value={0: (labels, full)}
            ) as annotated,
            patch("exp_four_plus.reviewed", return_value=(None, points())) as partial,
            patch("exp_four_plus.segment_windows", return_value=windows),
        ):
            frames, summary = compare({t.video: {0: None, t.frame: t}}, None)
        annotated.assert_called_once_with(t.video, [0], (32, 32))
        partial.assert_called_once_with(t, (32, 32), four_plus=True)
        self.assertEqual(frames.coverage.tolist(), ["all", "4+"])
        self.assertEqual(summary.iloc[0]["precision_4+"], 0.5)
        self.assertEqual(summary.iloc[0]["frames_3"], 1)


class FourPlusDiagnosticTests(unittest.TestCase):
    def test_track_same_junctions_and_only_count_triples_near_misses(self):
        truth = points((1, 1, 3), (10, 10, 4), (30, 30, 5), (50, 50, 4))
        # One hit, one miss with two nearby triples, one miss with no support.
        reference = points((10, 10, 5), (10, 13, 3), (30, 25, 3), (30, 32, 3))
        other = points((30, 30, 4))
        variants = {
            "cellpose": (None, other),
            "spatial": (None, points()),
            "temporal_cells": (None, reference),
            "temporal": (None, reference),
        }
        with patch(
            "exp_four_plus_errors.find_vertices",
            side_effect=[points(), reference, other],
        ):
            errors, radii = diagnose(truth, variants, complete=False)
        self.assertEqual(errors["misses"], 2)
        self.assertEqual(errors["misses_near_3"], 1)
        self.assertEqual(errors["misses_near_two_3s"], 1)
        self.assertEqual(errors["gain_vs_cellpose"], 1)
        self.assertEqual(errors["loss_vs_cellpose"], 1)
        self.assertEqual(errors["gain_vs_temporal"], 0)
        self.assertEqual([r["gain_vs_3px"] for r in radii], [0, 0, 1])
        self.assertEqual([r["loss_vs_3px"] for r in radii], [1, 0, 1])
        self.assertTrue(all("gt_3" not in r for r in radii))

    def test_empty_field_and_no_predicted_triples(self):
        labels = np.ones((20, 20), dtype=int)
        empty = points()
        names = ("cellpose", "spatial", "temporal_cells", "temporal")
        variants = dict.fromkeys(names, (labels, empty))
        for truth in (points(), points((8, 9, 4))):
            with self.subTest(n=len(truth)):
                errors, _ = diagnose(truth, variants, complete=True)
                self.assertEqual(errors["misses"], len(truth))
                self.assertEqual(errors["misses_near_3"], 0)
