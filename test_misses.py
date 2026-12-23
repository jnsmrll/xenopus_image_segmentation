"""Tests for the miss sorting and the review log, on small synthetic label images."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from misses import (
    CATEGORIES,
    LOG_COLUMNS,
    ReviewLog,
    agreement,
    case_id,
    classify,
    features,
    find_cases,
    load_queue,
    proposal_counts,
    vertex_cells,
)
from segment import find_vertices

SIZE = 41
P = (20, 20)  # the GT point in every synthetic image


def three_cells():
    """A on top, B bottom-left, C bottom-right: one 3-way junction at P."""
    labels = np.full((SIZE, SIZE), 1)
    labels[20:, :20] = 2
    labels[20:, 20:] = 3
    return labels


def split_image():
    """C left, D right, A top and B bottom only in a 12 px wide middle band.

    The 4-way junction is split into two 3-way junctions about 11 px apart,
    too far for the 3 px merge radius.
    """
    labels = np.full((SIZE, SIZE), 3)
    labels[:, 26:] = 4
    labels[:20, 15:26] = 1
    labels[20:, 15:26] = 2
    return labels


def short_tip_image():
    """Three cells meet at P. A 3 px wide cell D comes up from below between B
    and C but stops 9 px short of P."""
    labels = three_cells()
    labels[29:, 19:22] = 4
    return labels


def wide_cell_image():
    """Three cells meet at P. A 13 px wide cell D starts 9 px below P."""
    labels = three_cells()
    labels[29:, 14:27] = 4
    return labels


def missing_cell_image():
    """Like short_tip_image, but the fourth cell is unassigned (label 0)."""
    labels = three_cells()
    labels[26:, 17:24] = 0
    return labels


def case(labels, need=4):
    f = features(labels, vertex_cells(labels), *P, need=need)
    return f, classify(f)


class VertexCellsTests(unittest.TestCase):
    def test_same_vertices_as_detector(self):
        for labels in (
            three_cells(),
            split_image(),
            short_tip_image(),
            wide_cell_image(),
            missing_cell_image(),
        ):
            ours = vertex_cells(labels)
            theirs = find_vertices(labels)
            pd.testing.assert_frame_equal(
                ours[["y", "x", "degree"]].astype(float), theirs.astype(float)
            )
            self.assertTrue(all(len(c) == d for c, d in zip(ours.cells, ours.degree)))


class ClassifyTests(unittest.TestCase):
    def test_split(self):
        f, category = case(split_image())
        self.assertEqual(f["near_vertices"], 2)
        self.assertEqual(f["union_cells"], 4)
        self.assertEqual(category, "split")

    def test_short_tip(self):
        f, category = case(short_tip_image())
        self.assertEqual(f["near_vertices"], 1)
        self.assertEqual(f["cells_10px"], 4)
        self.assertLessEqual(f["extra_halfwidth_px"], 3)
        self.assertEqual(category, "short tip")

    def test_missing_cell_unassigned(self):
        f, category = case(missing_cell_image())
        self.assertGreater(f["unassigned_8px"], 0)
        self.assertEqual(category, "missing cell")

    def test_missing_cell_merged(self):
        """Only three cells, and many small cells far away make them look large."""
        labels = np.zeros((120, 120), int)
        labels[:SIZE, :SIZE] = three_cells()
        small = np.arange(1, 7 * 7 + 1).reshape(7, 7).repeat(10, 0).repeat(10, 1)
        labels[50:120, 50:120] = small + 10
        f = features(labels, vertex_cells(labels), *P, need=4)
        self.assertEqual(f["cells_10px"], 3)
        self.assertGreaterEqual(f["largest_area_ratio"], 2)
        self.assertEqual(classify(f), "missing cell")

    def test_other(self):
        """A fourth cell comes close, but it is wide and makes no nearby vertex."""
        f, category = case(wide_cell_image())
        self.assertEqual(f["cells_10px"], 4)
        self.assertEqual(f["near_vertices"], 1)
        self.assertGreater(f["extra_halfwidth_px"], 3)
        self.assertEqual(category, "other")

    def test_split_beats_tip_only_away_from_the_point(self):
        """With a vertex at the point and a narrow extra cell, it is a tip."""
        f, _ = case(split_image())
        self.assertEqual(
            classify(f | {"nearest_px": 2.0, "extra_halfwidth_px": 2.0}), "short tip"
        )
        self.assertEqual(
            classify(f | {"nearest_px": 5.0, "extra_halfwidth_px": 2.0}), "split"
        )

    def test_undercount_needs_five_cells(self):
        """The split image has four cells: enough for a miss, not for 5+."""
        _, category = case(split_image(), need=5)
        self.assertNotEqual(category, "split")

    def test_gt_questionable_is_never_proposed(self):
        for labels in (
            three_cells(),
            split_image(),
            short_tip_image(),
            wide_cell_image(),
            missing_cell_image(),
        ):
            self.assertIn(case(labels)[1], CATEGORIES)
            self.assertNotEqual(case(labels)[1], "GT questionable")


def points(*rows):
    return pd.DataFrame(rows, columns=["y", "x", "degree"], dtype=float)


class FindCasesTests(unittest.TestCase):
    def test_misses_and_undercounts(self):
        truth = points((10, 10, 4), (50, 50, 5), (90, 90, 5), (30, 30, 3))
        pred = points((11, 10, 3), (52, 50, 4), (90, 91, 5), (30, 30, 4))
        cases = find_cases(truth, pred)
        self.assertEqual(list(cases.kind), ["miss", "5+ undercount"])
        self.assertEqual(list(cases.y), [10, 50])
        self.assertEqual(cases.matched_degree.iloc[1], 4)


def cases_table():
    return pd.DataFrame(
        {
            "case": [
                case_id("v", 1, 10.4, 20.6),
                case_id("v", 1, 30, 40),
                case_id("w", 2, 5, 5),
            ],
            "batch": ["dev", "dev", "challenge"],
            "video": ["v", "v", "w"],
            "frame": [1, 1, 2],
            "y": [10.4, 30.0, 5.0],
            "x": [20.6, 40.0, 5.0],
            "gt_degree": [4, 5, 4],
            "kind": ["miss", "5+ undercount", "miss"],
            "proposed": ["split", "other", "short tip"],
        }
    )


class ReviewLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.cases = cases_table()
        self.path = self.tmp / "review.csv"

    def test_queue_hides_the_proposal(self):
        self.cases.to_csv(self.tmp / "cases.csv", index=False)
        queue = load_queue(self.tmp / "cases.csv")
        self.assertNotIn("proposed", queue.columns)
        self.assertEqual(list(queue.case), list(self.cases.case))

    def test_save_and_resume(self):
        log = ReviewLog(self.path, self.cases)
        self.assertEqual(log.first_open(), 0)
        log.set(0, category="split")
        log.set(1, note="hard to see")
        self.assertTrue(self.path.exists())
        again = ReviewLog(self.path, self.cases)
        self.assertEqual(again.category(0), "split")
        self.assertEqual(again.note(1), "hard to see")
        self.assertEqual(again.first_open(), 1)
        self.assertEqual(again.done(), 1)
        again.set(1, category="other")
        again.set(2, category="missing cell")
        self.assertEqual(ReviewLog(self.path, self.cases).first_open(), 3)

    def test_file_never_holds_the_proposal(self):
        ReviewLog(self.path, self.cases).set(0, category="other")
        saved = pd.read_csv(self.path)
        self.assertEqual(list(saved.columns), LOG_COLUMNS)

    def test_rejects_unknown_category_and_cases(self):
        log = ReviewLog(self.path, self.cases)
        with self.assertRaises(ValueError):
            log.set(0, category="typo")
        log.set(0, category="split")
        with self.assertRaises(ValueError):
            ReviewLog(self.path, self.cases.iloc[1:])

    def test_summaries(self):
        counts = proposal_counts(self.cases)
        self.assertEqual(counts.total.sum(), 3)
        log = ReviewLog(self.path, self.cases)
        log.set(0, category="short tip")
        log.set(2, category="short tip")
        confirmed, confusion = agreement(self.cases, log)
        self.assertEqual(confirmed["short tip"].sum(), 2)
        self.assertEqual(confusion.loc["proposed split", "short tip"], 1)
        self.assertEqual(confusion.loc["proposed short tip", "short tip"], 1)
        self.assertEqual(confusion.to_numpy().sum(), 2)


if __name__ == "__main__":
    unittest.main()
