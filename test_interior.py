"""Annotation state tests. All seeds and reviews live in a temporary directory."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from annotate_gt import TARGETS as ORIGINAL
from interior import TARGETS, Review, Target, prepare, reviewed


class InteriorTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch("interior.ROOT", Path(tmp)))
        self.dev, self.test = TARGETS[0], TARGETS[2]
        self.dev.folder.mkdir(parents=True)
        self.test.folder.mkdir(parents=True)
        self.cells = np.ones((32, 32), np.int32)
        self.cells[:, 16:] = 2
        self.cells[16:, :16] = 3
        self.shape = self.cells.shape

    def test_frames_are_unique_and_outside_the_original_tiff_layout(self):
        self.assertEqual(len({(t.video, t.frame) for t in TARGETS}), 4)
        for t in TARGETS:
            self.assertNotIn(t.frame, ORIGINAL.get(t.video, []))

    def test_prepare_creates_only_suggestions_and_never_resets_work(self):
        with (
            patch("interior.models.CellposeModel") as model,
            patch.object(Target, "image", return_value=self.cells),
            patch("interior.labels_cellpose", return_value=self.cells) as predict,
        ):
            prepare([self.dev, self.test])
            self.assertEqual(self.dev.status(), "ready")
            self.assertEqual(self.test.status(), "ready")
            self.assertFalse(self.dev.path.exists())
            np.testing.assert_array_equal(np.load(self.dev.seed), self.cells)
            self.assertEqual(np.load(self.test.seed).shape, (1, 3))
            Review.open(self.test).save()
            prepare([self.dev, self.test])
            self.assertEqual(self.test.status(), "blind")
            self.assertEqual(predict.call_count, 2)
            model.assert_called_once()

    def test_dev_uses_edited_instance_ids_and_requires_final_confirmation(self):
        np.save(self.dev.seed, self.cells)
        r = Review.open(self.dev)
        r.labels[16:, 16:] = 8
        r.save()
        r = Review.open(self.dev)
        self.assertEqual(r.stage, "cells")
        r.advance(self.shape)
        self.assertEqual(r.points[:, 2].tolist(), [4])
        with self.assertRaisesRegex(ValueError, "Finish"):
            reviewed(self.dev, self.shape)
        r.advance(self.shape)
        labels, points = reviewed(self.dev, self.shape)
        self.assertEqual(labels[-1, -1], 8)
        self.assertEqual(points.degree.tolist(), [4])
        np.testing.assert_array_equal(np.load(self.dev.seed), self.cells)

    def test_blind_pass_resumes_without_loading_suggestions_and_survives_edits(self):
        r = Review.open(self.test)  # no seed file available yet
        self.assertIsNone(r.labels)
        self.assertEqual(r.stage, "blind")
        r.points = np.array([[10, 10, 5]], float)
        r.save()
        r = Review.open(self.test)
        np.save(self.test.seed, [[10, 15, 3], [23, 23, 3]])
        r.advance(self.shape)
        np.testing.assert_array_equal(r.points, [[10, 10, 5], [23, 23, 3]])
        r.points[0, 2] = 4
        r.save()
        with self.assertRaises(ValueError):
            reviewed(self.test, self.shape)
        r = Review.open(self.test)
        self.assertEqual(r.stage, "review")
        r.advance(self.shape)
        labels, points = reviewed(self.test, self.shape)
        self.assertIsNone(labels)
        self.assertEqual(points.degree.tolist(), [4, 3])
        np.testing.assert_array_equal(Review.open(self.test).blind, [[10, 10, 5]])

    def test_zero_high_degree_points_is_valid_but_empty_review_is_not(self):
        np.save(self.test.seed, np.empty((0, 3)))
        review = Review.open(self.test)
        review.advance(self.shape)
        self.assertEqual(review.blind.shape, (0, 3))
        for invalid in ([], [[12, 12, 4], [12, 12, 5]], [[32, 8, 3]], [[4, 5, 2]]):
            review.points = np.array(invalid).reshape(-1, 3)
            with self.assertRaises(ValueError):
                review.advance(self.shape)
        self.assertEqual(self.test.status(), "review")
