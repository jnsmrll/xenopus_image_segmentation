"""Synthetic checks for the DEV-only geometry experiment."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from exp_junction_geometry import compare, inputs, pool, variants, windows
from junction_geometry import (
    MergeRule,
    contacts,
    fragments,
    geometry_vertices,
    membrane_profile,
    should_join,
)
from temporal import VERTEX_COLUMNS, segment_windows


def grid(distance):
    y, x = np.indices((64, 64))
    # The top and bottom divisions are displaced along a common horizontal edge.
    return np.where(y < 32, 1 + (x >= 28), 3 + (x >= 28 + distance))


def table(*rows):
    return pd.DataFrame(rows, columns=VERTEX_COLUMNS, dtype=float)


class GeometryTests(unittest.TestCase):
    def test_contacts_ignore_gaps_and_use_pixel_centers(self):
        labels = grid(0)
        p, cells = contacts(labels)
        np.testing.assert_allclose(p, [[31.5, 27.5]])
        self.assertEqual(cells, [{1, 2, 3, 4}])
        labels[labels == 4] = 0
        self.assertEqual(contacts(labels)[1], [{1, 2, 3}])
        labels[labels == 3] = 0
        empty = geometry_vertices(labels, np.zeros_like(labels, dtype=float))
        self.assertTrue(empty.empty)
        self.assertEqual(list(empty), VERTEX_COLUMNS)

    def test_merge_only_neighbors_and_preserve_masks(self):
        for distance, expected in [(3, [4]), (20, [3, 3])]:
            labels = grid(distance)
            old = labels.copy()
            points = geometry_vertices(labels, np.zeros(labels.shape))
            self.assertEqual(points.degree.tolist(), expected)
            np.testing.assert_array_equal(labels, old)

    def test_border_clipping_and_internal_fragments(self):
        labels = grid(0)
        labels[:2, :2] = 7
        labels[45:47, 45:47] = 8
        self.assertEqual(fragments(labels), {8})
        self.assertFalse(fragments(np.zeros_like(labels)))

    def test_profile_width_and_direction(self):
        a, b = np.array([20, 20]), np.array([20, 30])
        image = np.zeros((48, 48))
        image[20] = 0.4
        peak, thin = membrane_profile(image, a, b)
        self.assertAlmostEqual(peak, 0.4)
        image[19:22] = 0.4
        _, broad = membrane_profile(image, b, a)
        self.assertAlmostEqual(broad, 3 * thin)
        np.testing.assert_allclose(membrane_profile(image, a, b), [peak, broad])

    @patch("junction_geometry.tip_fraction", return_value=0.22)
    def test_merge_weak_broad_edge_but_keep_sharp_or_bright_edge(self, _):
        a, b = np.array([20, 20]), np.array([20, 30])
        image = np.zeros((48, 48))

        def join(degree):
            return should_join(None, image, a, b, {1, 4}, degree, MergeRule())

        image[20] = 0.4
        self.assertFalse(join(4))
        image[19:22] = 0.4
        self.assertTrue(join(4))
        self.assertFalse(join(5))
        image[19:22] = 1
        self.assertFalse(join(4))

    @patch("junction_geometry.tip_fraction", return_value=0.35)
    def test_guard_only_rejects_broad_tips_in_near_range(self, _):
        a, b = np.array([20, 20]), np.array([20, 27])
        self.assertTrue(should_join(None, None, a, b, {1, 4}, 4, MergeRule()))
        guard = MergeRule(guard_broad_tips=True)
        self.assertFalse(should_join(None, None, a, b, {1, 4}, 4, guard))
        self.assertTrue(should_join(None, None, a, b - [0, 2], {1, 4}, 4, guard))


class StudyTests(unittest.TestCase):
    def test_preserve_original_temporal_reference_at_ends_and_inside(self):
        class Model:
            def eval(self, image, normalize):
                return grid(4), None, None

        stack = np.random.default_rng(40).uniform(size=(5, 64, 64))
        model = Model()
        for t, _, methods, _ in segment_windows(stack, model, [2], [0, 2, 4]):
            baseline = methods["temporal_cells"][1]
            result, _ = variants(*inputs(stack, t, model))
            pd.testing.assert_frame_equal(result["reference"], baseline)

    def test_score_partial_frames_and_paired_detections(self):
        truth = table((12, 12, 4), (40, 40, 5))
        methods = {"reference": table((12, 12, 4)), "new": table((40, 40, 4))}
        scores = pool(pd.DataFrame(compare(truth, methods, complete=False)))
        new = scores.set_index("method").loc["new"]
        self.assertEqual((new.gained, new.lost, new["5+_to_4"]), (1, 1, 1))
        self.assertEqual(new.frames_3, 0)
        self.assertNotIn("recall_3", scores)

    def test_do_not_track_across_gaps_or_use_eval_neighbors(self):
        groups = windows([0, 6, 18], 22, [11, 21])
        self.assertEqual(
            [list(g) for g in groups], [list(range(9)), list(range(14, 19))]
        )
        with self.assertRaises(ValueError):
            windows([11], 20, [12])
