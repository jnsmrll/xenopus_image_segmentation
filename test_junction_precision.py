"""Synthetic checks for false-alarm filtering and paired comparisons."""

import unittest
from unittest.mock import patch

import numpy as np

from exp_junction_geometry import windows
from exp_junction_precision import compare_errors, predict_interval
from junction_geometry import Junction, junctions
from junction_precision import filter_junctions, fourth_arm, points, support, supported
from test_junction_geometry import grid, table


class EvidenceTests(unittest.TestCase):
    def test_signal_requires_four_visible_boundaries(self):
        labels = grid(0)
        center = (31.5, 27.5, 4)
        image = np.zeros(labels.shape)
        image[31:33, :] = 1
        image[:32, 27:29] = 1
        self.assertAlmostEqual(fourth_arm(labels, image, center), 0)
        image[32:, 27:29] = 1
        self.assertGreater(fourth_arm(labels, image, center), 0.9)
        labels[labels == 1] = 0
        self.assertEqual(fourth_arm(labels, image, center), 0)

    def test_rejecting_a_merge_restores_only_actual_triples(self):
        image = np.ones((64, 64))
        groups = list(junctions(grid(4), image))
        self.assertEqual(points(groups).degree.tolist(), [4])
        out = filter_junctions(groups, [0.01], {})
        np.testing.assert_allclose(out, [[31.5, 27.5, 3], [31.5, 31.5, 3]])
        direct = list(junctions(grid(0), image))
        self.assertTrue(filter_junctions(direct, [0], {}).empty)

    def test_only_high_proposals_consume_votes(self):
        groups = [
            Junction((12, 10, 3), (), False, False),
            Junction((25, 10, 4), (), True, False),
            Junction((40, 10, 5), (), False, True),
        ]
        votes = {-1: np.array([4, 4]), 1: np.array([4, 5])}
        out = filter_junctions(groups, [1, 1], votes)
        self.assertEqual(out.degree.tolist(), [3, 5])
        self.assertTrue(filter_junctions([], [], {}).empty)

    def test_one_to_one_motion_support_among_high_vertices(self):
        current = table((20, 16, 3), (20, 10, 4), (20, 13, 5))
        other = table((20, 20, 3), (20, 21, 4))
        flow = np.zeros((64, 64, 2))
        flow[:, :, 0] = 10
        votes = support(current, {1: (other, flow)})
        np.testing.assert_array_equal(votes[1], [4, 0])

    def test_time_boundaries_and_out_of_view(self):
        self.assertFalse(supported({-1: 0, 1: 0}, broad=False))
        self.assertTrue(supported({-1: -1, 1: 0}, broad=False))
        self.assertTrue(supported({-1: 4, 1: 0}, broad=False))
        self.assertFalse(supported({-1: 4, 1: 0}, broad=True))
        self.assertTrue(supported({-1: -1, 1: 4, 2: 5}, broad=True))
        self.assertFalse(supported({}, broad=True))

    @patch("exp_junction_precision.inputs")
    def test_cached_neighbors_and_stricter_dev_checks(self, inputs):
        stack = np.random.default_rng(42).uniform(size=(7, 64, 64))
        inputs.return_value = grid(0), np.ones((64, 64))
        predictions = dict(predict_interval(stack, np.arange(2, 5), None, {3}))
        self.assertEqual(
            sorted(call.args[1] for call in inputs.call_args_list), list(range(7))
        )
        self.assertEqual(predictions[3]["checked"].degree.tolist(), [4])
        self.assertIn("unanimous_additions", predictions[3])
        self.assertNotIn("unanimous_additions", predictions[4])

    def test_neighbor_intensity_window_cannot_reach_eval(self):
        with self.assertRaises(ValueError):
            windows([5], 20, [9], radius=0, context=4)
        intervals = windows([5], 20, [10], radius=5, context=4)
        self.assertEqual(list(intervals[0]), list(range(6)))

    def test_unchanged_count_can_hide_new_false_positives(self):
        truth = table((15, 15, 4))
        a = table((15, 15, 5), (20, 20, 4), (35, 35, 4))
        b = table((15, 15, 4), (21, 20, 5), (55, 55, 4))
        self.assertEqual(
            compare_errors(truth, a, b), dict(shared_fp=1, new_fp=1, removed_fp=1)
        )
