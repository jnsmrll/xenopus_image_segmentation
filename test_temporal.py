"""Synthetic regression tests. No microscopy data or model weights required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from annotate_gt import DEV, EVAL, TARGETS
from evaluate import checked_vertices
from exp_temporal import clip_pairs, frame_change, matched_iou, score, summarize
from temporal import (
    VERTEX_COLUMNS,
    align,
    cell_cores,
    consensus,
    neighbors,
    refine,
    segment_sequence,
    segment_windows,
    vertex_votes,
    vertices,
    window_radius,
)


class DevelopmentSetTests(unittest.TestCase):
    def test_full_frame_dev_and_eval_are_disjoint(self):
        self.assertEqual(
            DEV,
            {"0730_PAK4_E1": [0, 50], "0726_ctrl_E4": [0, 9], "0726_PAK4_E3": [0, 7]},
        )
        self.assertEqual(EVAL, {"0730_PAK4_E1": [99], "0730_ctrl_E1": [0, 119]})
        for vid, frames in TARGETS.items():
            self.assertCountEqual(DEV.get(vid, []) + EVAL.get(vid, []), frames)

    def test_short_clips_count_each_pair_once_without_bridging_gaps(self):
        self.assertEqual(clip_pairs([0, 7], 8), {(i, i + 1) for i in range(7)})
        self.assertEqual(len(clip_pairs([0, 9], 10)), 8)
        self.assertNotIn((4, 5), clip_pairs([0, 9], 10))
        self.assertNotIn((4, 48), clip_pairs([0, 50], 100))

    def test_only_reviewed_frames_supply_vertex_truth(self):
        with TemporaryDirectory() as folder, patch("builtins.print"):
            path = Path(folder) / "video_vertices.csv"
            points = pd.DataFrame(
                [[0, 8.0, 8.0, 3]], columns=["frame", *VERTEX_COLUMNS]
            )
            points.to_csv(path.with_name("video_vertices_auto.csv"), index=False)
            self.assertEqual(checked_vertices(path, [0, 7], allow_missing=True), {})
            points.to_csv(path, index=False)
            self.assertEqual(
                list(checked_vertices(path, [0, 7], allow_missing=True)), [0]
            )
            with self.assertRaisesRegex(ValueError, "frame 7"):
                checked_vertices(path, [0, 7])

    def test_missing_vertices_exclude_only_the_vertex_metrics(self):
        gt = np.ones((16, 16), int)
        truth = pd.DataFrame([[8.0, 8.0, 3]], columns=VERTEX_COLUMNS)
        checked = score(gt, truth, gt, truth)
        unchecked = score(gt, None, np.zeros_like(gt), pd.concat([truth, truth]))
        self.assertEqual(unchecked["pred_vertices"], 2)
        self.assertTrue(np.isnan(unchecked["gt_vertices"]))
        summary = summarize(pd.DataFrame([checked, unchecked]))
        self.assertEqual((summary["cell_frames"], summary["vertex_frames"]), (2, 1))
        self.assertEqual(summary["gt_cells"], 2)
        self.assertAlmostEqual(summary["f1"], 2 / 3)
        self.assertEqual(summary["pred_vertices"], 1)
        self.assertEqual(summary["v_count_mae"], 0)
        self.assertEqual(summary["v_f1"], 1)
        self.assertEqual(summary["f1_3"], 1)
        self.assertEqual(summarize(pd.DataFrame([unchecked]))["vertex_frames"], 0)


class TemporalTests(unittest.TestCase):
    def test_seconds_respect_each_videos_frame_interval(self):
        interval = 36.5400390625
        self.assertEqual(window_radius(interval, seconds=30), 0)
        self.assertEqual(window_radius(interval, seconds=2 * interval), 2)
        self.assertEqual(window_radius(interval, seconds=74), 2)
        self.assertEqual(window_radius(10.0, seconds=30), 3)
        self.assertEqual(window_radius(None, frames=2), 2)
        for bad in (0, None, np.nan):
            with self.assertRaises(ValueError):
                window_radius(bad, seconds=30)
        with self.assertRaises(ValueError):
            window_radius(interval, frames=-1)
        with self.assertRaises(ValueError):
            window_radius(interval, seconds=-0.1)

    def test_video_ends_never_wrap_or_repeat(self):
        self.assertEqual(neighbors(0, 6), (1, 2))
        self.assertEqual(neighbors(3, 6), (2, 4))
        self.assertEqual(neighbors(5, 6), (3, 4))
        self.assertEqual(neighbors(0, 2), ())
        self.assertEqual(neighbors(0, 1), ())
        self.assertEqual(neighbors(0, 6, 1), (1,))
        self.assertEqual(neighbors(3, 6, 2), (1, 2, 4, 5))
        self.assertEqual(neighbors(5, 6, 3), (2, 3, 4))
        self.assertEqual(neighbors(3, 6, 0), ())
        self.assertEqual(neighbors(1, 3, 5), (0, 2))

    def test_boundary_refinement_keeps_cellpose_ids_and_background(self):
        labels = np.zeros((32, 32), np.uint16)
        labels[:, 1:16] = 7
        labels[:, 16:31] = 2
        labels[3, 4] = 9
        image = np.zeros_like(labels, dtype=float)
        image[:, 14] = 1
        cores = cell_cores(labels)
        result = refine(image, labels, cores)
        np.testing.assert_array_equal(np.unique(labels), np.unique(result))
        np.testing.assert_array_equal(result[cores > 0], labels[cores > 0])
        np.testing.assert_array_equal(result == 0, labels == 0)
        self.assertTrue((labels != result).any())

    def test_flow_maps_target_to_neighbor_and_preserves_unseen_pixels(self):
        image = np.full((32, 40), 3.0)
        other = np.zeros_like(image)
        other[8, 22] = 1
        flow = np.full((*image.shape, 2), (7, -2), dtype=np.float32)
        result = align(image, other, flow)
        self.assertEqual(result[10, 15], 1)
        self.assertEqual(result[10, 38], 3)
        targets = pd.DataFrame(
            [[10, 15, 3], [10, 18, 3], [10, 35, 3]], columns=VERTEX_COLUMNS
        )
        support = pd.DataFrame([[8, 22, 4]], columns=VERTEX_COLUMNS)
        # A single neighbor cannot support two nearby detections.
        np.testing.assert_array_equal(vertex_votes(targets, support, flow), [4, 0, -1])

    def test_two_misses_remove_and_two_matching_degrees_override(self):
        points = pd.DataFrame([[y, 5, 3] for y in range(5, 10)], columns=VERTEX_COLUMNS)
        result = consensus(
            points, np.array([0, 3, 4, -1, 4]), np.array([0, 4, 4, 0, 0])
        )
        self.assertEqual(result.y.tolist(), [6, 7, 8, 9])
        self.assertEqual(result.degree.tolist(), [3, 4, 3, 3])
        self.assertTrue((points.degree == 3).all())

    def test_majority_counts_the_target_and_skips_out_of_view_neighbors(self):
        points = pd.DataFrame([[y, 8, 3] for y in range(5, 9)], columns=VERTEX_COLUMNS)
        votes = np.array([[0, 0, 4, 4], [0, 0, 4, 4], [0, 3, 4, -1], [4, -1, 3, -1]])
        result = consensus(points, *votes)
        self.assertEqual(result.y.tolist(), [6, 7, 8])
        self.assertEqual(result.degree.tolist(), [3, 4, 4])
        pd.testing.assert_frame_equal(consensus(points, votes[0]), points)

    def test_multiple_radii_share_inference_and_limit_the_median_to_the_window(self):
        stack = np.arange(5 * 32 * 32).reshape(5, 32, 32)
        model = Mock()
        one = np.ones((32, 32), np.uint16)
        two = one.copy()
        two[:, 16:] = 2
        model.eval.side_effect = [
            (labels, None, None) for labels in (one, two, two, one, one)
        ]
        with patch("temporal.motion", return_value=np.zeros((32, 32, 2), np.float32)):
            results = list(segment_windows(stack, model, [0, 1, 2]))
        self.assertEqual(model.eval.call_count, 5)
        self.assertEqual(len(results), 15)
        self.assertEqual([r[3]["median_cells"] for r in results[:3]], [1, 1.5, 2])
        for t, radius, variants, counts in results:
            self.assertEqual(counts["first_frame"], max(0, t - radius))
            self.assertEqual(counts["last_frame"], min(4, t + radius))
            self.assertEqual(len(variants["temporal"][1]), counts["vertices"])
            self.assertEqual(counts["unassigned_px"], 0)
            if radius == 0:
                np.testing.assert_array_equal(
                    variants["spatial"][0], variants["temporal"][0]
                )

    def test_sequence_infers_once_per_frame_and_handles_no_vertices(self):
        stack = np.arange(5 * 32 * 32).reshape(5, 32, 32)
        model = Mock()
        model.eval.return_value = np.ones((32, 32), np.uint16), None, None
        with patch("temporal.motion", return_value=np.zeros((32, 32, 2), np.float32)):
            result = list(segment_sequence(stack, model))
        self.assertEqual(model.eval.call_count, len(stack))
        for index, variants in result:
            labels, points = variants["temporal"]
            self.assertTrue(points.empty)
            self.assertEqual(points.columns.tolist(), VERTEX_COLUMNS)
            self.assertTrue((labels == 1).all())

    def test_matching_ignores_ids_and_excludes_exactly_half(self):
        gt = np.array([[1, 1, 2, 2]])
        pred = np.array([[8, 0, 5, 5]])
        self.assertEqual(matched_iou(gt, pred), 1.0)

    def test_empty_predictions_are_misses(self):
        gt = np.ones((16, 16), int)
        empty = np.zeros_like(gt)
        truth = pd.DataFrame([[8.0, 8.0, 3]], columns=VERTEX_COLUMNS)
        scores = score(gt, truth, empty, vertices(empty))
        self.assertEqual(scores["v_fn"], 1)
        self.assertEqual(scores["fn"], 1)
        summary = summarize(pd.DataFrame([scores]))
        self.assertEqual(summary["f1"], 0)
        self.assertEqual(summary["v_f1"], 0)
        self.assertTrue(np.isnan(summary["v_degree_agree"]))

    def test_consistency_measures_motion_in_the_common_field_only(self):
        labels = np.ones((20, 40), int)
        labels[:, 12:] = 2
        moved = np.roll(labels, 8, axis=1) + 5
        before = pd.DataFrame([[7, 12, 3], [9, 34, 4]], columns=VERTEX_COLUMNS)
        after = pd.DataFrame([[7, 20, 3]], columns=VERTEX_COLUMNS)
        flow = np.full((*labels.shape, 2), (8, 0), dtype=np.float32)
        result = frame_change((labels, before), (moved, after), flow)
        self.assertEqual(result["vertex_count_change"], -1)
        self.assertEqual(result["vertex_repeat"], 1.0)
        self.assertEqual(result["aligned_iou"], 1.0)

    def test_pooled_metrics_weight_matches_and_keep_absolute_count_error(self):
        df = pd.DataFrame(
            {
                "gt_cells": [1, 4],
                "pred_cells": [2, 3],
                "tp": [1, 3],
                "gt_vertices": [1, 4],
                "pred_vertices": [2, 3],
                "v_tp": [1, 3],
                "matched_iou": [1.0, 0.8],
                "v_degree_agree": [0.0, 1.0],
            }
        )
        for degree in ("3", "4", "5+"):
            for key in ("gt", "pred", "correct"):
                df[f"{key}_{degree}"] = 0
        scores = summarize(df)
        self.assertEqual(scores["v_count_mae"], 1)
        self.assertEqual(scores["v_f1"], 0.8)
        self.assertAlmostEqual(scores["matched_iou"], 0.85)
        self.assertEqual(scores["v_degree_agree"], 0.75)


if __name__ == "__main__":
    unittest.main()
