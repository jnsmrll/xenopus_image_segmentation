"""Synthetic tests for vertex tracking and degree flip-backs. No data needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from exp_stability import dev_videos, prediction_cache
from stability import counts, flip_backs, flip_changes, link, rates, sequences


def seq(text):
    return text.split(",")


def points(*rows):
    return pd.DataFrame(rows, columns=["y", "x", "degree"], dtype=float)


def still(shape=(20, 20)):
    return np.zeros((*shape, 2), dtype=np.float32)


class FlipBackTests(unittest.TestCase):
    def kinds(self, text):
        return [(f["kind"], f["outer"], f["length"]) for f in flip_backs(seq(text))]

    def test_short_reversal_counts_with_its_length(self):
        self.assertEqual(self.kinds("4,3,4"), [("3_4", "4", 1)])
        self.assertEqual(self.kinds("3,4,4,3"), [("3_4", "3", 2)])
        self.assertEqual(self.kinds("4,3,3,3,4"), [("3_4", "4", 3)])

    def test_long_runs_and_one_way_changes_do_not_count(self):
        self.assertEqual(self.kinds("4,3,3,3,3,4"), [])
        self.assertEqual(self.kinds("5+,4,4,3,3"), [])
        self.assertEqual(self.kinds("3,4,5+"), [])

    def test_track_ends_and_single_frames_never_count(self):
        self.assertEqual(self.kinds("4"), [])
        self.assertEqual(self.kinds("3,4"), [])
        self.assertEqual(self.kinds("3,4,4,4,4"), [])  # flip at the start
        self.assertEqual(self.kinds("4,4,4,4,3"), [])  # flip at the end
        self.assertEqual(self.kinds("3,4,4,4,3"), [("3_4", "3", 3)])

    def test_kind_ignores_order_and_separates_high_degrees(self):
        self.assertEqual(self.kinds("4,5+,4"), [("4_5+", "4", 1)])
        self.assertEqual(self.kinds("5+,4,5+"), [("4_5+", "5+", 1)])
        self.assertEqual(self.kinds("3,5+,3"), [("3_5+", "3", 1)])

    def test_alternation_counts_each_run_but_each_change_once(self):
        flips = flip_backs(seq("4,3,4,3,4"))
        self.assertEqual(len(flips), 3)
        self.assertEqual(flip_changes(flips), 4)


class TrackingTests(unittest.TestCase):
    def test_flow_moves_vertices_before_matching(self):
        flow = still()
        flow[..., 0] = 8  # everything moves 8 px to the right
        frames = [points([5, 5, 4]), points([5, 13, 3]), points([5, 13, 4])]
        ids = link(frames, [flow, still()])
        self.assertEqual([i.tolist() for i in ids], [[0], [0], [0]])
        self.assertEqual(sequences(frames, ids), [["4", "3", "4"]])

    def test_without_flow_a_distant_vertex_starts_a_new_track(self):
        frames = [points([5, 5, 4]), points([5, 13, 4])]
        ids = link(frames, [still()])
        self.assertEqual([i.tolist() for i in ids], [[0], [1]])

    def test_matching_is_one_to_one(self):
        frames = [points([5, 5, 3]), points([5, 6, 3], [5, 7, 4])]
        ids = link(frames, [still()])
        self.assertEqual(ids[1].tolist(), [0, 1])

    def test_empty_frames_break_tracks(self):
        frames = [points([5, 5, 3]), points(), points([5, 5, 3])]
        ids = link(frames, [still(), still()])
        self.assertEqual([i.tolist() for i in ids], [[0], [], [1]])

    def test_vertex_on_the_last_pixel_stays_in_bounds(self):
        frames = [points([19.6, 19.6, 3]), points([19, 19, 3])]
        self.assertEqual(link(frames, [still()])[1].tolist(), [0])

    def test_flow_count_must_match(self):
        with self.assertRaises(ValueError):
            link([points(), points()], [])


class CountTests(unittest.TestCase):
    def test_counts_and_pooled_rates(self):
        # Track A: 4,3,4,4 (high blip). Track B: 3,3,3 then lost. Track C: 3,4,3
        # found from frame 1 (low blip). Track D: one frame only.
        frames = [
            points([2, 2, 4], [10, 2, 3]),
            points([2, 2, 3], [10, 2, 3], [2, 15, 3]),
            points([2, 2, 4], [10, 2, 3], [2, 15, 4]),
            points([2, 2, 4], [2, 15, 3], [15, 15, 5]),
        ]
        ids = link(frames, [still()] * 3)
        row = counts(frames, ids)
        self.assertEqual(row["tracks"], 4)
        self.assertEqual(row["vertex_frames"], 11)
        self.assertEqual(row["high_frames"], 5)
        self.assertEqual(row["linkable"], 8)
        self.assertEqual(row["linked"], 7)  # track B ends before the last frame
        self.assertEqual(row["changes"], 4)
        self.assertEqual(row["flipbacks"], 2)
        self.assertEqual(row["flip_changes"], 4)
        self.assertEqual((row["high_blip"], row["low_blip"]), (1, 1))
        self.assertEqual((row["fb_3_4"], row["fb_len1"]), (2, 2))
        pooled = rates(pd.DataFrame([row, row]))
        self.assertAlmostEqual(pooled.linked_fraction[0], 7 / 8)
        self.assertAlmostEqual(pooled.mean_track_length[0], 11 / 4)
        self.assertAlmostEqual(pooled.flipbacks_per_100_high[0], 40)


class CacheTests(unittest.TestCase):
    def test_detector_changes_invalidate_predictions(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            for name in ("segment.py", "temporal.py", "preprocess.py", "evaluate.py"):
                (source / name).touch()
            before = prediction_cache(source)
            self.assertEqual(before, prediction_cache(source))
            (source / "segment.py").write_text("# Ignore background in degree counts")
            self.assertNotEqual(before, prediction_cache(source))


class DevVideoTests(unittest.TestCase):
    def test_runs_only_on_videos_with_dev_frames(self):
        videos = dev_videos()
        self.assertEqual(len(videos), 7)
        self.assertIn("0730_PAK4_E1", videos)  # DEV frames 0, 50 and EVAL frame 99
        for held_out in ("0730_ctrl_E1", "0730_PAK4_E3", "0730_PAK4_E5"):
            self.assertNotIn(held_out, videos)


if __name__ == "__main__":
    unittest.main()
