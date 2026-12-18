"""Scoring checks using synthetic reviews only."""

import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from annotate_gt import DEV, EVAL
from exp_temporal import (
    annotations,
    output_prefix,
    score,
    source_key,
    summaries,
    summarize,
    targets_for,
)
from interior import TARGETS, Review


class InteriorScoringTests(unittest.TestCase):
    def test_opt_in_targets_and_output_names_preserve_original_experiments(self):
        for split, original in [("dev", DEV), ("eval", EVAL)]:
            expected = {vid: list(times) for vid, times in original.items()}
            extended = targets_for(split, True)
            self.assertEqual(targets_for(split, False), expected)
            self.assertEqual(
                sum(map(len, extended.values())), 8 if split == "dev" else 5
            )
            for t in TARGETS:
                self.assertEqual(t.frame in extended.get(t.video, []), t.split == split)
            args = Namespace(
                split=split, window_frames=2, window_seconds=None, include_interior=True
            )
            self.assertEqual(output_prefix(args), f"docs/temporal_{split}_interior_2f")
            args.include_interior = False
            self.assertEqual(output_prefix(args), f"docs/temporal_{split}_2f")

    def test_eval_only_video_needs_no_mask_and_rejects_drafts(self):
        target = TARGETS[-1]
        with (
            TemporaryDirectory() as tmp,
            patch("interior.ROOT", Path(tmp)),
            patch("exp_temporal.tifffile.imread") as read,
        ):
            target.folder.mkdir(parents=True)
            np.save(target.seed, [[12, 12, 4]])
            r = Review.open(target)
            r.advance((32, 32))
            with self.assertRaisesRegex(ValueError, "Finish"):
                annotations(target.video, [target.frame], (32, 32))
            r.advance((32, 32))
            gt = annotations(target.video, [target.frame], (32, 32))
            self.assertIsNone(gt[target.frame][0])
            self.assertEqual(gt[target.frame][1].degree.tolist(), [4])
            read.assert_not_called()

    def test_vertex_only_frame_cannot_influence_any_cell_metric(self):
        mask = np.ones((32, 32), int)
        pts = pd.DataFrame([[10, 10, 4], [23, 23, 5]], columns=["y", "x", "degree"])
        base = score(mask, pts, mask, pts)
        masked = score(None, pts, np.zeros_like(mask), pts.assign(degree=[4, 3]))
        mixed = summarize(pd.DataFrame([base, masked]))
        self.assertEqual((mixed["cell_frames"], mixed["vertex_frames"]), (1, 2))
        self.assertEqual(mixed["f1"], 1)
        self.assertEqual(mixed["count_mae"], 0)
        self.assertEqual(mixed["f1_5+"], 2 / 3)
        self.assertNotIn("f1", summarize(pd.DataFrame([masked])))
        rows = []
        for vid, t, row in [("0730_ctrl_E1", 0, base), ("0730_ctrl_E1", 60, masked)]:
            rows.append({"variant": "temporal"} | source_key(vid, t, True) | row)
        by_source = summaries(pd.DataFrame(rows)).set_index("source")
        self.assertEqual(by_source.loc["manual_masks", "tp_5+"], 1)
        self.assertEqual(by_source.loc["blind_first", "fn_5+"], 1)
        self.assertEqual(by_source.loc["blind_first", "fp_3"], 1)
        self.assertTrue(np.isnan(by_source.loc["blind_first", "f1"]))
        self.assertEqual(
            source_key("0726_ctrl_E4", 5, True)["source"], "cellpose_assisted"
        )
        self.assertNotIn(
            "source", summaries(pd.DataFrame([base | {"variant": "temporal"}]))
        )
