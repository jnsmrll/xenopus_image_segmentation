"""Measure recall and false alarms of a fixed junction filter on DEV or challenge."""

import argparse
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from cellpose import models

from evaluate import match_vertices
from exp_four_plus import plan
from exp_four_plus_errors import detected
from exp_junction_geometry import WINDOW, compare, inputs, pool, track, windows
from exp_temporal import annotations, targets_for
from interior import reviewed
from junction_geometry import MergeRule, geometry_vertices, junctions
from junction_precision import filter_junctions, fourth_arm, points, support
from load_frames import load_stack, match_videos
from preprocess import normalize_frame
from temporal import MODEL, cell_cores, motion, neighbors, refine, vertices

METHODS = ("reference", "geometry", "guarded", "checked")


def false_alarms(truth, prediction):
    high = prediction[prediction.degree >= 4]
    _, matched = match_vertices(truth[truth.degree >= 4], high)
    keep = np.ones(len(high), dtype=bool)
    keep[matched] = False
    return high.iloc[keep]


def compare_errors(truth, reference, candidate):
    """Pair residual errors by distance after each method's usual GT assignment."""
    before = false_alarms(truth, reference)
    after = false_alarms(truth, candidate)
    shared, _ = match_vertices(before, after)
    return {
        "shared_fp": len(shared),
        "new_fp": len(after) - len(shared),
        "removed_fp": len(before) - len(shared),
    }


def predict_interval(stack, times, model, checks):
    @lru_cache(maxsize=2 * WINDOW + 1)
    def prepare(t):
        raw, image = inputs(stack, t, model)
        labels = refine(image, raw, cell_cores(raw, band=8))
        groups = list(junctions(labels, image))
        return raw, image, labels, groups, points(groups)

    # Normalize NumPy indices so the cache shares target and neighbor calls.
    for t in map(int, times):
        raw, image, labels, groups, geometry = prepare(t)
        frame = normalize_frame(stack[t])
        nearby = {
            s - t: (prepare(s)[-1], motion(frame, normalize_frame(stack[s])))
            for s in neighbors(t, len(stack), WINDOW)
        }
        votes = support(geometry, nearby)
        signals = [
            fourth_arm(labels, image, group.point)
            for group in groups
            if group.point[2] >= 4
        ]
        args = groups, signals, votes
        result = {
            "reference": vertices(refine(image, raw, cell_cores(raw))),
            "geometry": geometry,
            "guarded": geometry_vertices(
                labels, image, MergeRule(guard_broad_tips=True)
            ),
            "checked": filter_junctions(*args),
        }
        if t in checks:
            # A stricter DEV diagnostic for proposals absent from the reference.
            high = geometry[geometry.degree >= 4]
            additions = np.flatnonzero(~detected(high, result["reference"]))
            result.update(
                unanimous_additions=filter_junctions(*args, unanimous=set(additions)),
                no_fragment_check=filter_junctions(*args, fragments=False),
                no_signal_check=filter_junctions(*args, floor=None),
                no_temporal_check=filter_junctions(*args, temporal=False),
                one_neighbor_each_side=filter_junctions(
                    groups, signals, {k: v for k, v in votes.items() if abs(k) == 1}
                ),
                floor_025=filter_junctions(*args, floor=0.025),
                floor_100=filter_junctions(*args, floor=0.1),
            )
        yield t, result


def run(batch, model, *, stability=False):
    excluded = targets_for("eval", True)
    rows, tracks = [], []
    for video, tasks in plan(batch).items():
        stack, _ = load_stack(match_videos(video))
        shape = stack.shape[1:]
        full = [t for t, target in tasks.items() if target is None]
        gt = annotations(video, full, shape) if full else {}
        # Each voting neighbor has its own intensity window.
        intervals = windows(
            tasks,
            len(stack),
            excluded.get(video, []),
            5 if stability else 0,
            context=2 * WINDOW,
        )
        for times in intervals:
            print(batch, video, times, flush=True)
            predictions = dict(
                predict_interval(stack, times, model, tasks if batch == "dev" else ())
            )
            for t in times:
                if t not in tasks:
                    continue
                target = tasks[t]
                if target is not None:
                    gt[t] = reviewed(target, shape, four_plus=True)
                truth = gt[t][1]
                methods = predictions[t]
                for row in compare(truth, methods, complete=target is None):
                    errors = compare_errors(
                        truth, methods["reference"], methods[row["method"]]
                    )
                    rows.append({"video": video, "frame": t, **row, **errors})
            if stability:
                tracks.extend(
                    {"video": video, **row}
                    for row in track(stack, times, predictions, METHODS)
                )
    return pd.DataFrame(rows), pd.DataFrame(tracks)


def summarize(frames):
    totals = frames.groupby("method").sum(numeric_only=True, min_count=1)
    extra = totals[["shared_fp", "new_fp", "removed_fp"]].copy()
    for degree in ("4", "5+"):
        extra[f"fp_{degree}"] = (
            totals[f"pred_{degree}"] - totals[f"{degree}_to_{degree}"]
        )
    if "gt_3" in totals:
        extra["gt_3"] = totals.gt_3
        extra["correct_3"] = totals.correct_3
        extra["fp_3"] = totals.pred_3 - totals.correct_3
    return pool(frames).join(extra, on="method")


def save(batch, frames, tracks, out=Path("results/junction_precision")):
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(frames)
    summary.to_csv(out / f"{batch}.csv", index=False, float_format="%.8g")
    frames[frames.method.isin(METHODS)].to_csv(
        out / f"{batch}_frames.csv", index=False, float_format="%.8g"
    )
    print(summary.round(4).to_string(index=False))
    if not tracks.empty:
        from stability import rates

        tracks.to_csv(out / "windows.csv", index=False)
        totals = (
            tracks.drop(columns=["start", "end", "video"])
            .groupby("method")
            .sum()
            .reset_index()
        )
        stability = rates(totals)
        stability.to_csv(out / "stability.csv", index=False, float_format="%.8g")
        print(stability.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=("dev", "challenge"), default="dev")
    parser.add_argument(
        "--stability",
        action="store_true",
        help="Also track DEV using stability.py from PR #11",
    )
    args = parser.parse_args()
    if args.stability:
        if args.batch != "dev":
            parser.error("Use --stability only on DEV")
        if find_spec("stability") is None:
            parser.error("See docs/junction_precision.md for stability.py from PR #11")
    model = models.CellposeModel(gpu=True, pretrained_model=MODEL)
    save(args.batch, *run(args.batch, model, stability=args.stability))
