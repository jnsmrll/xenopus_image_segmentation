"""Diagnose 4+ misses on DEV with the same ±2-frame masks and fixed match radius."""

from pathlib import Path

import numpy as np
import pandas as pd
from cellpose import models
from scipy.spatial.distance import cdist

from evaluate import VERTEX_MATCH_RADIUS, match_vertices
from exp_four_plus import counts, plan, summarize
from exp_temporal import annotations
from interior import reviewed
from load_frames import load_stack, match_videos
from segment import find_vertices
from temporal import MODEL, VERTEX_COLUMNS, segment_windows


def detected(high, points):
    """One flag per 4+ annotation, in the same order for every comparison."""
    rows, _ = match_vertices(high, points[points.degree >= 4])
    hit = np.zeros(len(high), dtype=bool)
    hit[rows] = True
    return hit


def diagnose(truth, variants, *, complete):
    labels, reference = variants["temporal_cells"]
    high = truth[truth.degree >= 4]
    hit = detected(high, reference)
    missed = high.loc[~hit, ["y", "x"]]
    triples = reference.loc[reference.degree == 3, ["y", "x"]]
    nearby = (cdist(missed, triples) <= VERTEX_MATCH_RADIUS).sum(axis=1)
    errors = {
        "misses": (~hit).sum(),
        "misses_near_3": (nearby >= 1).sum(),
        "misses_near_two_3s": (nearby >= 2).sum(),
    }
    for name in ("cellpose", "spatial", "temporal"):
        other = detected(high, variants[name][1])
        errors[f"gain_vs_{name}"] = (hit & ~other).sum()
        errors[f"loss_vs_{name}"] = (~hit & other).sum()

    # Change only the spatial dilation radius used to merge vertex candidates.
    radii = []
    for radius in (2, 3, 4):
        points = find_vertices(labels, merge_radius=radius).reindex(
            columns=VERTEX_COLUMNS
        )
        if radius == 3:
            pd.testing.assert_frame_equal(points, reference)
        found = detected(high, points)
        radii.append(
            {
                "merge_px": radius,
                "gain_vs_3px": (found & ~hit).sum(),
                "loss_vs_3px": (~found & hit).sum(),
                **counts(truth, points, complete=complete),
            }
        )
    return errors, radii


def run(jobs, model):
    errors, radii = [], []
    for video, tasks in jobs.items():
        print(video, sorted(tasks), flush=True)
        stack, _ = load_stack(match_videos(video))
        shape = stack.shape[1:]
        full = [t for t, target in tasks.items() if target is None]
        gt = annotations(video, full, shape) if full else {}
        for t, _, variants, _ in segment_windows(stack, model, [2], sorted(tasks)):
            target = tasks[t]
            complete = target is None
            if not complete:
                gt[t] = reviewed(target, shape, four_plus=True)
            row, sweep = diagnose(gt[t][1], variants, complete=complete)
            key = {"video": video, "frame": t}
            errors.append(key | row)
            radii.extend(key | r for r in sweep)
    return pd.DataFrame(errors), pd.DataFrame(radii)


if __name__ == "__main__":
    jobs = plan("dev")
    errors, radii = run(jobs, models.CellposeModel(gpu=True, pretrained_model=MODEL))
    summary = pd.DataFrame(
        [
            {"merge_px": radius, **summarize(group)}
            for radius, group in radii.groupby("merge_px")
        ]
    )
    out = Path("results/four_plus")
    out.mkdir(parents=True, exist_ok=True)
    errors.to_csv(out / "errors.csv", index=False)
    radii.to_csv(out / "radius_frames.csv", index=False)
    summary.to_csv(out / "radius.csv", index=False)
    print(errors.drop(columns=["video", "frame"]).sum())
    print(summary.round(4).to_string(index=False))
