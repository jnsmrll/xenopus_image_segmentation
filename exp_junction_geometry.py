"""DEV experiment for 4+ detection. EVAL is unavailable from this entry point."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from cellpose import models

from annotate_gt import DEV
from exp_four_plus import counts, plan, summarize
from exp_four_plus_errors import detected
from exp_temporal import annotations, score_cells, targets_for
from interior import reviewed
from junction_geometry import MergeRule, geometry_vertices
from load_frames import load_stack, match_videos
from preprocess import normalize_frame
from temporal import (
    CURRENT_WEIGHT,
    MODEL,
    align,
    cell_cores,
    motion,
    neighbors,
    predict,
    refine,
    vertices,
)

WINDOW = 2
CANDIDATES = {
    "geometry": MergeRule(),
    "guarded": MergeRule(guard_broad_tips=True),
}


def inputs(stack, t, model):
    """Only the target requires inference. Neighbors contribute aligned intensities."""
    target = predict(stack[t], model)
    aligned = []
    for s in neighbors(t, len(stack), WINDOW):
        other = normalize_frame(stack[s])
        aligned.append(align(target.image, other, motion(target.image, other)))
    image = (CURRENT_WEIGHT * target.image + sum(aligned)) / (
        CURRENT_WEIGHT + len(aligned)
    )
    return target.labels, image


def variants(labels, image, *, ablations=True):
    base = refine(image, labels, cell_cores(labels))
    wide = refine(image, labels, cell_cores(labels, band=8))
    results = {"reference": vertices(base)}
    if ablations:
        results["band8"] = vertices(wide)
        results["contacts_only"] = geometry_vertices(wide, image, MergeRule(reach=0))
    for method, rule in CANDIDATES.items():
        results[method] = geometry_vertices(wide, image, rule)
    return results, {2: base, 8: wide}


def sensitivity(labels, image):
    """One parameter at a time around the recall-oriented setting."""
    settings = {
        "close": (7.0, 7.5),
        "reach": (12, 14, 16),
        "min_width": (2.0, 3.0),
        "max_peak": (0.4, 0.6),
    }
    return {
        f"{key}={value}": geometry_vertices(labels, image, MergeRule(**{key: value}))
        for key, values in settings.items()
        for value in values
    }


def compare(truth, predictions, *, complete):
    high = truth[truth.degree >= 4]
    reference = detected(high, predictions["reference"])
    for name, points in predictions.items():
        hit = detected(high, points)
        yield {
            "method": name,
            "gained": (hit & ~reference).sum(),
            "lost": (~hit & reference).sum(),
            **counts(truth, points, complete=complete),
        }


def pool(frames):
    return pd.DataFrame(
        [
            {
                "method": name,
                "gained": group.gained.sum(),
                "lost": group.lost.sum(),
                **summarize(group),
            }
            for name, group in frames.groupby("method", sort=False)
        ]
    )


def windows(times, length, excluded, radius=5, *, context=WINDOW):
    """Contiguous neighborhoods. Never link across a gap or use an EVAL neighbor."""
    selected = sorted(
        {
            s
            for t in times
            for s in range(max(0, t - radius), min(t + radius + 1, length))
            if all(abs(s - e) > context for e in excluded)
        }
    )
    if not set(times).issubset(selected):
        raise ValueError("A target's inference window overlaps EVAL")
    return np.split(selected, np.flatnonzero(np.diff(selected) > 1) + 1)


def track(stack, times, predictions, methods=("reference", *CANDIDATES)):
    # Optional dependency from the independent stability PR. See the report.
    from stability import counts as track_counts, link

    images = [normalize_frame(stack[t]) for t in times]
    flows = [motion(a, b) for a, b in zip(images, images[1:])]
    for name in methods:
        points = [predictions[t][name] for t in times]
        yield {
            "method": name,
            "start": times[0],
            "end": times[-1],
            **track_counts(points, link(points, flows)),
        }


def run(batch, model, *, stability=False):
    jobs = plan(batch)
    excluded = targets_for("eval", True)
    rows, tracks, masks = [], [], []
    for video, tasks in jobs.items():
        stack, _ = load_stack(match_videos(video))
        shape = stack.shape[1:]
        full = [t for t, target in tasks.items() if target is None]
        gt = annotations(video, full, shape) if full else {}
        intervals = windows(
            tasks, len(stack), excluded.get(video, []), 5 if stability else 0
        )
        for times in intervals:
            predictions = {}
            for t in times:
                print(batch, video, t, flush=True)
                labels, image = inputs(stack, int(t), model)
                predictions[t], refined = variants(labels, image, ablations=t in tasks)
                if t not in tasks:
                    continue
                target = tasks[t]
                if target is not None:
                    gt[t] = reviewed(target, shape, four_plus=True)
                if batch == "dev" and t in DEV.get(video, []):
                    for band, mask in refined.items():
                        masks.append(
                            {
                                "video": video,
                                "frame": t,
                                "band": band,
                                **score_cells(gt[t][0], mask),
                            }
                        )
                scored = predictions[t]
                if batch == "dev":
                    scored = scored | sensitivity(refined[8], image)
                key = {
                    "video": video,
                    "frame": t,
                    "coverage": "all" if target is None else "4+",
                }
                for row in compare(gt[t][1], scored, complete=target is None):
                    rows.append(key | row)
            if stability:
                tracks.extend(
                    {"video": video} | row for row in track(stack, times, predictions)
                )
    return pd.DataFrame(rows), pd.DataFrame(tracks), pd.DataFrame(masks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=("dev", "challenge"), default="dev")
    parser.add_argument(
        "--stability",
        action="store_true",
        help="Also score short DEV tracks using stability.py from PR #11",
    )
    args = parser.parse_args()
    if args.stability:
        if args.batch != "dev":
            parser.error("Use --stability only on DEV")
        try:
            from stability import rates
        except ModuleNotFoundError:
            parser.error(
                "--stability requires stability.py from PR #11. See docs/junction_geometry.md"
            )

    frames, tracks, masks = run(
        args.batch,
        models.CellposeModel(gpu=True, pretrained_model=MODEL),
        stability=args.stability,
    )
    out = Path("results/junction_geometry")
    out.mkdir(parents=True, exist_ok=True)
    if args.batch == "dev":
        checks = frames.method.str.contains("=")
        pool(frames[checks]).to_csv(out / "sensitivity.csv", index=False)
        frames = frames[~checks]
        masks.to_csv(out / "masks.csv", index=False)
    frames.to_csv(out / f"{args.batch}_frames.csv", index=False)
    summary = pool(frames)
    summary.to_csv(out / f"{args.batch}.csv", index=False)
    print(summary.round(4).to_string(index=False))
    if args.stability:
        tracks.to_csv(out / "windows.csv", index=False)
        pooled = (
            tracks.drop(columns=["start", "end", "video"])
            .groupby("method")
            .sum()
            .reset_index()
        )
        stability = rates(pooled)
        stability.to_csv(out / "stability.csv", index=False)
        print(stability.round(4).to_string(index=False))
