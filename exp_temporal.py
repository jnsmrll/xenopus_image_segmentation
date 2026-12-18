"""Score paired Cellpose variants on full-frame GT, without opening napari."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from cellpose import models

import interior
from annotate_gt import DEV, EVAL, TARGETS, WALL
from evaluate import (
    IOU_THRESHOLD,
    cell_scores,
    checked_vertices,
    degree_bin,
    match_vertices,
    overlap_table,
    vertex_scores,
)
from load_frames import load_stack, match_videos
from preprocess import normalize_frame
from segment import cells_to_labels
from temporal import (
    MODEL,
    add_window_args,
    motion,
    resolve_window,
    segment_sequence,
    segment_windows,
    vertex_votes,
    window_name,
)

FULL_GT = Path("private/gt_full")
SPLITS = {"dev": DEV, "eval": EVAL}


def matched_iou(gt, labels):
    """Mean IoU over the same one-to-one matches counted by cell_scores."""
    overlap = overlap_table(gt, labels)
    union = overlap.sum(axis=1).values[:, None] + overlap.sum(axis=0).values - overlap
    iou = (overlap / union).drop(index=0, columns=0, errors="ignore").to_numpy()
    matches = iou[iou > IOU_THRESHOLD]
    return matches.mean() if matches.size else np.nan


def score_cells(gt, labels):
    if gt is None:
        return {"gt_cells": np.nan}
    # The project scorers assume at least one match. A temporal vote can
    # remove the last detection, which should still count as a miss.
    with np.errstate(invalid="ignore"):
        cells = cell_scores(gt, labels)
    if not cells["tp"]:
        cells["f1"] = 0.0
    return {
        "gt_cells": cells["tp"] + cells["fn"],
        "pred_cells": cells["tp"] + cells["fp"],
        **cells,
        "matched_iou": matched_iou(gt, labels),
    }


def score(gt, truth, labels, points):
    scores = score_cells(gt, labels) | {
        "gt_vertices": len(truth) if truth is not None else np.nan,
        "pred_vertices": len(points),
    }
    if truth is None:
        return scores
    rows, cols = match_vertices(truth, points)
    if len(rows):
        junctions = vertex_scores(truth, points)
    else:
        junctions = {
            "v_tp": 0,
            "v_fp": len(points),
            "v_fn": len(truth),
            "v_precision": 0.0 if len(points) else np.nan,
            "v_recall": 0.0,
            "v_f1": 0.0,
            "v_degree_agree": np.nan,
        }
    scores.update(junctions)
    for degree in ("3", "4", "5+"):
        actual = (degree_bin(truth.degree) == degree).to_numpy()
        predicted = (degree_bin(points.degree) == degree).to_numpy()
        scores[f"gt_{degree}"] = actual.sum()
        scores[f"pred_{degree}"] = predicted.sum()
        scores[f"correct_{degree}"] = (actual[rows] & predicted[cols]).sum()
    return scores


def summarize(df):
    """Pool detections before computing F1, weight agreement by matched pairs."""
    masked = df[df.gt_cells.notna()]
    checked = df[df.gt_vertices.notna()]
    out = {"cell_frames": len(masked), "vertex_frames": len(checked)}
    for name, prefix, rows, metric in [
        ("cells", "", masked, "matched_iou"),
        ("vertices", "v_", checked, "v_degree_agree"),
    ]:
        if rows.empty:
            continue
        gt, pred = rows[f"gt_{name}"], rows[f"pred_{name}"]
        weights = rows[f"{prefix}tp"]
        tp = weights.sum()
        out.update(
            {
                f"gt_{name}": gt.sum(),
                f"pred_{name}": pred.sum(),
                f"{prefix}precision": tp / pred.sum() if pred.sum() else np.nan,
                f"{prefix}recall": tp / gt.sum(),
                f"{prefix}f1": 2 * tp / (gt.sum() + pred.sum()),
                f"{prefix}count_mae": (pred - gt).abs().mean(),
                metric: (rows[metric] * weights).sum() / tp if tp else np.nan,
            }
        )
    if checked.empty:
        return out
    for degree in ("3", "4", "5+"):
        total = checked[f"gt_{degree}"].sum() + checked[f"pred_{degree}"].sum()
        correct = checked[f"correct_{degree}"].sum()
        out[f"f1_{degree}"] = 2 * correct / total if total else np.nan
    return out


def summaries(df):
    """Keep results from the different annotation procedures separate."""
    if "source" not in df:
        return pd.DataFrame(
            [
                {"variant": name} | summarize(group)
                for name, group in df.groupby("variant", sort=False)
            ]
        )
    rows = []
    for (source, name), group in df.groupby(["source", "variant"], sort=False):
        row = {"source": source, "variant": name} | summarize(group)
        if row["vertex_frames"]:
            for degree in ("3", "4", "5+"):
                tp = group[f"correct_{degree}"].sum()
                row[f"tp_{degree}"] = tp
                row[f"fp_{degree}"] = group[f"pred_{degree}"].sum() - tp
                row[f"fn_{degree}"] = group[f"gt_{degree}"].sum() - tp
        rows.append(row)
    return pd.DataFrame(rows)


def targets_for(split, include_interior):
    frames = {vid: list(times) for vid, times in SPLITS[split].items()}
    if include_interior:
        for target in interior.TARGETS:
            if target.split == split:
                frames.setdefault(target.video, []).append(target.frame)
    return {vid: sorted(times) for vid, times in frames.items()}


def source_key(vid, frame, include_interior):
    if not include_interior:
        return {}
    for target in interior.TARGETS:
        if (target.video, target.frame) == (vid, frame):
            return {"source": target.source}
    return {"source": "manual_masks"}


def output_prefix(args):
    suffix = "_interior" if args.include_interior else ""
    return f"docs/temporal_{args.split}{suffix}{window_name(args)}"


def clip(t, length):
    """Five consecutive predictions per annotated time, shifted at video ends."""
    start = max(0, min(t - 2, length - 5))
    return range(start, min(length, start + 5))


def clip_pairs(targets, length):
    """Overlapping five-frame clips in short videos can share transitions."""
    return {pair for t in targets for pair in pairwise(clip(t, length))}


def frame_change(before, after, flow):
    """Motion-compensated consistency between predictions, independent of GT."""
    labels, points = before
    other, other_points = after
    # Nearest-neighbor sampling of instance labels, on the common field only.
    y, x = np.indices(labels.shape)
    x += np.rint(flow[..., 0]).astype(int)
    y += np.rint(flow[..., 1]).astype(int)
    h, w = other.shape
    valid = (0 <= x) & (x < w) & (0 <= y) & (y < h)
    votes = vertex_votes(points, other_points, flow)
    visible = votes[votes >= 0]
    return {
        "vertex_count_change": len(other_points) - len(points),
        "vertex_repeat": (visible > 0).mean() if visible.size else np.nan,
        "aligned_iou": matched_iou(labels[valid], other[y[valid], x[valid]])
        if valid.any()
        else np.nan,
    }


def stability(args, model):
    split = args.split
    rows = []
    for vid, targets in targets_for(split, args.include_interior).items():
        stack, meta = load_stack(match_videos(vid))
        radius = resolve_window(args, meta)
        pairs = clip_pairs(targets, len(stack))
        frames = sorted({t for pair in pairs for t in pair})
        print(f"{split} {vid} {len(pairs)} adjacent pairs", flush=True)
        results = segment_sequence(stack, model, frames, radius)
        for (prev, before), (index, after) in pairwise(results):
            if (prev, index) not in pairs:
                continue
            flow = motion(normalize_frame(stack[prev]), normalize_frame(stack[index]))
            for name in before:
                key = {
                    "variant": name,
                    "vid": vid,
                    "frame": index,
                    "previous_frame": prev,
                }
                rows.append(key | frame_change(before[name], after[name], flow))

    df = pd.DataFrame(rows)
    df.to_csv(
        f"{output_prefix(args)}_changes.csv",
        index=False,
        float_format="%.8f",
    )
    df["abs_change"] = df.vertex_count_change.abs()
    print(
        df.groupby("variant", sort=False)[
            ["abs_change", "vertex_repeat", "aligned_iou"]
        ]
        .mean()
        .round(4)
    )


def annotations(vid, targets, shape, *, allow_missing_vertices=False):
    gt = {}
    for target in interior.TARGETS:
        if target.video == vid and target.frame in targets:
            gt[target.frame] = interior.reviewed(target, shape)
    original = [t for t in targets if t not in gt]
    if not original:
        return gt
    painted = tifffile.imread(FULL_GT / f"{vid}.tif")
    checked = checked_vertices(
        FULL_GT / f"{vid}_vertices.csv", original, allow_missing=allow_missing_vertices
    )
    for t in original:
        tile = painted[TARGETS[vid].index(t)]
        if tile.shape != shape or (tile > 0).mean() < 0.99:
            raise ValueError(f"Incomplete full-frame annotations for {vid} {t}")
        gt[t] = cells_to_labels(tile > WALL), checked.get(t)
    return gt


def run(args, model):
    split = args.split
    rows = []
    for vid, targets in targets_for(split, args.include_interior).items():
        stack, meta = load_stack(match_videos(vid))
        radius = resolve_window(args, meta)
        gt = annotations(
            vid, targets, stack.shape[1:], allow_missing_vertices=split == "dev"
        )
        for t, variants in segment_sequence(stack, model, targets, radius):
            print(f"{split} {vid} frame {t}", flush=True)
            for name, (labels, points) in variants.items():
                key = {"variant": name, "vid": vid, "frame": t}
                key.update(source_key(vid, t, args.include_interior))
                rows.append(key | score(*gt[t], labels, points))

    df = pd.DataFrame(rows)
    summary = summaries(df)
    prefix = output_prefix(args)
    df.to_csv(f"{prefix}_frames.csv", index=False, float_format="%.8f")
    summary.to_csv(f"{prefix}.csv", index=False, float_format="%.8f")
    print(summary.round(4).to_string(index=False), flush=True)


def timelines(args, model):
    """Compare strict radii on the selected videos. Score only this split's targets."""
    split = args.split
    counts, scores = [], []
    for vid, targets in targets_for(split, args.include_interior).items():
        stack, meta = load_stack(match_videos(vid))
        interval = meta["frame_interval_sec"]
        gt = annotations(
            vid, targets, stack.shape[1:], allow_missing_vertices=split == "dev"
        )
        # The PAK4 E1 video contains targets from both splits. Keep the other
        # split's annotated frames out of the exported count timeline as well.
        excluded = set(TARGETS.get(vid, [])) - set(targets)
        frames = [t for t in range(len(stack)) if t not in excluded]
        for t, radius, variants, row in segment_windows(
            stack, model, [0, 1, 2, 3], frames
        ):
            if radius == 0 and t % 10 == 0:
                print(f"{vid} frame {t} of {len(stack)}", flush=True)
            key = {
                "vid": vid,
                "frame": t,
                "time_s": t * interval,
                "radius_frames": radius,
                "radius_s": radius * interval,
            }
            counts.append(key | row)
            if t in gt:
                scores.append(
                    key
                    | {"split": split}
                    | source_key(vid, t, args.include_interior)
                    | score(*gt[t], *variants["temporal"])
                )
    for name, rows in [("timeline", counts), ("windows", scores)]:
        df = pd.DataFrame(rows).sort_values(["vid", "frame", "radius_frames"])
        df.to_csv(f"{output_prefix(args)}_{name}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument(
        "--include-interior",
        action="store_true",
        help="include completed interior reviews and report each annotation source separately",
    )
    add_window_args(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stability",
        action="store_true",
        help="measure consistency in 5-frame clips instead of scoring GT",
    )
    mode.add_argument(
        "--timelines",
        action="store_true",
        help="compare radii 0 to 3 on videos from the selected split",
    )
    args = parser.parse_args()
    if args.timelines and window_name(args):
        parser.error("--timelines uses all four predefined radii")
    if args.include_interior and not args.stability:
        for target in interior.TARGETS:
            if target.split == args.split and target.status() != "done":
                parser.error(
                    f"Unfinished review for {target.video} frame {target.frame}. "
                    f"Run uv run annotate_interior.py --split {args.split} first."
                )
    model = models.CellposeModel(gpu=True, pretrained_model=MODEL)
    if args.timelines:
        timelines(args, model)
    elif args.stability:
        stability(args, model)
    else:
        run(args, model)
