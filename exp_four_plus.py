"""Compare the existing Cellpose variants on the fixed 4+ junction queues."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from cellpose import models

from evaluate import match_vertices
from exp_temporal import annotations, targets_for
from interior import CHALLENGE, FOUR_PLUS, reviewed
from load_frames import load_stack, match_videos
from temporal import MODEL, segment_windows


def counts(truth, predictions, *, complete):
    """One-to-one 4+ matches. The exact degree has no effect on assignment."""
    gt = truth[truth.degree >= 4]
    pred = predictions[predictions.degree >= 4]
    i, j = match_vertices(gt, pred)
    high_gt = gt.degree.to_numpy() >= 5
    high_pred = pred.degree.to_numpy() >= 5
    actual, detected = high_gt[i], high_pred[j]
    row = {
        "gt_4": (~high_gt).sum(),
        "gt_5+": high_gt.sum(),
        "pred_4": (~high_pred).sum(),
        "pred_5+": high_pred.sum(),
        "4_to_4": (~actual & ~detected).sum(),
        "4_to_5+": (~actual & detected).sum(),
        "5+_to_4": (actual & ~detected).sum(),
        "5+_to_5+": (actual & detected).sum(),
    }
    if complete:
        # Preserve the existing all-degree assignment for the 3-way metric.
        i, j = match_vertices(truth, predictions)
        a, b = truth.degree.to_numpy() == 3, predictions.degree.to_numpy() == 3
        row.update(gt_3=a.sum(), pred_3=b.sum(), correct_3=(a[i] & b[j]).sum())
    return row


def ratio(a, b):
    return a / b if b else np.nan


def summarize(frames):
    """Pool counts across frames before dividing, keeping empty reviews."""
    totals = frames.sum(numeric_only=True)
    gt = totals["gt_4"] + totals["gt_5+"]
    pred = totals["pred_4"] + totals["pred_5+"]
    pairs = ("4_to_4", "4_to_5+", "5+_to_4", "5+_to_5+")
    tp = sum(totals[k] for k in pairs)
    row = {
        "frames": len(frames),
        "gt_4+": gt,
        "tp_4+": tp,
        "fp_4+": pred - tp,
        "fn_4+": gt - tp,
        "recall_4+": ratio(tp, gt),
        "precision_4+": ratio(tp, pred),
        "f2_4+": ratio(5 * tp, 4 * gt + pred),
        "false_alarms_per_frame": (pred - tp) / len(frames),
        **{k: totals[k] for k in pairs},
    }
    for degree in ("4", "5+"):
        correct = totals[f"{degree}_to_{degree}"]
        row[f"gt_{degree}"] = totals[f"gt_{degree}"]
        row[f"recall_{degree}"] = ratio(correct, totals[f"gt_{degree}"])
        row[f"precision_{degree}"] = ratio(correct, totals[f"pred_{degree}"])
    row["frames_3"] = frames["gt_3"].count() if "gt_3" in frames else 0
    if row["frames_3"]:
        row["recall_3"] = ratio(totals.correct_3, totals.gt_3)
        row["precision_3"] = ratio(totals.correct_3, totals.pred_3)
    return row


def plan(batch):
    """The diagnostic sample never contributes to the pooled DEV estimate."""
    full = {} if batch == "challenge" else targets_for("dev", True)
    extra = {"dev": FOUR_PLUS, "challenge": CHALLENGE, "baseline": ()}[batch]
    missing = [t for t in extra if t.status() != "done"]
    if missing:
        option = "--challenge" if batch == "challenge" else "--four-plus"
        raise ValueError(
            f"{len(missing)} unfinished frames. Run uv run annotate_interior.py {option}"
        )
    jobs = {vid: dict.fromkeys(times) for vid, times in full.items()}
    for t in extra:
        frames = jobs.setdefault(t.video, {})
        if t.frame in frames:
            raise ValueError(f"Duplicate frame {t.video} {t.frame}")
        frames[t.frame] = t
    return jobs


def compare(jobs, model):
    rows = []
    for vid, tasks in jobs.items():
        stack, _ = load_stack(match_videos(vid))
        shape = stack.shape[1:]
        full = [t for t, target in tasks.items() if target is None]
        gt = annotations(vid, full, shape) if full else {}
        for t, target in tasks.items():
            if target is not None:
                gt[t] = reviewed(target, shape, four_plus=True)
        print(vid, sorted(tasks), flush=True)
        # Share the same inference across all radii and voting variants.
        for t, radius, variants, _ in segment_windows(
            stack, model, [None, 1, 2, 3], sorted(tasks)
        ):
            for name, (_, points) in variants.items():
                if radius is not None and name in ("cellpose", "spatial"):
                    continue
                key = {
                    "method": name if radius is None else f"{name}_{radius}f",
                    "video": vid,
                    "frame": t,
                    "coverage": "all" if tasks[t] is None else "4+",
                }
                rows.append(key | counts(gt[t][1], points, complete=tasks[t] is None))
    frames = pd.DataFrame(rows)
    summary = pd.DataFrame(
        [
            {"method": method} | summarize(group)
            for method, group in frames.groupby("method", sort=False)
        ]
    )
    return frames, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch",
        choices=["dev", "baseline", "challenge"],
        default="dev",
        help="dev: 8 previous + 4 new frames, baseline: previous 8, challenge: 4 selected cases only",
    )
    args = parser.parse_args()
    try:
        jobs = plan(args.batch)
    except ValueError as exc:
        parser.error(str(exc))
    frames, summary = compare(
        jobs, models.CellposeModel(gpu=True, pretrained_model=MODEL)
    )
    out = Path("results/four_plus")
    out.mkdir(parents=True, exist_ok=True)
    frames.to_csv(out / f"{args.batch}_frames.csv", index=False)
    summary.to_csv(out / f"{args.batch}.csv", index=False)
    print(summary.round(4).to_string(index=False))
