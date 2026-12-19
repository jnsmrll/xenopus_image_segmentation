"""Find and sort the reference method's missed 4+ junctions on DEV and challenge.

uv run --frozen python sort_misses.py

1. Predict the reference (temporal_cells_2f: ±2-frame boundary refinement, no
   voting) on the 12 DEV and 4 challenge frames. Images, masks and vertices are
   cached in private/miss_review/cache/ (they show cells, so they stay private).
2. List the cases (misses and 5+ undercounts, see misses.py), describe them
   and propose a category.
3. Write the per-case table to results/miss_review/cases.csv and the counts
   to docs/miss_review_counts.csv.

Never reads EVAL annotations.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from exp_four_plus import plan
from exp_temporal import annotations
from interior import reviewed
from load_frames import load_stack, match_videos
from misses import (
    case_id,
    classify,
    features,
    find_cases,
    proposal_counts,
    vertex_cells,
)
from temporal import (
    CURRENT_WEIGHT,
    VERTEX_COLUMNS,
    align,
    motion,
    neighbors,
    predict,
    refine,
    vertices,
)

RADIUS = 2  # the reference window: up to two frames on each side
CACHE = Path("private/miss_review/cache")
CASES = Path("results/miss_review/cases.csv")
COUNTS = Path("docs/miss_review_counts.csv")
BATCHES = ("dev", "challenge")


def reference(stack, t, model):
    """temporal_cells with a fixed ±2 window, as in temporal.segment_windows.

    Repeated here only to keep the averaged image for the viewer. main()
    checks the totals against the archived 4+ results.
    """
    target = predict(stack[t], model)
    aligned = []
    for s in neighbors(t, len(stack), RADIUS):
        other = predict(stack[s], model)
        aligned.append(
            align(target.image, other.image, motion(target.image, other.image))
        )
    average = (CURRENT_WEIGHT * target.image + sum(aligned)) / (
        CURRENT_WEIGHT + len(aligned)
    )
    labels = refine(average, target.labels, target.cores)
    return target.image, average, labels, vertices(labels)


def cache_path(video, frame):
    return CACHE / f"{video}_{frame}.npz"


def load_frame(video, frame):
    """Cached image, averaged image, labels, vertices and GT points of one frame."""
    with np.load(cache_path(video, frame)) as data:
        frame_data = {k: data[k] for k in data.files}
    for key in ("points", "truth"):
        frame_data[key] = pd.DataFrame(frame_data[key], columns=VERTEX_COLUMNS)
    return frame_data


def build_cache(batches=BATCHES):
    """Run Cellpose only for frames that are not cached yet."""
    model = None
    for batch in batches:
        for video, tasks in plan(batch).items():
            todo = [t for t in tasks if not cache_path(video, t).exists()]
            if not todo:
                continue
            if model is None:
                from cellpose import models

                from temporal import MODEL

                model = models.CellposeModel(gpu=True, pretrained_model=MODEL)
            stack, _ = load_stack(match_videos(video))
            shape = stack.shape[1:]
            full = [t for t in todo if tasks[t] is None]
            gt = annotations(video, full, shape) if full else {}
            for t in todo:
                print(f"Predicting {batch} {video} frame {t}", flush=True)
                if tasks[t] is not None:
                    gt[t] = reviewed(tasks[t], shape, four_plus=True)
                image, average, labels, points = reference(stack, t, model)
                CACHE.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache_path(video, t),
                    image=image.astype(np.float32),
                    average=average.astype(np.float32),
                    labels=labels.astype(np.int32),
                    points=points.to_numpy(dtype=float),
                    truth=gt[t][1][VERTEX_COLUMNS].to_numpy(dtype=float),
                )


def sort_cases(batches=BATCHES):
    rows, found = [], {}
    for batch in batches:
        found[batch] = [0, 0]
        for video, tasks in plan(batch).items():
            for t in sorted(tasks):
                data = load_frame(video, t)
                labels, points, truth = data["labels"], data["points"], data["truth"]
                cells = vertex_cells(labels)
                pd.testing.assert_frame_equal(
                    cells[VERTEX_COLUMNS].astype(float), points.astype(float)
                )
                cases = find_cases(truth, points)
                high = int((truth.degree >= 4).sum())
                found[batch][0] += high - int((cases.kind == "miss").sum())
                found[batch][1] += high
                for case in cases.itertuples():
                    need = 5 if case.kind == "5+ undercount" else 4
                    f = features(labels, cells, case.y, case.x, need=need)
                    rows.append(
                        {
                            "case": case_id(video, t, case.y, case.x),
                            "batch": batch,
                            "video": video,
                            "frame": t,
                            "y": round(case.y, 1),
                            "x": round(case.x, 1),
                            "gt_degree": int(case.degree),
                            "kind": case.kind,
                            "matched_degree": case.matched_degree,
                        }
                        | f
                        | {"proposed": classify(f)}
                    )
    return pd.DataFrame(rows), found


def main():
    build_cache()
    cases, found = sort_cases()
    for batch, (hit, total) in found.items():
        print(f"{batch}: reference found {hit} of {total} 4+ junctions")
    # Archived totals of temporal_cells_2f (docs/four_plus_results.md).
    expected = {"dev": [111, 139], "challenge": [43, 59]}
    if found != expected:
        raise RuntimeError(f"Expected {expected}, got {found}: reference differs")
    if cases.case.duplicated().any():
        raise RuntimeError("Two cases round to the same id")
    CASES.parent.mkdir(parents=True, exist_ok=True)
    cases.to_csv(CASES, index=False, float_format="%.2f")
    counts = proposal_counts(cases)
    counts.to_csv(COUNTS, index=False)
    print(counts.to_string(index=False))
    print(f"Wrote {CASES} and {COUNTS}")


if __name__ == "__main__":
    main()
