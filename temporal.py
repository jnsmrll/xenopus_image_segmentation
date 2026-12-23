"""Offline temporal refinement of Cellpose masks and junction counts.

Run on a stack with `uv run --with cellpose==4.2.1.1 temporal.py VIDEO_ID`.
Set a symmetric radius in frames or seconds. Without either option the
original experiment uses the nearest two neighbors, even at video ends.
"""

import argparse
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import tifffile
from cellpose import models
from skimage.segmentation import expand_labels, find_boundaries, watershed

from evaluate import match_vertices
from load_frames import load_stack, match_videos
from preprocess import normalize_frame
from segment import EDGE_MARGIN, EXPAND_DISTANCE, find_vertices

MODEL = "cpsam_v2"
BAND = 2  # distance in pixels from the thick Cellpose boundary
CURRENT_WEIGHT = 4  # each neighbor has weight 1
VERTEX_COLUMNS = ["y", "x", "degree"]


def add_window_args(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--window-frames", type=int, help="radius on each side, clipped at the ends"
    )
    group.add_argument(
        "--window-seconds",
        type=float,
        help="strict time radius on each side, from TIFF metadata",
    )


def window_radius(interval, *, frames=None, seconds=None) -> int | None:
    """Convert a time radius without admitting frames outside it."""
    if seconds is not None:
        if not np.isfinite(seconds) or seconds < 0 or frames is not None:
            raise ValueError("Specify one finite, nonnegative window radius")
        if not interval or not np.isfinite(interval) or interval <= 0:
            raise ValueError("A time window requires a positive TIFF frame interval")
        return math.floor(seconds / interval)
    if frames is not None and frames < 0:
        raise ValueError("Frame radius must be nonnegative")
    return frames


def window_name(args) -> str:
    if args.window_seconds is not None:
        return f"_{args.window_seconds}s"
    if args.window_frames is not None:
        return f"_{args.window_frames}f"
    return ""


def resolve_window(args, meta):
    interval = meta["frame_interval_sec"]
    radius = window_radius(
        interval, frames=args.window_frames, seconds=args.window_seconds
    )
    if radius is not None:
        duration = f" ({radius * interval:.3f} s)" if interval else ""
        print(f"Window covers up to {radius} frames{duration} on each side.")
    return radius


def neighbors(t: int, length: int, radius: int | None = None) -> tuple[int, ...]:
    """Explicit windows truncate at the endpoints. No padding or repeated votes."""
    if not 0 <= t < length:
        raise IndexError(t)
    if radius is not None:
        if radius < 0:
            raise ValueError("Frame radius must be nonnegative")
        return tuple(
            s for s in range(max(0, t - radius), min(length, t + radius + 1)) if s != t
        )
    if length < 3:
        return ()
    start = min(max(t - 1, 0), length - 3)
    return tuple(s for s in range(start, start + 3) if s != t)


def cell_cores(labels: np.ndarray, *, band: int = BAND) -> np.ndarray:
    """Lock the Cellpose interiors. Retain the deepest pixels of thin cells."""
    distance = ndi.distance_transform_edt(~find_boundaries(labels))
    depth = ndi.maximum(distance, labels, np.arange(int(labels.max()) + 1))
    keep = distance >= np.minimum(band, depth)[labels]
    return np.where(keep, labels, 0)


def refine(image: np.ndarray, labels: np.ndarray, cores: np.ndarray) -> np.ndarray:
    """Move only boundary pixels onto membrane ridges, keeping background fixed."""
    return watershed(image, cores, mask=labels > 0)


def vertices(labels: np.ndarray) -> pd.DataFrame:
    # find_vertices returns a columnless DataFrame if there are no junctions.
    return find_vertices(labels).reindex(columns=VERTEX_COLUMNS)


@dataclass
class Frame:
    image: np.ndarray
    labels: np.ndarray
    cores: np.ndarray
    spatial: np.ndarray
    points: pd.DataFrame
    cells: int


def predict(frame: np.ndarray, model) -> Frame:
    # Same single-frame baseline as labels_cellpose. Reuse the normalized image
    # for registration and marker refinement, without renormalizing the stack.
    image = normalize_frame(frame)
    masks, _, _ = model.eval(image, normalize=False)
    labels = expand_labels(masks, distance=EXPAND_DISTANCE)
    cores = cell_cores(labels)
    spatial = refine(image, labels, cores)
    cells = np.count_nonzero(np.bincount(labels.ravel())[1:])
    return Frame(image, labels, cores, spatial, vertices(spatial), cells)


def motion(image: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Displacement (dx, dy) from each target pixel to the other frame."""
    a, b = [(f.clip(0, 1) * 255).astype(np.uint8) for f in (image, other)]
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None)


def align(image: np.ndarray, other: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Sample the neighbor on the target grid. Ignore out-of-view evidence."""
    y, x = np.indices(image.shape, dtype=np.float32)
    x += flow[..., 0]
    y += flow[..., 1]
    aligned = cv2.remap(other.astype(np.float32), x, y, cv2.INTER_LINEAR)
    h, w = image.shape
    valid = (0 <= x) & (x <= w - 1) & (0 <= y) & (y <= h - 1)
    return np.where(valid, aligned, image)


def vertex_votes(
    points: pd.DataFrame, other: pd.DataFrame, flow: np.ndarray
) -> np.ndarray:
    """One-to-one support within the project's 5 px radius.

    Positive values are observed degrees, 0 is a miss, -1 is outside the
    usable field. Never discard a junction for leaving the field of view.
    """
    xy = points[["x", "y"]].to_numpy(dtype=float)
    x, y = np.rint(xy).astype(int).T
    projected = xy + flow[y, x]
    size = np.array(flow.shape[:2][::-1])
    visible = ((projected >= EDGE_MARGIN) & (projected < size - EDGE_MARGIN)).all(
        axis=1
    )
    votes = np.where(visible, 0, -1)
    if visible.any() and not other.empty:
        targets = pd.DataFrame(projected[visible], columns=["x", "y"])
        rows, cols = match_vertices(targets, other)
        votes[np.flatnonzero(visible)[rows]] = other["degree"].to_numpy()[cols]
    return votes


def consensus(points: pd.DataFrame, *votes: np.ndarray) -> pd.DataFrame:
    """Require a strict majority including the target. Ties retain its detection."""
    out = points.copy()
    if not votes or points.empty:
        return out
    observed = np.stack(votes)
    # -1 means out of view. The current frame always contributes one vote.
    half = (1 + (observed >= 0).sum(axis=0)) / 2
    for degree in np.unique(observed[observed > 0]):
        change = (observed == degree).sum(axis=0) > half
        out.loc[change, "degree"] = degree
    drop = (observed == 0).sum(axis=0) > half
    return out[~drop].reset_index(drop=True)


def segment_windows(stack: np.ndarray, model, radii, frames=None):
    """Compare one or several window sizes with shared Cellpose and motion estimates."""
    width = max(3 if r is None else 2 * r + 1 for r in radii)

    @lru_cache(maxsize=min(width, len(stack)))
    def get(t):
        return predict(stack[t], model)

    for t in range(len(stack)) if frames is None else frames:
        windows = {r: neighbors(t, len(stack), r) for r in radii}
        indices = sorted({t}.union(*windows.values()))
        samples = {s: get(s) for s in indices}
        target = samples[t]
        raw = vertices(target.labels)
        spatial = target.spatial, target.points
        unassigned = np.count_nonzero(target.labels == 0)
        flows = {s: motion(target.image, f.image) for s, f in samples.items() if s != t}
        aligned = {
            s: align(target.image, samples[s].image, flow) for s, flow in flows.items()
        }
        for radius, context in windows.items():
            labels, points = spatial
            if context:
                image = (
                    CURRENT_WEIGHT * target.image + sum(aligned[s] for s in context)
                ) / (CURRENT_WEIGHT + len(context))
                labels = refine(image, target.labels, target.cores)
                points = vertices(labels)
            # Independent spatial detections avoid feedback from earlier votes.
            votes = [vertex_votes(points, samples[s].points, flows[s]) for s in context]
            final = consensus(points, *votes)
            variants = {
                "cellpose": (target.labels, raw),
                "spatial": spatial,
                "temporal_cells": (labels, points),
                "temporal": (labels, final),
            }
            # The rolling medians are descriptive only. Use independent counts so
            # no frame outside the requested window can influence the estimate.
            window = (t, *context)
            counts = {
                "frame": t,
                "first_frame": min(window),
                "last_frame": max(window),
                "cells": target.cells,
                "cellpose_vertices": len(raw),
                "spatial_vertices": len(target.points),
                "vertices": len(final),
                "median_cells": np.median([samples[s].cells for s in window]),
                "median_vertices": np.median([len(samples[s].points) for s in window]),
                "unassigned_px": unassigned,
            }
            yield t, radius, variants, counts


def segment_sequence(stack: np.ndarray, model, frames=None, radius=None):
    for t, _, variants, _ in segment_windows(stack, model, [radius], frames):
        yield t, variants


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="video ID, e.g. 0730_PAK4_E1")
    add_window_args(parser)
    args = parser.parse_args()
    stack, meta = load_stack(match_videos(args.video))
    radius = resolve_window(args, meta)
    model = models.CellposeModel(gpu=True, pretrained_model=MODEL)
    out = Path("results/temporal" + window_name(args))
    out.mkdir(parents=True, exist_ok=True)
    masks, tables, timeline = [], [], []
    for t, _, variants, counts in segment_windows(stack, model, [radius]):
        labels, points = variants["temporal"]
        masks.append(labels)
        tables.append(points.assign(frame=t))
        interval = meta["frame_interval_sec"]
        timeline.append(counts | {"time_s": t * interval if interval else None})
    pd.DataFrame(timeline).to_csv(out / f"{args.video}_counts.csv", index=False)
    tifffile.imwrite(
        out / f"{args.video}_labels.tif",
        np.stack(masks).astype(np.uint16),
        imagej=True,
        metadata={"axes": "TYX"},
    )
    pd.concat(tables)[["frame", *VERTEX_COLUMNS]].to_csv(
        out / f"{args.video}_vertices.csv", index=False
    )
