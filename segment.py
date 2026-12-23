"""Segmentation pipeline: normalized frame -> hysteresis threshold -> seeds -> watershed -> vertices.
Only the chosen methods live here. Based on experiements in exp_*.py.
Parameters are constants so they can be saved with the results."""

import argparse
import warnings
from collections import defaultdict

import napari
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import tifffile
from cellpose import models
from skimage.filters import apply_hysteresis_threshold, threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import dilation, disk, h_maxima
from skimage.segmentation import expand_labels, watershed

from annotate_gt import DEV, EVAL, TARGETS, WALL, gt_path, vertex_path
from evaluate import (
    cell_scores,
    checked_vertices,
    degree_bin,
    degree_scores,
    mask_coverage,
    match_vertices,
    merge_split,
    vertex_scores,
)
from load_frames import load_stack, match_videos
from preprocess import normalize_frame

# Cellpose builds a sparse tensor internally; PyTorch warns that its validity
# checks are off. Harmless here, so only this one warning is hidden.
warnings.filterwarnings(
    "ignore", message="Sparse invariant checks", category=UserWarning
)

METHOD: str = "classical"  # "classical" or "cellpose"

LOW_FRACTION: float = 0.5  # low = 0.5 x Otsu
MIN_CELL_AREA: int = 50  # GT measured: drop specks < 50 px
EXPAND_DISTANCE: int = 8  # GT measured: cells meet mid-junction
SEED_H: int = 3  # h-maxima height in px of distance
SEED_MERGE_RADIUS: int = 2  # merge seed peaks a few px apart, avoids splits
VERTEX_MERGE_RADIUS: int = 3  # candidates within ~2x this (px) merge
EDGE_MARGIN: int = 3  # ignore vertices this close (px) to the frame edge


def hysteresis_mask(
    frame_norm: np.ndarray, low_fraction: float = LOW_FRACTION
) -> np.ndarray:
    """Boolean membrane mask of a normalized frame.
    high = Otsu threshold, low = low_fraction x high: pixels above low count as
    membrane only if they connect to a pixel above high."""
    high = threshold_otsu(frame_norm)
    low = low_fraction * high
    return apply_hysteresis_threshold(frame_norm, low, high)


def cells_to_labels(cells: np.ndarray) -> np.ndarray:
    """Bool "is cell" image -> int label image (0 = no cell), in three steps:
    1) 4-connected components,
    2) drop components < MIN_CELL_AREA px
    3) then expand the labels by EXPAND_DISTANCE px so they fill the junctions between them."""
    labels = label(cells, connectivity=1)
    sizes = np.bincount(labels.ravel())
    small = sizes < MIN_CELL_AREA
    labels[small[labels]] = 0
    labels = expand_labels(labels, distance=EXPAND_DISTANCE)
    return labels


def cell_seeds(cells: np.ndarray) -> np.ndarray:
    """
    Bool "is cell" image -> int label image with 0 everywhere except at the seeds.
    distance -> h_maxima -> merge nearby peaks -> label
    """
    cell_dists = ndi.distance_transform_edt(cells)
    cell_peaks = h_maxima(cell_dists, SEED_H)
    # Dilate peaks slightly to fix peaks which are a few px apart.
    cell_peaks = dilation(cell_peaks, disk(SEED_MERGE_RADIUS))
    labels = label(cell_peaks, connectivity=2)
    return labels


def find_vertices(
    labels: np.ndarray, merge_radius: int = VERTEX_MERGE_RADIUS
) -> pd.DataFrame:
    """
    Watershed labels touch each other directly.
    A vertex is therefore a place where >= 3 cells meet.

    Check every 2x2 pixel block:
    - contains >= 3 different cell labels --> vertex candidate
    - merge close-by candidates (dilation by merge_radius)
    - label the vertex regions
    - degree = number of unique cell labels in the region

    Label 0 (unassigned pixels, e.g. a cell Cellpose missed) is not a cell and
    is ignored in both steps. A missing cell then shows up as a missed vertex
    instead of a fake one or a too high degree.

    Returns a DataFrame with y, x and degree.
    """
    block = np.stack(
        [labels[:-1, :-1], labels[:-1, 1:], labels[1:, :-1], labels[1:, 1:]]
    )
    block = np.sort(block, axis=0)
    changes = np.diff(block, axis=0)
    # Distinct labels per block, minus label 0 (the sorted minimum) if present.
    n_labels = (changes != 0).sum(axis=0) + 1 - (block[0] == 0)
    candidates = np.zeros(labels.shape, bool)
    candidates[:-1, :-1] = n_labels >= 3
    candidates_merged = dilation(candidates, disk(merge_radius))
    vertex_regions = label(candidates_merged, connectivity=2)
    vertices = []
    for region in regionprops(vertex_regions):
        y, x = region.centroid
        if (y < EDGE_MARGIN or y >= labels.shape[0] - EDGE_MARGIN) or (
            x < EDGE_MARGIN or x >= labels.shape[1] - EDGE_MARGIN
        ):
            continue
        in_region = vertex_regions == region.label
        degree = np.count_nonzero(np.unique(labels[in_region]))
        vertices.append({"y": y, "x": x, "degree": degree})
    return pd.DataFrame(vertices)


def labels_classical(frame: np.ndarray) -> np.ndarray:
    frame_norm = normalize_frame(frame)
    mask = hysteresis_mask(frame_norm)
    seeds = cell_seeds(~mask)
    labels = watershed(frame_norm, seeds)
    return labels


def labels_cellpose(frame: np.ndarray, model) -> np.ndarray:
    """
    1) Raw frame
    2) normalize_frame
    3) Cellpose without its own normalization
    4) close gaps with expand_labels(EXPAND_DISTANCE), like the GT."""
    frame_norm = normalize_frame(frame)
    labels, _, _ = model.eval(frame_norm, normalize=False)
    labels = expand_labels(labels, distance=EXPAND_DISTANCE)
    return labels


def frame_labels(frame: np.ndarray, method: str = METHOD, model=None) -> np.ndarray:
    if method == "classical":
        return labels_classical(frame)
    elif method == "cellpose":
        return labels_cellpose(frame, model)
    raise ValueError(f"Unknown method: {method!r}")


def segment_frame(
    frame: np.ndarray, method: str = METHOD, model=None
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    raw frame -> full frame cell labels and vertices
    On 512x512 frame and NOT scored (no GT available).
    """
    labels = frame_labels(frame, method, model)
    vertices = find_vertices(labels)
    return labels, vertices


def view_labels(layers: dict) -> None:
    """One slider step per GT frame: normalized frame, hysteresis mask (classical only),
    GT labels (filled), predicted labels (outlines only), and GT (yellow) /
    predicted (cyan) vertices with their degree."""
    viewer = napari.Viewer(title="Cell labels: GT vs prediction")
    viewer.add_image(
        np.stack(layers["norm"]), name="norm", colormap="gray", contrast_limits=[0, 1]
    )
    if layers["mask"]:
        viewer.add_image(
            np.stack(layers["mask"]),
            name="mask",
            colormap="red",
            blending="additive",
            contrast_limits=[0, 1],
            visible=False,
        )
    viewer.add_labels(np.stack(layers["gt"]), name="GT labels", opacity=0.4)
    pred = viewer.add_labels(np.stack(layers["pred"]), name="predicted labels")
    pred.contour = 1  # outlines only, so the GT colors stay visible underneath
    # Vertices on top, each labeled with its degree
    for name, color in [("gt_vertices", "yellow"), ("pred_vertices", "cyan")]:
        if not layers[name]:
            continue
        vertices = pd.concat(layers[name], ignore_index=True)
        viewer.add_points(
            vertices[["tile", "y", "x"]].values,
            name=name,
            size=5,
            face_color=color,
            features=vertices[["degree"]],
            text={"string": "{degree}", "color": color, "anchor": "upper_left"},
        )
    viewer.dims.axis_labels = ("tile", "y", "x")


if __name__ == "__main__":
    # Run the pipeline on the DEV or EVAL frames and score each full GT frame.
    # "dev" for tuning; "eval" only for scoring
    parser = argparse.ArgumentParser(description="Score the full-frame GT in napari")
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    SPLIT = parser.parse_args().split
    targets = {"dev": DEV, "eval": EVAL}[SPLIT]
    rows = []
    layers = defaultdict(list)  # one list of frames per napari layer
    degrees = defaultdict(list)  # matched pairs + all degrees, pooled over frames
    model = None
    if METHOD == "cellpose":
        model = models.CellposeModel(gpu=True)
    for vid_name in targets:
        stack, _ = load_stack(match_videos(vid_name))
        gt_frames = tifffile.imread(gt_path(vid_name))  # (frame, Y, X)
        gt_vertices_all = checked_vertices(
            vertex_path(vid_name), targets[vid_name], allow_missing=SPLIT == "dev"
        )
        for frame in targets[vid_name]:
            gt_frame = gt_frames[TARGETS[vid_name].index(frame)]
            prediction = frame_labels(stack[frame], METHOD, model)
            frame_norm = normalize_frame(stack[frame])
            coverage_result = {}
            if METHOD == "classical":
                mask = hysteresis_mask(frame_norm)
                coverage_result = mask_coverage(mask, gt_frame)
                layers["mask"].append(mask)
            gt_labels = cells_to_labels(gt_frame > WALL)
            gt_vertices = gt_vertices_all.get(frame)
            pred_vertices = find_vertices(prediction)
            # Number of distinct cell labels in the frame (0 = no cell)
            gt_cells = np.unique(gt_labels[gt_labels > 0]).size
            pred_cells = np.unique(prediction[prediction > 0]).size
            rows.append(
                {"vid": vid_name, "frame": frame}
                | coverage_result
                | {"gt_cells": gt_cells, "pred_cells": pred_cells}
                | merge_split(gt_labels, prediction)
                | cell_scores(gt_labels, prediction)
                | {
                    "gt_vertices": len(gt_vertices)
                    if gt_vertices is not None
                    else np.nan,
                    "pred_vertices": len(pred_vertices),
                }
                | (
                    vertex_scores(gt_vertices, pred_vertices)
                    if gt_vertices is not None
                    else {}
                )
            )
            layers["norm"].append(frame_norm)
            layers["gt"].append(gt_labels)
            layers["pred"].append(prediction)
            tile = len(layers["gt"]) - 1
            layers["pred_vertices"].append(pred_vertices.assign(tile=tile))
            if gt_vertices is None:
                continue  # Exclude unreviewed frames from every vertex denominator.
            layers["gt_vertices"].append(gt_vertices.assign(tile=tile))
            gt_rows, pred_rows = match_vertices(gt_vertices, pred_vertices)
            degrees["pairs"].append(
                pd.DataFrame(
                    {
                        "gt_degree": gt_vertices["degree"].values[gt_rows],
                        "pred_degree": pred_vertices["degree"].values[pred_rows],
                    }
                )
            )
            degrees["gt"].append(gt_vertices["degree"])
            degrees["pred"].append(pred_vertices["degree"])
    print(pd.DataFrame(rows).round(4))
    pd.DataFrame(rows).to_csv(f"docs/cell_scores_{SPLIT}_{METHOD}.csv")

    # Pool vertex degrees only across frames with checked annotations.
    if degrees["pairs"]:
        pairs, gt_degrees, pred_degrees = (
            pd.concat(degrees[key], ignore_index=True)
            for key in ["pairs", "gt", "pred"]
        )
        scores = degree_scores(pairs, gt_degrees, pred_degrees)
        confusion = pd.crosstab(
            degree_bin(pairs["gt_degree"]).rename("gt_degree"),
            degree_bin(pairs["pred_degree"]).rename("pred_degree"),
            dropna=False,
        )
        print(scores.round(3), confusion, sep="\n\n")
        scores.round(3).to_csv(f"docs/vertex_degree_scores_{SPLIT}_{METHOD}.csv")
        confusion.to_csv(f"docs/vertex_degree_confusion_{SPLIT}_{METHOD}.csv")
    view_labels(layers)
    napari.run()
