"""Scoring against the GT tiles: membrane mask, cell labels and vertices."""

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.morphology import dilation, disk, erosion, skeletonize

from annotate_gt import WALL, gt_path

INTERIOR_MARGIN: int = 2  # Estimated with 2px from FWHM
JUNCTION_TOLERANCE: int = 1  # GT line may sit 1 px beside the membrane
IOU_THRESHOLD: float = 0.5  # required to make the matching 1:1
VERTEX_MATCH_RADIUS: int = 5  # Vertex found within this distance (px) of its GT vertex.
DEGREE_BINS: list[str] = ["3", "4", "5+"]  # degrees >= 5 are pooled into "5+"


def checked_vertices(
    path: Path, frames, *, allow_missing=False
) -> dict[int, pd.DataFrame]:
    """Return only checked frames. Automatic candidates are never ground truth."""
    checked = (
        pd.read_csv(path)
        if path.exists()
        else pd.DataFrame(columns=["frame", "y", "x", "degree"])
    )
    by_frame = {}
    for frame in frames:
        points = checked[checked["frame"] == frame]
        if points.empty:
            if not allow_missing:
                raise ValueError(
                    f"Missing checked vertices for frame {frame} in {path}"
                )
            print(
                f"{path.stem} frame {frame} has no checked vertices. Scoring cells only."
            )
        else:
            by_frame[frame] = points
    return by_frame


def separate_mask(gt_tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GT label tile (WALL = 1, cells > WALL) -> (junction, interior) bool masks.
    junction: 1-px centerline of the painted walls.
    interior: cell pixels at least INTERIOR_MARGIN px away from the painted walls."""
    junction_mask = skeletonize(gt_tile == WALL)
    cells = gt_tile > WALL
    interior_mask = erosion(cells, disk(INTERIOR_MARGIN))
    return junction_mask, interior_mask


def bf_separation(image_tile: np.ndarray, gt_tile: np.ndarray) -> dict:
    """Measures separation of background from foreground. Larger separation is better."""
    junction_mask, interior_mask = separate_mask(gt_tile)
    med = np.median(image_tile[junction_mask])
    p99 = np.percentile(image_tile[interior_mask], 99)
    separation = med - p99
    return {"med": med, "p99": p99, "separation": separation}


def mask_coverage(mask_tile: np.ndarray, gt_tile: np.ndarray) -> dict:
    """Returns:
    - Fraction of GT junction pixels that the mask marks as membrane.
    - Fraction of interior pixels the mask marks wrongly.
    junction_hit allows JUNCTION_TOLERANCE px: the mask is dilated before the lookup.
    """
    junction_mask, interior_mask = separate_mask(gt_tile)
    interior_on = np.mean(mask_tile[interior_mask])

    mask_tile = dilation(mask_tile, disk(JUNCTION_TOLERANCE))
    junction_hit = np.mean(mask_tile[junction_mask])

    return {"junction_hit": junction_hit, "interior_on": interior_on}


def merge_split(gt_labels: np.ndarray, pred_labels: np.ndarray) -> dict:
    """
    Merges and splits between GT and predicted cell labels, by best match
    (largest pixel overlap).
    Small slivers at the label edges don't count.
    - merge: one predicted label is the best match of >= 2 GT cells.
    - split: one GT cell is the best match of >= 2 predicted labels.
    """
    overlap = overlap_table(gt_labels, pred_labels)
    overlap = overlap.drop(index=0, columns=0, errors="ignore")  # 0 = no cell
    best_pred = overlap.idxmax(axis=1)  # GT cell -> its best predicted label
    gt_per_pred = best_pred.value_counts()  # how many GT cells each pred label takes
    merged = gt_per_pred[gt_per_pred >= 2]

    best_gt = overlap.idxmax(axis=0)  # predicted label -> its best GT cell
    pred_per_gt = best_gt.value_counts()
    split = pred_per_gt[pred_per_gt >= 2]

    return {
        "merges": len(merged),
        "gt_in_merges": merged.sum(),
        "splits": len(split),
        "pred_in_splits": split.sum(),
    }


def overlap_table(gt_labels: np.ndarray, pred_labels: np.ndarray) -> pd.DataFrame:
    """
    Overlap table:
    rows = GT labels,
    columns = predicted labels,
    values = shared px
    """
    return pd.crosstab(gt_labels.ravel(), pred_labels.ravel())


def cell_scores(gt_labels: np.ndarray, pred_labels: np.ndarray) -> dict:
    """
    Matching with IoU for every pair.
    IoU = overlap / (GT area + predicted area - overlap)
    Then return TP, FP, FN as well as Precision, Recall and F1.
    """
    overlap = overlap_table(gt_labels, pred_labels)
    gt_area = overlap.sum(axis=1)
    pred_area = overlap.sum(axis=0)
    overlap = overlap.drop(index=0, columns=0, errors="ignore")  # 0 = no cell
    gt_area = gt_area.drop(index=0, errors="ignore")  # 0 = no cell
    pred_area = pred_area.drop(index=0, errors="ignore")  # 0 = no cell

    iou = overlap / (gt_area.values[:, None] + pred_area.values[None, :] - overlap)
    matches = iou > IOU_THRESHOLD
    tp = matches.values.sum()
    precision = tp / len(pred_area)
    recall = tp / len(gt_area)
    return {
        "tp": tp,
        "fp": len(pred_area) - tp,
        "fn": len(gt_area) - tp,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall),
    }


def match_vertices(
    gt_vertices: pd.DataFrame, pred_vertices: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """1:1 pairs (GT row, pred row) within VERTEX_MATCH_RADIUS, as row positions."""
    dist = cdist(gt_vertices[["y", "x"]], pred_vertices[["y", "x"]])
    # Pairs further apart than the radius get a huge cost, so they are never chosen.
    cost = np.where(dist > VERTEX_MATCH_RADIUS, 1e6, dist)
    rows, cols = linear_sum_assignment(cost)
    ok = cost[rows, cols] <= VERTEX_MATCH_RADIUS
    return rows[ok], cols[ok]


def vertex_scores(gt_vertices: pd.DataFrame, pred_vertices: pd.DataFrame) -> dict:
    """Scores of the matched GT/predicted vertex pairs (match_vertices):
    TP, FP, FN, precision, recall, F1, and the share of pairs with the same degree.
    Keys start with v_ so they don't overwrite the cell scores."""
    rows, cols = match_vertices(gt_vertices, pred_vertices)
    tp = len(rows)
    precision = tp / len(pred_vertices)
    recall = tp / len(gt_vertices)
    # .values: rows/cols are positions, the filtered GT table keeps its old index
    same_degree = (
        gt_vertices["degree"].values[rows] == pred_vertices["degree"].values[cols]
    )
    return {
        "v_tp": tp,
        "v_fp": len(pred_vertices) - tp,
        "v_fn": len(gt_vertices) - tp,
        "v_precision": precision,
        "v_recall": recall,
        "v_f1": 2 * precision * recall / (precision + recall),
        "v_degree_agree": same_degree.mean(),
    }


def degree_bin(degrees: pd.Series) -> pd.Series:
    """Vertex degrees -> bins "3", "4", "5+" (DEGREE_BINS).
    Categorical with fixed categories, so empty bins still show up in counts and crosstabs."""
    bins = degrees.clip(upper=5).map({3: "3", 4: "4", 5: "5+"})
    return pd.Series(pd.Categorical(bins, categories=DEGREE_BINS), index=degrees.index)


def degree_scores(
    pairs: pd.DataFrame, gt_degrees: pd.Series, pred_degrees: pd.Series
) -> pd.DataFrame:
    """
    Per degree bin (3, 4, 5+):
    - GT and predicted counts
    - correct = matched pairs (by position) with the same bin
    - recall, precision, F1
    Empty bins are NaN."""
    gt_bins = degree_bin(pairs["gt_degree"])
    pred_bins = degree_bin(pairs["pred_degree"])
    same = gt_bins == pred_bins
    correct = gt_bins[same].value_counts(sort=False)
    gt = degree_bin(gt_degrees).value_counts(sort=False)
    pred = degree_bin(pred_degrees).value_counts(sort=False)
    df = pd.DataFrame({"gt": gt, "pred": pred, "correct": correct})
    df["recall"] = df["correct"] / df["gt"]
    df["precision"] = df["correct"] / df["pred"]
    df["f1"] = 2 * df["recall"] * df["precision"] / (df["recall"] + df["precision"])
    df.index.name = "degree"
    return df


if __name__ == "__main__":
    # Quick check on one frame: GT index 0 (= frame 0)
    gt_tile = tifffile.imread(gt_path("0730_PAK4_E1"))[0]
    junction, interior = separate_mask(gt_tile)
    print("painted wall px:", (gt_tile == WALL).sum())
    print("junction:", junction.shape, junction.dtype, junction.sum())
    print("interior:", interior.shape, interior.dtype, interior.sum())
    print("overlap:", (junction & interior).sum())
    print("painted wall inside interior:", (interior & (gt_tile == WALL)).sum())
