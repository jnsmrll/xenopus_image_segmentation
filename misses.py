"""Describe and sort missed 4+ junctions. No napari, no Cellpose: easy to test.

A "case" is a GT junction the reference method gets wrong at priority 1 or 2:
- "miss": a GT 4+ point with no 4+ prediction within 5 px (one-to-one),
- "5+ undercount": a GT 5+ point matched to a predicted 4.

Everything here only reads a predicted label image, its vertices and the GT
point. It never changes the detector.
"""

import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from skimage.measure import label, regionprops
from skimage.morphology import dilation, disk

from evaluate import match_vertices
from segment import EDGE_MARGIN, VERTEX_MERGE_RADIUS

# Categories in key order: key 1 is "split", key 5 is "other".
CATEGORIES = ("split", "short tip", "missing cell", "GT questionable", "other")
DEFINITIONS = {
    "split": "The junction is predicted as two or more nearby vertices that "
    "together touch enough distinct predicted cells.",
    "short tip": "A narrow, pointy cell tapers into the junction, but its "
    "predicted mask stops a few pixels short.",
    "missing cell": "The extra cell is not in the prediction at all: merged "
    "into a neighbour or left unassigned (label 0).",
    "GT questionable": "Looking at the image, the annotation itself is doubtful "
    "(for example two 3-way junctions combined into one point).",
    "other": "None of the above, or unclear.",
}

# Thresholds of the automatic proposal (in pixels unless noted). See classify().
NEAR_PX = 8  # predicted vertices this close to the GT point belong to the case
RADII = (5, 8, 10)  # count distinct cells within these radii of the GT point
AT_POINT_PX = 3  # a vertex this close sits "at" the GT point
TIP_REACH_PX = 10  # the extra cell must come at least this close
TIP_PROBE_PX = 10  # measure the extra cell's width within this distance of its tip
TIP_WIDTH_PX = 3  # a tip at most this half-width is "narrow": see extra_cell()
FAR_PX = 20  # descriptive only: look this far for a candidate extra cell


def vertex_cells(labels, merge_radius=VERTEX_MERGE_RADIUS):
    """find_vertices, but also return the set of cell labels of each vertex.

    Same steps as segment.find_vertices (2x2 blocks with >= 3 cell labels,
    dilation by merge_radius, one vertex per region, label 0 ignored). Kept as
    a copy here so the detector itself stays untouched. Tests check that both
    give the same vertices.
    """
    block = np.stack(
        [labels[:-1, :-1], labels[:-1, 1:], labels[1:, :-1], labels[1:, 1:]]
    )
    block = np.sort(block, axis=0)
    n_labels = (np.diff(block, axis=0) != 0).sum(axis=0) + 1 - (block[0] == 0)
    candidates = np.zeros(labels.shape, bool)
    candidates[:-1, :-1] = n_labels >= 3
    regions = label(dilation(candidates, disk(merge_radius)), connectivity=2)
    rows = []
    for region in regionprops(regions):
        y, x = region.centroid
        h, w = labels.shape
        if not (
            EDGE_MARGIN <= y < h - EDGE_MARGIN and EDGE_MARGIN <= x < w - EDGE_MARGIN
        ):
            continue
        cells = set(np.unique(labels[regions == region.label]).tolist()) - {0}
        rows.append({"y": y, "x": x, "degree": len(cells), "cells": frozenset(cells)})
    return pd.DataFrame(rows, columns=["y", "x", "degree", "cells"])


def find_cases(truth, points):
    """GT rows the reference gets wrong, with kind "miss" or "5+ undercount".

    Same 4+ matching as exp_four_plus.counts: one-to-one within 5 px, degree
    plays no role in the pairing.
    """
    gt = truth[truth.degree >= 4].reset_index(drop=True)
    pred = points[points.degree >= 4].reset_index(drop=True)
    i, j = match_vertices(gt, pred)
    matched = np.zeros(len(gt), bool)
    matched[i] = True
    pred_degree = np.full(len(gt), np.nan)
    pred_degree[i] = pred.degree.to_numpy()[j]
    gt = gt.assign(matched_degree=pred_degree)
    misses = gt[~matched].assign(kind="miss")
    under = gt[matched & (gt.degree >= 5) & (pred_degree < 5)].assign(
        kind="5+ undercount"
    )
    return pd.concat([misses, under], ignore_index=True)


def distance_to_point(shape, y, x):
    yy, xx = np.indices(shape)
    return np.hypot(yy - y, xx - x)


def extra_cell(labels, dist, base, reach):
    """Distance and tip half-width of the closest cell not in base.

    Only cells within reach px of the point count; (nan, nan) if there is none.
    The half-width is the largest distance to the cell's own border among its
    pixels within TIP_PROBE_PX of its pixel closest to the point. Within 10 px
    a flat edge gives 5, a 90 degree corner about 4, a 45 degree wedge or a
    6 px wide strip about 3.
    """
    best, best_dist = 0, np.inf
    for cell in np.unique(labels[dist <= reach]):
        if cell == 0 or cell in base:
            continue
        closest = dist[labels == cell].min()
        if closest < best_dist:
            best, best_dist = cell, closest
    if not best:
        return np.nan, np.nan
    mine = labels == best
    inside = ndi.distance_transform_edt(np.pad(mine, 1))[1:-1, 1:-1]
    ty, tx = np.unravel_index(np.argmin(np.where(mine, dist, np.inf)), dist.shape)
    tip = mine & (distance_to_point(labels.shape, ty, tx) <= TIP_PROBE_PX)
    return best_dist, inside[tip].max()


def features(labels, cells, y, x, *, need):
    """Numbers that describe the prediction around one GT point (y, x).

    labels: predicted label image; cells: vertex_cells(labels);
    need: how many cells must meet (4 for a miss, 5 for a 5+ undercount).
    """
    dist = distance_to_point(labels.shape, y, x)
    row = {}
    for r in RADII:
        inside = labels[dist <= r]
        row[f"cells_{r}px"] = np.unique(inside[inside > 0]).size
    row["unassigned_8px"] = int(np.count_nonzero(labels[dist <= NEAR_PX] == 0))

    # Predicted vertices of any degree near the point, nearest first.
    d = np.hypot(cells.y - y, cells.x - x)
    near = cells.assign(dist=d)[d <= NEAR_PX].sort_values("dist")
    row["near_vertices"] = len(near)
    row["near_degrees"] = " ".join(str(v) for v in near.degree)
    row["near_dists"] = " ".join(f"{v:.1f}" for v in near.dist)
    row["nearest_px"] = near.dist.iloc[0] if len(near) else np.nan
    union = frozenset().union(*near.cells) if len(near) else frozenset()
    row["union_cells"] = len(union)

    # The "extra" cell: the closest cell that the nearest vertex does not touch.
    # Without a nearby vertex, every cell counts as extra.
    base = near.cells.iloc[0] if len(near) else frozenset()
    row["base_cells"] = len(base)
    row["extra_cell_px"], row["extra_halfwidth_px"] = extra_cell(
        labels, dist, base, TIP_REACH_PX
    )
    # Descriptive only: is there a candidate further away (a very short tip)?
    row["far_cell_px"], row["far_halfwidth_px"] = extra_cell(labels, dist, base, FAR_PX)

    # Descriptive only: a merged cell may show up as an unusually large cell.
    areas = np.bincount(labels.ravel())
    median = np.median(areas[1:][areas[1:] > 0])
    touching = np.unique(labels[dist <= NEAR_PX])
    touching = touching[touching > 0]
    row["largest_area_ratio"] = (
        areas[touching].max() / median if touching.size else np.nan
    )
    row["need"] = need
    return row


def classify(f):
    """Proposed category from one features() row. First matching rule wins.

    1. split: >= 2 predicted vertices within NEAR_PX that together touch
       >= need cells. Exception: if the nearest one sits at the GT point
       (within AT_POINT_PX) and the extra cell is narrow, rule 2 decides.
    2. short tip: >= need cells within TIP_REACH_PX, and the closest cell that
       the nearest vertex does not touch is narrow at its tip
       (half-width <= TIP_WIDTH_PX).
    3. missing cell: fewer than need cells within TIP_REACH_PX. The prediction
       has no candidate for the extra cell nearby.
    4. other: enough cells nearby, but no split and no narrow tip.
    "GT questionable" is never proposed: only the image can tell it apart
    from "missing cell".
    """
    need = f["need"]
    enough = f[f"cells_{TIP_REACH_PX}px"] >= need
    narrow = f["extra_halfwidth_px"] <= TIP_WIDTH_PX  # False for NaN
    if f["near_vertices"] >= 2 and f["union_cells"] >= need:
        if f["nearest_px"] > AT_POINT_PX or not narrow:
            return "split"
    if enough and narrow:
        return "short tip"
    if not enough:
        return "missing cell"
    return "other"


# ---- Review log: one row per case, rewritten after every key press. ----

LOG_COLUMNS = [
    "case",
    "video",
    "frame",
    "y",
    "x",
    "gt_degree",
    "kind",
    "category",
    "note",
]


QUEUE_COLUMNS = ["case", "batch", "video", "frame", "y", "x", "gt_degree", "kind"]


def case_id(video, frame, y, x):
    return f"{video}_{int(frame)}_{round(float(y))}_{round(float(x))}"


def load_queue(path):
    """The case list for the blind review: no features, no proposed category."""
    return pd.read_csv(path, usecols=QUEUE_COLUMNS)[QUEUE_COLUMNS]


class ReviewLog:
    """Confirmed categories by case id. Never holds the proposed category."""

    def __init__(self, path, cases):
        self.path = Path(path)
        self.cases = cases.reset_index(drop=True)
        self.rows = {}
        if self.path.exists():
            for row in pd.read_csv(self.path, dtype=str, keep_default_na=False).to_dict(
                "records"
            ):
                self.rows[row["case"]] = row
        known = set(self.cases.case)
        unknown = set(self.rows) - known
        if unknown:
            raise ValueError(f"{len(unknown)} reviewed cases are not in the case list")

    def get(self, index):
        return self.rows.get(self.cases.case[index], {})

    def category(self, index):
        return self.get(index).get("category", "")

    def note(self, index):
        return self.get(index).get("note", "")

    def first_open(self):
        """Index of the first case without a category, or len(cases) if done."""
        for index in range(len(self.cases)):
            if not self.category(index):
                return index
        return len(self.cases)

    def done(self):
        return sum(bool(self.category(i)) for i in range(len(self.cases)))

    def set(self, index, *, category=None, note=None):
        if category is not None and category not in CATEGORIES:
            raise ValueError(f"Unknown category {category!r}")
        case = self.cases.iloc[index]
        row = self.rows.setdefault(
            case.case,
            {
                "case": case.case,
                "video": case.video,
                "frame": str(case.frame),
                "y": f"{case.y:.1f}",
                "x": f"{case.x:.1f}",
                "gt_degree": str(case.gt_degree),
                "kind": case.kind,
                "category": "",
                "note": "",
            },
        )
        if category is not None:
            row["category"] = category
        if note is not None:
            row["note"] = note
        self.save()

    def save(self):
        """Write a temporary file first, so a crash never leaves half a CSV."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        order = {c: i for i, c in enumerate(self.cases.case)}
        rows = sorted(self.rows.values(), key=lambda r: order[r["case"]])
        with NamedTemporaryFile(
            "w", dir=self.path.parent, delete=False, newline="", suffix=".tmp"
        ) as tmp:
            writer = csv.DictWriter(tmp, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp.name, self.path)


# ---- Summaries ----


def proposal_counts(cases):
    """Counts of the proposed categories by batch and kind (all categories)."""
    table = pd.crosstab(
        [cases.batch, cases.kind],
        pd.Categorical(cases.proposed, CATEGORIES),
        dropna=False,
    )
    table.columns = list(CATEGORIES)
    table["total"] = table.sum(axis=1)
    return table.reset_index()


def agreement(cases, log):
    """Proposed vs confirmed categories for the reviewed cases.

    Returns (counts by batch/kind of the confirmed categories, confusion table
    with proposed in rows and confirmed in columns).
    """
    reviewed = pd.DataFrame(log.rows.values(), columns=LOG_COLUMNS)
    reviewed = reviewed[reviewed.category != ""]
    merged = cases.merge(reviewed[["case", "category"]], on="case")
    confirmed = pd.crosstab(
        [merged.batch, merged.kind],
        pd.Categorical(merged.category, CATEGORIES),
        dropna=False,
    )
    confirmed.columns = list(CATEGORIES)
    confirmed["total"] = confirmed.sum(axis=1)
    confusion = pd.crosstab(
        pd.Categorical(merged.proposed, CATEGORIES),
        pd.Categorical(merged.category, CATEGORIES),
        dropna=False,
    )
    confusion.index = [f"proposed {c}" for c in CATEGORIES]
    confusion.columns = list(CATEGORIES)
    return confirmed.reset_index(), confusion
