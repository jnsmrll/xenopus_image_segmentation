"""Experimental junction detector using Cellpose contacts and membrane profiles.

All lengths are in pixels at the native resolution of the DEV stacks. Neither
ground truth nor video identity enters the detector.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from segment import EDGE_MARGIN
from temporal import VERTEX_COLUMNS


@dataclass(frozen=True)
class MergeRule:
    # The existing 3 px dilation joins candidates roughly 7 px apart.
    close: float = 7.25
    reach: float = 15.0
    max_peak: float = 0.5
    min_width: float = 2.5
    guard_broad_tips: bool = False


def contacts(labels):
    """Collapse touching 2x2 junction blocks and retain their incident cell IDs."""
    blocks = np.lib.stride_tricks.sliding_window_view(labels, (2, 2))
    values = np.sort(blocks.reshape(*blocks.shape[:2], 4), axis=-1)
    distinct = (np.diff(values, axis=-1) != 0).sum(axis=-1) + (values[..., 0] != 0)
    components, _ = ndi.label(distinct >= 3, structure=np.ones((3, 3)))
    positions, cells = [], []
    for key, box in enumerate(ndi.find_objects(components), start=1):
        mask = components[box] == key
        y, x = np.nonzero(mask)
        # Block centers lie half a pixel away from their top-left corner.
        positions.append((box[0].start + y.mean() + 0.5, box[1].start + x.mean() + 0.5))
        cells.append(set(np.unique(values[box][mask])) - {0})
    return np.asarray(positions, dtype=float).reshape(-1, 2), cells


def tip_fraction(labels, a, b, tips):
    """Estimate the angular fraction occupied by the non-shared cells.

    Sample a ring 8.4 to 14 px from each end of the short contact, keeping
    only tip pixels on that endpoint's side of the perpendicular bisector.
    A quarter of a complete ring corresponds to a right angle.
    """
    center = np.rint((a + b) / 2).astype(int)
    lo, hi = np.maximum(center - 22, 0), np.minimum(center + 23, labels.shape)
    patch = labels[lo[0] : hi[0], lo[1] : hi[1]]
    xy = np.indices(patch.shape).reshape(2, -1).T + lo
    target = np.isin(patch.ravel(), list(tips))
    direction = (b - a) / np.linalg.norm(b - a)
    fractions = []
    for point, inward in ((a, direction), (b, -direction)):
        delta = xy - point
        radius = np.linalg.norm(delta, axis=1)
        ring = (radius >= 0.6 * 14) & (radius <= 14)
        near = (xy - (a + b) / 2) @ inward < 0
        fractions.append((ring & target & near).sum() / max(1, ring.sum()))
    return np.mean(fractions)


def membrane_profile(image, a, b):
    """Return central ridge intensity and effective width across a short edge."""
    direction = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-direction[1], direction[0]])
    # Seven parallel cross-sections in the middle 40% avoid the endpoints.
    centers = a + np.linspace(0.3, 0.7, 7)[:, None] * (b - a)
    coords = centers[:, None] + np.arange(-8, 9)[None, :, None] * normal
    strips = ndi.map_coordinates(
        image, np.moveaxis(coords, -1, 0), order=1, mode="nearest"
    ).clip(min=0)
    peak = strips[:, 6:11].max(axis=1)
    # Integrated intensity / height approximates width. Regularize near black.
    return np.median(peak), np.mean(strips.sum(axis=1) / (peak + 0.02))


def broad_tips(labels, a, b, tips):
    return np.linalg.norm(b - a) >= 6 and tip_fraction(labels, a, b, tips) > 0.30


def should_join(labels, image, a, b, tips, degree, rule):
    """Decide whether one contact represents a single higher-order junction."""
    distance = np.linalg.norm(b - a)
    if distance <= rule.close:
        return not rule.guard_broad_tips or not broad_tips(labels, a, b, tips)
    if distance > rule.reach or (degree >= 5 and distance > 12):
        return False
    fraction = tip_fraction(labels, a, b, tips)
    peak, width = membrane_profile(image, a, b)
    if width < rule.min_width:
        return False
    if degree >= 5:
        # Crowded centers can be bright. Require more acute tips instead.
        return fraction <= 0.18
    return peak <= rule.max_peak and fraction <= (0.25 if distance <= 12 else 0.20)


def fragments(labels):
    """Very small interior regions are weak evidence for an extra cell."""
    ids, areas = np.unique(labels[labels > 0], return_counts=True)
    if not len(ids):
        return set()
    border = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    return set(ids[areas < 0.05 * np.median(areas)]) - set(border)


@dataclass(frozen=True)
class Junction:
    """A geometry proposal and its original three-cell contacts, if any."""

    point: tuple[float, float, int]
    parts: tuple[tuple[float, float, int], ...]
    has_fragment: bool
    broad: bool


def junctions(labels, image, rule=MergeRule()):
    """Join nearby contacts sharing an edge, shortest first. Leave masks intact."""
    positions, cells = contacts(labels)
    pairs = cKDTree(positions).query_pairs(max(rule.close, rule.reach))
    edges = sorted(
        (np.linalg.norm(positions[i] - positions[j]), i, j) for i, j in pairs
    )
    owner = np.arange(len(cells))
    members = {i: [i] for i in owner}
    incident = [s.copy() for s in cells]
    broad = set()
    for distance, i, j in edges:
        left, right = owner[i], owner[j]
        if (
            left == right
            or len(cells[i] & cells[j]) < 2
            or len(cells[i] | cells[j]) < 4
        ):
            continue
        combined = incident[left] | incident[right]
        if should_join(
            labels,
            image,
            positions[i],
            positions[j],
            cells[i] ^ cells[j],
            len(combined),
            rule,
        ):
            if (
                distance <= rule.close
                and not rule.guard_broad_tips
                and broad_tips(labels, positions[i], positions[j], cells[i] ^ cells[j])
            ):
                broad.add(i)
            owner[members[right]] = left
            members[left].extend(members.pop(right))
            incident[left] = combined

    ignore = fragments(labels)

    def inside(position):
        return np.all(
            (position >= EDGE_MARGIN)
            & (position < np.array(labels.shape) - EDGE_MARGIN)
        )

    for root, indices in members.items():
        degree = len(incident[root] - ignore)
        center = positions[indices].mean(axis=0)
        if degree < 3 or not inside(center):
            continue
        parts = tuple(
            (*positions[i], 3)
            for i in indices
            if len(cells[i] - ignore) == 3 and inside(positions[i])
        )
        yield Junction(
            (*center, degree),
            parts,
            bool(incident[root] & ignore),
            not broad.isdisjoint(indices),
        )


def geometry_vertices(labels, image, rule=MergeRule()):
    points = [group.point for group in junctions(labels, image, rule)]
    return pd.DataFrame(points, columns=VERTEX_COLUMNS, dtype=float)
