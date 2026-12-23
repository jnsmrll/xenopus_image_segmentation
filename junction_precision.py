"""Check proposed 4+ merges using membrane intensity and nearby frames."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from temporal import VERTEX_COLUMNS, vertex_votes


def fourth_arm(labels, image, point):
    """Median signal at the fourth-brightest cell boundary on concentric rings."""
    radii = np.arange(5, 17)
    angles = np.arange(216) * (2 * np.pi / 216)
    directions = np.stack([np.sin(angles), np.cos(angles)])
    coords = np.asarray(point[:2])[:, None, None] + directions[:, None] * radii[:, None]
    ids = ndi.map_coordinates(labels, coords, order=0, mode="nearest")
    signal = ndi.map_coordinates(image, coords, order=1, mode="nearest")
    # Allow ~7 degrees either way for imperfectly centered boundaries.
    peaks = ndi.maximum_filter1d(signal, 9, axis=-1, mode="wrap")
    previous = np.roll(ids, 1, axis=1)
    edges = (ids != previous) & (ids > 0) & (previous > 0)
    fourth = [
        np.sort(row[mask])[-4] for row, mask in zip(peaks, edges) if mask.sum() >= 4
    ]
    return np.median(fourth) if fourth else 0.0


def points(groups):
    return pd.DataFrame([g.point for g in groups], columns=VERTEX_COLUMNS, dtype=float)


def support(current, neighbors):
    """One-to-one votes between 4+ proposals, keyed by signed frame offset."""
    high = current[current.degree >= 4]
    return {
        offset: vertex_votes(high, other[other.degree >= 4], flow)
        for offset, (other, flow) in neighbors.items()
    }


def supported(votes, broad):
    """Ignore out-of-view projections. Require stronger support for broad tips."""
    visible = [offset for offset, vote in votes.items() if vote >= 0]
    if broad:
        return bool(visible) and all(votes[k] >= 4 for k in visible)
    # Don't discard ordinary calls for one-sided evidence at a movie end.
    surrounded = any(k < 0 for k in visible) and any(k > 0 for k in visible)
    return not surrounded or any(votes[k] >= 4 for k in visible)


def filter_junctions(
    groups, signals, votes, *, floor=0.05, fragments=True, temporal=True, unanimous=()
):
    """Restore original triples from rejected groups.

    Signals, votes and optional stricter checks index just the 4+ proposals.
    """
    result = []
    i = 0
    for group in groups:
        if group.point[2] < 4:
            result.append(group.point)
            continue
        evidence = {k: values[i] for k, values in votes.items()}
        reject = (
            (fragments and group.has_fragment)
            or (floor is not None and signals[i] < floor)
            or (temporal and not supported(evidence, group.broad or i in unanimous))
        )
        if reject:
            result.extend(group.parts)
        else:
            result.append(group.point)
        i += 1
    return pd.DataFrame(result, columns=VERTEX_COLUMNS, dtype=float)
