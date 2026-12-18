"""Vertex merge radius on the DEV tiles.

    uv run exp_vertices.py  # -> docs/vertex_radius.csv

The cell labels come from the frozen pipeline and are computed once per tile; only
the merge radius of find_vertices changes. Scored against the hand-checked GT
vertices, per degree bin (3, 4, 5+) and pooled over all tiles.
"""

import numpy as np
import pandas as pd
from skimage.segmentation import watershed

from annotate_gt import CROP_DEV as DEV
from evaluate import degree_scores, match_vertices
from load_frames import load_stack, match_videos
from legacy_crops import crop_tiles, crop_vertex_path
from preprocess import normalize_frame
from segment import cell_seeds, find_vertices, hysteresis_mask

VERTEX_MERGE_RADII: list[int] = [2, 3, 4]


def dev_tiles() -> list[tuple[pd.DataFrame, np.ndarray]]:
    """(GT vertices, predicted labels) for every DEV tile, labels from the pipeline."""
    tiles = []
    for vid_name in DEV:
        stack, _ = load_stack(match_videos(vid_name))
        gt_vertices_all = pd.read_csv(crop_vertex_path(vid_name))
        for frame in DEV[vid_name]:
            frame_norm = normalize_frame(stack[frame])
            crop_norm = crop_tiles(frame_norm)
            crop_mask = crop_tiles(hysteresis_mask(frame_norm))
            for crop_index in range(len(crop_mask)):
                gt_vertices = gt_vertices_all[
                    (gt_vertices_all["frame"] == frame)
                    & (gt_vertices_all["crop"] == crop_index)
                ]
                seeds = cell_seeds(~crop_mask[crop_index])
                tiles.append((gt_vertices, watershed(crop_norm[crop_index], seeds)))
    return tiles


if __name__ == "__main__":
    tiles = dev_tiles()
    results = []
    for radius in VERTEX_MERGE_RADII:
        pairs, gt_degrees, pred_degrees = [], [], []
        for gt_vertices, labels in tiles:
            pred_vertices = find_vertices(labels, merge_radius=radius)
            rows, cols = match_vertices(gt_vertices, pred_vertices)
            pairs.append(
                pd.DataFrame(
                    {
                        "gt_degree": gt_vertices["degree"].values[rows],
                        "pred_degree": pred_vertices["degree"].values[cols],
                    }
                )
            )
            gt_degrees.append(gt_vertices["degree"])
            pred_degrees.append(pred_vertices["degree"])
        scores = degree_scores(
            pd.concat(pairs, ignore_index=True),
            pd.concat(gt_degrees, ignore_index=True),
            pd.concat(pred_degrees, ignore_index=True),
        )
        results.append(scores.assign(radius=radius))
    df = pd.concat(results)
    df.round(4).to_csv("docs/vertex_radius.csv")
    print(df.round(3))
