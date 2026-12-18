"""Check the GT vertices in napari manually, one full frame per slider step.

For a frame that is not in private/gt_full/<ID>_vertices.csv yet, it starts from
- the hand-checked vertices of the old crops (<ID>_vertices_crops.csv, migrate_gt.py),
- plus find_vertices on the GT labels wherever no crop vertex lies within
  VERTEX_MATCH_RADIUS: the new quadrants and the old crop edges.
The detector output is kept in private/gt_full/<ID>_vertices_auto.csv.
One points layer per degree: add, delete or move points.
Closing the window saves private/gt_full/<ID>_vertices.csv (frame, y, x, degree).
Running it again resumes from that file.

    uv run annotate_vertices.py 0726_ctrl_E4
"""

import argparse

import napari
import numpy as np
import pandas as pd
import tifffile
from scipy.spatial.distance import cdist

from annotate_gt import DEV, EVAL, TARGETS, WALL, gt_path, vertex_path
from evaluate import VERTEX_MATCH_RADIUS
from load_frames import load_stack, match_videos
from preprocess import normalize_frame
from segment import cells_to_labels, find_vertices

DEGREES = {3: "green", 4: "orange", 5: "red"}  # one points layer per degree
COLUMNS = ["frame", "y", "x", "degree"]


def start_vertices(auto: pd.DataFrame, checked: pd.DataFrame) -> pd.DataFrame:
    """Hand-checked vertices of one frame, plus the detector vertices that are
    farther than VERTEX_MATCH_RADIUS from all of them."""
    if checked.empty or auto.empty:
        return pd.concat([checked, auto], ignore_index=True)
    dist = cdist(auto[["y", "x"]], checked[["y", "x"]])
    far = (dist > VERTEX_MATCH_RADIUS).all(axis=1)
    return pd.concat([checked, auto[far]], ignore_index=True)


def annotate(vid_name: str, frames: list[int]) -> None:
    """Open the GT frames with their vertices; save on close.
    Rows of other frames in the CSV (e.g. DEV when annotating EVAL) are kept as they are."""
    stack, _ = load_stack(match_videos(vid_name))
    gt = tifffile.imread(gt_path(vid_name))  # (frame, Y, X)
    norm_frames = [normalize_frame(stack[frame]) for frame in frames]
    gt_labels = [
        cells_to_labels(gt[TARGETS[vid_name].index(frame)] > WALL) for frame in frames
    ]

    # Start: the hand-checked file if it exists, crop vertices + detector otherwise
    out = vertex_path(vid_name)
    saved = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=COLUMNS)
    crops_path = vertex_path(vid_name, "_crops")
    crop_vertices = (
        pd.read_csv(crops_path)
        if crops_path.exists()
        else pd.DataFrame(columns=COLUMNS)
    )
    new_frames = [frame for frame in frames if frame not in set(saved["frame"])]
    if new_frames:
        auto = {
            frame: find_vertices(labels).assign(frame=frame)
            for frame, labels in zip(frames, gt_labels)
            if frame in new_frames
        }
        auto_path = vertex_path(vid_name, "_auto")
        old_auto = [pd.read_csv(auto_path)] if auto_path.exists() else []
        pd.concat(old_auto + list(auto.values()), ignore_index=True).to_csv(
            auto_path, index=False
        )
        start = [
            start_vertices(auto[frame], crop_vertices[crop_vertices["frame"] == frame])
            for frame in new_frames
        ]
        saved = pd.concat([saved, *start], ignore_index=True)
    # Numeric columns: the empty start table is object dtype, napari needs floats
    saved = saved.astype({"frame": int, "y": float, "x": float, "degree": int})
    shown = saved["frame"].isin(frames)
    other, vertices = saved[~shown], saved[shown].copy()
    vertices["tile"] = [frames.index(frame) for frame in vertices["frame"]]

    viewer = napari.Viewer(title=f"GT vertices {vid_name}, frames {frames}")
    viewer.add_image(
        np.stack(norm_frames), name=vid_name, colormap="gray", contrast_limits=[0, 1]
    )
    cells = viewer.add_labels(np.stack(gt_labels), name="GT labels", opacity=0.5)
    cells.contour = 1  # outlines only
    layers = {}
    for degree, color in DEGREES.items():
        rows = vertices[vertices["degree"] == degree]
        layers[degree] = viewer.add_points(
            rows[["tile", "y", "x"]].values,
            ndim=3,
            name=f"degree {degree}",
            size=5,
            face_color=color,
            opacity=0.5,  # see the junction underneath
        )
    viewer.dims.axis_labels = ("tile", "y", "x")
    for tile, frame in enumerate(frames):
        print(f"tile {tile} = frame {frame}")
    napari.run()  # blocks until the window is closed

    # Save: points of every degree layer, tile -> frame, plus untouched rows
    checked = []
    for degree, layer in layers.items():
        points = pd.DataFrame(layer.data, columns=["tile", "y", "x"])
        tiles = points.pop("tile").round().astype(int)
        checked.append(
            points.assign(frame=[frames[tile] for tile in tiles], degree=degree)
        )
    result = pd.concat([other] + checked, ignore_index=True)
    result = result[COLUMNS].astype({"frame": int, "degree": int})
    result = result.sort_values(["frame", "y", "x"])
    result.to_csv(out, index=False)
    print("saved", out, len(result), "vertices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check full-frame vertex annotations in napari"
    )
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    parser.add_argument(
        "video", nargs="?", help="review only this video in the selected split"
    )
    args = parser.parse_args()
    targets = {"dev": DEV, "eval": EVAL}[args.split]
    if args.video:
        if args.video not in targets:
            parser.error(f"{args.video} is outside the {args.split} split")
        targets = {args.video: targets[args.video]}
    for vid_name, frames in targets.items():
        annotate(vid_name, frames)
