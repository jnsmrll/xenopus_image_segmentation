"""Check the GT vertices in napari manually.

Starts from find_vertices on the GT labels;
that unchecked version is kept in private/gt/<ID>_vertices_auto.csv.
One points layer per degree: add, delete or move points
Closing the window saves private/gt/<ID>_vertices.csv (frame, crop, y, x, degree).
Running it again resumes from that file.

    uv run annotate_vertices.py
"""

import napari
import numpy as np
import pandas as pd
import tifffile

from annotate_gt import DEV, EVAL, TARGETS, WALL, gt_path, vertex_path
from load_frames import load_stack, match_videos
from preprocess import crop_tiles, normalize_frame
from segment import cells_to_labels, find_vertices

DEGREES = {3: "green", 4: "orange", 5: "red"}  # one points layer per degree


def annotate(vid_name: str, frames: list[int]) -> None:
    """Open the GT tiles of these frames with their vertices; save on close.
    Rows of other frames in the CSV (e.g. DEV when annotating EVAL) are kept as they are."""
    # Tiles in slider order; tile_ids[i] = (frame, crop) of slider position i
    stack, _ = load_stack(match_videos(vid_name))
    gt_tiles = tifffile.imread(gt_path(vid_name))
    norm_tiles, gt_labels, tile_ids = [], [], []
    for frame in frames:
        gt_index = TARGETS[vid_name].index(frame)
        crop_norm = crop_tiles(normalize_frame(stack[frame]))
        for crop_index in range(len(crop_norm)):
            norm_tiles.append(crop_norm[crop_index])
            gt_labels.append(cells_to_labels(gt_tiles[crop_index, gt_index] > WALL))
            tile_ids.append((frame, crop_index))

    # Start: the hand-checked file if it exists, the detector for tiles not in it yet
    out = vertex_path(vid_name)
    saved = (
        pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["frame", "crop"])
    )
    in_file = set(zip(saved["frame"], saved["crop"]))
    new = [
        find_vertices(labels).assign(frame=frame, crop=crop)
        for labels, (frame, crop) in zip(gt_labels, tile_ids)
        if (frame, crop) not in in_file
    ]
    if new:
        new = pd.concat(new, ignore_index=True)
        auto = vertex_path(vid_name, "_auto")
        old_auto = [pd.read_csv(auto)] if auto.exists() else []
        pd.concat(old_auto + [new], ignore_index=True).to_csv(auto, index=False)
        saved = pd.concat([saved, new], ignore_index=True)
    shown = [(f, c) in tile_ids for f, c in zip(saved["frame"], saved["crop"])]
    other, vertices = saved[~np.array(shown)], saved[np.array(shown)].copy()
    vertices["tile"] = [
        tile_ids.index((f, c)) for f, c in zip(vertices["frame"], vertices["crop"])
    ]

    viewer = napari.Viewer(title=f"GT vertices {vid_name}, frames {frames}")
    viewer.add_image(
        np.stack(norm_tiles), name=vid_name, colormap="gray", contrast_limits=[0, 1]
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
    for tile, (frame, crop) in enumerate(tile_ids):
        print(f"tile {tile} = frame {frame}, crop {crop}")
    napari.run()  # blocks until the window is closed

    # Save: points of every degree layer, tile -> (frame, crop), plus untouched rows
    checked = []
    for degree, layer in layers.items():
        points = pd.DataFrame(layer.data, columns=["tile", "y", "x"])
        tiles = points.pop("tile").round().astype(int)
        checked.append(
            points.assign(
                frame=[tile_ids[t][0] for t in tiles],
                crop=[tile_ids[t][1] for t in tiles],
                degree=degree,
            )
        )
    result = pd.concat([other] + checked, ignore_index=True)
    result = result[["frame", "crop", "y", "x", "degree"]].astype(
        {"frame": int, "crop": int, "degree": int}
    )
    result = result.sort_values(["frame", "crop", "y", "x"])
    result.to_csv(out, index=False)
    print("saved", out, len(result), "vertices")


if __name__ == "__main__":
    SPLIT = "eval"  # "dev" or "eval"; tiles that are already in the CSV are resumed
    for vid_name, frames in {"dev": DEV, "eval": EVAL}[SPLIT].items():
        annotate(vid_name, frames)
