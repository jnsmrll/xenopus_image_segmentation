"""Run segment_frame on every full frame videos.

uv run run_video.py
    -> results/<ID>_labels.tif, <ID>_vertices.csv, <ID>_overlay.mp4, params.json
    -> docs/degree_counts.csv (vertex degree bins per video)
view_video opens one video's results in napari.
"""

import json
import time
from pathlib import Path

import cv2
import napari
import numpy as np
import pandas as pd
import tifffile
from skimage.segmentation import find_boundaries

from evaluate import degree_bin
from load_frames import load_stack, video_id, videos
from preprocess import normalize_frame
from segment import (
    EDGE_MARGIN,
    LOW_FRACTION,
    SEED_H,
    SEED_MERGE_RADIUS,
    VERTEX_MERGE_RADIUS,
    segment_frame,
)

RESULTS: Path = Path("results")
DEGREE_COLORS: dict = {
    "3": "green",
    "4": "orange",
    "5+": "red",
}  # one points layer per bin
DEGREE_BGR: dict = {"3": (0, 255, 0), "4": (0, 165, 255), "5+": (0, 0, 255)}


def run_video(path: Path, n_frames: int | None = None) -> float:
    """
    Loads frames of a video.
    Creates tif with labels.
    Creates csv with vertices.
    """
    start = time.perf_counter()
    stack, _ = load_stack(path)
    vid_name = video_id(path)
    labels = []
    vertices = []
    for index, frame in enumerate(stack[:n_frames]):
        frame_labels, frame_vertices = segment_frame(frame)
        labels.append(frame_labels)
        vertices.append(frame_vertices.assign(frame=index))
    labels = np.stack(labels)
    tifffile.imwrite(
        RESULTS / f"{vid_name}_labels.tif",
        labels.astype(np.uint16),
        imagej=True,
        metadata={"axes": "TYX"},
    )
    df = pd.concat(vertices, ignore_index=True)
    df[["frame", "y", "x", "degree"]].to_csv(
        RESULTS / f"{vid_name}_vertices.csv", index=False
    )
    end = time.perf_counter()
    # print(f"Video: {vid_name}")
    # print(f"Frames: {len(labels)}")
    # print(f"Mean number of cells: {labels.max(axis=(1, 2)).mean():.3f}")
    # print(f"Number of vertices: {len(df)}")
    return end - start


def view_video(path: Path) -> None:
    """Saved labels (outlines) and vertices (colored by degree bin) of one video
    over its normalized frames in napari."""
    stack, _ = load_stack(path)
    vid_name = video_id(path)
    labels = tifffile.imread(RESULTS / f"{vid_name}_labels.tif")
    vertices = pd.read_csv(RESULTS / f"{vid_name}_vertices.csv")
    bins = degree_bin(vertices["degree"])

    viewer = napari.Viewer(title=f"Results {vid_name}")
    viewer.add_image(
        np.stack([normalize_frame(frame) for frame in stack]),
        name=vid_name,
        colormap="gray",
        contrast_limits=[0, 1],
    )
    cells = viewer.add_labels(labels, name="labels", opacity=0.5)
    cells.contour = 1  # outlines only
    for name, color in DEGREE_COLORS.items():
        rows = vertices[bins == name]
        viewer.add_points(
            rows[["frame", "y", "x"]].values,
            ndim=3,
            name=f"degree {name}",
            size=5,
            face_color=color,
        )
    viewer.dims.axis_labels = ("frame", "y", "x")
    napari.run()  # blocks until the window is closed


def overlay_frame(
    frame_norm: np.ndarray, labels: np.ndarray, vertices: pd.DataFrame
) -> np.ndarray:
    """Generates one frame overlayed by vertices."""
    frame_clip = np.clip(frame_norm, 0, 1) * 255
    frame_8bit = frame_clip.astype(np.uint8)
    img = cv2.cvtColor(frame_8bit, cv2.COLOR_GRAY2BGR)
    cell_boundaries = find_boundaries(labels, mode="inner")
    img[cell_boundaries] = (180, 0, 180)
    vertices = vertices.assign(bin=degree_bin(vertices["degree"]))
    for row in vertices.itertuples():
        cv2.circle(
            img, (int(round(row.x)), int(round(row.y))), 3, DEGREE_BGR[row.bin], -1
        )
    return img


def write_overlay(path: Path, fps: int = 5) -> None:
    """Steps through video and overlays vertices on every frame.
    Returns new mp4."""
    stack, _ = load_stack(path)
    vid_name = video_id(path)
    labels = tifffile.imread(RESULTS / f"{vid_name}_labels.tif")
    vertices = pd.read_csv(RESULTS / f"{vid_name}_vertices.csv")
    n_frames, height, width = labels.shape
    writer = cv2.VideoWriter(
        str(RESULTS / f"{vid_name}_overlay.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Writer not opened properly.")
    for i in range(n_frames):
        frame_norm = normalize_frame(stack[i])
        frame_labels = labels[i]
        frame_vertices = vertices[vertices["frame"] == i]
        img = overlay_frame(frame_norm, frame_labels, frame_vertices)
        writer.write(img)
    writer.release()


def degree_counts(video_split: str) -> None:
    """Vertex degree bins per video over all its frames -> docs/degree_counts.csv:
    frames, mean vertices per frame and the share (%) of each bin."""
    all_vertices = []
    for path in videos(video_split):
        vid_name = video_id(path)
        vertices = pd.read_csv(RESULTS / f"{vid_name}_vertices.csv")
        all_vertices.append(vertices.assign(vid=vid_name))
    df = pd.concat(all_vertices, ignore_index=True)
    df["bin"] = degree_bin(df["degree"])

    by_vid = df.groupby("vid", sort=False)
    frames = by_vid["frame"].nunique()
    # bin is categorical, so empty bins (e.g. no 5+ in E5) stay as 0 %
    shares = by_vid["bin"].value_counts(normalize=True).unstack() * 100
    counts = pd.DataFrame(
        {"frames": frames, "vertices_per_frame": by_vid.size() / frames}
    ).join(shares.add_prefix("pct_"))
    print(counts.round(2))
    counts.round(2).to_csv("docs/degree_counts.csv")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    params = {
        "edge_margin": EDGE_MARGIN,
        "low_fraction": LOW_FRACTION,
        "seed_h": SEED_H,
        "seed_merge_radius": SEED_MERGE_RADIUS,
        "vertex_merge_radius": VERTEX_MERGE_RADIUS,
    }
    with open(RESULTS / "params.json", "w") as f:
        json.dump(params, f, indent=2)

    for path in videos("0730"):
        # duration = run_video(path)
        # write_overlay(path)
        # print(f"Segmentation of {video_id(path)} took {duration:.2f}s.")
        print("-" * 60)
    # view_video(path)  # last video of the loop
    degree_counts("0730")
