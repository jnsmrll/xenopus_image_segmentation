import argparse
from pathlib import Path

import napari
import numpy as np
import tifffile

from load_frames import load_stack, match_videos

WALL = 1  # label id for traced junctions; cells get 2, 3, ...
CROPS = [
    (0, 256, 0, 256),
    (256, 512, 256, 512),
]  # top-left, bottom-right
GT_DIR = Path("private/gt")  # offline, never in git (shows the cells)
# One control and one PAK4 video per session, first and last frame
TARGETS = {
    "0730_PAK4_E1": [0, 50, 99],
    "0730_ctrl_E1": [0, 119],
    "0726_ctrl_E4": [0, 9],  # textured cytoplasm, most saturated
    "0726_PAK4_E3": [0, 7],
}
# Tune on DEV only, freeze parameters, then score EVAL once (both crops each).
# 0726 stays held out for the transfer test.
DEV = {"0730_PAK4_E1": [0, 50]}
EVAL = {"0730_PAK4_E1": [99], "0730_ctrl_E1": [0, 119]}


def gt_path(vid: str) -> Path:
    return GT_DIR / f"{vid}.tif"


def vertex_path(vid: str, suffix: str = "") -> Path:
    return GT_DIR / f"{vid}_vertices{suffix}.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Annotate GT tiles in napari")
    parser.add_argument(
        "video", nargs="?", choices=TARGETS, help="omit to list progress"
    )
    args = parser.parse_args()

    if args.video is None:
        for vid, frames in TARGETS.items():
            path = gt_path(vid)
            gt = tifffile.imread(path) if path.exists() else np.zeros((0, 0, 0, 0))
            done = (gt == WALL).any(axis=(2, 3)).sum()
            print(f"{vid}  frames {frames}  {done}/{len(frames) * len(CROPS)} traced")
        raise SystemExit

    vid = args.video
    frames = TARGETS[vid]
    out = gt_path(vid)
    stack, meta = load_stack(match_videos(vid))

    # (crop, frame, Y, X)
    tiles = np.stack([stack[frames, y0:y1, x0:x1] for y0, y1, x0, x1 in CROPS])
    # Resume a previous session if the GT file already exists
    gt = (
        tifffile.imread(out) if out.exists() else np.zeros(tiles.shape, dtype=np.uint16)
    )

    viewer = napari.Viewer(title=f"GT {vid}, frames {frames}")
    viewer.add_image(tiles, name=vid, colormap="gray")
    layer = viewer.add_labels(gt, name="gt", opacity=0.5)
    layer.brush_size = 2
    layer.selected_label = WALL
    viewer.dims.axis_labels = ("crop", "frame", "y", "x")
    napari.run()

    out.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        out, layer.data.astype(np.uint16), metadata={"frames": frames, "crops": CROPS}
    )
    print("saved", out, "frames", frames, "crops", CROPS)
