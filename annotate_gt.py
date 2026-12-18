import argparse
from pathlib import Path

import napari
import numpy as np
import tifffile

from load_frames import load_stack, match_videos

WALL = 1  # label id for traced junctions; cells get 2, 3, ...
GT_DIR = Path("private/gt_full")  # (frame, Y, X), offline, never in git (shows the cells)
# One control and one PAK4 video per session, first and last frame
TARGETS = {
    "0730_PAK4_E1": [0, 50, 99],
    "0730_ctrl_E1": [0, 119],
    "0726_ctrl_E4": [0, 9],  # textured cytoplasm, most saturated
    "0726_PAK4_E3": [0, 7],
}
# Preserve the original two-frame split for the historical crop experiments.
CROP_DEV = {"0730_PAK4_E1": [0, 50]}
# Tune on the full-frame DEV set. Only score EVAL after freezing the method.
DEV = {
    **CROP_DEV,
    "0726_ctrl_E4": TARGETS["0726_ctrl_E4"],
    "0726_PAK4_E3": TARGETS["0726_PAK4_E3"],
}
EVAL = {"0730_PAK4_E1": [99], "0730_ctrl_E1": [0, 119]}


def gt_path(vid: str) -> Path:
    return GT_DIR / f"{vid}.tif"


def vertex_path(vid: str, suffix: str = "") -> Path:
    return GT_DIR / f"{vid}_vertices{suffix}.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Annotate full-frame GT in napari")
    parser.add_argument(
        "video", nargs="?", choices=TARGETS, help="omit to list progress"
    )
    args = parser.parse_args()

    if args.video is None:
        # Painted = wall or cell; untraced pixels are 0
        for vid, frames in TARGETS.items():
            path = gt_path(vid)
            if not path.exists():
                print(f"{vid}  frames {frames}  no GT yet")
                continue
            painted = (tifffile.imread(path) > 0).mean(axis=(1, 2))
            done = "  ".join(f"{f}: {100 * p:.0f} %" for f, p in zip(frames, painted))
            print(f"{vid}  painted per frame  {done}")
        raise SystemExit

    vid = args.video
    frames = TARGETS[vid]
    out = gt_path(vid)
    stack, meta = load_stack(match_videos(vid))

    images = stack[frames]  # (frame, Y, X)
    # Resume a previous session if the GT file already exists
    gt = (
        tifffile.imread(out) if out.exists() else np.zeros(images.shape, dtype=np.uint16)
    )

    viewer = napari.Viewer(title=f"GT {vid}, frames {frames}")
    viewer.add_image(images, name=vid, colormap="gray")
    layer = viewer.add_labels(gt, name="gt", opacity=0.5)
    layer.brush_size = 2
    layer.selected_label = WALL
    viewer.dims.axis_labels = ("frame", "y", "x")
    napari.run()

    out.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out, layer.data.astype(np.uint16), metadata={"frames": frames})
    print("saved", out, "frames", frames)
