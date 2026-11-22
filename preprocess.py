import napari
import numpy as np
import tifffile

from annotate_gt import CROPS, TARGETS, gt_path
from load_frames import load_stack, match_videos


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Input 2-D frame
    Return: Float image where background is about 0 and the membrane is about 1."""
    frame = frame.astype(float)
    med, p999 = np.percentile(frame, [50, 99.9])  # Background, Bright Membrane Tail
    return (frame - med) / (p999 - med)


def crop_tile(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop the last two axes (Y, X) to box = (y0, y1, x0, x1).
    Works on a frame (Y, X) or a stack (..., Y, X). Process full frames first, then crop."""
    y0, y1, x0, x1 = box
    return img[..., y0:y1, x0:x1]


def crop_tiles(img: np.ndarray, boxes=CROPS) -> np.ndarray:
    """All boxes stacked along a new first axis: (crop, ..., Y, X), the GT layout."""
    return np.stack([crop_tile(img, box) for box in boxes])


if __name__ == "__main__":
    vids = [vid for vid in TARGETS if vid.startswith("0730")]
    for vid in vids:
        frames = TARGETS[vid]
        stack, meta = load_stack(match_videos(vid))
        gt = tifffile.imread(gt_path(vid))
        frames_norm = np.stack([normalize_frame(frame) for frame in stack[frames]])
        viewer = napari.Viewer(title=f"GT {vid}, frames {frames}")
        viewer.add_image(crop_tiles(stack[frames]), name=vid, colormap="gray")
        viewer.add_image(
            crop_tiles(frames_norm),
            name=vid + " norm",
            colormap="gray",
            contrast_limits=[0, 1],
        )
        viewer.add_labels(gt, name="gt", opacity=0.5)
        viewer.dims.axis_labels = ("crop", "frame", "y", "x")
        napari.run()
