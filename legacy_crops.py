"""First GT version: two 256 x 256 crops per frame. Only the exp_*.py scripts use it,
so the experiment numbers in the README stay reproducible.
Pipeline, scoring and annotation use the full-frame GT (annotate_gt.py)."""

from pathlib import Path

import numpy as np

CROPS = [
    (0, 256, 0, 256),
    (256, 512, 256, 512),
]  # top-left, bottom-right
CROP_GT_DIR = Path("private/gt")  # (crop, frame, Y, X), offline, never in git


def crop_gt_path(vid: str) -> Path:
    return CROP_GT_DIR / f"{vid}.tif"


def crop_vertex_path(vid: str, suffix: str = "") -> Path:
    return CROP_GT_DIR / f"{vid}_vertices{suffix}.csv"


def crop_tile(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop the last two axes (Y, X) to box = (y0, y1, x0, x1).
    Works on a frame (Y, X) or a stack (..., Y, X). Process full frames first, then crop."""
    y0, y1, x0, x1 = box
    return img[..., y0:y1, x0:x1]


def crop_tiles(img: np.ndarray, boxes=CROPS) -> np.ndarray:
    """All boxes stacked along a new first axis: (crop, ..., Y, X), the crop GT layout."""
    return np.stack([crop_tile(img, box) for box in boxes])
