# Xenopus Image Segmentation

Course project for **CSI5550 Visual Computing**.

## Goal

Build a pipeline that turns Xenopus microscopy images (and videos) into labeled cell maps. The pipeline finds every junction (vertex) where cell boundaries meet and reports how many cells meet at each one.

### Deliverables

1. **Label image**: every cell segmented and assigned a unique label.
2. **Vertex table**: one row per detected vertex, with its position and the number of cells meeting there.
3. **Overlay figure**: cell boundaries and vertices drawn over the original image, colored by degree (3 = green, 4 = orange, 5+ = red).
4. **Summary**: aggregate statistics, e.g. the distribution of vertex orders (3-cell, 4-cell, …).

## Environment

The project uses [uv](https://docs.astral.sh/uv/) with Python 3.12 (pinned in `.python-version`). Dependencies are declared in `pyproject.toml` and locked in `uv.lock`:

- `tifffile`, `imageio`: reading the source TIFs
- `numpy`, `scipy`, `pandas`: array processing and tables
- `scikit-image`, `opencv-python`: segmentation and image processing
- `matplotlib`, `napari`: plotting and interactive viewing

Set up the environment with:

```sh
uv sync
```

The raw data (`*.tif`, `*.png`, `*.mov`, `*.csv`) is not tracked in git.

## Dataset

The source TIFs have been analyzed for their format, and the results are recorded in `dataset.csv` (one row per video: file, shape, dtype, pixel size, frame interval, channel). Both videos are single-channel `uint16` time-lapse stacks (`T × 512 × 512`) with a pixel size of 0.4143 µm and a frame interval of 36.54 s.

`load_frames.py` loads the control and test stacks, checks that they are grayscale, and opens them side by side in napari (optional):

```sh
uv run load_frames.py [-c CONTROL_TIF] [-t TEST_TIF]
```
