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

Ten videos in `data/` from two imaging sessions, each with control and PAK4 N term embryos. All are single-channel `uint16` time-lapse stacks (`T × 512 × 512`) with a pixel size of 0.4143 µm.

| Session | Videos | Frames | Frame interval |
|---|---|---|---|
| 0730 (BFP-ZO1, LifeAct-miRFP) | ctrl E1; PAK4 E1, E3, E4, E5 | 43–120 | 36.5 s (PAK4 E5: 56.4 s) |
| 0726 (ZnUMBA, LifeAct-miRFP) | ctrl E2, E3, E4; PAK4 E1, E3 | 8–10 | 108 s (ctrl), 162 s (PAK4) |

Videos are referred to by IDs such as `0730_PAK4_E1` (session, condition, embryo), taken from the file names. `intensity_hist.py` writes `docs/dataset.csv` with one row per video: format, metadata, and the intensity metrics below.

`load_frames.py` loads a control and a test stack (default `0730_ctrl_E1` and `0730_PAK4_E1`), checks that they are grayscale, and opens them side by side in napari:

```sh
uv run load_frames.py [-c CONTROL_TIF] [-t TEST_TIF]
```

## Ground truth

Ground truth was annotated by hand in napari for one control and one PAK4 video per session, each on two 256 × 256 crops from different parts of the field of view: top-left `(y 0–256, x 0–256)` and bottom-right `(y 256–512, x 256–512)`. `0726_ctrl_E4` was chosen as the worst case (textured cytoplasm, most saturated).

| Video | Frames | Tiles |
|---|---|---|
| `0730_PAK4_E1` | 0, 50, 99 | 6 |
| `0730_ctrl_E1` | 0, 119 | 4 |
| `0726_ctrl_E4` | 0, 9 | 4 |
| `0726_PAK4_E3` | 0, 7 | 4 |

`annotate_gt.py` opens a video's tiles in napari and writes `gt/<ID>.tif` (`uint16`, `crop × frame × Y × X`, with the frame indices and crop boxes in the TIF metadata) when the window is closed. Re-running it resumes from the saved file; without an ID it lists progress:

```sh
uv run annotate_gt.py [ID]
```

Junctions are painted as label 1 and cells as label 2. To get a label image, cells are split into connected components (4-connected, so a traced line always separates them), specks under 50 px are dropped, and the cells are expanded by 8 px so neighbors meet in the middle of the junction line.

### Cell size

Measured on the ground truth, using only cells that do not touch the crop border (edge cells are cut off by the crop and would bias the size down). Diameter is the equivalent diameter, i.e. the diameter of a circle with the same area as the cell.

| Video | Cells | Mean diameter |
|---|---|---|
| `0730_PAK4_E1` | 51 | 27.6 ± 4.1 µm (67 ± 10 px) |
| `0730_ctrl_E1` | 27 | 24.7 ± 4.7 µm (60 ± 11 px) |
| `0726_ctrl_E4` | 56 | 22.2 ± 3.7 µm (53 ± 9 px) |
| `0726_PAK4_E3` | 23 | 28.6 ± 6.6 µm (69 ± 16 px) |
| **All** | **157** | **25.3 ± 5.2 µm (61 ± 13 px)** |

Mean ± standard deviation; median 25.0 µm, range 13.7–38.1 µm (33–92 px). Cell size differs between embryos: both controls have smaller cells than both PAK4 videos, but two embryos per condition are too few to call that a PAK4 effect. Size parameters in the segmentation (minimum seed distance, minimum cell area) should cover this whole range rather than assume one diameter.

## Intensity

`intensity_hist.py` checks the intensity range and image quality of all videos over time, saves two figures to `docs/`, and writes `docs/dataset.csv`:

```sh
uv run intensity_hist.py
```

![Intensity histogram of 0730_PAK4_E1](docs/intensity_hist.png)

The histogram of `0730_PAK4_E1` (frames 0, 50, 99, log scale) shows a narrow background peak around 185 and a long, thin tail of bright membrane pixels. The tail shrinks over time: the brightest pixels reach ~2200 in frame 0 but only ~750 in frame 99.

![Per-frame quality metrics for all videos](docs/intensity_quality.png)

Per frame, the script measures:

- **Background**: median intensity.
- **Membrane**: 99.9th percentile (the membrane signal is only a small fraction of the pixels).
- **Noise σ**: robust standard deviation (1.4826 × MAD), taken from the dimmest 20 % of 16 × 16 px blocks (ranked by their 95th percentile), so that blocks containing membrane are excluded. 16 px is well below the cell diameter.
- **CNR**: contrast-to-noise ratio, (membrane − background) / σ.
- **Junction CNR** (GT videos and frames only): same, but with the median intensity on the GT junctions as the membrane signal. The painted junctions are skeletonized to 1 px first, since the brush strokes are wider than the membrane and would pull in background.
- **Saturation**: percentage of pixels at 4095.

| Video | Background | Noise σ | Membrane change | Max saturated | CNR (mean) | Junction CNR (first → last) |
|---|---|---|---|---|---|---|
| `0730_ctrl_E1` | 205 | 13.6 | +13 % | 0.02 % | 199 | 46 → 42 |
| `0730_PAK4_E1` | 185 | 11.0 | −56 % | < 0.01 % | 52 | 29 → 9 |
| `0730_PAK4_E3` | 293 | 25.8 | −18 % | 0.06 % | 115 | – |
| `0730_PAK4_E4` | 302 | 29.6 | −15 % | 0.02 % | 86 | – |
| `0730_PAK4_E5` | 215 | 14.9 | −47 % | < 0.01 % | 78 | – |
| `0726_ctrl_E2` | 875 | 164 | clipped | 2.5 % | 20\* | – |
| `0726_ctrl_E3` | 1455 | 239 | clipped | 6.0 % | 11\* | – |
| `0726_ctrl_E4` | 1607 | 288 | clipped | 7.9 % | 9\* | 9\* → 8\* |
| `0726_PAK4_E1` | 241 | 20.7 | −3 % | < 0.01 % | 94 | – |
| `0726_PAK4_E3` | 286 | 20.4 | clipped | 0.49 % | 187\* | 73 → 60 |

\* The membrane value is clipped at 4095, so the CNR is a lower bound.

Findings:

- **12-bit data.** The files are `uint16`, but every video tops out at exactly 4095, so the camera is 12-bit and 4095 is the saturation ceiling.
- **Saturation depends on the session.** It is negligible in the 0730 videos (≤ 0.06 % of pixels per frame). The 0726 controls clip 2.5–7.9 % of each frame, and in `0726_ctrl_E4` half of the traced junction pixels sit at 4095.
- **σ is not noise in the 0726 controls.** Their cytoplasm is bright and speckled, so even the dimmest blocks contain structure, and σ (160–290) measures that texture. Their background (875–1607) is also 3–9× higher than in the other videos (185–302).
- **Bleaching varies by embryo.** The 0730 PAK4 videos lose 15–56 % of their membrane signal, while the only long control (`0730_ctrl_E1`) gains 13 %. With a single long control, we cannot tell whether this is a PAK4 effect or an imaging effect.
- **Contrast varies a lot between embryos.** In the 0730 session, every PAK4 video has a lower CNR than the control (52–115 vs 199), and `0730_PAK4_E1` is the lowest. The 0726 CNRs cannot be compared this way, because of clipping and texture.
- **Junctions are much fainter than the p99.9 suggests.** The junction CNR is only 25–40 % of the p99.9 CNR. The faintest cases are `0730_PAK4_E1` by its last frame (~9σ) and `0726_ctrl_E4` (~8σ above a textured background).
- **`0730_ctrl_E1` has transient background spikes** around frames 22, 47, and 62, visible in both the median and the noise σ.

Background differs by up to 9× and contrast by over 20× between videos, so a single fixed global threshold will not work. Intensities should be normalized per frame (e.g. by background and membrane percentiles), or the segmentation should use local/adaptive thresholds. The 0726 controls are the hard case: bright, textured cytoplasm next to saturated junctions.
