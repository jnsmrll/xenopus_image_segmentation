# Xenopus Image Segmentation

Course project for **CSI5550 Visual Computing**.

The [temporal Cellpose experiment](docs/temporal.md) compares full-frame masks, vertex counts and degree estimates with the hand-checked ground truth. It also provides count timelines and configurable windows in seconds or frames. The original course results below use the earlier crop-based evaluation.

For the new [4+ annotation queue](docs/four_plus.md), run `uv run annotate_interior.py --four-plus`. Only four-way and five-plus points are needed.

To sort the reference method's missed 4+ junctions and confirm each one in a quick napari queue, see [why 4+ junctions are missed](docs/miss_review.md).

To review the original four interior frames, run `uv run annotate_interior.py`. The [annotation guide](docs/interior.md) covers mask correction, the independent first pass on EVAL, and resuming a draft.

## Goal

Turn Xenopus microscopy videos into labeled cell maps, find every vertex where cell boundaries meet, and report how many cells meet at each one.

### Deliverables

1. **Label image**: every cell segmented with a unique label.
2. **Vertex table**: one row per vertex, with position and degree (number of cells meeting there).
3. **Overlay figure**: boundaries and vertices over the image, colored by degree (3 = green, 4 = orange, 5+ = red).
4. **Summary**: e.g. the distribution of vertex degrees.

## Environment

[uv](https://docs.astral.sh/uv/) with Python 3.12 (`.python-version`); dependencies in `pyproject.toml` / `uv.lock`: `tifffile`, `imageio`, `numpy`, `scipy`, `pandas`, `scikit-image`, `opencv-python`, `matplotlib`, `napari`.

```sh
uv sync
```

Nothing that shows the cells is tracked in git: raw data (`data/`), results (`results/`), the GT and image figures (`private/`) stay offline. `docs/` holds only derived tables and plots.

## Code layout

- **Data and GT**: `load_frames.py` (load videos), `annotate_gt.py` (GT painting tool, crop boxes, DEV/EVAL split), `annotate_vertices.py` (GT vertex check).
- **Pipeline**: `preprocess.py` (normalization, crops), `segment.py` (chosen steps and parameters), `evaluate.py` (scoring against the GT). `uv run segment.py` runs the pipeline on the DEV or EVAL tiles (`SPLIT` in `__main__`), writes `docs/cell_scores_<split>.csv` (cell and vertex scores per tile), `docs/vertex_degree_scores_<split>.csv` and `docs/vertex_degree_confusion_<split>.csv`, and opens labels, seeds and vertices in napari.
- **Full videos**: `run_video.py` runs the pipeline on every full frame of the 0730 videos (see Results).
- **Experiments**: `exp_*.py` reproduce the numbers in the sections below. They import from the pipeline, never the other way round.

## Pipeline

Per frame: normalize (median to 0, p99.9 to 1), apply a hysteresis threshold on the full frame and crop the tiles. Then, per tile: watershed seeds, watershed on the normalized tile, vertices.

| Parameter | Value | Section |
|---|---|---|
| `LOW_FRACTION` | 0.5 | Hysteresis threshold |
| `SEED_H`, `SEED_MERGE_RADIUS` | 3 px, 2 px | Watershed |
| `VERTEX_MERGE_RADIUS`, `EDGE_MARGIN` | 3 px, 3 px | Vertices |

All parameters were chosen on DEV (`0730_PAK4_E1` frames 0 and 50, both crops). EVAL (`0730_PAK4_E1` frame 99, `0730_ctrl_E1`) is run once with frozen parameters.

## Dataset

Five videos from session 0730, control and PAK4 N term embryos. Single-channel `uint16` stacks (`T x 512 x 512`), pixel size 0.4143 µm.

| Session | Videos | Frames | Frame interval |
|---|---|---|---|
| 0730 (BFP-ZO1, LifeAct-miRFP) | ctrl E1; PAK4 E1, E3, E4, E5 | 43-120 | 36.5 s (PAK4 E5: 56.4 s) |

IDs such as `0730_PAK4_E1` (session, condition, embryo) come from the file names. `load_frames.py` opens a control and a test stack side by side in napari:

```sh
uv run load_frames.py [-c CONTROL_TIF] [-t TEST_TIF]
```

## Ground truth

Painted by hand in napari for one control and one PAK4 video, on two 256 x 256 crops each: top-left `(y 0-256, x 0-256)` and bottom-right `(y 256-512, x 256-512)`.

| Video | Frames | Tiles |
|---|---|---|
| `0730_PAK4_E1` | 0, 50, 99 | 6 |
| `0730_ctrl_E1` | 0, 119 | 4 |

`annotate_gt.py` writes `private/gt/<ID>.tif` (`crop x frame x Y x X`, frames and crop boxes in the metadata) when the window closes; re-running resumes, without an ID it lists progress:

```sh
uv run annotate_gt.py [ID]
```

Junctions are label 1, cells label 2. Label image (`cells_to_labels`): 4-connected components (a traced line always separates cells), drop specks < 50 px, expand by 8 px so neighbors meet mid-junction.

One error was fixed: an unpainted junction at the bottom edge of `0730_PAK4_E1` frame 50, crop 0 (x about 85-95) joined two cells. It is clearly visible in the image and showed up as the only split in the cell-label check.

### Cell size

On GT cells not touching the crop border; equivalent diameter.

| Video | Cells | Mean diameter |
|---|---|---|
| `0730_PAK4_E1` | 51 | 27.6 ± 4.1 µm (67 ± 10 px) |
| `0730_ctrl_E1` | 27 | 24.7 ± 4.7 µm (60 ± 11 px) |
| **All** | **78** | **26.6 ± 4.5 µm (64 ± 11 px)** |

Median 26.6 µm, range 17.3-37.4 µm (42-90 px). The control has smaller cells than the PAK4 video, but one embryo per condition is too few to call that a PAK4 effect. Size-dependent parameters must cover the whole range; the watershed seeds therefore avoid a cell-size assumption.

### GT vertices

`annotate_vertices.py` starts from `find_vertices` on the GT labels (kept as `private/gt/<ID>_vertices_auto.csv`), shows one points layer per degree in napari and writes `private/gt/<ID>_vertices.csv` (`frame, crop, y, x, degree`) on close. `SPLIT` in `__main__` picks the DEV or EVAL tiles.

```sh
uv run annotate_vertices.py
```

**Rule:** if a membrane is visible between two crossings, even a short one, they are two vertices; otherwise one.

Hand check, automatic vs checked vertices (matched within 3 px):

| Split | Tiles | Start radius | Automatic | Checked | Kept | Degree changed | Deleted | Added | Checked 3 / 4 / 5+ |
|---|---|---|---|---|---|---|---|---|---|
| DEV | 4 | 2 | 121 | 110 | 100 | 7 | 21 | 10 | 87 / 23 / 0 |
| EVAL | 6 | 3 | 175 | 174 | 162 | 3 | 13 | 12 | 153 / 17 / 4 |

- DEV: most changes merged two close 3-ways into one 4-way (radius 2 was too small, see Vertices). EVAL started from radius 3, so fewer merges were needed.
- A first EVAL pass placed 9 vertices in `0730_ctrl_E1` frame 0, crop 0 on membranes with gaps, where the painted GT has one cell. They were removed, so the vertex GT follows the cell GT.
- All 4 GT 5+ vertices are in `0730_ctrl_E1`; DEV has none.

## Intensity

`uv run exp_intensity.py` writes `docs/dataset.csv` (one row per video) and two figures.

![Intensity histogram of 0730_PAK4_E1](docs/intensity_hist.png)

`0730_PAK4_E1` (frames 0, 50, 99): narrow background peak around 185, long thin tail of membrane pixels that shrinks over time (max ~2200 in frame 0, ~750 in frame 99).

![Per-frame quality metrics for all videos](docs/intensity_quality.png)

Per frame: **background** = median; **membrane** = p99.9; **noise σ** = 1.4826 x MAD of the dimmest 20 % of 16 x 16 px blocks (by their p95, excluding membrane); **CNR** = (membrane - background) / σ; **junction CNR** = the same with the median on the GT junctions (skeletonized to 1 px); **saturation** = % pixels at 4095.

| Video | Background | Noise σ | Membrane change | Max saturated | CNR (mean) | Junction CNR (first / last) |
|---|---|---|---|---|---|---|
| `0730_ctrl_E1` | 205 | 13.6 | +13 % | 0.02 % | 199 | 46 / 42 |
| `0730_PAK4_E1` | 185 | 11.0 | -56 % | < 0.01 % | 52 | 29 / 9 |
| `0730_PAK4_E3` | 293 | 25.8 | -18 % | 0.06 % | 115 | - |
| `0730_PAK4_E4` | 302 | 29.6 | -15 % | 0.02 % | 86 | - |
| `0730_PAK4_E5` | 215 | 14.9 | -47 % | < 0.01 % | 78 | - |

Findings:

- **12-bit data**: every video tops out at exactly 4095 (saturation ceiling).
- **Saturation is negligible**: <= 0.06 % of pixels.
- **Bleaching varies by embryo**: the PAK4 videos lose 15-56 % of membrane signal, the only long control gains 13 %; one control cannot separate a PAK4 effect from imaging.
- **Contrast varies ~4x**: every PAK4 video has a lower CNR than the control (52-115 vs 199), `0730_PAK4_E1` the lowest.
- **Junctions are much fainter than p99.9**: junction CNR is 25-40 % of the p99.9 CNR; faintest is `0730_PAK4_E1` late (~9σ).
- **`0730_ctrl_E1`** has background spikes around frames 22, 47 and 62.

**Consequence:** no fixed global threshold; frames are normalized per frame (median to 0, p99.9 to 1).

## Junction width

`uv run exp_junction_width.py` measures intensity profiles across 14 hand-placed junctions (`docs/junction_profiles.csv`: 8 in `0730_PAK4_E1`, 6 in `0730_ctrl_E1`, weakest to strongest per tile) on the normalized tiles and writes `docs/junction_profiles.pdf`, `docs/junction_widths.csv`.

- **Profiles** (`profile_line`): bilinear (`order=1`), `mode="reflect"`, line width 3 px (averages along the junction; same shape as lw=1 on 13 of 14 lines). Peak heights range 0.08-0.72 (~9x).
- **FWHM**: baseline = mean of the first and last 3 samples, half level between baseline and peak, crossings refined by linear interpolation; σ = FWHM / 2 sqrt(2 ln 2).

| | FWHM | σ |
|---|---|---|
| Median | 1.96 px (0.81 µm) | 0.83 px |
| Range | 1.75-2.30 px | 0.74-0.98 px |
| `0730_PAK4_E1` / `0730_ctrl_E1` | 2.05 / 1.85 px | 0.87 / 0.78 px |
| Frame 0 / later frames | 1.87 / 2.09 px | 0.79 / 0.89 px |

Findings: width is nearly constant (groups differ ~0.2 px, unrelated to brightness, Spearman -0.13); junctions are only **~2 px wide**, near the resolution limit (apparent width, not membrane thickness); σ < 1 px, so a ridge filter would work at σ = 1 px.

## Top-hat background removal (rejected)

`uv run exp_threshold.py tophat` applies a white top-hat (disk, r = 3-6 px) to the normalized full frame and writes `docs/tophat_separation.csv`, `private/figures/tophat_<ID>_r<r>.pdf`. Criterion `bf_separation` (`evaluate.py`): median on the GT junctions (1 px skeleton) minus the p99 of the GT interiors (eroded by 2 px, about one FWHM). Higher is better.

| Frame, crop | r = 0 | r = 3 | r = 4 | r = 5 | r = 6 |
|---|---|---|---|---|---|
| 0, 0 | **0.326** | 0.297 | 0.316 | 0.322 | 0.325 |
| 0, 1 | **0.204** | 0.183 | 0.191 | 0.199 | 0.202 |
| 50, 0 | **0.153** | 0.120 | 0.133 | 0.142 | 0.146 |
| 50, 1 | **0.054** | 0.036 | 0.043 | 0.051 | 0.051 |

r = 0 is the normalized frame. Findings: the top-hat never helps; small disks eat the junction shoulders, large disks subtract a near-constant offset (r = 10, 15 match r = 0 within 0.001). Normalization already removed the additive background; what remains is a **gain** difference (crop 1 separates 37-65 % worse than crop 0, frame 50 worse than frame 0), which subtraction cannot fix.

**Decision:** no top-hat. Divisive illumination correction is left for the outlook.

## Otsu threshold: 1-px scoring tolerance

`uv run exp_threshold.py otsu` thresholds the normalized full frame with Otsu and writes `docs/otsu_coverage.csv`, `private/figures/otsu_<ID>.pdf` (image, mask, GT junctions, misses exact and with tolerance, false interior). `mask_coverage` (`evaluate.py`):

- **`junction_hit`**: fraction of GT junction pixels (1 px skeleton) covered by the mask. Higher is better.
- **`interior_on`**: fraction of GT interior pixels (eroded by 2 px) marked as membrane. Lower is better.

`junction_hit` with the mask dilated by 0, 1 or 2 px:

| Frame, crop | 0 px | **1 px** | 2 px |
|---|---|---|---|
| 0, 0 | 0.770 | **0.963** | 0.989 |
| 0, 1 | 0.561 | **0.902** | 0.968 |
| 50, 0 | 0.541 | **0.865** | 0.970 |
| 50, 1 | 0.371 | **0.740** | 0.927 |

- Most exact misses are thin dashes **beside** a mask that does cover the membrane: the hand-painted GT line follows the stroke, not the intensity ridge.
- 1 px = half a junction width, so a mask pixel 1 px off still lies on the same membrane.
- 2 px equals the interior margin and would hide real gaps (largest gain on frame 50).

**Decision:** `junction_hit` uses a 1-px tolerance (`JUNCTION_TOLERANCE`); `interior_on` stays exact. Remaining misses are real: almost none in frame 0, short gaps in frame 50, crop 0, dashed faint junctions in frame 50, crop 1. False positives are specks and small round blobs only (`interior_on` <= 0.001).

## Small-object removal (not used)

`uv run exp_mask_objects.py small_objects` labels the Otsu mask (8-connected), prints object sizes and shows in napari what `remove_small_objects` (`max_size` 10 or 20 px) would delete.

| Frame | Objects | Five largest (px) | <= 5 px | <= 10 px | <= 20 px | <= 50 px | <= 100 px |
|---|---|---|---|---|---|---|---|
| 0 | 329 | 6710, 655, 537, 435, 383 | 203 | 247 | 280 | 302 | 311 |
| 50 | 474 | 2903, 1102, 575, 553, 449 | 281 | 351 | 398 | 430 | 445 |

| Frame | Cutoff | Deleted px | Within 2 px of a GT junction | In GT interior |
|---|---|---|---|---|
| 0 | 10 px | 351 | 93 % | 5 % |
| 0 | 20 px | 584 | 95 % | 3 % |
| 50 | 10 px | 675 | 87 % | 6 % |
| 50 | 20 px | 945 | 86 % | 4 % |

Findings: most small objects are **pieces of faint junctions**, not noise (deleted even in frame 0); real noise is rare (3-6 %, a few dots and rings); the network is **fragmented** (largest object about half the mask in frame 0, far less in frame 50), and each break can merge two cells. Blobs attached to a junction cannot be caught by size, and small objects at the frame edge can be real junctions.

**Decision:** no size filter; fix the fragmentation at the threshold step.

## Hysteresis threshold

`hysteresis_mask` (`segment.py`, `apply_hysteresis_threshold`): `high` = Otsu threshold of the normalized frame, `low` = `low_fraction` x `high`. Pixels between `low` and `high` count only if connected to a pixel above `high`, so faint junction pieces join the network and isolated noise stays out.

```sh
uv run exp_threshold.py hysteresis        # -> docs/hysteresis_coverage.csv
uv run exp_mask_objects.py connectivity  # -> docs/hysteresis_connectivity.csv + napari
```

**Connectivity** (main criterion): share of mask pixels in the largest 8-connected object. `junction_hit` hardly sees small gaps because of its 1-px tolerance.

| Frame | 1.0 | 0.8 | 0.7 | 0.6 | 0.5 |
|---|---|---|---|---|---|
| 0 | 0.51 | 0.74 | 0.80 | 0.91 | 0.95 |
| 50 | 0.21 | 0.46 | 0.68 | 0.82 | 0.96 |

**Coverage** (`junction_hit` / `interior_on`):

| Frame, crop | 1.0 | 0.6 | 0.5 |
|---|---|---|---|
| 0, 0 | 0.963 / 0.0004 | 0.975 / 0.0023 | 0.977 / 0.0029 |
| 0, 1 | 0.902 / 0.0001 | 0.949 / 0.0002 | 0.967 / 0.0004 |
| 50, 0 | 0.865 / 0.0011 | 0.913 / 0.0024 | 0.926 / 0.0030 |
| 50, 1 | 0.740 / 0.0011 | 0.832 / 0.0027 | 0.848 / 0.0034 |

Findings:

- **The network connects**: frame 50 goes from 0.21 to 0.96 (going lower to 0.4 adds little: 0.98); dashed junctions become lines, no new lines across cells.
- **Bright round bulbs fill up** (already at 0.6) and cause most of the `interior_on` rise (frame 0, crop 0: 0.0029 drops to 0.0003 without isolated objects <= 200 px).
- **A size filter cannot remove them**: bulbs and loose junction pieces have the same size (about 50-200 px); removing them reopens gaps (frame 50, crop 1: `junction_hit` drops from 0.848 to 0.800).
- **Bulbs are mostly harmless**: inside a cell they become a hole, on a junction they thicken it. Exception: a bulb hole can split an edge cell into two watershed seeds (see Watershed).
- `apply_hysteresis_threshold` links 4-connected only; dashes touching at a corner stay apart.

**Decision:** `LOW_FRACTION = 0.5`.

## Cell labels

First attempt: label the inverted mask with the GT convention (`cells_to_labels`). The threshold runs on the full frame, the **labeling runs per tile**, exactly as for the GT.

**Merges and splits** (`merge_split`, `evaluate.py`): each GT cell is matched to the predicted label it overlaps most, and vice versa. A predicted label that is the best match of >= 2 GT cells is a merge; a GT cell that is the best match of >= 2 predicted labels is a split. Best match, so slivers at label edges do not count.

| Frame, crop | GT cells | Predicted | Merges | GT cells in merges | Splits |
|---|---|---|---|---|---|
| 0, 0 | 25 | 23 | 2 | 4 | 0 |
| 0, 1 | 25 | 15 | 4 | 14 | 0 |
| 50, 0 | 34 | 27 | 4 | 11 | 0 |
| 50, 1 | 25 | 13 | 4 | 16 | 0 |

All errors are merges through gaps in faint junctions (checked in napari), mostly in the dimmer crop 1, where single labels swallow 3-4 cells although `junction_hit` is 0.85-0.97.

**Decision:** replaced by watershed below; `cells_to_labels` is kept for the GT.

## Cell scoring

`cell_scores` (`evaluate.py`): a GT and a predicted cell match if IoU > 0.5, which is one-to-one by construction. TP = matches, FP / FN = unmatched predicted / GT cells; precision, recall, F1 per tile.

With the connected-component labels above:

| Frame, crop | TP / FP / FN | Precision | Recall | F1 |
|---|---|---|---|---|
| 0, 0 | 23 / 0 / 2 | 1.000 | 0.920 | 0.958 |
| 0, 1 | 13 / 2 / 12 | 0.867 | 0.520 | 0.650 |
| 50, 0 | 26 / 1 / 8 | 0.963 | 0.765 | 0.852 |
| 50, 1 | 10 / 3 / 15 | 0.769 | 0.400 | 0.526 |

A merge costs recall (swallowed GT cells) and usually precision (the merged label matches nothing).

## Watershed

A gap in the mask is still a faint ridge in the image, so cells are grown from one seed each over the normalized tile (`cell_seeds` + `skimage.segmentation.watershed`, per tile):

- **Seeds**: distance transform of the cell area (`~mask`); two cells joined through a gap have two peaks with a low neck. `h_maxima` keeps peaks >= `SEED_H = 3` px above that neck (h = 1: extra seeds, h = 5: lost cells). Unlike `peak_local_max(min_distance)` it needs no cell size (33-92 px). Peaks a few px apart merge into one seed (dilation by `SEED_MERGE_RADIUS = 2`, 8-connected `label`).
- **Landscape**: the normalized tile, no mask, so boundaries follow the junctions through gaps and cells meet mid-junction like in the GT. The distance image as landscape lost one GT cell; smoothing changed nothing.

| Frame, crop | Predicted cells | Merges | Splits | TP / FP / FN | F1 (components / watershed) |
|---|---|---|---|---|---|
| 0, 0 | 26 | 0 | 1 | 25 / 1 / 0 | 0.958 / **0.980** |
| 0, 1 | 25 | 0 | 0 | 25 / 0 / 0 | 0.650 / **1.000** |
| 50, 0 | 35 | 0 | 1 | 34 / 1 / 0 | 0.852 / **0.986** |
| 50, 1 | 26 | 0 | 1 | 25 / 1 / 0 | 0.526 / **0.980** |

Findings: no merges, every GT cell found (recall 1.0). Three splits remain, each a cell with two seeds: a wide cell at the left edge of frame 50, crop 0 (limit of distance seeds), and the bottom-left corner cells of frame 0, crop 0 and frame 50, crop 1, cut by the tile edge (in frame 50, crop 1 a bulb hole puts one peak on each side).

**Decision:** watershed labels are the prediction.

## Vertices

`find_vertices` (`segment.py`): watershed labels touch directly, so a vertex is where >= 3 labels meet.

1. Every 2 x 2 pixel block with >= 3 different labels is a candidate.
2. Candidates are dilated by `VERTEX_MERGE_RADIUS` and labeled: one region per vertex (candidates within ~2 x radius merge).
3. Position = region centroid; degree = number of different cell labels in the region (so 5+ is possible, although one block holds at most 4).
4. Vertices within `EDGE_MARGIN = 3` px of the tile edge are dropped (cut cells).

**Scoring** (`evaluate.py`), against the hand-checked GT vertices:

- `match_vertices`: one-to-one pairs with minimal total distance (`linear_sum_assignment`), at most `VERTEX_MATCH_RADIUS = 5` px apart. An assignment is needed here: two predicted vertices can lie near the same GT vertex.
- `vertex_scores`: TP / FP / FN, precision, recall, F1 per tile.
- `degree_scores`: pooled over all tiles, per degree bin 3, 4, 5+ (`degree_bin`). A vertex is **correct** only if it is matched by position **and** has the same bin; denominators are all GT / predicted vertices of the bin. Per bin, because 3-ways dominate the overall F1.

**Merge radius** (`uv run exp_vertices.py`, writes `docs/vertex_radius.csv`):

| Radius | Bin | GT | Pred | Correct | Recall | Precision | F1 |
|---|---|---|---|---|---|---|---|
| 2 | 3 | 87 | 108 | 86 | 0.989 | 0.796 | 0.882 |
| 2 | 4 | 23 | 13 | 13 | 0.565 | 1.000 | 0.722 |
| **3** | **3** | 87 | 100 | 86 | 0.989 | 0.860 | **0.920** |
| **3** | **4** | 23 | 17 | 17 | 0.739 | 1.000 | **0.850** |
| 4 | 3 | 87 | 88 | 78 | 0.897 | 0.886 | 0.891 |
| 4 | 4 | 23 | 23 | 19 | 0.826 | 0.826 | 0.826 |

5+: none in GT or prediction at any radius. Radius 2 splits 4-ways into two 3-ways; radius 4 merges real 3-ways into false 4-ways. Radius 3 is best in both bins.

**Result at radius 3** (`uv run segment.py`):

| Frame, crop | GT | Pred | TP / FP / FN | F1 |
|---|---|---|---|---|
| 0, 0 | 23 | 26 | 23 / 3 / 0 | 0.939 |
| 0, 1 | 26 | 27 | 25 / 2 / 1 | 0.943 |
| 50, 0 | 36 | 38 | 36 / 2 / 0 | 0.973 |
| 50, 1 | 25 | 26 | 24 / 2 / 1 | 0.941 |

Degree confusion of the 108 matched pairs (`docs/vertex_degree_confusion_dev.csv`):

| GT \ predicted | 3 | 4 | 5+ |
|---|---|---|---|
| 3 | 86 | 0 | 0 |
| 4 | 5 | 17 | 0 |
| 5+ | 0 | 0 | 0 |

Findings: position is almost always right (recall 0.96-1.0); errors are extra vertices. A 3-way is never called a 4-way, but 5 of 23 GT 4-ways come out as 3-ways, typically split into two (one matched with the wrong degree, the other an FP). Only 23 GT 4-ways: radius 3 vs 4 differs by ~2 vertices in the 4 bin. 5+ cannot be evaluated on DEV, and it is rare: in the unused videos `0730_PAK4_E3` to `E5` (every 10th frame) the detector finds 6 5+ among ~1,830 vertices (0.3 %).

**Decision:** `VERTEX_MERGE_RADIUS = 3`.

## Evaluation

`SPLIT = "eval"` in `segment.py`, run once with the parameters frozen on DEV; writes `docs/cell_scores_eval.csv`, `docs/vertex_degree_scores_eval.csv`, `docs/vertex_degree_confusion_eval.csv`. Nothing was changed afterwards.

Pooled over all tiles:

| Split | Tiles | Cells P / R / F1 | Vertices P / R / F1 |
|---|---|---|---|
| DEV | 4 | 0.973 / 1.000 / **0.986** | 0.923 / 0.982 / **0.952** |
| EVAL | 6 | 0.876 / 0.940 / **0.907** | 0.839 / 0.931 / **0.883** |

Per tile:

| Video, frame, crop | `junction_hit` | Merges / splits | Cells TP / FP / FN | Cell F1 | Vertex F1 |
|---|---|---|---|---|---|
| `PAK4_E1` 99, 0 | 0.993 | 0 / 5 | 32 / 5 / 0 | 0.928 | 0.900 |
| `PAK4_E1` 99, 1 | 0.896 | 0 / 2 | 27 / 2 / 0 | 0.964 | 0.952 |
| `ctrl_E1` 0, 0 | 0.959 | 0 / 5 | 19 / 11 / 1 | 0.760 | 0.680 |
| `ctrl_E1` 0, 1 | 0.861 | 2 / 2 | 29 / 2 / 2 | 0.935 | 0.848 |
| `ctrl_E1` 119, 0 | 0.993 | 0 / 1 | 23 / 1 / 0 | 0.979 | 0.957 |
| `ctrl_E1` 119, 1 | 0.756 | 6 / 0 | 26 / 1 / 7 | 0.867 | 0.935 |

Per degree bin (pooled; DEV F1 for comparison):

| Bin | GT | Pred | Correct | Recall | Precision | F1 | DEV F1 |
|---|---|---|---|---|---|---|---|
| 3 | 153 | 170 | 137 | 0.895 | 0.806 | 0.848 | 0.920 |
| 4 | 17 | 18 | 10 | 0.588 | 0.556 | 0.571 | 0.850 |
| 5+ | 4 | 5 | 3 | 0.750 | 0.600 | 0.667 | - |

| GT \ predicted | 3 | 4 | 5+ |
|---|---|---|---|
| 3 | 137 | 5 | 1 |
| 4 | 4 | 10 | 1 |
| 5+ | 0 | 1 | 3 |

Findings:

- **Recall holds, precision drops**: most cells and vertices are found; the errors are extra pieces (splits give extra cells and vertices).
- **`ctrl_E1` 0, 0 is mostly a GT question**: the prediction cuts the painted "one cell" regions along the membranes with gaps (15 labels for 5 GT cells). 7 of its 15 false vertices lie within 5 px of the 9 vertices removed in the first annotation pass (see GT vertices).
- **Extra seeds in the weak late frame** (`PAK4_E1` 99, 0: 5 splits; highest `interior_on`, 0.008), the same failure type as on DEV.
- **Merges come back on the faintest junctions** (`ctrl_E1` 119, 1: `junction_hit` 0.756, 6 merges); the watershed cannot bridge gaps that leave no ridge in the image.
- **Degrees**: the "4" bin drops most (F1 0.85 to 0.57), and 3-ways are now also called 4-ways (5 times). 5+: 3 of 4 found, 3 of 5 predicted correct, too few for a stable F1.

## Results (all 0730 frames)

`uv run run_video.py` runs `segment_frame` (the same steps on the full 512 x 512 frame, no crops, not scored) on all 420 frames, about 0.25 s per frame. Outputs in `results/`:

- `<ID>_labels.tif`: cell labels, one image per frame (uint16).
- `<ID>_vertices.csv`: one row per vertex (frame, y, x, degree).
- `<ID>_overlay.mp4`: boundaries and vertices colored by degree (3 = green, 4 = orange, 5+ = red), 5 fps.
- `params.json`: the frozen parameters.

`view_video` opens one video's results in napari. `degree_counts` summarizes the vertex CSVs in `docs/degree_counts.csv`:

| Video | Frames | Vertices / frame | 3 (%) | 4 (%) | 5+ (%) |
|---|---|---|---|---|---|
| `ctrl_E1` | 120 | 124.1 | 81.9 | 13.7 | 4.4 |
| `PAK4_E1` | 100 | 131.7 | 84.3 | 15.4 | 0.3 |
| `PAK4_E3` | 57 | 83.7 | 94.7 | 4.8 | 0.5 |
| `PAK4_E4` | 100 | 63.8 | 94.7 | 4.8 | 0.5 |
| `PAK4_E5` | 43 | 141.5 | 98.0 | 2.0 | 0.0 |

Findings:

- **3-ways dominate** (82-98 %), 4-ways are 2-15 %.
- **No ctrl vs PAK4 conclusion**: the PAK4 embryos differ as much from each other (`E1` 15 % 4-ways, `E3` to `E5` 2-5 %) as from ctrl. With one ctrl embryo and a 4-way F1 of 0.57 on EVAL, the table describes the videos, not the conditions.
- **5+ in ctrl (4.4 %, ~5 per frame) is an upper bound**: all GT 5+ are in ctrl, but on EVAL only 3 of 5 predicted 5+ were correct.
- **`PAK4_E4` has about half the vertices per frame** of the others; not checked whether this is larger cells or merges.

## Outlook

- **Second session**: the pipeline will be further evaluated on a second imaging session (0726, GT already painted) with the same frozen parameters.
- **GT at partial membranes**: whether a membrane with gaps separates two cells decides several EVAL errors (`ctrl_E1` 0, 0); a second annotator or a written rule would make it reproducible.
- **Illumination gain**: crop 1 and late frames are dimmer by a factor, not an offset; a divisive correction (heavy blur) could even out the threshold.
- **Ridge filter** (e.g. Sato, σ = 1 px): responds to line shape, so faint junctions would score above bright bulbs.
- **Seeds**: edge cells and bulb holes give extra seeds; filling bulb holes or seeding on the full frame could remove these splits.
- **4-way definition**: the merge radius stands in for "no visible membrane between two crossings"; a short-junction length measure would be closer to the biology. More GT 4-ways are needed; 5+ (0.3 % of vertices, 4 in EVAL) would need far more annotated tiles for a reliable F1.

## AI assistance

The README was written with the support of an AI assistant (Claude by Anthropic). The assistant read the code and the result tables in `docs/` and helped write the documentation from them.
