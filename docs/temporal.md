# Temporal refinement of Cellpose

## Current development set

Use `uv run exp_temporal.py --split dev` for the [DEV summary](temporal_dev.csv) and [per-frame scores](temporal_dev_frames.csv). The full-frame DEV set includes **six frames and 522 labeled cells**. The older crop experiments retain their original inputs.

| Video | DEV frames | Labeled cells | Frame interval |
|---|---|---:|---:|
| `0730_PAK4_E1` | 0, 50 | 177 | 36.54 s |
| `0726_ctrl_E4` | 0, 9 | 255 | 108.48 s |
| `0726_PAK4_E3` | 0, 7 | 90 | 161.73 s |

All six frames now have checked vertices, with 668 three-way, 71 four-way and 4 five-plus junctions (743 total). The summary reports the number of masks and reviewed vertex frames separately. Missing vertex annotations leave the corresponding accuracy fields blank. Automatic candidates never count as GT.

The [stability check](temporal_dev_changes.csv) counts each adjacent pair once, including where the short 0726 clips overlap. `--timelines` now writes separate timeline and window tables for the selected split. Scoring and vertex review default to DEV. Request EVAL explicitly only after freezing the method.

## Including the interior reviews

The [historical eight-frame DEV comparison](interior_dev.md) reports the original and assisted annotations separately and compares the default with four explicit radii.

Complete both [interior frames](interior.md) in the selected split first. Use the DEV command to score eight frames after review.

```sh
uv run exp_temporal.py --split dev --include-interior
```

Once the method and window are frozen, `uv run exp_temporal.py --split eval --include-interior` scores five EVAL frames for vertices. Only the original three EVAL frames have cell masks. Closing the editor with a draft or preparing suggestions never qualifies a frame for scoring.

The expanded reports use a separate prefix such as `docs/temporal_dev_interior`. The summary and per-frame CSVs identify the source of the labels. Each summary row includes per-degree true positives, false positives and misses alongside F1. Compare variants within the same source.

| Source | Cell scoring | Vertex scoring |
|---|---|---|
| `manual_masks` | Original hand-painted masks | Checked vertices from the original workflow |
| `cellpose_assisted` | Edited DEV cell IDs | Reviewed points from corrected masks |
| `blind_first` | Excluded from all cell metrics | EVAL high-degree points marked independently before a full review with suggestions |

The second pass can still favor Cellpose, especially for missed junctions. Keep these measurements separate from the original benchmark. The DEV and EVAL commands without `--include-interior` retain their original targets and filenames. The flag also supports a fixed window, `--timelines` or the prediction-only `--stability` check.

<details>
<summary>Historical experiment on 0730 only, including previously reported EVAL results</summary>

On the three EVAL frames, a window of up to two frames on each side reduced mean absolute vertex count error from **9 to 5 per frame**. Single-frame boundary refinement alone reduced it to 6.33. Cell detection F1 held at **97.02%**, while mean overlap of matched cells rose from **92.84% to 94.25%**. Most of the improvement came from placing boundaries closer to the visible membranes.

## Choosing a window

Both annotated videos have **36.5400390625 seconds per frame** in the TIFF metadata. A strict ±30 s window contains only the current image. Use `--window-frames 2` to include up to two earlier and two later images here. Use `--window-seconds 74` for the same result on these two videos. With a different acquisition rate the number of frames can change.

| Radius | Maximum time on each side | Frames used at frame 0 | Frames used at frame 50 |
|---|---:|---|---|
| 0 | 0 s | 0 | 50 |
| 1 | 36.54 s | 0–1 | 49–51 |
| 2 | 73.08 s | 0–2 | 48–52 |
| 3 | 109.62 s | 0–3 | 47–53 |

An explicit window stops at either end of the video. The time conversion rounds down. Omitting both options reproduces the initial experiment with the nearest two distinct neighbors. That uses one on each side in the interior and two on the available side at an endpoint. It falls back to single-frame refinement for clips shorter than three frames. The method uses future frames and runs offline.

## Accuracy against GT

The initial split used two DEV frames from `0730_PAK4_E1` (0 and 50) and three EVAL frames from `0730_PAK4_E1` (99) and `0730_ctrl_E1` (0 and 119). Each had a fully painted 512 × 512 mask and checked vertices. At the time, the 0726 masks covered only half of each frame.

The original experiment used DEV to select the boundary refinement and temporal weights. Simple averaging of aligned images before Cellpose lost a matched DEV cell. The selected method refines the masks after inference. The baseline reproduced the existing full-frame Cellpose scores on all five frames.

| EVAL method | Cell F1 | Matched cell IoU | Vertex F1 | Vertex count MAE | Degree agreement |
|---|---:|---:|---:|---:|---:|
| Cellpose | 97.02% | 92.84% | 92.72% | 9.00 | 92.57% |
| Single-frame boundary refinement | 97.02% | 94.15% | 94.51% | 6.33 | 94.33% |
| Add temporal boundary refinement | 97.02% | 94.25% | 94.51% | 6.33 | 94.33% |
| Add temporal vertex voting | 97.02% | 94.25% | 94.75% | 5.00 | 94.89% |

The full method found 352 of 364 GT vertices, with 27 false positives and 12 misses. Cellpose alone found 350, with 41 false positives and 14 misses. The voting step removed three false positives and one true positive relative to temporal boundary refinement. F1 for four-way junctions increased from 71.70% to 83.64%. There were only 11 GT vertices of degree 5 or greater.

| EVAL frame | GT vertices | Cellpose | Single-frame refinement | Temporal boundaries | With voting |
|---|---:|---:|---:|---:|---:|
| PAK4 E1, 99 | 132 | 139 | 137 | 137 | 136 |
| Control E1, 0 | 118 | 130 | 128 | 129 | 126 |
| Control E1, 119 | 114 | 122 | 118 | 117 | 117 |

The follow-up window comparison is exploratory, since the original EVAL scores had already been inspected. All three EVAL frames are endpoints. The initial experiment and a strict radius of two use exactly the same context on those frames.

| Strict radius | DEV vertex F1 | DEV count MAE | EVAL vertex F1 | EVAL count MAE | EVAL matched cell IoU |
|---|---:|---:|---:|---:|---:|
| 0 | 93.39% | 9.50 | 94.51% | 6.33 | 94.15% |
| 1 | 93.76% | 7.50 | 94.12% | 6.67 | 94.21% |
| 2 | 92.70% | 8.00 | 94.75% | 5.00 | 94.25% |
| 3 | 93.36% | 8.50 | 94.50% | 5.67 | 94.27% |

The only annotated interior frame, PAK4 E1 frame 50, favored a radius of one. It had 123 GT vertices and predictions of 131 at radius one and 134 at radius two. More consecutive interior annotations would help determine how often smoothing removes real changes.

## How the method works

1. Normalize each frame independently by its median and 99.9th percentile. Run Cellpose 4.2.1.1 with `cpsam_v2`, internal normalization disabled, and expand the labels by 8 px as in the project baseline.
2. Retain the Cellpose interiors and the deepest pixels of thin cells. Use a marker-controlled watershed only near the boundary, with the original background fixed. Every cell ID comes from Cellpose. This preserves the number of detections, so persistent splits or missing cells need a separate correction. IDs are local to one frame.
3. For temporal refinement, use OpenCV DIS optical flow to sample each neighbor on the target grid. The target intensity gets weight four and each aligned neighbor gets weight one. An out-of-view sample uses the target pixel. The resulting intensity image guides the same boundary adjustment.
4. Find vertices using the project's 2 × 2 detector. Project them into each neighboring frame and match them one-to-one to independently refined detections within 5 px. A strict majority of visible frames, including the target, must agree to remove a vertex or change its degree. Ties retain the target observation. Positions come from the target mask.

The GT scorer matches cells at IoU strictly greater than 0.5 and vertices one-to-one within 5 px. F1 pools matches, false positives and misses. Mean IoU uses matched cells and degree agreement uses matched vertices. Count MAE averages the absolute prediction error per frame. A smaller count error can coincide with worse localization.

## Timelines and stability

The [timeline](temporal_timeline.csv) has one row per video, frame and radius. `time_s` is elapsed time from frame zero. `first_frame` and `last_frame` are inclusive. `cells` and `vertices` count actual detections. The separate `median_cells` and `median_vertices` columns summarize the independent single-frame counts inside the same window. They can be fractional at the ends. Medians do not change the exported masks or vertex rows.

Across **220 frames and 218 consecutive pairs** in the two videos, the mean absolute change in the Cellpose vertex count was 1.50 and the largest jump was 7. For cells, those values were 0.67 and 4. The table excludes the transition from one video to the other.

| Radius | Mean change in detected vertices | Largest jump | Mean change in median vertices | Largest jump in median | Mean change in median cells |
|---|---:|---:|---:|---:|---:|
| 0 | 1.70 | 8 | 1.70 | 8 | 0.67 |
| 1 | 1.61 | 11 | 0.73 | 7 | 0.36 |
| 2 | 1.50 | 12 | 0.58 | 4 | 0.26 |
| 3 | 1.41 | 10 | 0.44 | 3 | 0.23 |

Use the median to inspect trends and the detected counts to look up actual junctions. At radius two, the median estimates had EVAL count errors of 3.33 cells and 6.33 vertices per frame. The detections had errors of 4.33 cells and 5.00 vertices. A smoother trend can lose accuracy on individual frames.

**A failure to inspect** occurred at PAK4 E1 frame 37. The `unassigned_px` column shows a gap of 3,479 pixels after label expansion. All those pixels belonged to a single cell in each adjacent frame. The existing vertex detector counts background as a distinct label at such gaps. With a radius of two, voting rejected nine of 126 candidates, seven within two pixels of the gap. The detected count jumped from 117 to 129 on the next frame, while the median moved from 126 to 129. Frame 37 has no GT, so the correct count is unknown.

The initial experiment also compared adjacent predictions in five-frame clips around each GT time. Across the 12 EVAL transitions, the mean absolute change in vertex count was 1.08 for Cellpose and 1.42 with temporal refinement. The fraction of visible vertices matched in the next frame after motion correction was 98.83% and 98.89%, respectively. Matched-cell overlap between successive aligned predictions was 97.90% and 97.65%. These measure repeatability only. There is no consecutive-frame GT to distinguish real changes from errors.

</details>

## Run the current DEV experiments

Use the project root, the local TIFFs in `data/` and the full-frame masks and checked vertex CSVs in `private/gt_full/`. The commands specify the Cellpose version explicitly so they also work from a clean branch checkout. The original run used Apple MPS.

```sh
uv run --with cellpose==4.2.1.1 python -m unittest -v test_temporal
uv run --with cellpose==4.2.1.1 exp_temporal.py --split dev
uv run --with cellpose==4.2.1.1 exp_temporal.py --split dev --stability
uv run --with cellpose==4.2.1.1 exp_temporal.py --split dev --timelines
```

To try a custom window on GT or export a full video, use either window option. Each choice has its own output suffix.

```sh
uv run --with cellpose==4.2.1.1 exp_temporal.py --split dev --window-seconds 30
uv run --with cellpose==4.2.1.1 temporal.py 0730_PAK4_E1 --window-frames 2
```

The video command writes labels, vertices and counts to `results/temporal_2f/`. The DEV timeline command writes `docs/temporal_dev_timeline.csv` and `docs/temporal_dev_windows.csv`. The original combined [window scores](temporal_windows.csv) remain a snapshot of the 0730 experiment.
