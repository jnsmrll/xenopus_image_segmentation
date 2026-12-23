# Detecting 4+ junctions on 12 DEV frames

**Use Cellpose with ±2-frame boundary refinement and no vertex voting as the reference for the next experiment.** It found 111 of 139 junctions with 29 false alarms. That is 18 more detections and four fewer false alarms than Cellpose alone. Of those 18 net gains, 13 came from refining boundaries on the current frame and five from incorporating neighboring frames.

The tables below use the same detector as the linked CSVs. It [ignores unassigned pixels](ignore_background.md) when counting cells at a junction. That correction eliminated three false alarms and left the 111 matched junctions unchanged. The [earlier report](https://github.com/jnsmrll/xenopus_image_segmentation/blob/2bc11dfb67f36fee94a5731fffebd0003d0acef6/docs/four_plus_results.md) preserves the original results. This comparison uses DEV only for method selection.

## 1. Finding 4+ junctions

The four new midpoint reviews contributed 47 junctions to the previous 92. We pooled all 12 frames from seven videos, with 132 four-way and seven five-plus junctions in total. Two of the older frames used Cellpose-assisted annotations, which may favor the baseline. The new reviews started with empty point layers.

We followed the [measurement plan](four_plus.md#measurement-plan). Match 4+ predictions to 4+ annotations one-to-one within five pixels. Degree plays no role in pairing. A 4↔5+ swap counts as a detection and a degree error. We rank by recall and report the false alarm cost, precision and F2, which weights recall more heavily than precision.

| Method | Found / 139 | Missed | False alarms | Alarms per frame | Recall | Precision | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cellpose | 93 | 46 | 33 | 2.75 | 66.9% | 73.8% | 68.2% |
| Single-frame refinement | 106 | 33 | 27 | 2.25 | 76.3% | 79.7% | 76.9% |
| Nearest two neighbors | 109 | 30 | 30 | 2.50 | 78.4% | 78.4% | 78.4% |
| **±2 frames** | **111** | **28** | **29** | **2.42** | **79.9%** | **79.3%** | **79.7%** |
| ±2 frames with voting | 110 | 29 | 29 | 2.42 | 79.1% | 79.1% | 79.1% |

See [all ten variants](four_plus_dev.csv) and [counts by frame](four_plus_dev_frames.csv). The ±2 window takes up to two frames on either side, clipped to the video. Its duration in seconds varies across videos. The reference is `temporal_cells_2f`. Voting uses the same masks and revises individual vertex detections and degrees.

**How stable is the result?** Compared with single-frame refinement, the reference recovered seven junctions and lost two. Compared with voting, it gained four and lost three. Recomputing pooled recall after omitting each video in turn, the reference led outright four times, tied twice and trailed voting by one detection once (omitting `0726_PAK4_E3`). This measures sensitivity to the composition of DEV. It cannot establish that one window will generalize best.

## 2. Distinguishing four from five or more

| Reference result | Predicted 4 | Predicted 5+ | Missed as 4+ | Exact recall |
|---|---:|---:|---:|---:|
| Actual 4 | 103 | 1 | 28 | 103/132 (78.0%) |
| Actual 5+ | 4 | 3 | 0 | 3/7 (42.9%) |
| Unmatched predictions | 25 | 4 | — | — |

All seven actual 5+ junctions were located. Four were labeled as four-way. Only three of eight 5+ predictions were correct (37.5% precision). Voting retained the same three correct 5+ calls and reduced the number of 5+ predictions to five. Cellpose alone classified four of seven correctly. One example moves 5+ recall by 14.3 percentage points, so this sample provides little evidence for choosing between methods on degree alone.

## 3. Finding three-way junctions

Only the eight fully reviewed frames have three-way labels. Using the original all-degree pairing, the reference found 845 of 913 three-way junctions (92.6% recall and 90.7% precision). Single-frame refinement found 850 and ±2 with voting found 836. The additional point reviews supply no new mask or three-way scores.

## Where the reference fails

- Of 28 missed junctions, 20 had a predicted three-way junction within five pixels. Six of those 20 had at least two. These are proximity counts. They cannot establish whether the detector split a junction or the mask missed a cell.
- `0730_PAK4_E1` accounts for 13 of 28 misses and just one false alarm. `0726_PAK4_E3` accounts for nine of 29 false alarms and three misses. A change that helps one video can hurt the other.
- The original detector made three false four-way calls that each counted three distinct cells and label zero. The degree calculation included zero, which marks unassigned pixels. No matched 4+ prediction contained zero. The [paired analysis](ignore_background.md) also documents the three lost true three-way calls.
- On four additional challenge frames, the reference found 43 of 59 junctions with four false alarms. Cellpose alone found 33 with five false alarms. These frames were selected using earlier classical predictions. They serve only to inspect difficult cases and carry no weight in the ranking. See [challenge summary](four_plus_challenge.csv) and [counts by frame](four_plus_challenge_frames.csv).

### Exploratory check of the merge radius

After examining misses, we held the ±2 masks fixed and varied only the radius used to dilate and merge junction candidates. The evaluation tolerance stayed at five pixels. This check uses the same DEV labels as the method comparison above.

| Merge radius | Found | False alarms | Recall | Precision | F2 | Correct / predicted 5+ | Three-way recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 px | 77 | 13 | 55.4% | 85.6% | 59.6% | 2/5 | 94.4% |
| 3 px (current) | 111 | 29 | 79.9% | 79.3% | 79.7% | 3/8 | 92.6% |
| 4 px | 117 | 51 | 84.2% | 69.6% | 80.8% | 6/14 | 89.9% |

At 4 px we recovered seven junctions and lost one. This added 22 false alarms overall. Correct 5+ detections rose to six of seven actual cases and 5+ precision rose from 37.5% to 42.9%. F2 alone obscures the cost of widening the merge radius across the entire image.

**Next experiment.** Keep the ±2 masks fixed and inspect candidates that merge at 4 px but stay separate at 3 px. Test whether a visible membrane between neighboring triples can help reject false merges. Compare gains and losses against the 3 px reference on the same junctions, report false alarms by video and check both degree confusion and three-way recall. Agree on an acceptable false alarm cost before choosing a final setting and opening EVAL.

## Reproduction

Use the local image stacks, completed reviews and locked dependencies with Cellpose `cpsam_v2`. These commands only read DEV or challenge annotations.

```sh
uv run --frozen python exp_four_plus.py --batch dev
uv run --frozen python exp_four_plus.py --batch challenge
uv run --frozen python exp_four_plus_errors.py
```

The first two commands write summaries and per-frame counts under `results/four_plus/`. The third reproduces the [paired errors](four_plus_errors.csv), [radius comparison](four_plus_radius.csv) and [radius counts by frame](four_plus_radius_frames.csv). Gains and losses in the errors file refer to the ±2 reference versus each named alternative. The radius file compares each setting with 3 px. The archived CSVs use a `four_plus_` prefix and rounded rates. Blank three-way counts mean there was no coverage.

The original validation of the eight-frame baseline and the independent matching check are documented in the [earlier report](https://github.com/jnsmrll/xenopus_image_segmentation/blob/2bc11dfb67f36fee94a5731fffebd0003d0acef6/docs/four_plus_results.md). The [background comparison](ignore_background.md) describes the rerun.
