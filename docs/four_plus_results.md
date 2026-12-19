# Detecting 4+ junctions on 12 DEV frames

**Use Cellpose with ±2-frame boundary refinement and no vertex voting as the reference for the next experiment.** It found 111 of 139 junctions with 32 false alarms. That is 18 more detections and five fewer false alarms than Cellpose alone. Of those 18 net gains, 13 came from refining boundaries on the current frame and five from incorporating neighboring frames.

This is a development comparison. The method remains provisional. We have kept EVAL out of this run and left the detector defaults unchanged.

> **Update.** The numbers on this page were measured before `find_vertices` stopped counting unassigned pixels (label 0) as a cell. The archived `four_plus_*.csv` files now hold the results of the new detector. Detections are unchanged; the reference has 29 instead of 32 false alarms. See [ignoring unassigned pixels](ignore_background.md).

## 1. Finding 4+ junctions

The four new midpoint reviews contributed 47 junctions to the previous 92. We pooled all 12 frames from seven videos, with 132 four-way and seven five-plus junctions in total. Two of the older frames used Cellpose-assisted annotations, which may favor the baseline. The new reviews started with empty point layers.

We followed the [measurement plan](four_plus.md#measurement-plan). Match 4+ predictions to 4+ annotations one-to-one within five pixels. Degree plays no role in pairing. A 4↔5+ swap counts as a detection and a degree error. We rank by recall and report the false alarm cost, precision and F2, which weights recall more heavily than precision.

| Method | Found / 139 | Missed | False alarms | Alarms per frame | Recall | Precision | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cellpose | 93 | 46 | 37 | 3.08 | 66.9% | 71.5% | 67.8% |
| Single-frame refinement | 106 | 33 | 31 | 2.58 | 76.3% | 77.4% | 76.5% |
| Nearest two neighbors | 109 | 30 | 34 | 2.83 | 78.4% | 76.2% | 78.0% |
| **±2 frames** | **111** | **28** | **32** | **2.67** | **79.9%** | **77.6%** | **79.4%** |
| ±2 frames with voting | 110 | 29 | 31 | 2.58 | 79.1% | 78.0% | 78.9% |

See [all ten variants](four_plus_dev.csv) and [counts by frame](four_plus_dev_frames.csv). The ±2 window takes up to two frames on either side, clipped to the video. Its duration in seconds varies across videos. The reference is `temporal_cells_2f`. Voting uses the same masks and revises individual vertex detections and degrees.

**How stable is the result?** Compared with single-frame refinement, the reference recovered seven junctions and lost two. Compared with voting, it gained four and lost three. Recomputing pooled recall after omitting each video in turn, the reference led outright four times, tied twice and trailed voting by one detection once (omitting `0726_PAK4_E3`). This measures sensitivity to the composition of DEV. It cannot establish that one window will generalize best.

## 2. Distinguishing four from five or more

| Reference result | Predicted 4 | Predicted 5+ | Missed as 4+ | Exact recall |
|---|---:|---:|---:|---:|
| Actual 4 | 103 | 1 | 28 | 103/132 (78.0%) |
| Actual 5+ | 4 | 3 | 0 | 3/7 (42.9%) |
| Unmatched predictions | 28 | 4 | — | — |

All seven actual 5+ junctions were located. Four were labeled as four-way. Only three of eight 5+ predictions were correct (37.5% precision). Voting retained the same three correct 5+ calls and reduced the number of 5+ predictions to five. Cellpose alone classified four of seven correctly. One example moves 5+ recall by 14.3 percentage points, so this sample provides little evidence for choosing between methods on degree alone.

## 3. Finding three-way junctions

Only the eight fully reviewed frames have three-way labels. Using the original all-degree pairing, the reference found 848 of 913 three-way junctions (92.9% recall and 86.2% precision). Single-frame refinement found 853 and ±2 with voting found 835. The additional point reviews supply no new mask or three-way scores.

## Where the reference fails

- Of 28 missed junctions, 20 had a predicted three-way junction within five pixels. Six of those 20 had at least two. These are proximity counts. They cannot establish whether the detector split a junction or the mask missed a cell.
- `0730_PAK4_E1` accounts for 13 of 28 misses and just one false alarm. `0726_PAK4_E3` accounts for 11 of 32 false alarms and three misses. A change that helps one video can hurt the other.
- A check of the merged regions revealed three false four-way calls that each counted three distinct cells and label zero. The degree calculation included zero, which marks unassigned pixels. No matched 4+ prediction contained zero. Zero is now ignored; see [its effect, including three-way calls](ignore_background.md).
- On four additional challenge frames, the reference found 43 of 59 junctions with five false alarms. Cellpose alone found 33 with seven false alarms. These frames were selected using earlier classical predictions. They serve only to inspect difficult cases and carry no weight in the ranking. See [challenge summary](four_plus_challenge.csv) and [counts by frame](four_plus_challenge_frames.csv).

### Exploratory check of the merge radius

After examining misses, we held the ±2 masks fixed and varied only the radius used to dilate and merge junction candidates. The evaluation tolerance stayed at five pixels. This check uses the same DEV labels as the method comparison above.

| Merge radius | Found | False alarms | Recall | Precision | F2 | Correct / predicted 5+ | Three-way recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 px | 77 | 15 | 55.4% | 83.7% | 59.4% | 2/5 | 94.7% |
| 3 px (current) | 111 | 32 | 79.9% | 77.6% | 79.4% | 3/8 | 92.9% |
| 4 px | 117 | 56 | 84.2% | 67.6% | 80.2% | 6/16 | 90.3% |

At 4 px we recovered seven junctions and lost one. This added 24 false alarms overall. Correct 5+ detections rose to six of seven actual cases, while 5+ precision stayed at 37.5%. F2 alone obscures the cost of widening the merge radius across the entire image.

**Next experiment.** Keep the ±2 masks fixed and inspect candidates that merge at 4 px but stay separate at 3 px. Test whether a visible membrane between neighboring triples can help reject false merges. Compare gains and losses against the 3 px reference on the same junctions, report false alarms by video and check both degree confusion and three-way recall. Agree on an acceptable false alarm cost before choosing a final setting and opening EVAL.

## Reproduction

Use the local image stacks, completed reviews and locked dependencies with Cellpose `cpsam_v2`. These commands only read DEV or challenge annotations.

```sh
uv run --frozen python exp_four_plus.py --batch dev
uv run --frozen python exp_four_plus.py --batch challenge
uv run --frozen python exp_four_plus_errors.py
```

The first two commands write summaries and per-frame counts under `results/four_plus/`. The third reproduces the [paired errors](four_plus_errors.csv), [radius comparison](four_plus_radius.csv) and [radius counts by frame](four_plus_radius_frames.csv). Gains and losses in the errors file refer to the ±2 reference versus each named alternative. The radius file compares each setting with 3 px. The archived CSVs use a `four_plus_` prefix and rounded rates. Blank three-way counts mean there was no coverage.

All 80 method-by-frame count records on the original eight frames matched the earlier baseline. We also checked the number of 4+ matches independently by maximum bipartite matching for all 120 DEV and 40 challenge records.
