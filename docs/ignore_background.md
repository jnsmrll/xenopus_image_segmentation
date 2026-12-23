# Ignoring unassigned pixels in vertex detection

**`find_vertices` no longer counts label 0 as a cell.** Label 0 marks pixels that no cell covers, for example where Cellpose missed a cell or a gap wider than the 8 px label expansion remains. Before this change, two cells beside such a gap formed a "three-label" candidate, and a real three-way junction beside a gap got degree 4. Now a 2×2 block is a candidate only if it holds at least three different cell labels, and the degree counts only cell labels. A missing cell therefore shows up as a missed vertex, not as a fake one.

On the 12 DEV frames the reference (`temporal_cells_2f`, ±2 frames, no voting) found exactly the same 111 of 139 4+ junctions. Three false alarms disappeared, and three-way precision rose from 86.2% to 90.7%. Three-way recall fell by three junctions, all in one frame with a large gap. EVAL was not run.

## 1. Finding 4+ junctions

Same matching as in [the 4+ results](four_plus_results.md#1-finding-4-junctions): 4+ predictions to 4+ annotations, one-to-one within five pixels.

| Method | Found / 139 | Missed | False alarms | Recall | Precision | F2 |
|---|---:|---:|---:|---:|---:|---:|
| Cellpose | 93 | 46 | 37 → 33 | 66.9% | 71.5% → 73.8% | 67.8% → 68.2% |
| Single-frame refinement | 106 | 33 | 31 → 27 | 76.3% | 77.4% → 79.7% | 76.5% → 76.9% |
| Nearest two neighbors | 109 | 30 | 34 → 30 | 78.4% | 76.2% → 78.4% | 78.0% → 78.4% |
| **±2 frames** | **111** | **28** | **32 → 29** | **79.9%** | **77.6% → 79.3%** | **79.4% → 79.7%** |
| ±2 frames with voting | 110 | 29 | 31 → 29 | 79.1% | 78.0% → 79.1% | 78.9% → 79.1% |

"Before → after"; a single value did not change. See [all ten variants](four_plus_dev.csv) and [counts by frame](four_plus_dev_frames.csv), now with the new detector. The [previous tables](https://github.com/jnsmrll/xenopus_image_segmentation/tree/2bc11dfb67f36fee94a5731fffebd0003d0acef6/docs) preserve the old values.

**Paired check for the reference.** We applied the old and the new `find_vertices` to the same ±2 masks. No 4+ junction was gained or lost, and every matched junction kept its predicted degree. The three false alarms that disappeared were the three four-way calls noted earlier, each with label 0 inside its region (`0726_ctrl_E4` frame 5, `0726_PAK4_E3` frames 0 and 7). No false alarm appeared.

| Video | Frames | False alarms before | After |
|---|---:|---:|---:|
| `0726_PAK4_E3` | 3 | 11 | 9 |
| `0726_ctrl_E3` | 1 | 7 | 7 |
| `0726_ctrl_E4` | 3 | 8 | 7 |
| `0726_ctrl_E2` | 1 | 2 | 2 |
| `0726_PAK4_E1` | 1 | 2 | 2 |
| `0730_PAK4_E1` | 2 | 1 | 1 |
| `0730_PAK4_E4` | 1 | 1 | 1 |

The other methods behave the same way: equal detections, two to four fewer false alarms, mostly in `0726_PAK4_E3`.

## 2. Distinguishing four from five or more

The degree confusion of the reference is unchanged: of 132 actual four-way junctions, 103 were predicted 4 and 1 was predicted 5+; of seven actual 5+, four were predicted 4 and three 5+. There are still eight 5+ predictions, three of them correct. All three removed false alarms were predicted as four-way. The gap did not cause any of the 4↔5+ errors on DEV.

## 3. Finding three-way junctions

On the eight fully reviewed frames the reference now predicts 932 instead of 984 three-way junctions. It found 845 of 913 instead of 848 (recall 92.9% → 92.6%, precision 86.2% → 90.7%). The voting variant: recall 91.5% → 91.6%, precision 88.2% → 91.2%.

The 52 removed three-way predictions came from `0726_PAK4_E3` (46) and `0726_ctrl_E4` frame 5 (6), the only fully reviewed frames with unassigned pixels. They were two cells beside a gap. The three lost true three-way junctions are all in `0726_ctrl_E4` frame 5. The annotation covers the whole frame, so the gap is a missing cell there. Before, predictions on the gap edge matched these junctions only because the gap counted as one of the three labels. This loss is intended: the junction is now missed because the cell is missing.

## Unassigned pixels per frame

This change hides the gap from the vertex counts, so the gaps themselves need to stay visible. The table gives the unassigned pixels in the reference masks (512 × 512 frames). "Interior" counts only gaps that do not touch the frame edge.

| Video | Frame | Unassigned px | Share | Interior px | Vertices before → after |
|---|---:|---:|---:|---:|---:|
| `0726_PAK4_E3` | 0 | 37,623 | 14.4% | 0 | 77 → 68 |
| `0726_PAK4_E3` | 4 | 40,904 | 15.6% | 204 | 88 → 70 |
| `0726_PAK4_E3` | 7 | 52,761 | 20.1% | 211 | 79 → 58 |
| `0726_ctrl_E4` | 5 | 7,445 | 2.8% | 0 | 196 → 189 |
| `0730_PAK4_E4` | 50 | 7,358 | 2.8% | 7,103 | 60 → 52 |
| `0726_PAK4_E1` | 4 | 36 | 0.0% | 0 | 142 |

The other six DEV frames have no unassigned pixels. See [all frames, including the challenge frames](ignore_background_frames.csv). In `0726_PAK4_E3` a sixth of each frame is uncovered and almost all of it touches the frame edge. We have not checked whether this is missed cells or an area without cells. `0730_PAK4_E4` frame 50 has one large interior gap (7,103 px), likely one or more missed cells; it has only 4+ annotations, so its three-way effect is not scored. Any later work on missed cells should start from these frames.

## Challenge frames

On the four challenge frames the reference still found 43 of 59 junctions. False alarms fell from five to four (`0730_PAK4_E4` frame 37, the only challenge frame with a large gap). Cellpose alone: 33 found, false alarms 7 → 5. These frames do not count for ranking. See [challenge summary](four_plus_challenge.csv) and [counts by frame](four_plus_challenge_frames.csv).

## Merge radius check

The [radius comparison](four_plus_radius.csv) was rerun with the new detector. Detections are unchanged at all three radii. False alarms: 15 → 13 at 2 px, 32 → 29 at 3 px, 56 → 51 at 4 px. The trade-off described in the 4+ results stays the same.

## Caveats

- The change affects every caller of `find_vertices`. Classical watershed labels cover the whole frame, so the classical method is unaffected. Annotation suggestions from `annotate_vertices.py` and `interior.candidates` would differ for labels with gaps, but the saved suggestions and checked annotations are not regenerated.
- The paired before/after numbers and the unassigned pixel counts come from a one-off script that applied a copy of the old function to the same masks. That script is not in the repository. It reproduced the archived totals (111 found, 32 false alarms, 848 of 984 three-way) before comparing.
- Gaps can still affect degrees through refinement: `refine` keeps label 0 fixed, so cells next to a gap cannot grow into it.

## Reproduction

```sh
uv run --frozen python exp_four_plus.py --batch dev
uv run --frozen python exp_four_plus.py --batch challenge
uv run --frozen python exp_four_plus_errors.py
uv run --frozen python -m unittest test_segment
```

The archived CSVs use the `four_plus_` prefix and eight decimals, as before. `four_plus_errors.csv` did not change.
