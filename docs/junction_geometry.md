# Detecting high-degree junctions from cell shape and membrane intensity

**The recall setting recovered 15 previously missed 4+ junctions and lost one.** It reduced misses from 28 to 14 on pooled DEV. That gain cost eight extra false alarms. The stricter setting recovered 15 and lost four, with the original number of false alarms.

Use the recall setting as the experimental candidate when missing a 4+ junction is the primary concern. Keep the stricter setting as the comparison if false alarms are costly. The existing detector remains the default. These settings were selected on DEV and still need independent validation.

## What improved by ten percentage points?

The reference is the [background-corrected ±2-frame method](ignore_background.md) without vertex voting. All three methods use the same Cellpose model, labels and motion-aligned intensities as inputs. All scores use the [same matching rules](four_plus.md#measurement-plan) and the same labels. Both 4+ sets are filtered before one-to-one distance matching within 5 px. A degree swap counts as a detection and a classification error.

| Pooled DEV | Reference | Recall setting | Change in pp | Stricter setting |
|---|---:|---:|---:|---:|
| 4+ recall | 111/139 (79.9%) | 125/139 (89.9%) | **+10.1** | 122/139 (87.8%) |
| Exact four-way recall | 103/132 (78.0%) | 117/132 (88.6%) | **+10.6** | 114/132 (86.4%) |
| Exact 5+ recall | 3/7 (42.9%) | 5/7 (71.4%) | **+28.6** | 5/7 (71.4%) |
| Correct degree among 4+ matches | 106/111 (95.5%) | 122/125 (97.6%) | +2.1 | 119/122 (97.5%) |
| Three-way recall | 845/913 (92.6%) | 850/913 (93.1%) | +0.5 | 859/913 (94.1%) |
| Three-way precision | 90.7% | 92.3% | +1.6 | 91.7% |
| 4+ precision | 79.3% | 77.2% | −2.1 | 80.8% |
| 4+ F1 | 79.6% | 83.1% | +3.5 | 84.1% |
| 4+ F2 | 79.7% | 87.0% | +7.3 | 86.3% |
| False alarms | 29 | 37 | — | 29 |

Changes use unrounded rates. All 12 frames in seven videos contribute to 4+ scores. Eight frames have three-way labels. Two older frames used Cellpose-assisted labeling. The pending review of failure causes was not used.

**Degree errors.** Both candidates called one four-way a 5+, the same count as the reference. Both called two actual 5+ junctions four-way, down from four. The remaining 5+ junctions were correctly classified. Both candidates made seven 5+ predictions, five correct, compared with three correct out of eight predictions. There are only seven 5+ examples, so one junction changes recall by 14.3 points.

See the [DEV summary](geometry_dev.csv) and [per-frame counts](geometry_dev_frames.csv). The `gained` and `lost` columns compare the same annotated junctions against the reference.

## How it works

1. **Let the boundary move farther.** Keep the current frame weighted four times as much as each aligned neighbor, using up to two neighbors on each side. Increase the watershed boundary band from 2 to 8 px. This lets narrow tips move toward a junction while keeping each label's deepest pixels.
2. **Identify the cells at each contact.** Combine touching 2×2 blocks containing at least three positive cell IDs. Consider neighboring contacts in order of increasing distance. They must share at least two cells and together involve at least four. Sharing IDs is a proxy for a common edge. The final degree counts distinct incident cells. Interior fragments smaller than 5% of median cell area are discounted. Border cells can be small because of cropping and are exempt.
3. **Check the cell tips and membrane.** For contacts farther than 7.25 px apart, estimate how much of a ring around each endpoint the two outer cell tips occupy. Sample seven cross-sections through the middle of the edge. A sharp, narrow ridge supports keeping two vertices. A broader weak signal with narrow cell tips can support a merge. The rule permits pairs up to 15 px apart, with tighter limits past 12 px. A potential 5+ merge requires particularly narrow tips and a distance at most 12 px. Brightness alone does not veto that merge.
4. **Compare two settings.** The recall setting accepts close contacts based on distance and shared cells. The stricter setting also checks the tips between 6 and 7.25 px and keeps broad tips separate. Neither setting uses video names, coordinates of annotations or review answers to make a prediction.

The [detector](../junction_geometry.py) and [experiment](../exp_junction_geometry.py) are separate from the production path. The only change in [temporal refinement](../temporal.py) is an optional boundary-band argument with its original default.

## Which parts mattered?

The wider band alone found 111 high-degree junctions, with three-way recall rising to 863/913. Switching to contact-based counting with long merges disabled found 112. Selectively merging longer edges accounted for the remaining net increase to 125. Some real three-way junctions are also combined, so inspect both recall and precision.

On the [six frames with mask labels](geometry_masks.csv), the wider band improved matched cells from 506 to 507 of 522. Pooled cell F1 rose from 95.1% to 95.3%. Mean IoU across matched cells rose from 93.2% to 93.6%. The vertex rules leave these masks unchanged.

## Robustness and limitations

- **Concentration of gains.** Eight of the 14 net gains came from `0730_PAK4_E1`. On that video both candidates reduced correct three-way detections from 168 to 159 of 173. Omitting each video from the pooled totals in turn gives a 4+ recall gain of 6.9 to 11.6 points for the recall setting. This checks sensitivity to video mix. The same DEV labels informed parameter selection throughout.
- **Tuning.** The exploratory work included different Cellpose scales, smoothing, merge distances, tip geometry and membrane profiles. A wider uniform merge distance increased false alarms and lost three-way detections. The [single-parameter checks](geometry_sensitivity.csv) show how sensitive the chosen rule is. A close distance of 7.0 instead of 7.25 px gives 120 detections. A reach of 14 instead of 15 gives 124. This makes a guaranteed ten-point gain implausible on present evidence.
- **Challenge frames.** After fixing the settings, both candidates found 49/59 compared with 43/59 (+10.2 pp). False alarms rose from four to ten with the recall setting and to seven with stricter merging. Exact four-way recall rose from 40/56 to 47/56. All methods correctly classified one of three 5+ cases. The [challenge summary](geometry_challenge.csv) and [per-frame counts](geometry_challenge_frames.csv) are diagnostic. Earlier predictions were used to select these frames from videos also in DEV.
- **Time consistency.** We applied the [degree stability metric from PR #11](https://github.com/jnsmrll/xenopus_image_segmentation/pull/11) to 74 frames across eight contiguous intervals, including up to five frames on either side of each DEV target. Overlapping intervals were combined and gaps broke tracks. The reference had 67 short reversals, the recall setting 51 and the stricter setting 46. The corresponding rates per 100 high-degree vertex observations were 6.80, 4.40 and 4.23. Specifically, 4→3→4 dips were 16, 17 and 15. The overall improvement does not establish an improvement in those dips. See [pooled stability](geometry_stability.csv) and [interval counts](geometry_windows.csv).

**Next check.** Inspect false merges and lost three-way calls on `0730_PAK4_E1`. Choose the acceptable false alarm cost before evaluating a single frozen method on EVAL. The current annotation queue and held-out scores are unchanged.

## Reproduce

From this branch with the local stacks, annotations and `cpsam_v2` weights, run the following commands. They write aggregate tables under `results/junction_geometry/`. The archived copies use the `geometry_` prefix and rounded rates.

```sh
uv run --frozen python exp_junction_geometry.py
uv run --frozen python exp_junction_geometry.py --batch challenge
uv run --frozen python -m unittest discover
```

For the optional stability run, use the independent stability implementation at commit `849cfca`. This also reproduces the DEV tables.

```sh
mkdir -p results/junction_geometry/support
git show 849cfca:stability.py > results/junction_geometry/support/stability.py
PYTHONPATH="$PWD/results/junction_geometry/support" uv run --frozen python exp_junction_geometry.py --stability
```

See the [false-positive checks](junction_precision.md) for the follow-up on membrane and temporal evidence.
