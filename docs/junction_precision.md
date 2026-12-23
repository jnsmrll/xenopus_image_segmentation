# Can we gain ten points of 4+ recall without more false positives?

**Yes on pooled DEV.** With [the original ±2-frame Cellpose reference](ignore_background.md), the target was at least 125 correct detections and at most 29 false positives. The new checks gave **125 detections and 26 false positives**. The gain was 10.1 percentage points in recall and 6.6 points in F1. The checks removed 11 false positives from the [geometry candidate](junction_geometry.md) while retaining all 125 correct detections.

**The result depends on how we count errors.** Against the original reference, 11 false alarms disappeared, 18 persisted and 8 appeared at new locations. False positives increased on two of the 12 DEV frames and on the separate challenge sample. We tuned on DEV. The default detector, pending annotation review and held-out EVAL are unchanged.

## Pooled DEV results

| Task | Reference hits | Checked hits | Recall change | False positives | Precision |
|---|---:|---:|---:|---:|---:|
| Detect 4+ | 111/139 | 125/139 | +10.1 pp | 29 → 26 | 79.3% → 82.8% |
| Exact four-way | 103/132 | 117/132 | +10.6 pp | 29 → 27 | 78.0% → 81.3% |
| Exact 5+ | 3/7 | 5/7 | +28.6 pp | 5 → 2 | 37.5% → 71.4% |
| Three-way | 845/913 | 856/913 | +1.2 pp | 87 → 79 | 90.7% → 91.6% |

We recovered 15 previously missed high-degree junctions and lost one. Among detected 4+ junctions, correct classification rose from 106/111 to 122/125 (+2.1 pp). Four actual 5+ junctions were called four-way before and two after. Both methods called one actual four-way a 5+. A single 5+ annotation moves its recall by 14.3 points.

All 12 DEV frames from seven videos contribute to the high-degree scores. Eight have complete three-way labels. Two older frames had Cellpose-assisted annotations. We used the [existing scoring protocol](four_plus.md#measurement-plan), including one-to-one matching within 5 px after filtering both sets to 4+. Exact-class false positives include wrong-degree calls, so their counts can sum to more than the pooled 4+ count. Three-way scores use the original all-degree assignment. We paired the unmatched 4+ predictions of each method against the reference again within 5 px to distinguish shared, removed and new false alarms. These are approximate location matches.

See the [DEV summary](precision_dev.csv) and [individual frames](precision_dev_frames.csv). The summary includes results of changing one check at a time.

## What changed?

The [geometry detector](../junction_geometry.py) retains its original proposal, the contributing three-cell contacts, and two flags. The [new filter](../junction_precision.py) checks the following evidence before accepting a proposed 4+ junction.

1. **Cell fragments.** A tiny interior region can connect several contacts even when it is discounted from the final degree. Reject a group that includes such a region. The existing cutoff is 5% of median cell area, with border cells exempt.
2. **Evidence for a fourth membrane.** Sample rings of radius 5 to 16 px around the proposed junction. At transitions between positive cell IDs, look for the brightest signal within about 7 degrees on either side. Take the fourth-brightest response on each ring with at least four transitions. Require a median of at least 0.05 on the normalized image. A proposal with no such ring fails. This is an image-based proxy and nearby boundaries may share a peak.
3. **Agreement over time.** Project the proposal by optical flow to each available neighbor up to two frames away. Match 4+ proposals one-to-one within 5 px, ignoring projections outside the usable image. For ordinary proposals with visibility on both sides, require at least one match anywhere in the window. At a movie end one-sided evidence alone cannot veto an ordinary proposal. For merges rejected by the broad-tip rule in the geometry experiment, require at least one visible neighbor and agreement from every visible neighbor.

The votes use unfiltered geometry proposals. They confirm a 4+ location while leaving its coordinates and exact degree to the target frame. Each neighbor has its own ±2-frame intensity window, so raw images up to four frames away can contribute. The [experiment](../exp_junction_precision.py) excludes that full range around EVAL and caches Cellpose predictions within each interval. Neighboring windows overlap, so votes are correlated.

When a proposal fails, restore only constituent contacts with three valid cells. A rejected direct four-way contact without such parts disappears. The filter leaves the geometry experiment's cell masks intact.

## Which constraints matter?

| DEV setting | Correct 4+ | 4+ false positives | New false positives vs reference |
|---|---:|---:|---:|
| Reference | 111 | 29 | 0 |
| Geometry | 125 | 37 | 9 |
| Guarded geometry | 122 | 29 | 9 |
| All checks | 125 | 26 | 8 |
| Skip temporal check | 125 | 31 | 9 |
| Skip fragment check | 125 | 29 | 8 |
| Skip signal check | 125 | 29 | 8 |
| Vote with just the nearest frame on each side | 123 | 27 | 8 |
| Require unanimous support for every addition | 121 | 20 | 2 |

The last row applies the broad-tip voting rule to every 4+ proposal without a nearby reference detection. It reduces new false positives to two and gives a 7.2-point gain in recall. The proposed setting uses the same checks for every video and does not need the reference detector. Lowering the membrane cutoff to 0.025 left the pooled result unchanged. Raising it to 0.10 gave 124 hits and 25 false alarms. Losing just one hit brings the gain below ten points.

## Where does the result hold up?

- **Video mix matters.** On `0730_PAK4_E1`, true 4+ detections rose from 39 to 47 out of 52, but false positives rose from one to six. Correct triples fell from 168 to 159 out of 173. On `0726_PAK4_E3`, false positives fell from nine to three. Omitting each video in turn changes the pooled recall gain to between 6.9 and 11.6 points and the false-positive change to between −8 and +3. This is a sensitivity check on the same DEV data.
- **Challenge frames.** With settings fixed, recall rose from 43/59 to 49/59 (+10.2 pp) while false positives rose from four to seven. Five new errors appeared and two were removed. The stricter geometry setting also reached 49 with seven false positives. These four frames were selected using earlier predictions from videos represented in DEV. They remain a diagnostic sample. See [summary](precision_challenge.csv) and [frames](precision_challenge_frames.csv).
- **Time consistency.** In 74 frames across eight contiguous intervals, short degree reversals fell from 67 to 35 (6.80 to 3.18 per 100 high-degree observations). The 4→3→4 dips fell from 16 to 10. The fraction linked stayed near 96.6%. The [stability metric](https://github.com/jnsmrll/xenopus_image_segmentation/pull/11) counts reversals without knowing whether a real event occurred. See [summary](precision_stability.csv) and [intervals](precision_windows.csv).

I would inspect the five new false alarms on `0730_PAK4_E1` before choosing a method for EVAL. The available results support a lower aggregate count on DEV. They do not establish a guarantee for each movie or for unseen videos.

## Reproduce

Run from the project root with the local stacks, completed annotations and `cpsam_v2` weights. Aggregate CSVs go under `results/junction_precision/`. The archived tables here use the `precision_` prefix.

```sh
uv run --frozen python exp_junction_precision.py
uv run --frozen python exp_junction_precision.py --batch challenge
uv run --frozen python -m unittest discover
```

To reproduce the optional tracking comparison with the independent stability implementation from PR #11, run the following.

```sh
mkdir -p results/junction_precision/support
git show 849cfca:stability.py > results/junction_precision/support/stability.py
PYTHONPATH="$PWD/results/junction_precision/support" uv run --frozen python exp_junction_precision.py --stability
```
