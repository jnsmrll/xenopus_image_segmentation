# Annotating 4-way and 5+ junctions

Run this command from the project root to start or resume the four new DEV frames.

```sh
uv run annotate_interior.py --four-plus
```

| Order | Video | Zero-based frame |
|---|---|---:|
| 1 | `0726_ctrl_E2` | 5 |
| 2 | `0726_ctrl_E3` | 5 |
| 3 | `0726_PAK4_E1` | 4 |
| 4 | `0730_PAK4_E4` | 50 |

These are midpoint frames from four additional embryos. The editor starts with the raw image and empty point layers. There are no automatic suggestions, mask corrections or three-way labels.

1. Sweep the **whole image** in strips. Ignore the outer three pixels, matching the detector's border rule.
2. Press **4** for orange four-way points or **5** for red five-plus points. The **Add** buttons do the same thing. Click once at the center of each junction. Count distinct cells meeting there. If a short visible boundary separates two three-way junctions, leave both unmarked.
3. Use napari's Select tool on the relevant layer to move or delete a point. To change degree, delete it and add it on the other layer.
4. Confirm **Finish frame** only after scanning the whole image. A frame with no 4+ junctions is valid. Confirming it lets us count false alarms. **Save draft** or close to pause. Drafts never enter the scores.

Append `--status` to see progress. The original `uv run annotate_interior.py` queue is unchanged. New reviews live under `private/gt_interior/four_plus/` and carry an explicit coverage tag. Keep them local.

## Optional challenge frames

```sh
uv run annotate_interior.py --challenge
```

This uses the same two point layers on four additional frames. These were selected using earlier classical predictions to look for rare junctions. Their ±3-frame windows do not overlap other annotated windows. An automated candidate can be wrong. Check the whole field even if no junctions qualify. This batch is for diagnosing errors and stays outside the main DEV estimate.

## Measurement plan

Run `uv run exp_four_plus.py` after completing the main queue. Every method sees the same 12 frames. The original eight DEV frames and four new frames contribute to a single pooled result. Two original frames used Cellpose-assisted labels, which may favor the baseline. Only the original eight include three-way labels. All scoring here is DEV-only.

1. **Detect 4+ junctions.** Filter both the truth and predictions to degree ≥4 before matching. Match by distance alone, one-to-one within 5 pixels. A 4↔5+ mix-up counts as a detection. A prediction of 3 at a 4+ junction is a miss. Rank by recall and examine false alarms per frame, precision and recall-weighted F2 alongside it. Pool raw counts before computing the rates.
2. **Distinguish 4 from 5+.** Inspect the four matched degree counts and each class's precision and recall. A 4↔5+ mix-up is an error here. Keep the number of actual 5+ examples visible when interpreting these scores.
3. **Detect three-way junctions.** Measure three-way recall and precision on the fully reviewed frames using the original all-degree assignment. Leave missing coverage out of the denominators. Continue to use the original mask evaluation for segmentation.

Use `--batch baseline` to reproduce the original eight-frame comparison or `--batch challenge` for just the optional cases. Reports go to `results/four_plus/`. Each batch has a pooled summary and a per-frame CSV. Blank rates have zero denominator. The default temporal methods use the nearest two neighbors. Suffixes `_1f`, `_2f` and `_3f` select a fixed radius, truncated at the video ends. The candidate methods and window settings are unchanged.

Before tuning, inspect errors by video. Keep the challenge cases out of method ranking, then fix the method and window before scoring EVAL.

See the [12-frame DEV results and error analysis](four_plus_results.md) for the completed comparison.

See the [junction geometry experiment](junction_geometry.md) for the next DEV comparison.
