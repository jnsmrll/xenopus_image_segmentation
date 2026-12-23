# Historical window comparison on eight DEV frames

This comparison records the detector and annotation sources at [f307687](https://github.com/jnsmrll/xenopus_image_segmentation/tree/f307687). It predates the four additional DEV reviews and the correction for unassigned pixels. For the primary 4+ measure, use the [pooled 12-frame comparison](https://github.com/jnsmrll/xenopus_image_segmentation/pull/9).

The two new 0726 frames contribute **183 cells and 262 vertices**. Seventeen vertices are four-way and none are 5+. We can check whether temporal voting improves detection on these frames, but we cannot estimate 5+ recall from them.

The six earlier frames have hand-painted masks. The two new frames started from Cellpose predictions that were manually corrected. Both new frames are interior observations from videos already in DEV. Annotation procedure, time position and video mix all change together, so differences between groups cannot be attributed to any one factor.

## Which step helps?

Read each column from top to bottom. Vertex detection F1 uses one-to-one matches within 5 pixels regardless of degree. Four-way F1 also requires the degree to be correct. Count MAE is the mean absolute difference in the total number of vertices per frame.

| Method | Original vertex F1 | Assisted vertex F1 | Original 4-way F1 | Assisted 4-way F1 |
|---|---:|---:|---:|---:|
| Cellpose | 89.93% | 90.77% | 67.67% | 89.47% |
| Single-frame boundary refinement | 92.07% | 89.38% | 76.81% | 78.79% |
| Add temporal boundary refinement | 92.25% | 89.34% | 76.26% | 85.71% |
| Add vertex voting | 92.47% | 90.15% | 73.76% | 88.24% |

Most of the gain on the original frames comes from refining boundaries within one image. On the assisted frames, voting recovers some of the losses from boundary refinement. Compared with raw Cellpose, the default temporal method removes six false positives but misses eight more real vertices across those two frames.

- On `0726_ctrl_E4` frame 5, the reference has 199 vertices. Cellpose detects 196 and the full temporal method detects 188.
- On `0726_PAK4_E3` frame 4, the reference has 63 vertices. Cellpose detects 84 and the full temporal method detects 78. The smaller count error still comes with ten missed vertices and 25 false positives.

Cell detection F1 is unchanged across methods within each source (95.11% original, 92.60% assisted). The default temporal method moves the mean IoU of matched cells from 92.65% to 93.14% on the original masks and from 97.75% to 94.06% on the assisted masks. The edited masks share their starting boundaries with Cellpose, so interpret the second comparison with care.

## How much context?

| Context | Original vertex F1 | Assisted vertex F1 | Original count MAE | Assisted count MAE |
|---|---:|---:|---:|---:|
| Default, nearest two neighbors | 92.47% | 90.15% | 8.33 | 13.00 |
| Current image only, spatial refinement | 92.07% | 89.38% | 10.00 | 13.00 |
| ±1 frame | 92.05% | 90.15% | 9.33 | 13.00 |
| ±2 frames | 92.02% | 90.87% | 8.83 | 12.00 |
| ±3 frames | 92.46% | 90.98% | 8.50 | 8.50 |

The default and ±1 coincide on interior frames. At a video endpoint, the default takes two frames on the available side and ±1 takes only one. On the two new frames ±3 reaches about 325 s and 485 s in each direction, respectively. A strict ±30 s window would use only the current image on every DEV video.

**Window trade-off.** The initial comparison used the nearest two neighbors as the default. A radius of three improves count MAE on the two assisted frames but lowers their four-way F1 from 88.24% to 81.25%. The four original 5+ labels are too few to choose a window. No method or parameter has been changed here.

## Reproduction

To reproduce the archived numbers, use the revision linked above with the completed private annotations. Run the default comparison and each explicit radius from the project root.

```sh
uv run exp_temporal.py --split dev --include-interior
for radius in 0 1 2 3
do
    uv run exp_temporal.py --split dev --include-interior --window-frames "$radius"
done
```

The [summary](temporal_dev_interior.csv) and [per-frame results](temporal_dev_interior_frames.csv) show the four methods with the default window. The [radius table](temporal_dev_interior_radii.csv) contains the `temporal` rows of the five summaries with a `window` column. The experiment shared Cellpose inference across radii using `segment_windows`. The six original frames reproduce the published DEV results. No held-out scores enter this comparison.
