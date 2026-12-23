# How often vertex degrees flip back

If we follow one physical junction over time, its degree can change for real, for example from 5+ to 4 to 3 as cells rearrange. It should not flicker, for example 4 → 3 for a frame or two and back to 4. This check counts that flicker on whole DEV videos. It reads no annotations, so it measures **consistency, not accuracy**. A method can be stable and wrong.

**Historical baseline.** The [pooled summary](stability.csv) and [per-video counts](stability_videos.csv) use the detector at [849cfca](https://github.com/jnsmrll/xenopus_image_segmentation/tree/849cfca), before the background correction in [PR #9](https://github.com/jnsmrll/xenopus_image_segmentation/pull/9). These 246 whole-video frames and the later 74-frame comparison cover different intervals.

Run `uv run --frozen python exp_stability.py` to measure the checked-out detector. The first run takes about 20 minutes with Cellpose on MPS. The command prints a directory under `results/stability/` for the predictions and fresh reports. Subset reports go in its `subset/` directory. The archived CSVs above stay intact. See the [tracking code](../stability.py) and [tests](../test_stability.py).

## Definitions

- **Tracking.** A vertex at frame t is linked to a vertex at t + 1 when the second vertex lies within 5 px of the first one's position after it is moved by the DIS optical flow between the two frames (`temporal.motion`). Matching is one-to-one (`evaluate.match_vertices`). A vertex with no link starts a new track. Tracks never bridge a missing frame.
- **Degree bins.** 3, 4 and 5+, as in the 4+ experiment.
- **Degree change.** Two consecutive frames of one track fall in different bins.
- **Flip-back.** A run of one bin lasting at most three frames, with the same other bin on both sides: 4,3,4 or 3,4,4,3. A run at either end of a track never counts, because we cannot see what comes after it. Kinds are 3↔4, 4↔5+ and 3↔5+.
- **High blip** is 4,…,4 with a short run of 3 inside: a 4-way that briefly loses a cell. **Low blip** is 3,…,3 with a short run of 4 inside: two 3-ways that briefly merge.
- **Flip-backs per 100 high-degree vertex-frames** divides by the number of vertex-frames with degree 4 or more. Pooled rates divide summed counts, so long videos weigh more.
- **Changes in flip-backs** counts each degree change that enters or leaves a flip-back once. An alternation such as 4,3,4,3,4 contains three flip-backs but only four changes.
- **Linked** is the share of vertices, in every frame but the last, that continue their track into the next frame. **Mean track length** is vertex-frames divided by tracks.

## Videos

All seven videos with a DEV frame: `0730_PAK4_E1`, `0730_PAK4_E4`, `0726_ctrl_E2`, `0726_ctrl_E3`, `0726_ctrl_E4`, `0726_PAK4_E1` and `0726_PAK4_E3`. That is 246 frames in total. Videos that hold only EVAL frames (`0730_ctrl_E1`, `0730_PAK4_E3`) are never opened. `0730_PAK4_E1` also holds the EVAL frame 99. It is included because no labels are read, so its predictions inform nothing about EVAL scores. `0730_PAK4_E5` belongs to neither split and is left out.

All four variants use the ±2-frame window of the reference (`temporal_cells_2f`), clipped at the video ends.

## Results

| Method | 4+ vertex-frames | Degree changes | Changes in flip-backs | Flip-backs | Length 1 / 2 / 3 | 3↔4 / 4↔5+ | High / low blips | Per 100 4+ vertex-frames |
|---|---:|---:|---:|---:|---|---|---|---:|
| Cellpose | 2,366 | 452 | 322 | 204 | 133 / 52 / 19 | 184 / 20 | 71 / 113 | 8.6 |
| Single-frame refinement | 2,794 | 585 | 438 | 279 | 190 / 60 / 29 | 243 / 36 | 105 / 138 | 10.0 |
| **±2 frames (reference)** | **2,836** | **494** | **353** | **222** | **155 / 46 / 21** | **182 / 40** | **71 / 111** | **7.8** |
| ±2 frames with voting | 2,772 | 273 | 123 | 81 | 55 / 17 / 9 | 61 / 20 | 26 / 35 | 2.9 |

No 3↔5+ flip-backs occurred. Tracking quality is similar for all methods:

| Method | Linked to next frame | Mean track length (frames) |
|---|---:|---:|
| Cellpose | 97.1% | 15.6 |
| Single-frame refinement | 95.8% | 13.1 |
| ±2 frames (reference) | 96.3% | 14.0 |
| ±2 frames with voting | 97.6% | 16.8 |

Flip-backs per 100 high-degree vertex-frames by video:

| Video | Frames | 4+ vertex-frames (reference) | Cellpose | Single-frame | ±2 (reference) | ±2 with voting |
|---|---:|---:|---:|---:|---:|---:|
| `0730_PAK4_E1` | 100 | 2,023 | 7.6 | 8.2 | 6.2 | 2.4 |
| `0730_PAK4_E4` | 100 | 193 | 15.6 | 27.2 | 26.4 | 3.7 |
| `0726_ctrl_E2` | 10 | 174 | 9.4 | 10.5 | 5.2 | 2.4 |
| `0726_ctrl_E3` | 10 | 185 | 12.3 | 11.2 | 7.6 | 5.5 |
| `0726_ctrl_E4` | 10 | 90 | 6.1 | 12.5 | 8.9 | 7.0 |
| `0726_PAK4_E1` | 8 | 105 | 4.9 | 8.7 | 8.6 | 3.9 |
| `0726_PAK4_E3` | 8 | 66 | 4.5 | 7.4 | 7.6 | 4.7 |

Observations:

- **Most degree changes are short reversals.** For the reference, 353 of 494 changes (71%) enter or leave a flip-back. 155 of its 222 flip-backs last a single frame.
- **The reference finds more 4+ vertex-frames than Cellpose (2,836 vs 2,366) with a slightly lower flip rate (7.8 vs 8.6 per 100).** In absolute numbers it has more flip-backs (222 vs 204). Single-frame refinement adds about as many 4+ vertex-frames but flickers most.
- **Voting removes about two thirds of the flip-backs** while keeping 2,772 4+ vertex-frames. This is partly by construction: voting replaces a vertex's degree by the majority over the same ±2 frames, which is exactly what suppresses one-frame reversals. A low flip rate for voting therefore says little about accuracy. In the 4+ experiment voting found one 4+ junction fewer than the reference.
- **Low blips outnumber high blips** for every method (111 vs 71 for the reference). A 3-way pair that briefly merges into a 4-way is more common than a 4-way that briefly splits.
- **`0730_PAK4_E4` drives the differences.** It has few 4+ vertices, and its refined masks flip about 26 times per 100 of them, against 16 for Cellpose. Most of these are low blips (28 of 51 for the reference). `0730_PAK4_E1` alone contributes 71% of the reference's 4+ vertex-frames, so the pooled rate mostly reflects that video.

## Caveats

- **Some flips are real.** During a T1 rearrangement two 3-ways merge into a 4-way and separate again, so a tracked point going 3 → 4 → 3 can be real when the 4 lasts several frames. One-frame reversals are the clearest noise candidates. Low blips of length 2 or 3 are the most ambiguous.
- **No consecutive-frame GT.** We cannot say which flips are errors. This is a consistency measure only.
- **Tracking errors.** A wrong link between two nearby vertices can create or hide a flip-back. Linking succeeds for 93 to 99% of vertices per video and method in 0730 and 83 to 98% in 0726 (lowest in `0726_PAK4_E3`). A split junction (two close 3-ways) and its merged 4-way may also be matched to different tracks, which ends one track and starts another instead of counting a change.
- **Short 0726 clips.** These videos have 8 to 10 frames, 108 to 162 s apart. Tracks there last four to eight frames on average, and a flip-back needs at least three frames of one track. The ±2 window also spans three to four times more time than in 0730. Per-video rates on 0726 rest on 3 to 19 flip-backs each.
- **Coverage.** Four PAK4 and three control embryos, of which only the two 0730 PAK4 videos are long. There is no long control video in DEV. Differences between conditions or embryos are not interpretable here.
- **Degree definition.** The archived run counted unassigned pixels (label 0) as a neighbor. Prediction caches now depend on the model name, frame radius and source files for segmentation, preprocessing, matching and temporal voting. The pre-fix cache cannot supply predictions for the corrected detector. Use `--force` after changing an input video or replacing weights under the same name.

## Sanity check

A prototype run on `0730_PAK4_E1` and `0730_PAK4_E4` gave 177 flip-backs for the reference (8.0 per 100 4+ vertex-frames), 159 for Cellpose (8.7), 216 for single-frame refinement (9.9) and 54 for voting (2.5). The production code reproduces all per-video counts in the table exactly on both videos.
