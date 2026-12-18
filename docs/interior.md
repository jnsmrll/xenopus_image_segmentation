# Review four interior frames

From the project root, start or resume the queue with one command.

```sh
uv run annotate_interior.py
```

Napari opens the first unfinished frame. **Save draft** or close the window to pause. Running the same command again resumes the current stage. Only **Finish frame** followed by confirmation marks the frame as usable for scoring. The next unfinished frame opens automatically.

| Order | Split | Video | Frame (zero-based) | Work |
|---|---|---|---:|---|
| 1 | DEV | `0726_ctrl_E4` | 5 | Correct cells, then vertices |
| 2 | DEV | `0726_PAK4_E3` | 4 | Correct cells, then vertices |
| 3 | EVAL | `0730_ctrl_E1` | 60 | Mark 4 and 5+ first, then review all vertices |
| 4 | EVAL | `0730_PAK4_E3` | 28 | Mark 4 and 5+ first, then review all vertices |

Only the center image needs annotation. The temporal model reads neighboring images itself. To work on a single split, append `--split dev` or `--split eval`. To check progress without opening a window, use `uv run annotate_interior.py --status`.

## DEV

1. Start with the single-frame Cellpose mask. Toggle **Highlight unassigned pixels** to look for missed cells. Background can stay at zero.
2. Give each cell its own positive ID. Pick a neighboring ID and paint or fill to fix a split. Use **Paint a new cell ID** to separate merged cells. In this editor, ID 1 is an ordinary cell. Drawing the wall label used in the older TIFF editor would incorrectly join unrelated regions.
3. **Confirm cells and find vertices** locks the edited mask and generates suggestions from the corrected cell IDs. Check the points as described below.

## EVAL

1. Scan the whole image with only the two empty point layers. Mark all 4-way and 5+ junctions using **Add 4** and **Add 5+**. A first pass with no high-degree vertices is valid.
2. **Save first pass and reveal suggestions** preserves your independent marks and adds single-frame Cellpose suggestions more than 5 pixels away from them. A previously revealed frame resumes in review. You never need to paint cells on EVAL.
3. Check all three degrees. The initial pass remains available separately from the corrected points.

## Checking vertices on both splits

- Sweep the entire image, including areas without suggestions. Inspect short edges carefully to distinguish two nearby 3-way junctions from one 4-way junction. Follow the existing 3-pixel edge exclusion.
- Green is 3-way, orange is 4-way, red is 5+. Use **Add** for the desired degree. Choose the corresponding points layer and napari's Select tool to move or delete points. To change a degree, delete the old point and add it to the correct layer.
- Use **Finish frame** only after checking for missed, misplaced and spurious vertices. Completed frames leave the queue.

## Local files

`uv run annotate_interior.py --prepare` caches missing Cellpose suggestions without opening napari. The main command also prepares missing frames automatically. Preparation preserves existing reviews. EVAL suggestions stay hidden until the manual pass is confirmed.

Each frame has its own ignored directory under `private/gt_interior/<split>/<video>_<frame>/`. The original TIFF stacks and vertex CSV files under `private/gt_full/` are never modified. The seed is `cells.npy` for DEV or `suggestions.npy` for EVAL. The atomic `review.npz` checkpoint holds the stage and points in y, x, degree order, plus DEV instance labels or the EVAL first pass after reveal. Keep this directory private.
