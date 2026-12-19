# Why are 4+ junctions missed?

The reference (`temporal_cells_2f`: ±2-frame boundary refinement, no voting) misses 28 of 139 4+ junctions on the 12 DEV frames and 16 of 59 on the four challenge frames. It also labels four of seven actual 5+ junctions on DEV as four-way (two more on the challenge frames). Before choosing a fix we need to know which failure dominates. This page sorts the 50 cases automatically and adds a quick blind napari check so you can confirm each one. Nothing here changes the detector, the segmentation or the reference. EVAL is not read.

## The categories

| Key | Category | Definition |
|---:|---|---|
| 1 | split | The junction is predicted as two or more nearby vertices that together touch enough distinct predicted cells (fix: merge selectively). |
| 2 | short tip | A narrow, pointy cell tapers into the junction, but its predicted mask stops a few pixels short (fix: let the cell reach the junction). |
| 3 | missing cell | The extra cell is not in the prediction at all: merged into a neighbour or left unassigned (a segmentation problem). |
| 4 | GT questionable | Looking at the image, the annotation itself is doubtful, for example two 3-way junctions whose 6 px circles touched were combined. |
| 5 | other | None of the above, or unclear. |

"Enough cells" means four for a missed junction and five for a 5+ undercount.

## Automatic proposal

Cases are found with the same matching as [the 4+ results](four_plus_results.md): 4+ predictions to 4+ annotations, one-to-one within 5 px. A **miss** is a GT 4+ point without a 4+ match. A **5+ undercount** is a GT 5+ point matched to a predicted 4.

| Batch | Kind | Split | Short tip | Missing cell | GT questionable | Other | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| DEV | miss | 15 | 0 | 8 | 0 | 5 | 28 |
| DEV | 5+ undercount | 1 | 1 | 2 | 0 | 0 | 4 |
| Challenge | miss | 8 | 1 | 7 | 0 | 0 | 16 |
| Challenge | 5+ undercount | 0 | 0 | 1 | 0 | 1 | 2 |

See [the counts](miss_review_counts.csv). **These are proposals from the label image only.** They describe what the prediction looks like around the GT point, not what the image shows. Until you have reviewed the cases, treat them as a first guess.

What the proposal says so far:

- **Split is the largest group** (24 of 50). In all 24 there are two 3-way (or one 3-way and one 4-way) predictions 1.4 to 7.4 px from the GT point, together touching four or five cells. The 3 px merge radius keeps them apart.
- **Missing cell is next** (18 of 50). In all 18 the prediction has fewer cells than needed within 10 px. In 16 of them a normal 3-way (or 4-way for an undercount) vertex sits within 6.3 px of the point, so the detector does see a junction there, just with one cell too few. No case has unassigned pixels within 8 px, so any missing cell is merged into a neighbour, not left as a gap.
- **Short tip is rare by these rules** (3 of 50). But the rule for "split" wins whenever the GT point lies between two vertices. In 5 of the 24 splits the extra cell is narrow at its tip (half-width ≤ 3 px), so these could also be short tips. In 3 of the 18 missing-cell cases another narrow-ish cell (half-width ≤ 3.6 px) ends 11 to 16 px away, which could be a very short tip. The review decides.
- `0730_PAK4_E1` holds 26 of the 50 cases (14 DEV, 12 challenge).

### How a case is sorted

All numbers come from the predicted labels and vertices around the GT point p ([`misses.py`](../misses.py), `features` and `classify`). "Extra cell" is the closest cell within 10 px of p that the nearest predicted vertex does not touch. Its tip half-width is the largest distance to its own border within 10 px of its pixel closest to p: about 5 for a flat edge, about 4 for a right-angled corner, 3 or less for a 45° wedge or a strip at most 6 px wide.

1. **split**: at least two predicted vertices (any degree) within 8 px that together touch enough cells, and the nearest one is more than 3 px from p. If the nearest is within 3 px and the extra cell is narrow, rule 2 applies instead.
2. **short tip**: enough cells within 10 px and the extra cell is narrow at its tip (half-width ≤ 3 px).
3. **missing cell**: fewer cells than needed within 10 px.
4. **other**: enough cells nearby, but no split and no narrow tip.

"GT questionable" is never proposed. Only the image can tell it apart from a missing cell. The per-case table (`results/miss_review/cases.csv`, kept local) also has the cell counts within 5, 8 and 10 px, unassigned pixels within 8 px, the degrees and distances of nearby vertices, the closest candidate within 20 px, and the area of the largest touching cell relative to the frame median.

## Review the cases

The code is on branch `review/12-miss-review`. Run the commands from a checkout of that branch. Your main checkout is on another branch, so use either the worktree where it was built:

```sh
cd /Users/janis/.t3/worktrees/Project/t3-7e6606f0-1a51679e64fadcf6
uv run --frozen python review_misses.py
```

or check out the branch in the main checkout (commit or stash your work first) and rebuild the case list from the cached predictions, which takes a few seconds:

```sh
git fetch origin && git checkout review/12-miss-review
uv run --frozen python sort_misses.py
uv run --frozen python review_misses.py
```

Each case opens as an 80 × 80 px crop around the GT point. You see the normalized image, the predicted cell outlines, predicted vertices (3 green, 4 orange, 5+ red), other GT points (small yellow rings) and the case itself (cyan ring = the 5 px match radius, cyan dot = the GT point). The temporal average used for refinement is a hidden layer. The text in the corner gives the case number, batch, GT degree and kind. The proposed category is not shown.

| Key | Action |
|---|---|
| 1 to 5 | choose the category and open the next case |
| Right or N | next case |
| Left or B | previous case (to change a choice) |

Click the image once so the keys reach napari. The buttons on the right do the same; hover over a category button to see its definition. Type an optional note and press Enter. Every choice and note is saved at once to `private/miss_review/review.csv`. Close the window whenever you like; the next run resumes at the first case without a category. About 50 cases at 10 to 20 seconds each take 10 to 15 minutes.

When you are done:

```sh
uv run --frozen python summarize_misses.py
```

It prints the confirmed counts (DEV and challenge, misses and 5+ undercounts) and the proposed-versus-confirmed table, and writes them to `docs/miss_review_confirmed.csv` and `docs/miss_review_agreement.csv`. Add `--partial` to only print them before you finish.

## Caveats

- The proposal looks only at the label image. A split and a short tip can produce the same picture: two 3-way vertices joined by a short edge. The rule calls it a split unless one vertex sits on the GT point and the extra cell is narrow. Use the image to decide.
- "Missing cell" means the prediction has no candidate within 10 px. A tip that stops more than 10 px short also lands here.
- The thresholds (8 px, 10 px, 3 px half-width) were chosen by looking at these same 50 cases. They are a description, not a tuned classifier.
- `sort_misses.py` repeats the reference steps to keep the averaged image. It checks that it finds the archived totals (111 of 139 on DEV, 43 of 59 on challenge) and that its vertices equal `find_vertices` on every frame.
- The cache in `private/miss_review/cache/` holds images and masks. Like `results/`, it stays local.

## Reproduction

```sh
uv run --frozen python sort_misses.py          # about 5 minutes the first time (Cellpose), then seconds
uv run --frozen python -m unittest test_misses
```
