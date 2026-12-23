"""Blind napari review of the missed 4+ junctions, one case at a time.

uv run --frozen python review_misses.py

Run sort_misses.py first (it writes the case list). Keys: 1 split, 2 short
tip, 3 missing cell, 4 GT questionable, 5 other; Right or N next, Left or B
back. Every key press is saved to private/miss_review/review.csv. Rerun to
resume at the first case without a category. The proposed category is never
shown.
"""

import argparse
from functools import lru_cache, partial
from pathlib import Path

import napari
import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from misses import CATEGORIES, DEFINITIONS, ReviewLog, load_queue
from sort_misses import CASES, load_frame

OUT = Path("private/miss_review/review.csv")
HALF = 40  # the crop is 2 * HALF pixels wide, centred on the GT point
COLORS = {3: "lime", 4: "orange", 5: "red"}  # as in annotate_interior.py
MATCH_PX = 5  # the evaluation radius, drawn around the GT point


@lru_cache(maxsize=2)
def frame(video, t):
    return load_frame(video, t)


def crop_window(y, x, shape, half=HALF):
    """Top-left corner of a 2*half square around (y, x), kept inside the image."""
    y0 = int(np.clip(round(y) - half, 0, shape[0] - 2 * half))
    x0 = int(np.clip(round(x) - half, 0, shape[1] - 2 * half))
    return y0, x0


class ReviewQueue:
    def __init__(self, viewer, log, half=HALF):
        self.viewer = viewer
        self.log = log
        self.half = half
        self.index = min(log.first_open(), len(log.cases) - 1)
        empty = np.zeros((2 * half, 2 * half), np.float32)
        none = np.empty((0, 2))
        # Layers are created once; show() swaps their data for each case.
        self.image = viewer.add_image(
            empty, name="normalized image", colormap="gray", contrast_limits=[0, 1]
        )
        self.average = viewer.add_image(
            empty,
            name="temporal average (refinement input)",
            colormap="gray",
            contrast_limits=[0, 1],
            visible=False,
        )
        self.cells = viewer.add_labels(
            empty.astype(np.int32), name="predicted cells", opacity=0.5
        )
        self.cells.contour = 1
        self.cells.editable = False
        self.vertices = {
            degree: viewer.add_points(
                none,
                name="predicted 5+" if degree == 5 else f"predicted {degree}-way",
                size=3,
                face_color=color,
                border_width=0,
            )
            for degree, color in COLORS.items()
        }
        self.other_gt = viewer.add_points(
            none,
            name="other GT points",
            size=6,
            face_color="transparent",
            border_color="yellow",
            border_width=0.15,
            opacity=0.6,
        )
        self.gt = viewer.add_points(
            none,
            name="GT case (5 px match radius)",
            size=2 * MATCH_PX,
            face_color="transparent",
            border_color="cyan",
            border_width=0.1,
        )
        self.gt_center = viewer.add_points(
            none, name="GT case centre", size=1.5, face_color="cyan", border_width=0
        )
        for layer in viewer.layers:
            layer.mode = "pan_zoom"
        self.text = viewer.canvas.overlays.text
        self.text.visible = True
        self.text.font_size = 12
        self.text.color = "white"
        self.build_panel()
        self.bind_keys()
        self.show()

    def build_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.header = QLabel()
        self.header.setWordWrap(True)
        layout.addWidget(self.header)
        grid = QGridLayout()
        for key, category in enumerate(CATEGORIES, 1):
            button = QPushButton(f"{key}  {category}")
            button.setToolTip(DEFINITIONS[category])
            button.setFocusPolicy(Qt.NoFocus)  # keep the number keys on the canvas
            button.clicked.connect(partial(self.choose, category))
            grid.addWidget(button, key - 1, 0)
        layout.addLayout(grid)
        self.choice = QLabel()
        layout.addWidget(self.choice)
        layout.addWidget(QLabel("Note (optional, Enter saves):"))
        self.note = QLineEdit()
        self.note.editingFinished.connect(self.save_note)
        layout.addWidget(self.note)
        row = QHBoxLayout()
        for text, step in (("◀ Back (B)", -1), ("Next (N) ▶", 1)):
            button = QPushButton(text)
            button.setFocusPolicy(Qt.NoFocus)
            button.clicked.connect(partial(self.move, step))
            row.addWidget(button)
        layout.addLayout(row)
        first = QPushButton("First unreviewed case")
        first.setFocusPolicy(Qt.NoFocus)
        first.clicked.connect(self.first_open)
        layout.addWidget(first)
        help_text = QLabel(
            "Click the image once so it has the keyboard focus. "
            "Hover over a button for its definition. Each choice is saved at once "
            "and opens the next case. Closing the window is safe."
        )
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        layout.addStretch()
        self.viewer.window.add_dock_widget(panel, name="Miss review", area="right")

    def bind_keys(self):
        """Napari layers handle digits (labels/points modes) before the viewer,
        so bind on the viewer and on every layer (as in annotate_interior.py)."""
        keys = {str(k): partial(self.choose, c) for k, c in enumerate(CATEGORIES, 1)}
        keys |= {
            "Right": partial(self.move, 1),
            "n": partial(self.move, 1),
            "Left": partial(self.move, -1),
            "b": partial(self.move, -1),
        }
        for provider in (self.viewer, *self.viewer.layers):
            for key, action in keys.items():
                provider.bind_key(key, lambda _, a=action: a(), overwrite=True)

    def show(self):
        case = self.log.cases.iloc[self.index]
        data = frame(case.video, int(case.frame))
        y0, x0 = crop_window(case.y, case.x, data["labels"].shape, self.half)
        window = np.s_[y0 : y0 + 2 * self.half, x0 : x0 + 2 * self.half]
        for layer, key in (
            (self.image, "image"),
            (self.average, "average"),
            (self.cells, "labels"),
        ):
            layer.data = data[key][window]
            layer.translate = (y0, x0)  # keep full-frame coordinates
        for layer in (self.image, self.average):
            # Stretch each crop so dim membranes stay visible.
            top = float(np.percentile(layer.data, 99.5))
            layer.contrast_limits = [0, max(top, 0.1)]

        def inside(points):
            yx = points[["y", "x"]].to_numpy()
            keep = (
                (yx >= (y0, x0)) & (yx < (y0 + 2 * self.half, x0 + 2 * self.half))
            ).all(1)
            return points[keep]

        pred = inside(data["points"])
        for degree, layer in self.vertices.items():
            match = pred.degree >= 5 if degree == 5 else pred.degree == degree
            layer.data = pred.loc[match, ["y", "x"]].to_numpy()
        truth = inside(data["truth"])
        here = np.hypot(truth.y - case.y, truth.x - case.x) < 0.5
        self.other_gt.data = truth.loc[~here, ["y", "x"]].to_numpy()
        self.gt.data = [[case.y, case.x]]
        self.gt_center.data = [[case.y, case.x]]

        total = len(self.log.cases)
        degree = "5+" if case.gt_degree >= 5 else str(case.gt_degree)
        text = (
            f"Case {self.index + 1}/{total} · {case.batch.upper()} · "
            f"GT degree {degree} · {case.kind}"
        )
        self.text.text = text
        self.viewer.title = f"Miss review · {case.video} frame {case.frame}"
        self.header.setText(
            f"<b>{text}</b><br>{case.video} frame {case.frame}, "
            f"y={case.y:.0f} x={case.x:.0f}<br>Reviewed {self.log.done()}/{total}"
        )
        chosen = self.log.category(self.index)
        self.choice.setText(f"Your choice: <b>{chosen or '—'}</b>")
        self.note.setText(self.log.note(self.index))
        self.viewer.reset_view()

    def choose(self, category):
        self.save_note()
        self.log.set(self.index, category=category)
        if self.index + 1 < len(self.log.cases):
            self.index += 1
        elif self.log.first_open() < len(self.log.cases):
            self.index = self.log.first_open()
        else:
            self.viewer.status = "All cases reviewed. Run summarize_misses.py."
        self.show()

    def move(self, step):
        self.save_note()
        self.index = int(np.clip(self.index + step, 0, len(self.log.cases) - 1))
        self.show()

    def first_open(self):
        self.save_note()
        self.index = min(self.log.first_open(), len(self.log.cases) - 1)
        self.show()

    def save_note(self):
        text = self.note.text().strip()
        if text != self.log.note(self.index):
            self.log.set(self.index, note=text)
        self.note.clearFocus()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="review CSV (autosaved)")
    parser.add_argument("--half", type=int, default=HALF, help="half crop size in px")
    args = parser.parse_args()
    if not CASES.exists():
        parser.error(f"{CASES} not found. Run uv run --frozen python sort_misses.py")
    log = ReviewLog(args.out, load_queue(CASES))
    print(f"{log.done()} of {len(log.cases)} cases reviewed. Saving to {args.out}")
    ReviewQueue(napari.Viewer(title="Miss review"), log, args.half)
    napari.run()
    print(f"{log.done()} of {len(log.cases)} cases reviewed.")


if __name__ == "__main__":
    main()
