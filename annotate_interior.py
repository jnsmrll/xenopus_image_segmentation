"""Review interior frames in napari. Use --four-plus for the new manual DEV queue."""

import argparse
from functools import partial

import napari
import numpy as np
from qtpy.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from interior import CHALLENGE, FOUR_PLUS, TARGETS, Review, prepare
from segment import EDGE_MARGIN

STAGES = {
    "four_plus": (
        "Scan the entire image. Mark only 4-way (orange) and 5+ (red) junctions. "
        f"Skip the outer {EDGE_MARGIN} pixels. No masks or 3-way points are needed. "
        "Press 4 or 5 to add points. Use Select to move or delete them.",
        "Finish frame",
    ),
    "cells": (
        "Correct the Cellpose mask. Each cell needs its own ID. Use the picker and "
        "paint or fill to merge regions. Use a fresh ID to split a cell. Zero is background.",
        "Confirm cells and find vertices",
    ),
    "blind": (
        "Mark every 4-way and 5+ junction across the image. No predictions are visible. "
        "Revealing suggestions saves this first pass, even if zero points were found.",
        "Save first pass and reveal suggestions",
    ),
    "review": (
        "Check all three degrees across the whole frame. Add missed junctions and remove "
        "false ones. Use Select to move or delete points. Change degree by deleting "
        "and adding on the correct layer.",
        "Finish frame",
    ),
}
COLORS = {3: "lime", 4: "orange", 5: "red"}


class Session:
    def __init__(self, viewer, targets):
        self.viewer = viewer
        self.queue = enumerate(targets, 1)
        self.total = len(targets)
        self.panel = QWidget()
        layout = QVBoxLayout(self.panel)
        self.header = QLabel()
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setMaximumWidth(285)
        layout.addWidget(self.header)
        layout.addWidget(self.hint)
        row = QHBoxLayout()
        self.tools = {}
        for degree in COLORS:
            button = QPushButton("Add 5+" if degree == 5 else f"Add {degree}")
            button.clicked.connect(partial(self.add, degree))
            row.addWidget(button)
            self.tools[degree] = button
        layout.addLayout(row)
        self.new_id = QPushButton("Paint a new cell ID")
        self.new_id.clicked.connect(self.paint_new)
        layout.addWidget(self.new_id)
        self.show_gaps = QCheckBox("Highlight unassigned pixels")
        self.show_gaps.toggled.connect(self.toggle_gaps)
        layout.addWidget(self.show_gaps)
        self.next = QPushButton()
        self.next.clicked.connect(self.confirm)
        layout.addWidget(self.next)
        draft = QPushButton("Save draft")
        draft.clicked.connect(self.save)
        layout.addWidget(draft)
        layout.addWidget(QLabel("Closing saves an unfinished draft."))
        layout.addStretch()
        viewer.window.add_dock_widget(self.panel, name="Frame review", area="right")
        self.load_next()

    def load_next(self):
        item = next(self.queue, None)
        if item is None:
            self.review = None
            print("All selected frames reviewed.", flush=True)
            self.viewer.close()
            return
        index, target = item
        self.review = Review.open(target)
        self.image = target.image()
        self.show_gaps.setChecked(False)
        self.viewer.layers.clear()
        title = f"{target.split.upper()} · {target.video} · frame {target.frame}"
        self.header.setText(f"{index}/{self.total} · {title}")
        self.viewer.title = title
        self.viewer.add_image(
            self.image,
            name="Raw image",
            contrast_limits=np.percentile(self.image, [50, 99.9]),
        )
        self.cells = None
        if self.review.labels is not None:
            self.cells = self.viewer.add_labels(
                self.review.labels, name="Cells", opacity=0.4
            )
            self.cells.brush_size = 3
            self.cells.events.labels_update.connect(self.refresh_gaps)
        self.points = {}
        self.show_stage()
        self.viewer.reset_view()

    def show_stage(self):
        stage = self.review.stage
        hint, action = STAGES[stage]
        self.hint.setText(hint)
        self.next.setText(action)
        self.show_gaps.setChecked(False)
        self.show_gaps.setVisible(stage == "cells")
        self.new_id.setVisible(stage == "cells")
        if stage == "review" and self.cells is not None:
            self.cells.editable = False
            self.cells.contour = 1
        for layer in self.points.values():
            self.viewer.layers.remove(layer)
        self.points = {}
        data = self.review.points
        for degree, button in self.tools.items():
            visible = stage == "review" or (
                stage in ("blind", "four_plus") and degree >= 4
            )
            button.setVisible(visible)
            if visible:
                self.points[degree] = self.viewer.add_points(
                    data[data[:, 2] == degree, :2].copy(),
                    ndim=2,
                    name="5+ way" if degree == 5 else f"{degree}-way",
                    size=6,
                    face_color=COLORS[degree],
                    opacity=0.7,
                )
        if stage == "four_plus":
            # Napari's points layer handles 4 and 5 before viewer shortcuts.
            for provider in (self.viewer, *self.viewer.layers):
                provider.bind_key("4", lambda layer: self.add(4), overwrite=True)
                provider.bind_key("5", lambda layer: self.add(5), overwrite=True)
        if stage in ("blind", "four_plus"):
            self.add(4)

    def add(self, degree):
        layer = self.points[degree]
        self.viewer.layers.selection.active = layer
        layer.mode = "add"

    def paint_new(self):
        self.viewer.layers.selection.active = self.cells
        self.cells.selected_label = int(self.cells.data.max()) + 1
        self.cells.mode = "paint"

    def toggle_gaps(self, visible):
        if visible:
            self.gaps = self.viewer.add_image(
                (self.cells.data == 0).astype(np.uint8),
                name="Unassigned",
                colormap="magenta",
                blending="additive",
                contrast_limits=[0, 1],
                opacity=0.65,
            )
            self.viewer.layers.selection.active = self.cells
        else:
            self.viewer.layers.remove(self.gaps)

    def refresh_gaps(self, event):
        if self.show_gaps.isChecked():
            self.gaps.data = (self.cells.data == 0).astype(np.uint8)

    def capture(self):
        if self.cells is not None:
            self.review.labels = self.cells.data
        if self.points:
            self.review.points = np.vstack(
                [
                    np.column_stack((layer.data, np.full(len(layer.data), degree)))
                    for degree, layer in self.points.items()
                ]
            )

    def save(self):
        if self.review is None:
            return
        self.capture()
        self.review.save()
        print(f"Draft saved for {self.review.target}", flush=True)
        self.viewer.status = "Draft saved"

    def confirm(self):
        self.capture()
        if self.review.stage == "four_plus":
            degrees = self.review.points[:, 2]
            counts = (
                f"{sum(degrees == 4)} four-way and {sum(degrees == 5)} five-plus points."
                if len(degrees)
                else "No 4+ points marked. This will count as a reviewed empty frame."
            )
            question = f"{counts}\n\nHave you checked the whole frame for 4+ junctions?"
        elif self.review.stage == "cells":
            empty = np.mean(self.cells.data == 0)
            question = (
                f"{empty:.1%} of the image is unassigned. Have you checked these "
                "areas for missed cells? Continuing locks the cell IDs."
            )
        elif self.review.stage == "blind":
            question = (
                "Save the independent 4-way and 5+ pass and reveal model suggestions?"
            )
        else:
            question = (
                "Have you checked the full image for missed and incorrect vertices? "
                "This marks the frame as reviewed for scoring."
            )
        if (
            QMessageBox.question(self.panel, "Confirm review", question)
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            self.review.advance(self.image.shape)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self.panel, "Cannot advance", str(exc))
            return
        if self.review.stage == "done":
            self.load_next()
        else:
            self.show_stage()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    queue = parser.add_mutually_exclusive_group()
    queue.add_argument(
        "--split", choices=["dev", "eval"], help="original queue, default both splits"
    )
    queue.add_argument(
        "--four-plus",
        action="store_true",
        help="mark only 4 and 5+ in four new DEV frames",
    )
    queue.add_argument(
        "--challenge",
        action="store_true",
        help="optional 4+ diagnostic frames outside pooled DEV",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--prepare", action="store_true", help="cache initial suggestions only"
    )
    action.add_argument(
        "--status", action="store_true", help="show progress without opening napari"
    )
    args = parser.parse_args()
    if args.four_plus:
        targets = FOUR_PLUS
    elif args.challenge:
        targets = CHALLENGE
    else:
        targets = [t for t in TARGETS if not args.split or t.split == args.split]
    if not args.status:
        prepare(targets)
    for target in targets:
        print(
            f"{target.split:4} {target.video} frame {target.frame}: {target.status()}"
        )
    pending = [t for t in targets if t.status() != "done"]
    if args.prepare or args.status or not pending:
        return
    session = Session(napari.Viewer(), pending)
    napari.run()
    session.save()


if __name__ == "__main__":
    main()
