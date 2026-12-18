"""Private, frame-addressed reviews, separate from the hand-painted TIFF stacks."""

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from cellpose import models

from annotate_vertices import start_vertices
from load_frames import load_stack, match_videos
from segment import labels_cellpose
from temporal import MODEL, VERTEX_COLUMNS, vertices

ROOT = Path("private/gt_interior")


@dataclass(frozen=True)
class Target:
    split: str
    video: str
    frame: int

    @property
    def folder(self):
        return ROOT / self.split / f"{self.video}_{self.frame}"

    @property
    def seed(self):
        return self.folder / ("cells.npy" if self.split == "dev" else "suggestions.npy")

    @property
    def path(self):
        return self.folder / "review.npz"

    @property
    def source(self):
        return "cellpose_assisted" if self.split == "dev" else "blind_first"

    def image(self):
        stack, _ = load_stack(match_videos(self.video))
        return stack[self.frame].copy()

    def status(self):
        if self.path.exists():
            with np.load(self.path) as data:
                return str(data["stage"])
        return "ready" if self.seed.exists() else "unprepared"


# Chosen by time, before looking at predictions. All indices are zero-based.
TARGETS = (
    Target("dev", "0726_ctrl_E4", 5),
    Target("dev", "0726_PAK4_E3", 4),
    Target("eval", "0730_ctrl_E1", 60),
    Target("eval", "0730_PAK4_E3", 28),
)


def candidates(labels):
    points = vertices(labels)
    points["degree"] = points.degree.clip(upper=5)
    return points


def prepare(targets):
    """Cache only initial suggestions. Never regenerate or approve existing work."""
    model = None
    for target in targets:
        if target.seed.exists() or target.path.exists():
            continue
        if model is None:
            model = models.CellposeModel(gpu=True, pretrained_model=MODEL)
        print(
            f"Preparing {target.split} {target.video} frame {target.frame}", flush=True
        )
        labels = labels_cellpose(target.image(), model)
        if not labels.any():
            raise ValueError(f"Cellpose found no cells for {target}")
        seed = (
            labels.astype(np.int32)
            if target.split == "dev"
            else candidates(labels).to_numpy(dtype=float)
        )
        target.folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.folder, delete=False) as tmp:
            np.save(tmp, seed)
        Path(tmp.name).replace(target.seed)


@dataclass
class Review:
    target: Target
    stage: str
    labels: np.ndarray | None = None
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    blind: np.ndarray | None = None

    @classmethod
    def open(cls, target):
        if target.path.exists():
            with np.load(target.path) as data:
                return cls(
                    target,
                    str(data["stage"]),
                    data.get("labels"),
                    data["points"],
                    data.get("blind"),
                )
        if target.split == "dev":
            return cls(target, "cells", np.load(target.seed))
        # Do not even load the EVAL candidates until the annotator reveals them.
        return cls(target, "blind")

    def save(self):
        data = {"points": self.points, "stage": self.stage}
        if self.labels is not None:
            data["labels"] = self.labels
        if self.blind is not None:
            data["blind"] = self.blind
        with NamedTemporaryFile(dir=self.target.folder, delete=False) as tmp:
            np.savez_compressed(tmp, **data)
        Path(tmp.name).replace(self.target.path)

    def validate(self, shape):
        if self.target.split == "dev":
            if (
                self.labels is None
                or self.labels.shape != shape
                or not self.labels.any()
                or self.labels.min() < 0
            ):
                raise ValueError("Check the cell labels before continuing.")
        elif self.labels is not None or (self.stage != "blind" and self.blind is None):
            raise ValueError(
                "Expected an EVAL review with a saved first pass and no masks."
            )
        if self.stage in ("review", "done") and not len(self.points):
            raise ValueError("Review all degrees before finishing the frame.")
        allowed = (4, 5) if self.stage == "blind" else (3, 4, 5)
        xy = self.points[:, :2]
        if not (
            np.isin(self.points[:, 2], allowed).all()
            and ((xy >= 0) & (xy < shape)).all()
        ):
            raise ValueError("Check degrees and remove points outside the image.")
        if len(np.unique(xy, axis=0)) != len(xy):
            raise ValueError("Remove duplicate points at the same position.")

    def advance(self, shape):
        """Only an explicit final confirmation makes an annotation scoreable."""
        self.validate(shape)
        if self.stage == "cells":
            self.points = candidates(self.labels).to_numpy(dtype=float, copy=True)
        elif self.stage == "blind":
            manual = pd.DataFrame(self.points, columns=VERTEX_COLUMNS)
            auto = pd.DataFrame(np.load(self.target.seed), columns=VERTEX_COLUMNS)
            self.blind = self.points.copy()
            self.points = start_vertices(auto, manual).to_numpy(dtype=float, copy=True)
        elif self.stage != "review":
            raise ValueError("Frame already completed.")
        self.stage = "done" if self.stage == "review" else "review"
        self.save()


def reviewed(target, shape):
    """Read only verified labels. EVAL supplies vertex truth without a cell mask."""
    if target.status() != "done":
        raise ValueError(
            f"Finish {target.video} frame {target.frame} in annotate_interior.py first."
        )
    review = Review.open(target)
    review.validate(shape)
    truth = pd.DataFrame(review.points, columns=VERTEX_COLUMNS).astype({"degree": int})
    return review.labels, truth
