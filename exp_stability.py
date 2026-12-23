"""Degree stability of four Cellpose variants on whole DEV videos, without labels.

Stage 1 caches per-frame vertices (window ±2 frames) under results/stability/.
Stage 2 links them over time and counts degree flip-backs (stability.py).
Only predictions are used. No annotation file is opened.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from annotate_gt import DEV
from interior import FOUR_PLUS, TARGETS
from load_frames import load_stack, match_videos
from preprocess import normalize_frame
from stability import COUNT_COLUMNS, counts, link, rates
from temporal import MODEL, VERTEX_COLUMNS, motion, segment_windows

RADIUS = 2  # the ±2 window of the 4+ reference (temporal_cells_2f)
VARIANTS = {
    "cellpose": "Cellpose",
    "spatial": "Single-frame refinement",
    "temporal_cells": "±2 frames (reference)",
    "temporal": "±2 frames with voting",
}


def prediction_cache(source=Path(__file__).parent):
    """A detector change can alter degrees even on identical masks."""
    key = sha256(f"{MODEL}/{RADIUS}".encode())
    for name in ("segment.py", "temporal.py", "preprocess.py", "evaluate.py"):
        key.update((source / name).read_bytes())
    return Path("results/stability") / key.hexdigest()[:16]


CACHE = prediction_cache()


def dev_videos() -> list[str]:
    """Every video with a DEV frame: full-frame, interior and 4+ reviews.

    0730_PAK4_E1 also holds the EVAL frame 99. Only its predictions are used.
    Videos with nothing but EVAL frames are never opened.
    """
    videos = set(DEV)
    videos |= {t.video for t in TARGETS + FOUR_PLUS if t.split == "dev"}
    return sorted(videos)


def predict(vid: str, model, force=False) -> Path:
    path = CACHE / f"{vid}_vertices.csv"
    if path.exists() and not force:
        return path
    stack, _ = load_stack(match_videos(vid))
    rows = []
    for t, _, variants, _ in segment_windows(stack, model, [RADIUS]):
        for name, (_, points) in variants.items():
            rows.append(points.assign(variant=name, frame=t))
        print(f"{vid} frame {t + 1} of {len(stack)}", flush=True)
    columns = ["variant", "frame", *VERTEX_COLUMNS]
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.concat(rows)[columns].to_csv(path, index=False)
    return path


def video_counts(vid: str) -> list[dict]:
    stack, _ = load_stack(match_videos(vid))
    images = [normalize_frame(f) for f in stack]
    flows = [motion(a, b) for a, b in zip(images, images[1:])]
    points = pd.read_csv(CACHE / f"{vid}_vertices.csv")
    rows = []
    for name in VARIANTS:
        p = points[points.variant == name]
        frames = [p[p.frame == t].reset_index(drop=True) for t in range(len(stack))]
        rows.append({"vid": vid, "variant": name} | counts(frames, link(frames, flows)))
    return rows


def report(df: pd.DataFrame) -> pd.DataFrame:
    pooled = df.groupby("variant", sort=False)[COUNT_COLUMNS].sum().reset_index()
    return rates(pooled.assign(vid="all", videos=df.vid.nunique()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="*", help="default: all DEV videos")
    parser.add_argument("--force", action="store_true", help="recompute cached vertices")
    args = parser.parse_args()
    videos = args.videos or dev_videos()
    if unknown := set(videos) - set(dev_videos()):
        parser.error(f"Not a DEV video: {sorted(unknown)}")
    missing = [v for v in videos if args.force or not (CACHE / f"{v}_vertices.csv").exists()]
    if missing:
        from cellpose import models

        model = models.CellposeModel(gpu=True, pretrained_model=MODEL)
        for vid in missing:
            predict(vid, model, force=True)
    df = pd.DataFrame([row for vid in videos for row in video_counts(vid)])
    by_video = rates(df)
    pooled = report(df)
    # Keep the historical report intact when the detector changes.
    out = CACHE / "subset" if args.videos else CACHE
    out.mkdir(parents=True, exist_ok=True)
    print(f"Writing stability tables to {out}")
    by_video.to_csv(out / "stability_videos.csv", index=False, float_format="%.4f")
    pooled.to_csv(out / "stability.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    shown = ["vid", "variant", "high_frames", "changes", "flipbacks", "fb_len1",
             "linked_fraction", "mean_track_length", "flipbacks_per_100_high"]
    print(by_video[shown].round(3).to_string(index=False))
    print(pooled[shown].round(3).to_string(index=False))
