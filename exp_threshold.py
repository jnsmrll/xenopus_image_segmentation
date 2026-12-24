"""Threshold experiments on the DEV tiles.

uv run exp_threshold.py tophat      # -> docs/tophat_separation.csv + private/figures/tophat_<ID>_r<r>.pdf
uv run exp_threshold.py otsu        # -> docs/otsu_coverage.csv + private/figures/otsu_<ID>.pdf
uv run exp_threshold.py hysteresis  # -> docs/hysteresis_coverage.csv
"""

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from skimage.filters import threshold_otsu
from skimage.morphology import dilation, disk, white_tophat

from annotate_gt import CROP_DEV as DEV
from annotate_gt import TARGETS
from evaluate import JUNCTION_TOLERANCE, bf_separation, mask_coverage, separate_mask
from load_frames import load_stack, match_videos
from legacy_crops import crop_gt_path, crop_tiles
from preprocess import normalize_frame
from segment import hysteresis_mask

TOPHAT_RADIUS: int = 3  # Top-hat rejected: no radius beats the normalized frame
TOPHAT_RADII: list[int] = [3, 4, 5, 6]  # Radii compared in the top-hat experiment
LOW_FRACTIONS: list[float] = [1.0, 0.8, 0.7, 0.6, 0.5]  # 1.0 = plain Otsu


def tophat_frame(frame: np.ndarray, radius: int = TOPHAT_RADIUS) -> np.ndarray:
    """Return tophat frame of a 2-D input frame."""
    footprint = disk(radius)
    tophat = white_tophat(frame, footprint)
    return tophat


def otsu_mask(frame_norm: np.ndarray) -> np.ndarray:
    """Boolean membrane mask from a global Otsu threshold (baseline, replaced by
    hysteresis_mask in segment.py)."""
    threshold = threshold_otsu(frame_norm)
    return threshold <= frame_norm


def plot_tophat(vid_name, row_labels, norm_tiles, tophat_tiles, radius):
    """Normalized tile, its opening and its top-hat (= norm - opening), per row."""
    norm = np.stack(norm_tiles)
    tophat = np.stack(tophat_tiles)
    opening = norm - tophat
    columns = [
        ("norm", norm, *np.percentile(norm, [1, 99.5])),
        ("opening", opening, *np.percentile(opening, [1, 99.5])),
        ("tophat", tophat, 0, np.percentile(tophat, 99.5)),
    ]

    fig, axes = plt.subplots(len(row_labels), len(columns), figsize=(9, 12))
    # Each row is one (frame, crop) tile, each column one image type
    for row, label in enumerate(row_labels):
        for col, (name, data, vmin, vmax) in enumerate(columns):
            ax = axes[row, col]
            ax.imshow(data[row], cmap="gray", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(label)

    fig.suptitle(f"{vid_name}, white top-hat r = {radius}")
    fig.tight_layout()
    fig.savefig(f"private/figures/tophat_{vid_name}_r{radius}.pdf")
    plt.close(fig)


def plot_otsu(vid_name, row_labels, norm_tiles, mask_tiles, gt_tiles):
    """Normalized tile, Otsu mask, GT junctions, the GT junctions FNs
    (and FNs with the mask widened by 1 px) and FPs inside the cell
    interior, per row."""
    vmin, vmax = np.percentile(np.stack(norm_tiles), [1, 99.5])

    fig, axes = plt.subplots(len(row_labels), 6, figsize=(18, 12))
    for row, label in enumerate(row_labels):
        junction, interior = separate_mask(gt_tiles[row])
        mask = mask_tiles[row]
        missed = junction & ~mask
        missed_1px = junction & ~dilation(mask, disk(JUNCTION_TOLERANCE))
        false_pos = mask & interior
        axes[row, 0].imshow(norm_tiles[row], cmap="gray", vmin=vmin, vmax=vmax)
        axes[row, 1].imshow(mask, cmap="gray")
        axes[row, 2].imshow(junction, cmap="gray")
        axes[row, 3].imshow(missed, cmap="gray")
        axes[row, 4].imshow(missed_1px, cmap="gray")
        axes[row, 5].imshow(false_pos, cmap="gray")
        axes[row, 0].set_ylabel(label)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    titles = [
        "norm",
        "Otsu mask",
        "GT junctions",
        "missed",
        "missed (1 px tol.)",
        "false in interior",
    ]
    for ax, name in zip(axes[0], titles):
        ax.set_title(name)

    fig.suptitle(f"{vid_name}, Otsu on the normalized frame")
    fig.tight_layout()
    fig.savefig(f"private/figures/otsu_{vid_name}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("eval_setting", choices=["tophat", "otsu", "hysteresis"])
    eval_setting = parser.parse_args().eval_setting
    rows = []
    for vid_name in DEV:
        stack, _ = load_stack(match_videos(vid_name))
        gt_tiles = tifffile.imread(crop_gt_path(vid_name))
        # Figure rows, one per (frame, crop): a label plus the tiles of each image type
        row_labels = []
        fig_tiles = defaultdict(list)
        for frame in DEV[vid_name]:
            gt_index = TARGETS[vid_name].index(frame)
            frame_norm = normalize_frame(stack[frame])
            row_labels += [f"frame {frame}, crop {c}" for c in range(len(gt_tiles))]

            if eval_setting == "tophat":
                # radius 0 = baseline, no top-hat
                variants = [(0, crop_tiles(frame_norm))]
                for r in TOPHAT_RADII:
                    variants.append((r, crop_tiles(tophat_frame(frame_norm, r))))

                for radius, tiles in variants:
                    fig_tiles[radius].extend(tiles)  # reused by plot_tophat below
                    for crop_index in range(len(tiles)):
                        result = bf_separation(
                            tiles[crop_index], gt_tiles[crop_index, gt_index]
                        )
                        rows.append(
                            {
                                "vid": vid_name,
                                "frame": frame,
                                "crop": crop_index,
                                "radius": radius,
                            }
                            | result
                        )
            elif eval_setting == "otsu":
                otsu = otsu_mask(frame_norm)
                crop_otsu = crop_tiles(otsu)
                fig_tiles["norm"].extend(crop_tiles(frame_norm))
                fig_tiles["mask"].extend(crop_otsu)
                fig_tiles["gt"].extend(gt_tiles[:, gt_index])
                for crop_index in range(len(crop_otsu)):
                    coverage_result = mask_coverage(
                        crop_otsu[crop_index], gt_tiles[crop_index, gt_index]
                    )
                    rows.append(
                        {"vid": vid_name, "frame": frame, "crop": crop_index}
                        | coverage_result
                    )
            elif eval_setting == "hysteresis":
                for frac in LOW_FRACTIONS:
                    crop_mask = crop_tiles(hysteresis_mask(frame_norm, frac))
                    for crop_index in range(len(crop_mask)):
                        coverage_result = mask_coverage(
                            crop_mask[crop_index], gt_tiles[crop_index, gt_index]
                        )
                        rows.append(
                            {
                                "vid": vid_name,
                                "frame": frame,
                                "crop": crop_index,
                                "low_fraction": frac,
                            }
                            | coverage_result
                        )

        if eval_setting == "tophat":
            for r in TOPHAT_RADII:
                plot_tophat(vid_name, row_labels, fig_tiles[0], fig_tiles[r], r)
        elif eval_setting == "otsu":
            plot_otsu(
                vid_name,
                row_labels,
                fig_tiles["norm"],
                fig_tiles["mask"],
                fig_tiles["gt"],
            )

    df = pd.DataFrame(rows)
    if eval_setting == "tophat":
        table = df.pivot(index=["frame", "crop"], columns="radius", values="separation")
        print(table.round(3))
        table.to_csv("docs/tophat_separation.csv")
    elif eval_setting == "otsu":
        print(df)
        df.to_csv("docs/otsu_coverage.csv")
    elif eval_setting == "hysteresis":
        table = df.pivot(
            index=["frame", "crop"],
            columns="low_fraction",
            values=["junction_hit", "interior_on"],
        )
        print(table.round(4))
        table.to_csv("docs/hysteresis_coverage.csv")
