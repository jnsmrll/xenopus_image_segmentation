"""Junction width (FWHM) from hand-placed profiles in docs/junction_profiles.csv.
Writes docs/junction_profiles.pdf and docs/junction_widths.csv."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.measure import profile_line

from legacy_crops import CROPS, crop_tile
from load_frames import load_stack, match_videos
from preprocess import normalize_frame


def fwhm(profile, spacing) -> tuple[float, float, float, float]:
    """Returns half level, x_left, x_right and width"""
    baseline = np.mean(np.concatenate((profile[:3], profile[-3:])))
    max_val = np.max(profile)
    max_idx = np.argmax(profile)
    half_level = (max_val - baseline) / 2 + baseline
    left_mask = profile[:max_idx] <= half_level
    left_idxs = np.flatnonzero(left_mask)
    if left_idxs.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    i = left_idxs[-1]
    left = i + (half_level - profile[i]) / (profile[i + 1] - profile[i])

    right_mask = profile[max_idx:] <= half_level
    right_idxs = np.flatnonzero(right_mask)
    if right_idxs.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    j = right_idxs[0] + max_idx
    right = (j - 1) + (half_level - profile[j - 1]) / (profile[j] - profile[j - 1])

    return half_level, left * spacing, right * spacing, (right - left) * spacing


def junction_profiles(data_df, frame_stacks) -> list[dict]:
    fig, axes = plt.subplots(3, 5, figsize=(20, 10))
    results = []
    for row, ax in zip(data_df.itertuples(), axes.flat):
        stack, meta = frame_stacks[row.vid]
        tile_norm = crop_tile(normalize_frame(stack[row.frame]), CROPS[row.crop])
        length_px = np.hypot((row.y_start - row.y_end), (row.x_start - row.x_end))
        for lw in [1, 3]:
            profile = profile_line(
                tile_norm,
                (row.y_start, row.x_start),
                (row.y_end, row.x_end),
                linewidth=lw,
                order=1,
                mode="reflect",
            )
            spacing = length_px / (len(profile) - 1)
            if lw == 3:
                half_level, left, right, width = fwhm(profile, spacing)
                ax.hlines(half_level, left, right, color="g")
                ax.text(left, half_level, f"{width:.2f}")
                results.append(
                    {
                        "index": row.Index,
                        "vid": row.vid,
                        "frame": row.frame,
                        "crop": row.crop,
                        "note": row.note,
                        "half_level": half_level,
                        "peak": np.max(profile),
                        "width_px": width,
                        "um_per_px": meta["um_per_px"],
                    }
                )
            ax.plot(
                np.arange(len(profile)) * spacing,
                profile,
                label=f"lw={lw}",
            )
        ax.set_xlabel("px")
        ax.set_ylabel("intensity normalized")
        ax.set_title(
            f"vid:{row.vid} - frame:{row.frame} - crop:{row.crop}\nIndex: {row.Index} - {row.note}"
        )
        ax.legend()
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig("docs/junction_profiles.pdf")
    return results


if __name__ == "__main__":
    df = pd.read_csv("docs/junction_profiles.csv")
    stacks = {}
    for vid in df["vid"].unique():
        stack, meta = load_stack(match_videos(vid))
        stacks[vid] = (stack, meta)
    results = pd.DataFrame(junction_profiles(df, stacks))

    # Gaussian: FWHM = 2 * sqrt(2*ln(2)) * sigma
    fwhm_per_sigma = 2 * np.sqrt(2 * np.log(2))
    results["width_um"] = results["width_px"] * results["um_per_px"]
    results["sigma_px"] = results["width_px"] / fwhm_per_sigma
    results["sigma_um"] = results["width_um"] / fwhm_per_sigma
    results["time"] = np.where(results["frame"] == 0, "early", "late")
    results["strength"] = np.where(
        results["peak"] >= results["peak"].median(), "strong", "weak"
    )
    results.to_csv("docs/junction_widths.csv", index=False)
