"""Intensity range and image quality of all videos over time.
Writes docs/intensity_hist.png, docs/intensity_quality.png and docs/dataset.csv."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from skimage.morphology import skeletonize

from annotate_gt import WALL
from legacy_crops import crop_gt_path
from load_frames import TEST, VIDEOS, load_stack, video_id

DATASET = "docs/dataset.csv"

# id -> (path, stack, meta), sorted by session, condition, embryo
videos = {video_id(p): (p, *load_stack(p)) for p in sorted(VIDEOS, key=video_id)}
stack = videos[video_id(TEST)][1]
frames = [0, len(stack) // 2, len(stack) - 1]

# Shared bins over range of the frames (2^8 instead of 2^16 for initial try)
sel = stack[frames]
bins = np.linspace(sel.min(), sel.max(), 256 + 1)

fig, ax = plt.subplots(figsize=(7, 4))
for f in frames:
    ax.hist(stack[f].ravel(), bins=bins, label=f"frame {f}")
ax.set_xlabel("intensity")
ax.set_ylabel("pixel count")
ax.set_yscale("log")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("docs/intensity_hist.png", dpi=300)


# Part 2: Saturation check and quality metrics
SATURATION = 4095  # 12-bit ceiling assumed from hist
BLOCK = 16  # Less than ~65px cell diameter
FLAT_FRAC = 0.2  # dimmest 20% of blocks


def noise_sigma(frame: np.ndarray) -> float:
    ny, nx = frame.shape[0] // BLOCK, frame.shape[1] // BLOCK
    blocks = (
        frame[: ny * BLOCK, : nx * BLOCK]
        .reshape(ny, BLOCK, nx, BLOCK)
        .swapaxes(1, 2)
        .reshape(ny * nx, -1)
        .astype(np.float32)
    )
    p95 = np.percentile(blocks, 95, axis=1)
    flat = blocks[p95 <= np.quantile(p95, FLAT_FRAC)]
    mad = np.median(np.abs(flat - np.median(flat, axis=1, keepdims=True)), axis=1)
    return float((1.4826 * mad).mean())


def frame_stats(stack: np.ndarray) -> dict[str, np.ndarray]:
    med, p999 = np.percentile(stack, [50, 99.9], axis=(1, 2))
    sigma = np.array([noise_sigma(f) for f in stack])
    return {
        "median": med,
        "p99.9": p999,
        "sigma": sigma,
        "CNR": (p999 - med) / sigma,
        "saturated %": 100 * (stack >= SATURATION).mean(axis=(1, 2)),
    }


def junction_cnr(
    stack: np.ndarray, s: dict[str, np.ndarray], path: Path
) -> dict[str, np.ndarray]:
    with tifffile.TiffFile(path) as tif:
        gt = tif.asarray()  # (crop, frame, Y, X)
        md = tif.shaped_metadata[0]
    frames = np.array(md["frames"])
    med = np.array(
        [
            np.median(
                np.concatenate(
                    [
                        stack[f, y0:y1, x0:x1][skeletonize(g[i] == WALL)]
                        for (y0, y1, x0, x1), g in zip(md["crops"], gt)
                    ]
                )
            )
            for i, f in enumerate(frames)
        ]
    )
    return {
        "frames": frames,
        "median": med,
        "CNR": (med - s["median"][frames]) / s["sigma"][frames],
    }


stats = {vid: frame_stats(st) for vid, (_, st, _) in videos.items()}
gt_cnr = {
    vid: junction_cnr(st, stats[vid], crop_gt_path(vid))
    for vid, (_, st, _) in videos.items()
    if crop_gt_path(vid).exists()
}
labels = {
    "median": "median\n(background)",
    "p99.9": "99.9th pct\n(membrane)",
    "sigma": "noise σ\n(1.4826xMAD)",
    "CNR": "CNR\n(p99.9 - med) / σ",
    "saturated %": f"% pixels ≥ {SATURATION}",
}

# Colour by condition (one shade per embryo), line style by session
shades = {}
for cond, cmap in (("ctrl", plt.cm.Blues), ("PAK4", plt.cm.Oranges)):
    vids = [v for v in videos if v.split("_")[1] == cond]
    shades |= dict(zip(vids, cmap(np.linspace(0.45, 0.95, len(vids)))))
STYLES = {"0730": "-", "0726": "--"}


def minutes(vid: str, frames: np.ndarray) -> np.ndarray:
    return frames * videos[vid][2]["frame_interval_sec"] / 60


fig2, axes = plt.subplots(len(labels), 1, figsize=(9, 10), sharex=True)
for ax, (key, label) in zip(axes, labels.items()):
    for vid, s in stats.items():
        ax.plot(
            minutes(vid, np.arange(len(s[key]))),
            s[key],
            lw=1.2,
            color=shades[vid],
            ls=STYLES[vid.split("_")[0]],
            label=vid,
        )
    ax.set_ylabel(label)
    ax.grid(axis="y", color="0.9")
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_yscale("symlog", linthresh=0.01)
axes[-1].set_xlabel("time (min)")
axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
cnr_ax = axes[list(labels).index("CNR")]
for vid, g in gt_cnr.items():
    cnr_ax.plot(minutes(vid, g["frames"]), g["CNR"], "o", color=shades[vid], mfc="none")
cnr_ax.plot([], [], "o", color="0.4", mfc="none", label="GT junction median")
cnr_ax.legend(
    handles=cnr_ax.get_legend_handles_labels()[0][-1:],
    frameon=False,
    fontsize=8,
    loc="upper left",
    bbox_to_anchor=(1, 1),
)

fig2.tight_layout()
fig2.savefig("docs/intensity_quality.png", dpi=300)
plt.show()


rows = {}
for vid, (path, st, meta) in videos.items():
    s = stats[vid]
    session, condition, embryo = vid.split("_")
    rows[vid] = {
        "file": path.name,
        "session": session,
        "condition": condition,
        "embryo": embryo,
        "shape (T,Y,X)": "x".join(map(str, st.shape)),
        "dtype": str(st.dtype),
        "pixel_size_um": round(meta["um_per_px"], 4),
        "frame_interval_s": round(meta["frame_interval_sec"], 2),
        "background_median": round(s["median"].mean(), 1),
        "noise_sigma": round(s["sigma"].mean(), 1),
        "p999_change_pct": round(100 * (s["p99.9"][-1] / s["p99.9"][0] - 1)),
        "p999_clipped_frames": int((s["p99.9"] >= SATURATION).sum()),
        "saturated_pct_max": round(s["saturated %"].max(), 3),
        "cnr_p999_mean": round(s["CNR"].mean(), 1),
        "cnr_p999_first": round(s["CNR"][0], 1),
        "cnr_p999_last": round(s["CNR"][-1], 1),
    }
    if vid in gt_cnr:
        g = gt_cnr[vid]["CNR"]
        rows[vid] |= {
            "cnr_junction_first": round(g[0], 1),
            "cnr_junction_last": round(g[-1], 1),
        }

df = pd.DataFrame.from_dict(rows, orient="index").rename_axis("id")
print(df.drop(columns=["file", "dtype", "pixel_size_um"]).to_string())
df.to_csv(DATASET)
