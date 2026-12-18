"""Connected objects in the membrane masks.

uv run exp_mask_objects.py small_objects  # Otsu object sizes + napari
uv run exp_mask_objects.py connectivity   # -> docs/hysteresis_connectivity.csv + napari
"""

import argparse
from collections import defaultdict

import napari
import numpy as np
import pandas as pd
from skimage.measure import label
from skimage.morphology import remove_small_objects

from annotate_gt import CROP_DEV as DEV
from exp_threshold import LOW_FRACTIONS, otsu_mask
from load_frames import load_stack, match_videos
from preprocess import normalize_frame
from segment import hysteresis_mask


def small_objects(vid_name: str) -> None:
    """Otsu-mask object sizes and the pixels remove_small_objects would delete
    at 10 and 20 px, opened in napari."""
    layers = defaultdict(list)  # one list of frames per layer
    stack, _ = load_stack(match_videos(vid_name))
    for frame in DEV[vid_name]:
        frame_norm = normalize_frame(stack[frame])
        otsu = otsu_mask(frame_norm)
        labels = label(otsu, connectivity=2)
        sizes = np.bincount(labels.ravel())
        sizes = sizes[1:]  # Drop background
        sizes = np.sort(sizes, descending=True)
        print(f"Frame: {frame}")
        print(f"number of objects: {len(sizes)}")
        print(f"5 largest: {sizes[:5]}")
        for k in [5, 10, 20, 50, 100]:
            print(f"Objects <={k}: {(sizes <= k).sum()}")

        cleaned_20 = remove_small_objects(otsu, max_size=20, connectivity=2)
        cleaned_10 = remove_small_objects(otsu, max_size=10, connectivity=2)
        to_delete_20 = otsu & ~cleaned_20
        to_delete_10 = otsu & ~cleaned_10
        layers["frame_norm"].append(frame_norm)
        layers["otsu"].append(otsu)
        layers["to_delete_20"].append(to_delete_20)
        layers["to_delete_10"].append(to_delete_10)
    view_small_objects(vid_name, layers)


def connectivity(vid_name: str) -> None:
    """Connectivity of the full-frame hysteresis mask for each low fraction:
    number of objects, largest object and its share of all mask pixels.
    A higher share means fewer gaps in the junction network."""
    rows = []
    layers = defaultdict(list)  # one list of frames per layer, for napari
    stack, _ = load_stack(match_videos(vid_name))
    for frame in DEV[vid_name]:
        frame_norm = normalize_frame(stack[frame])
        layers["frame_norm"].append(frame_norm)
        for frac in LOW_FRACTIONS:
            mask = hysteresis_mask(frame_norm, frac)
            layers[frac].append(mask)
            labels = label(mask, connectivity=2)
            sizes = np.bincount(labels.ravel())
            sizes = sizes[1:]  # Drop background
            sizes = np.sort(sizes, descending=True)
            rows.append(
                {
                    "vid": vid_name,
                    "frame": frame,
                    "low_fraction": frac,
                    "num_objects": len(sizes),
                    "largest_object": sizes[0],
                    "largest_share": sizes[0] / sizes.sum(),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv("docs/hysteresis_connectivity.csv")
    print(df.round(4))
    view_connectivity(vid_name, layers)


def view_small_objects(vid_name: str, layers: dict):
    """Normalized frame with the Otsu mask and the pixels deleted at 20 and 10 px."""
    viewer = napari.Viewer(title=f"OTSU small object analysis, {vid_name}")
    viewer.add_image(
        np.stack(layers["frame_norm"]),
        name=vid_name,
        colormap="gray",
        contrast_limits=[0, 1],
    )
    viewer.add_image(
        np.stack(layers["otsu"]),
        name="otsu",
        colormap="red",
        blending="additive",
        contrast_limits=[0, 1],
    )
    viewer.add_image(
        np.stack(layers["to_delete_20"]),
        name="delete <=20",
        colormap="green",
        blending="additive",
        contrast_limits=[0, 1],
    )
    viewer.add_image(
        np.stack(layers["to_delete_10"]),
        name="delete <=10",
        colormap="blue",
        blending="additive",
        contrast_limits=[0, 1],
    )
    viewer.dims.axis_labels = ("frame", "y", "x")


def view_connectivity(vid_name: str, layers: dict):
    """Normalized frame with one mask layer per low fraction.
    white = already in Otsu (1.0),
    cyan = added by 0.6,
    blue = added only at 0.5.
    Other fractions start hidden (eye icon)."""
    colors = {1.0: "red", 0.6: "green", 0.5: "blue"}
    viewer = napari.Viewer(title=f"Connectivity analysis, {vid_name}")
    viewer.add_image(
        np.stack(layers["frame_norm"]),
        name=vid_name,
        colormap="gray",
        contrast_limits=[0, 1],
    )
    for frac in LOW_FRACTIONS:
        viewer.add_image(
            np.stack(layers[frac]),
            name=f"low {frac}",
            colormap=colors.get(frac, "yellow"),
            blending="additive",
            contrast_limits=[0, 1],
            visible=frac in colors,
        )
    viewer.dims.axis_labels = ("frame", "y", "x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("analysis", choices=["small_objects", "connectivity"])
    analysis = {"small_objects": small_objects, "connectivity": connectivity}
    run = analysis[parser.parse_args().analysis]
    for vid_name in DEV:
        run(vid_name)
    napari.run()
