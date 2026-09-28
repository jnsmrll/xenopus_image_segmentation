import argparse

import napari
import numpy as np
import tifffile

CONTROL = "MAX_BFP ZO1_LifeACtmiRFP_Control _Embryo 1_73025_0002-1.tif"
TEST = "MAX_BFP ZO1_LifeACtmiRFP_PAK4 N term _Embryo 1_73025-1.tif"


def load_stack(input: str) -> tuple[np.ndarray, dict]:
    with tifffile.TiffFile(input) as tif:
        series = tif.series[0]
        assert series.axes == "TYX", f"unexpected axes {series.axes}"
        stack = series.asarray()  # Convert to (T, Y, X) uint16
        xres = tif.pages[0].tags["XResolution"].value
        meta = {
            "um_per_px": xres[1] / xres[0],
            "frame_interval_sec": tif.imagej_metadata.get("finterval"),
        }
    return stack, meta


def is_grayscale(input: str) -> bool:
    with tifffile.TiffFile(input) as tif:
        series = tif.series[0]
        page = tif.pages[0]
        # Single sample per pixel, stored as intensity, and no channel axis
        if (
            page.samplesperpixel == 1
            and page.photometric
            in (tifffile.PHOTOMETRIC.MINISBLACK, tifffile.PHOTOMETRIC.MINISWHITE)
            and "C" not in series.axes
        ):
            return True
        # Stored as RGB(A): still grayscale if the colour samples are identical
        if "S" in series.axes and "C" not in series.axes:
            samples = np.moveaxis(series.asarray(), series.axes.index("S"), 0)
            return bool(
                np.array_equal(samples[0], samples[1])
                and np.array_equal(samples[1], samples[2])
            )
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Control and Test TIFs if not defaulting"
    )
    parser.add_argument("-c", "--control", type=str, help="Pass control TIF path")
    parser.add_argument("-t", "--test", type=str, help="Pass test TIF path")
    args = parser.parse_args()
    if args.control:
        CONTROL = args.control
    if args.test:
        TEST = args.test

    viewer = napari.Viewer()
    for name, input_path in (("control", CONTROL), ("test", TEST)):
        if not is_grayscale(input_path):
            raise ValueError(f"{input_path} is not grayscale")
        print(name, "grayscale")
        stack, meta = load_stack(input_path)
        print(name, stack.shape, stack.dtype, stack.min(), stack.max(), meta)
        first = stack[0]  # Give initial frame
        viewer.add_image(
            stack,
            name=name,
            colormap="gray",
            scale=(meta["frame_interval_sec"], meta["um_per_px"], meta["um_per_px"]),
        )
    viewer.grid.enabled = True
    # napari.run()
