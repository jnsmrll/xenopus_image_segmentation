"""Label-free degree stability: follow vertices over time and count flip-backs.

A vertex at frame t is linked to a vertex at t + 1 when the latter lies within
the 5 px match radius of its optical-flow projection (one-to-one). Unlinked
vertices start new tracks. Along a track, degrees are binned into 3 / 4 / 5+.
A flip-back is a run of one bin, at most MAX_FLIP frames long, with the same
other bin on both sides, e.g. 4,3,4 or 3,4,4,3. No ground truth is read.
"""

import numpy as np
import pandas as pd

from evaluate import degree_bin, match_vertices

MAX_FLIP = 3  # longest run (frames) that still counts as a flip-back
COUNT_COLUMNS = [
    "frames",
    "vertex_frames",
    "high_frames",
    "tracks",
    "linkable",
    "linked",
    "changes",
    "flip_changes",
    "flipbacks",
    "fb_3_4",
    "fb_4_5+",
    "fb_3_5+",
    "fb_len1",
    "fb_len2",
    "fb_len3",
    "high_blip",
    "low_blip",
]


def project(points: pd.DataFrame, flow: np.ndarray) -> pd.DataFrame:
    """Move each vertex along the flow (dx, dy) sampled at its nearest pixel."""
    xy = points[["x", "y"]].to_numpy(dtype=float)
    h, w = flow.shape[:2]
    x = np.clip(np.rint(xy[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.rint(xy[:, 1]).astype(int), 0, h - 1)
    return pd.DataFrame(xy + flow[y, x], columns=["x", "y"])


def link(frames: list[pd.DataFrame], flows: list[np.ndarray]) -> list[np.ndarray]:
    """Track id of every vertex in every frame. flows[t] maps frame t to t + 1."""
    if len(flows) != max(len(frames) - 1, 0):
        raise ValueError("Need exactly one flow per pair of consecutive frames")
    ids = [np.arange(len(frames[0]))] if frames else []
    count = len(ids[0]) if ids else 0
    for t, flow in enumerate(flows):
        before, after = frames[t], frames[t + 1]
        current = np.full(len(after), -1)
        if len(before) and len(after):
            rows, cols = match_vertices(project(before, flow), after)
            current[cols] = ids[t][rows]
        new = np.flatnonzero(current == -1)
        current[new] = count + np.arange(len(new))
        count += len(new)
        ids.append(current)
    return ids


def sequences(frames: list[pd.DataFrame], ids: list[np.ndarray]) -> list[list[str]]:
    """Degree bins per track, in time order."""
    count = 1 + max((int(i.max()) for i in ids if len(i)), default=-1)
    out = [[] for _ in range(count)]
    for points, track in zip(frames, ids):
        for i, b in zip(track, degree_bin(points["degree"].reset_index(drop=True))):
            out[i].append(b)
    return out


def runs(sequence: list[str]) -> list[tuple[str, int]]:
    out = []
    for b in sequence:
        if out and out[-1][0] == b:
            out[-1] = (b, out[-1][1] + 1)
        else:
            out.append((b, 1))
    return out


def flip_backs(sequence: list[str], max_len: int = MAX_FLIP) -> list[dict]:
    """Short runs enclosed by one other bin. Runs at the track ends never count."""
    r = runs(sequence)
    out = []
    for k, ((outer, _), (inner, length), (after, _)) in enumerate(
        zip(r, r[1:], r[2:]), start=1
    ):
        if outer == after and length <= max_len:
            kind = "_".join(sorted([outer, inner]))  # "3_4", "3_5+", "4_5+"
            out.append({"kind": kind, "outer": outer, "length": length, "run": k})
    return out


def flip_changes(flips: list[dict]) -> int:
    """Distinct degree changes that enter or leave a flip-back run."""
    # Change k sits between runs k - 1 and k. Alternations such as 4,3,4,3,4
    # give overlapping flip-backs that share changes.
    return len({k for f in flips for k in (f["run"], f["run"] + 1)})


def counts(frames: list[pd.DataFrame], ids: list[np.ndarray]) -> dict:
    """Raw counts for one video and method. Add rates only after pooling."""
    seqs = sequences(frames, ids)
    per_track = [flip_backs(s) for s in seqs]
    flips = pd.DataFrame(
        [f for track in per_track for f in track],
        columns=["kind", "outer", "length", "run"],
    )
    linkable = sum(len(f) for f in frames[:-1])
    # A vertex is linked if its track continues in the next frame.
    linked = sum(np.isin(a, b).sum() for a, b in zip(ids, ids[1:]))
    three = flips.kind == "3_4"
    out = {
        "frames": len(frames),
        "vertex_frames": sum(len(s) for s in seqs),
        "high_frames": sum(b != "3" for s in seqs for b in s),
        "tracks": len(seqs),
        "linkable": linkable,
        "linked": int(linked),
        "changes": sum(x != y for s in seqs for x, y in zip(s, s[1:])),
        "flip_changes": sum(flip_changes(track) for track in per_track),
        "flipbacks": len(flips),
    }
    for kind in ("3_4", "4_5+", "3_5+"):
        out[f"fb_{kind}"] = int((flips.kind == kind).sum())
    for length in range(1, MAX_FLIP + 1):
        out[f"fb_len{length}"] = int((flips.length == length).sum())
    out["high_blip"] = int((three & (flips.outer == "4")).sum())  # 4,3,4
    out["low_blip"] = int((three & (flips.outer == "3")).sum())  # 3,4,3
    return out


def rates(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios of summed counts, so pooled rows weight vertices, not videos."""
    out = df.copy()
    out["linked_fraction"] = out.linked / out.linkable
    out["mean_track_length"] = out.vertex_frames / out.tracks
    out["flipbacks_per_100_high"] = 100 * out.flipbacks / out.high_frames
    out["flip_change_share"] = out.flip_changes / out.changes
    return out
