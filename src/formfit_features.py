"""Repetition-level feature extraction shared by every notebook.

The same function turns a frame table (supplied MediaPipe angles or our own
YOLO26 angles) into one row per repetition, so the two pose sources are
compared on identical features. No label, participant or split information
enters the predictors.
"""

import numpy as np
import pandas as pd

from formfit_config import ANGLES

META = ["video", "participant", "label", "split"]
STATS = [
    "mean",
    "median",
    "std",
    "p5",
    "p95",
    "iqr",
    "robust_range",
    "median_abs_velocity",
]
FEATURES = [f"{angle}_{stat}" for angle in ANGLES for stat in STATS] + [
    "duration_s",
    "bottom_knee",
    "bottom_trunk",
]
RULE_FEATURES = ["bottom_knee", "bottom_trunk", "hip_angle_p5"]

# A clip is usable when at least 70% of its frame span has all three angles
# and it has at least ten such frames. Fixed before any test evaluation.
MIN_COVERAGE = 0.70
MIN_VALID = 10


def flag_angles(data):
    """Add exploratory quality flags to a frame table.

    range_anomaly: knee or hip below 20 deg, or trunk beyond 100 deg from
    vertical. jump_anomaly: any angle changing by more than 30 deg per
    elapsed frame. The flags are for inspection only; they are never used
    as model inputs.
    """
    d = data.sort_values(["video", "frame"]).copy()
    d["range_anomaly"] = (
        (d.knee_angle < 20) | (d.hip_angle < 20) | (d.trunk_angle > 100)
    )
    delta = d.groupby("video")[ANGLES].diff().abs()
    gap = d.groupby("video").frame.diff()
    rate = delta.div(gap.where(gap > 0), axis=0)
    d["jump_anomaly"] = rate.gt(30).any(axis=1)
    d["flagged"] = d.range_anomaly | d.jump_anomaly
    return d


def extract_features(data, default_fps=30.0):
    """Return one feature row per video.

    Statistics are computed on the frames that have all three angles; raw
    minimum and maximum are deliberately left out because single bad frames
    dominate them. Missing frames are never interpolated. The "bottom"
    features are the median knee and trunk angle over the frames whose
    smoothed hip angle is in the lowest 10% for that clip, which is the
    set-up / lock-off position in this dataset.
    """
    rows = []
    for video, g in data.groupby("video", sort=True):
        g = g.sort_values("frame").copy()
        fps = float(g.fps.iloc[0]) if "fps" in g else default_fps
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid frame rate: {video}")
        frames = g.frame.to_numpy(dtype=float)
        if len(frames) > 1 and not np.all(np.diff(frames) > 0):
            raise ValueError(f"Nonunique frame indices: {video}")
        span = int(frames[-1] - frames[0] + 1)
        values = g[ANGLES].to_numpy(dtype=float)
        good = np.isfinite(values).all(axis=1)
        g.loc[~good, ANGLES] = np.nan
        n = int(good.sum())
        coverage = n / span
        row = {key: g[key].iloc[0] for key in META}
        row.update(
            coverage=coverage,
            valid_frames=n,
            frame_span=span,
            eligible=(coverage >= MIN_COVERAGE and n >= MIN_VALID),
            duration_s=span / fps,
        )
        for col in ANGLES:
            a = g[col].to_numpy(float)
            v = a[np.isfinite(a)]
            if len(v):
                p5, p25, p75, p95 = np.percentile(v, [5, 25, 75, 95])
                dt = np.diff(frames) / fps
                ok = np.isfinite(a[1:]) & np.isfinite(a[:-1]) & (np.diff(frames) <= 3)
                vel = np.abs(np.diff(a)[ok] / dt[ok])
                stats = [
                    v.mean(),
                    np.median(v),
                    v.std(),
                    p5,
                    p95,
                    p75 - p25,
                    p95 - p5,
                    np.median(vel) if len(vel) else np.nan,
                ]
            else:
                stats = [np.nan] * len(STATS)
            row.update({f"{col}_{s}": x for s, x in zip(STATS, stats)})
        if n:
            # Centred rolling median over the observed frames; no gap filling.
            h = g.hip_angle.rolling(5, center=True, min_periods=1).median().where(good)
            bottom = good & h.le(h.quantile(0.10)).to_numpy()
            row["bottom_knee"] = g.loc[bottom, "knee_angle"].median()
            row["bottom_trunk"] = g.loc[bottom, "trunk_angle"].median()
        else:
            row["bottom_knee"] = row["bottom_trunk"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)
