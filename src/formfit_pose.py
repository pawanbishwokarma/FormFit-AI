"""YOLO26 pose extraction, joint geometry and annotated video rendering.

Angle definitions follow the dataset's documented measurements so the two
sources can be compared frame by frame: knee = hip-knee-ankle interior angle,
hip = shoulder-hip-knee interior angle, trunk = angle between the hip-to-
shoulder segment and the image vertical. One anatomical side is chosen per
clip from landmark confidence; the unsigned angles are the same for a lifter
facing left or right.
"""

import logging
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from formfit_config import ANGLES

# COCO keypoint indices: shoulder, hip, knee, ankle for each side.
SIDES = {"left": (5, 11, 13, 15), "right": (6, 12, 14, 16)}
KPT_COLUMNS = [f"kp{i}_{v}" for i in range(17) for v in ("x", "y", "conf")]
KEYPOINT_MIN = 0.35


def quiet_ultralytics():
    """Hide the repeated 'half is deprecated' notice.

    The cached features were produced with half precision, and the cache id
    includes that setting, so the argument is kept and only the log line is
    filtered. Nothing about inference changes.
    """
    logger = logging.getLogger("ultralytics")

    class _Filter(logging.Filter):
        def filter(self, record):
            return "'half' is deprecated" not in record.getMessage()

    logger.addFilter(_Filter())


def interior_angle(a, b, c):
    """Interior angle ABC in degrees from pixel-space vectors."""
    u, v = np.asarray(a, float) - b, np.asarray(c, float) - b
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    if not np.isfinite(denom) or denom < 1e-8:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / denom, -1, 1))))


def inclination(hip, shoulder):
    """Angle between the hip-to-shoulder vector and the image upward vertical."""
    return interior_angle(np.asarray(hip) + [0, -1], hip, shoulder)


def calculate_angles(points, side, min_conf=KEYPOINT_MIN):
    """Knee, hip and trunk angles for one frame, or NaNs if any landmark is weak."""
    s, h, k, a = points[list(SIDES[side])]
    if not np.isfinite([s, h, k, a]).all() or min(s[2], h[2], k[2], a[2]) < min_conf:
        return [np.nan] * 3
    return [
        interior_angle(h[:2], k[:2], a[:2]),
        interior_angle(s[:2], h[:2], k[:2]),
        inclination(h[:2], s[:2]),
    ]


def bbox_iou(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    inter = np.prod(np.maximum(hi - lo, 0))

    def area(x):
        return np.prod(np.maximum(x[2:] - x[:2], 0))

    return inter / max(area(a) + area(b) - inter, 1e-9)


def select_person(result, previous):
    """Single-lifter assumption: largest detection first, then box overlap."""
    empty = np.full((17, 3), np.nan)
    if result.boxes is None or result.keypoints is None or not len(result.boxes):
        return empty, None
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    pts = result.keypoints.data.detach().cpu().numpy()
    if pts.ndim != 3 or pts.shape[1:] != (17, 3) or len(pts) != len(boxes):
        raise ValueError("Expected COCO 17 keypoints with confidence")
    areas = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    idx = int(np.argmax(areas))
    if previous is not None:
        overlap = np.array([bbox_iou(b, previous) for b in boxes])
        if overlap.max() >= 0.15:
            idx = int(np.argmax(overlap))
    return pts[idx], boxes[idx]


def choose_side(points_stack):
    """Pick the side with the most frames above the confidence floor."""
    scores = {}
    for side, idx in SIDES.items():
        c = points_stack[:, list(idx), 2]
        weakest = np.min(np.nan_to_num(c, nan=0), axis=1)
        scores[side] = (
            float(np.mean(weakest >= KEYPOINT_MIN)),
            float(np.mean(weakest)),
        )
    return max(scores, key=scores.get)


def extract_video(path, model, device=0, batch_size=8, imgsz=640):
    """Run pose estimation on every frame of one clip.

    Returns a frame table (17 keypoints + three angles, NaN where the pose
    is missing) and a summary dict with decode and timing information.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot decode {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")
    rows, previous, missed = [], None, 0
    start = time.perf_counter()
    try:
        while True:
            batch = []
            for _ in range(batch_size):
                ok, frame = cap.read()
                if not ok:
                    break
                batch.append(frame)
            if not batch:
                break
            results = model.predict(
                batch,
                device=device,
                imgsz=imgsz,
                conf=0.25,
                verbose=False,
                half=(device != "cpu"),
            )
            assert len(results) == len(batch)
            for r in results:
                p, b = select_person(r, previous)
                if b is None:
                    missed += 1
                    if missed > 10:
                        previous = None
                else:
                    previous, missed = b, 0
                rows.append(p)
    finally:
        cap.release()
    if not rows:
        raise ValueError("No decoded frames")
    p = np.stack(rows)
    side = choose_side(p)
    angles = np.array([calculate_angles(x, side) for x in p])
    d = pd.DataFrame(p.reshape(len(p), -1), columns=KPT_COLUMNS)
    d.insert(0, "frame", np.arange(1, len(p) + 1))
    d["fps"] = fps
    d["side"] = side
    d[ANGLES] = angles
    elapsed = time.perf_counter() - start
    summary = dict(
        decoded_frames=len(p),
        header_frames=expected,
        fps=fps,
        side=side,
        valid_frames=int(np.isfinite(angles).all(axis=1).sum()),
        elapsed_s=elapsed,
        processing_fps=len(p) / max(elapsed, 1e-9),
    )
    return d, summary


def render_video(path, pose, out_path, prediction="Pose visualization"):
    """Draw the cached landmarks and angles onto the original clip."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w, h = int(cap.get(3)), int(cap.get(4))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    if not writer.isOpened():
        cap.release()
        raise OSError("Video writer unavailable")
    by_frame = pose.set_index("frame")
    count = 0
    colour = (0, 220, 180)
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            count += 1
            lines = [str(prediction), "Dataset-pattern assessment, not a safety rating"]
            if count in by_frame.index:
                r = by_frame.loc[count]
                pts = r[KPT_COLUMNS].to_numpy(float).reshape(17, 3)
                idx = SIDES[r["side"]]
                for i in idx:
                    x, y, c = pts[i]
                    if np.isfinite([x, y, c]).all() and c >= KEYPOINT_MIN:
                        cv2.circle(im, (int(x), int(y)), 7, colour, -1)
                for i, j in zip(idx[:-1], idx[1:]):
                    a, b = pts[i], pts[j]
                    if np.isfinite([a, b]).all() and min(a[2], b[2]) >= KEYPOINT_MIN:
                        cv2.line(
                            im,
                            tuple(a[:2].astype(int)),
                            tuple(b[:2].astype(int)),
                            colour,
                            4,
                        )
                lines.append(
                    " | ".join(
                        (
                            f"{name.split('_')[0]} {r[name]:.1f} deg"
                            if pd.notna(r[name])
                            else f"{name.split('_')[0]} unavailable"
                        )
                        for name in ANGLES
                    )
                )
            else:
                lines.append("Pose unavailable")
            font = max(0.5, min(1.0, w / 1600))
            step = int(36 * font + 8)
            cv2.rectangle(im, (0, 0), (w, step * len(lines) + 12), (25, 25, 25), -1)
            for i, line in enumerate(lines):
                cv2.putText(
                    im,
                    line,
                    (12, step * (i + 1)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            writer.write(im)
    finally:
        cap.release()
        writer.release()
    if not count:
        raise ValueError("No rendered frames")
    return out_path
