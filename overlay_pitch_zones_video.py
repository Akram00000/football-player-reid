"""
Overlay a minimap with pitch zones and player dots on top of the source video.

This uses the same pitch-centering logic as the main pipeline and can read
pitch coords from projection CSVs (preferred) or from JSONL.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PITCH_HALF_LENGTH_M = 52.5
PITCH_HALF_WIDTH_M = 34.0
COORD_DETECT_SAMPLE = 20000

DEFAULT_GK_THRESHOLD_M = 37.0

ZONE_COLORS_BGR = {
    "top_left": (39, 48, 215),
    "top_center": (89, 141, 252),
    "top_right": (144, 205, 254),
    "mid_left": (219, 191, 145),
    "mid_center": (180, 117, 69),
    "mid_right": (209, 173, 116),
    "bottom_left": (80, 152, 26),
    "bottom_center": (99, 189, 102),
    "bottom_right": (106, 214, 166),
    "unknown": (160, 160, 160),
}


def _pf(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_pitch_x(pitch_x: Optional[float]) -> Optional[float]:
    if pitch_x is None:
        return None
    try:
        px = float(pitch_x)
    except (TypeError, ValueError):
        return None
    return max(-PITCH_HALF_LENGTH_M, min(PITCH_HALF_LENGTH_M, px))


def _clamp_pitch_y(pitch_y: Optional[float]) -> Optional[float]:
    if pitch_y is None:
        return None
    try:
        py = float(pitch_y)
    except (TypeError, ValueError):
        return None
    return max(-PITCH_HALF_WIDTH_M, min(PITCH_HALF_WIDTH_M, py))


def _pitch_zone(pitch_x: Optional[float], pitch_y: Optional[float], gk_threshold: float) -> Optional[str]:
    if pitch_x is None or pitch_y is None:
        return None
    px = _normalize_pitch_x(pitch_x)
    py = _clamp_pitch_y(pitch_y)
    if px is None or py is None:
        return None
    if px <= -gk_threshold:
        v_zone = "top"
    elif px >= gk_threshold:
        v_zone = "bottom"
    else:
        v_zone = "mid"
    if py < -PITCH_HALF_WIDTH_M / 3.0:
        h_zone = "left"
    elif py > PITCH_HALF_WIDTH_M / 3.0:
        h_zone = "right"
    else:
        h_zone = "center"
    return f"{v_zone}_{h_zone}"


def _pixel_zone(cx_norm: Optional[float], cy_norm: Optional[float]) -> Optional[str]:
    if cx_norm is None or cy_norm is None:
        return None
    h_zone = "left" if cx_norm < 0.33 else ("right" if cx_norm > 0.67 else "center")
    v_zone = "top" if cy_norm < 0.33 else ("bottom" if cy_norm > 0.67 else "mid")
    return f"{v_zone}_{h_zone}"


def _normalize_cx_cy(cx: Optional[float], cy: Optional[float], frame_w: int, frame_h: int) -> Tuple[Optional[float], Optional[float]]:
    if cx is None or cy is None:
        return None, None
    try:
        cx_f = float(cx)
        cy_f = float(cy)
    except (TypeError, ValueError):
        return None, None

    if 0.0 <= cx_f <= 1.5 and 0.0 <= cy_f <= 1.5:
        return cx_f, cy_f

    if frame_w > 0 and frame_h > 0:
        return cx_f / float(frame_w), cy_f / float(frame_h)

    return None, None


def detect_pitch_coord_system(jsonl_path: str, projection_dir: Optional[str]) -> Tuple[float, float, float, float]:
    xs: List[float] = []
    ys: List[float] = []

    if projection_dir and os.path.isdir(projection_dir):
        pattern = os.path.join(projection_dir, "segment_*.csv")
        for fpath in sorted(glob.glob(pattern))[:5]:
            try:
                with open(fpath, newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        px = _pf(row.get("Pitch_X"))
                        py = _pf(row.get("Pitch_Y"))
                        if px is not None:
                            xs.append(px)
                        if py is not None:
                            ys.append(py)
                        if len(xs) >= COORD_DETECT_SAMPLE:
                            break
            except Exception:
                pass
            if len(xs) >= COORD_DETECT_SAMPLE:
                break

    if len(xs) < COORD_DETECT_SAMPLE and jsonl_path and os.path.exists(jsonl_path):
        need = COORD_DETECT_SAMPLE - len(xs)
        try:
            with open(jsonl_path, encoding="utf-8") as f:
                for line in f:
                    if need <= 0:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    px = _pf(d.get("pitch_x"))
                    py = _pf(d.get("pitch_y"))
                    if px is not None:
                        xs.append(px)
                    if py is not None:
                        ys.append(py)
                    need -= 1
        except Exception:
            pass

    if not xs:
        return 0.0, 0.0, 0.0, 0.0

    med_x = float(median(xs))
    med_y = float(median(ys)) if ys else 0.0

    shift_x = PITCH_HALF_LENGTH_M if med_x > 10.0 else 0.0
    shift_y = PITCH_HALF_WIDTH_M if med_y > 5.0 else 0.0

    return shift_x, shift_y, med_x, med_y


def load_pitch_index(
    projection_dir: Optional[str],
    shift_x: float,
    shift_y: float,
    start_frame: Optional[int],
    end_frame: Optional[int],
) -> Dict[Tuple[int, int], Dict[str, Optional[float]]]:
    index: Dict[Tuple[int, int], Dict[str, Optional[float]]] = {}
    if not projection_dir or not os.path.isdir(projection_dir):
        return index

    pattern = os.path.join(projection_dir, "segment_*.csv")
    for fpath in sorted(glob.glob(pattern)):
        try:
            with open(fpath, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        frame = int(row.get("Frame"))
                        track_id = int(row.get("Track_ID"))
                    except (TypeError, ValueError):
                        continue
                    if start_frame is not None and frame < start_frame:
                        continue
                    if end_frame is not None and frame > end_frame:
                        continue
                    raw_x = _pf(row.get("Pitch_X"))
                    raw_y = _pf(row.get("Pitch_Y"))
                    pitch_x = (raw_x - shift_x) if raw_x is not None else None
                    pitch_y = (raw_y - shift_y) if raw_y is not None else None
                    index[(frame, track_id)] = {
                        "pitch_x": pitch_x,
                        "pitch_y": pitch_y,
                    }
        except Exception:
            pass

    return index


def load_detections(jsonl_path: str, start_frame: Optional[int], end_frame: Optional[int]) -> Dict[int, List[dict]]:
    by_frame: Dict[int, List[dict]] = defaultdict(list)
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue

            try:
                frame = int(d.get("frame"))
            except (TypeError, ValueError):
                continue

            if start_frame is not None and frame < start_frame:
                continue
            if end_frame is not None and frame > end_frame:
                continue

            if "cx" not in d:
                x1 = _pf(d.get("x1"))
                x2 = _pf(d.get("x2"))
                if x1 is not None and x2 is not None:
                    d["cx"] = (x1 + x2) / 2.0
            if "cy" not in d:
                y1 = _pf(d.get("y1"))
                y2 = _pf(d.get("y2"))
                if y1 is not None and y2 is not None:
                    d["cy"] = (y1 + y2) / 2.0

            by_frame[frame].append(d)
    return by_frame


def pitch_to_map(px: float, py: float, map_w: int, map_h: int) -> Tuple[int, int]:
    x = (px + PITCH_HALF_LENGTH_M) / (2.0 * PITCH_HALF_LENGTH_M)
    y = (py + PITCH_HALF_WIDTH_M) / (2.0 * PITCH_HALF_WIDTH_M)
    mx = int(max(0.0, min(1.0, x)) * (map_w - 1))
    my = int(max(0.0, min(1.0, y)) * (map_h - 1))
    return mx, my


def draw_minimap(
    dets: List[dict],
    pitch_index: Dict[Tuple[int, int], Dict[str, Optional[float]]],
    shift_x: float,
    shift_y: float,
    gk_threshold: float,
    map_w: int,
    map_h: int,
) -> Tuple[any, List[Tuple[int, int, Tuple[int, int, int]]]]:
    bg = (30, 60, 30)
    fg = (230, 230, 230)
    canvas = np.full((map_h, map_w, 3), bg, dtype=np.uint8)

    cv2.rectangle(canvas, (0, 0), (map_w - 1, map_h - 1), fg, 1)

    gk_left_x, _ = pitch_to_map(-gk_threshold, 0.0, map_w, map_h)
    gk_right_x, _ = pitch_to_map(gk_threshold, 0.0, map_w, map_h)
    cv2.line(canvas, (gk_left_x, 0), (gk_left_x, map_h - 1), (150, 150, 150), 1)
    cv2.line(canvas, (gk_right_x, 0), (gk_right_x, map_h - 1), (150, 150, 150), 1)

    y1 = pitch_to_map(0.0, -PITCH_HALF_WIDTH_M / 3.0, map_w, map_h)[1]
    y2 = pitch_to_map(0.0, PITCH_HALF_WIDTH_M / 3.0, map_w, map_h)[1]
    cv2.line(canvas, (0, y1), (map_w - 1, y1), (150, 150, 150), 1)
    cv2.line(canvas, (0, y2), (map_w - 1, y2), (150, 150, 150), 1)

    points: List[Tuple[int, int, Tuple[int, int, int]]] = []
    for d in dets:
        try:
            frame = int(d.get("frame"))
        except (TypeError, ValueError):
            continue
        try:
            track_id = int(d.get("track_id", -1))
        except (TypeError, ValueError):
            track_id = -1

        pitch_x = None
        pitch_y = None
        info = pitch_index.get((frame, track_id)) if pitch_index else None
        if info and (info.get("pitch_x") is not None or info.get("pitch_y") is not None):
            pitch_x = info.get("pitch_x")
            pitch_y = info.get("pitch_y")
        else:
            raw_px = _pf(d.get("pitch_x"))
            raw_py = _pf(d.get("pitch_y"))
            if raw_px is not None or raw_py is not None:
                pitch_x = (raw_px - shift_x) if raw_px is not None else None
                pitch_y = (raw_py - shift_y) if raw_py is not None else None

        if pitch_x is None or pitch_y is None:
            continue

        zone = _pitch_zone(pitch_x, pitch_y, gk_threshold) or "unknown"
        color = ZONE_COLORS_BGR.get(zone, ZONE_COLORS_BGR["unknown"])
        mx, my = pitch_to_map(pitch_x, pitch_y, map_w, map_h)
        points.append((mx, my, color))

    for mx, my, color in points:
        cv2.circle(canvas, (mx, my), 3, color, -1, lineType=cv2.LINE_AA)

    return canvas, points


def overlay_minimap(frame, minimap, position: str, margin: int = 12):
    fh, fw = frame.shape[:2]
    mh, mw = minimap.shape[:2]

    if position == "top_left":
        x0, y0 = margin, margin
    elif position == "top_right":
        x0, y0 = fw - mw - margin, margin
    elif position == "bottom_left":
        x0, y0 = margin, fh - mh - margin
    else:
        x0, y0 = fw - mw - margin, fh - mh - margin

    x0 = max(0, min(fw - mw, x0))
    y0 = max(0, min(fh - mh, y0))

    frame[y0:y0 + mh, x0:x0 + mw] = minimap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay pitch zones minimap on video")
    parser.add_argument("--video", required=True, help="Path to source video")
    parser.add_argument("--detections", required=True, help="Path to detections JSONL")
    parser.add_argument("--projection-dir", default="projection_output", help="Directory with segment_*.csv")
    parser.add_argument("--output", default="zone_overlay.mp4", help="Output video path")
    parser.add_argument("--start-frame", type=int, default=None, help="Start frame (inclusive)")
    parser.add_argument("--end-frame", type=int, default=None, help="End frame (inclusive)")
    parser.add_argument("--start-min", type=float, default=None, help="Start minute (requires --fps)")
    parser.add_argument("--duration-sec", type=float, default=None, help="Duration seconds (requires --fps)")
    parser.add_argument("--fps", type=float, default=None, help="FPS override for start/duration")
    parser.add_argument("--gk-threshold", type=float, default=DEFAULT_GK_THRESHOLD_M, help="GK threshold in meters")
    parser.add_argument("--map-width", type=int, default=360, help="Minimap width")
    parser.add_argument("--map-height", type=int, default=220, help="Minimap height")
    parser.add_argument(
        "--map-position",
        choices=["top_left", "top_right", "bottom_left", "bottom_right"],
        default="top_right",
        help="Minimap position on the video",
    )
    parser.add_argument("--draw-bboxes", action="store_true", help="Draw player boxes on video")
    parser.add_argument("--label-zones", action="store_true", help="Add zone label next to bbox")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    video_path = Path(args.video)
    detections_path = Path(args.detections)
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")
    if not detections_path.exists():
        raise SystemExit(f"Detections not found: {detections_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if args.fps is not None:
        fps = float(args.fps)
    if fps <= 0:
        fps = 25.0

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = args.start_frame
    end_frame = args.end_frame
    if (args.start_min is not None or args.duration_sec is not None) and start_frame is None:
        start_frame = int(round((args.start_min or 0.0) * 60.0 * fps))
        if args.duration_sec is not None:
            end_frame = start_frame + int(round(args.duration_sec * fps)) - 1

    shift_x, shift_y, med_x, med_y = detect_pitch_coord_system(
        str(detections_path), args.projection_dir
    )
    print("[overlay] coord detect:")
    print(f"  median_x={med_x:.2f} median_y={med_y:.2f}")
    print(f"  shift_x={-shift_x:.1f} shift_y={-shift_y:.1f}")

    pitch_index = load_pitch_index(args.projection_dir, shift_x, shift_y, start_frame, end_frame)
    if pitch_index:
        print(f"[overlay] projection index: {len(pitch_index):,} entries")
    else:
        print("[overlay] projection index: none")

    by_frame = load_detections(str(detections_path), start_frame, end_frame)
    if not by_frame:
        raise SystemExit("No detections found in the requested frame range")

    out_path = Path(args.output)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        raise SystemExit(f"Failed to create output video: {out_path}")

    if start_frame is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_idx = start_frame if start_frame is not None else int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    last_frame = end_frame if end_frame is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1

    while frame_idx <= last_frame:
        ret, frame = cap.read()
        if not ret:
            break

        dets = by_frame.get(frame_idx, [])

        minimap, _ = draw_minimap(
            dets,
            pitch_index,
            shift_x,
            shift_y,
            args.gk_threshold,
            args.map_width,
            args.map_height,
        )
        overlay_minimap(frame, minimap, args.map_position)

        if args.draw_bboxes:
            for d in dets:
                x1 = _pf(d.get("x1"))
                y1 = _pf(d.get("y1"))
                x2 = _pf(d.get("x2"))
                y2 = _pf(d.get("y2"))
                if None in (x1, y1, x2, y2):
                    continue
                x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)

                pitch_x = None
                pitch_y = None
                info = pitch_index.get((frame_idx, int(d.get("track_id", -1)))) if pitch_index else None
                if info and (info.get("pitch_x") is not None or info.get("pitch_y") is not None):
                    pitch_x = info.get("pitch_x")
                    pitch_y = info.get("pitch_y")
                else:
                    raw_px = _pf(d.get("pitch_x"))
                    raw_py = _pf(d.get("pitch_y"))
                    if raw_px is not None or raw_py is not None:
                        pitch_x = (raw_px - shift_x) if raw_px is not None else None
                        pitch_y = (raw_py - shift_y) if raw_py is not None else None

                zone = _pitch_zone(pitch_x, pitch_y, args.gk_threshold)
                if zone is None:
                    cx_n, cy_n = _normalize_cx_cy(d.get("cx"), d.get("cy"), frame_w, frame_h)
                    zone = _pixel_zone(cx_n, cy_n)

                color = ZONE_COLORS_BGR.get(zone or "unknown", ZONE_COLORS_BGR["unknown"])
                cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), color, 2)

                if args.label_zones and zone:
                    label = zone
                    cv2.putText(
                        frame,
                        label,
                        (x1i, max(15, y1i - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

        writer.write(frame)
        frame_idx += 1

    writer.release()
    cap.release()
    print(f"[overlay] saved {out_path}")


if __name__ == "__main__":
    main()
