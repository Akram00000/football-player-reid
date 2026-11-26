"""Generate a synthetic pitch clip and tracked detections for the CPU demo."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def make_demo(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    size = (560, 320)
    video = cv2.VideoWriter(
        str(output_dir / "pitch.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24, size
    )
    if not video.isOpened():
        raise RuntimeError("OpenCV could not open an MP4 writer")

    try:
        with (output_dir / "tracks.jsonl").open("w", encoding="utf-8") as detections:
            for frame in range(120):
                image = np.full((size[1], size[0], 3), (44, 111, 43), dtype=np.uint8)
                cv2.rectangle(image, (16, 16), (544, 304), (200, 220, 200), 2)
                cv2.line(image, (280, 16), (280, 304), (200, 220, 200), 2)
                cv2.circle(image, (280, 160), 42, (200, 220, 200), 2)
                players = [
                    (1 if frame < 52 else 7, "team_a", 92 + frame, 102, (35, 65, 230)),
                    (2, "team_b", 416 - frame, 172, (235, 125, 45)),
                ]
                for track_id, team, x, y, color in players:
                    if team == "team_a" and 52 <= frame < 66:
                        continue
                    cv2.circle(image, (x, y + 8), 7, (112, 168, 203), -1)
                    cv2.rectangle(image, (x - 13, y + 16), (x + 13, y + 43), color, -1)
                    cv2.line(image, (x - 6, y + 42), (x - 7, y + 57), (27, 30, 35), 5)
                    cv2.line(image, (x + 6, y + 42), (x + 7, y + 57), (27, 30, 35), 5)
                    row = {
                        "frame": frame,
                        "track_id": track_id,
                        "cls_name": "player",
                        "pitch_team": team,
                        "pitch_x": (x - 280) / 5,
                        "pitch_y": (y + 61 - 160) / 4.25,
                        "speed_kmh": 17.28,
                        "conf": 0.98,
                        "x1": x - 15,
                        "y1": y,
                        "x2": x + 15,
                        "y2": y + 61,
                    }
                    detections.write(json.dumps(row) + "\n")
                video.write(image)
    finally:
        video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo"))
    make_demo(parser.parse_args().output_dir)
