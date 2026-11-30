"""Generate a synthetic pitch clip and tracked detections for the CPU demo.

Six players (three per team) move across a drawn pitch. Three of them leave the frame
(occlusion / camera cut) and come back under a new tracker ID, which is the situation
re-identification has to repair. Each player has a slightly different appearance
(shorts, socks, skin and hair tone) so that appearance features can tell teammates apart.

The ground truth (which track IDs belong to the same person) is written to
`ground_truth.json` so results can be scored.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, N_FRAMES = 640, 360, 24, 192
PITCH = (20, 20, 620, 340)  # x1, y1, x2, y2 of the drawn touchlines

# BGR colours
KITS = {"team_a": (40, 50, 215), "team_b": (215, 120, 40)}

# person, team, base path (x0, y0) -> (x1, y1), wobble, shorts, socks, skin, hair, segments
# segments: list of (track_id, first_frame, last_frame); missing frames = the player is not detected.
PLAYERS = [
    ("A1", "team_a", (90, 110), (400, 150), 10, (240, 240, 240), (240, 240, 240), (112, 168, 203), (20, 20, 20),
     [(1, 0, 70), (11, 96, N_FRAMES - 1)]),
    ("A2", "team_a", (130, 250), (330, 210), 14, (25, 25, 25), (25, 25, 25), (70, 110, 150), (15, 30, 60),
     [(2, 0, N_FRAMES - 1)]),
    ("A3", "team_a", (240, 170), (520, 260), 8, (40, 50, 215), (230, 230, 230), (150, 190, 225), (40, 70, 120),
     [(3, 0, 110), (13, 134, N_FRAMES - 1)]),
    ("B1", "team_b", (560, 120), (250, 100), 12, (255, 255, 255), (215, 120, 40), (112, 168, 203), (20, 20, 20),
     [(4, 0, N_FRAMES - 1)]),
    ("B2", "team_b", (500, 270), (200, 280), 9, (30, 30, 30), (30, 30, 30), (80, 120, 160), (10, 10, 10),
     [(5, 0, 60), (15, 88, N_FRAMES - 1)]),
    ("B3", "team_b", (430, 190), (150, 160), 11, (215, 120, 40), (255, 255, 255), (150, 190, 225), (60, 110, 170),
     [(6, 0, N_FRAMES - 1)]),
]


def draw_pitch() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    for i in range(0, W, 64):  # mowing stripes
        img[:, i:i + 32] = (40, 118, 46)
        img[:, i + 32:i + 64] = (46, 128, 52)
    x1, y1, x2, y2 = PITCH
    line = (215, 230, 215)
    cv2.rectangle(img, (x1, y1), (x2, y2), line, 2)
    cv2.line(img, ((x1 + x2) // 2, y1), ((x1 + x2) // 2, y2), line, 2)
    cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), 46, line, 2)
    cv2.rectangle(img, (x1, 110), (x1 + 70, 250), line, 2)
    cv2.rectangle(img, (x2 - 70, 110), (x2, 250), line, 2)
    return img


def position(p, frame):
    (x0, y0), (x1, y1), wobble = p[2], p[3], p[4]
    t = frame / (N_FRAMES - 1)
    x = x0 + (x1 - x0) * t + wobble * math.sin(frame / 9 + x0)
    y = y0 + (y1 - y0) * t + wobble * 0.6 * math.cos(frame / 11 + y0)
    return int(round(x)), int(round(y))


def draw_player(img, x, y, team, shorts, socks, skin, hair, frame):
    kit = KITS[team]
    stride = int(4 * math.sin(frame / 3))
    cv2.line(img, (x - 6, y + 46), (x - 7 - stride, y + 62), socks, 5)  # legs / socks
    cv2.line(img, (x + 6, y + 46), (x + 7 + stride, y + 62), socks, 5)
    cv2.rectangle(img, (x - 12, y + 38), (x + 12, y + 48), shorts, -1)
    cv2.rectangle(img, (x - 13, y + 15), (x + 13, y + 40), kit, -1)  # shirt
    cv2.line(img, (x - 13, y + 18), (x - 18, y + 34), skin, 4)  # arms
    cv2.line(img, (x + 13, y + 18), (x + 18, y + 34), skin, 4)
    cv2.circle(img, (x, y + 7), 7, skin, -1)
    cv2.ellipse(img, (x, y + 3), (7, 4), 0, 180, 360, hair, -1)


def make_demo(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(output_dir / "pitch.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not video.isOpened():
        raise RuntimeError("OpenCV could not open an MP4 writer")
    truth = {p[0]: [seg[0] for seg in p[9]] for p in PLAYERS}
    try:
        with (output_dir / "tracks.jsonl").open("w", encoding="utf-8") as out:
            for frame in range(N_FRAMES):
                img = draw_pitch()
                # draw back-to-front so lower players overlap higher ones
                visible = []
                for p in PLAYERS:
                    seg = next((s for s in p[9] if s[1] <= frame <= s[2]), None)
                    if seg is None:
                        continue  # off camera / occluded: neither drawn nor detected
                    visible.append((position(p, frame), p, seg[0]))
                for (x, y), p, track_id in sorted(visible, key=lambda v: v[0][1]):
                    draw_player(img, x, y, p[1], *p[5:9], frame)
                    row = {
                        "frame": frame, "track_id": track_id, "cls_name": "player", "pitch_team": p[1],
                        # metres from the top-left corner flag of a 105 x 68 m pitch, measured at the feet
                        "pitch_x": round((x - PITCH[0]) / (PITCH[2] - PITCH[0]) * 105, 2),
                        "pitch_y": round((y + 62 - PITCH[1]) / (PITCH[3] - PITCH[1]) * 68, 2),
                        "speed_kmh": 16.0, "conf": 0.97,
                        "x1": x - 19, "y1": y - 2, "x2": x + 19, "y2": y + 64,
                    }
                    out.write(json.dumps(row) + "\n")
                video.write(img)
    finally:
        video.release()
    (output_dir / "ground_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo"))
    make_demo(parser.parse_args().output_dir)
