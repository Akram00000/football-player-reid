"""Web interface for the re-identification pipeline.

Run from the repository root:
    python -m uvicorn webapp.app:app --port 8000
Then open http://localhost:8000. "Run the demo" generates the synthetic clip (if needed) and
runs the pipeline on it; "Upload" runs it on your own video + tracked detections (JSONL).
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("REID_RUNS_DIR", ROOT / "runs"))
STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_MB = int(os.environ.get("REID_MAX_UPLOAD_MB", "200"))
PIPELINE_ARGS = ["--embedder", "histogram", "--no-squad", "--no-checkpoint", "--no-debug", "--no-probe", "--export-jsonl"]

app = FastAPI(title="Football player re-identification")
_jobs: dict[str, dict] = {}
_lock = threading.Lock()


# ── pipeline ────────────────────────────────────────────────────────────────

def _to_webm(src: Path, dst: Path) -> None:
    """Re-encode to VP8/WebM so every browser can play it (OpenCV's MP4 output is mp4v, which browsers reject)."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out.write(frame)
    finally:
        cap.release()
        out.release()


def _run(run_id: str, run_dir: Path) -> None:
    job = _jobs[run_id]
    try:
        if job["kind"] == "demo" and not (run_dir / "tracks.jsonl").exists():
            job["stage"] = "Generating the synthetic clip"
            subprocess.run([sys.executable, str(ROOT / "examples" / "make_demo.py"), "--output-dir", str(run_dir)],
                           check=True, capture_output=True)
        job["stage"] = "Running re-identification"
        t0 = time.time()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run(
            [sys.executable, str(ROOT / "player_reid_pipeline.py"), "--video", "pitch.mp4",
             "--detections", "tracks.jsonl", "--output", "annotated.mp4", *PIPELINE_ARGS],
            cwd=run_dir, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        (run_dir / "pipeline.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        if proc.returncode != 0 or not (run_dir / "annotated.mp4").exists():
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-6:]
            raise RuntimeError("The pipeline failed:\n" + "\n".join(tail))
        job["runtime_s"] = round(time.time() - t0, 1)
        job["stage"] = "Encoding videos for the browser"
        _to_webm(run_dir / "pitch.mp4", run_dir / "original.webm")
        _to_webm(run_dir / "annotated.mp4", run_dir / "annotated.webm")
        job["result"] = summarise(run_dir)
        job["result"]["runtime_s"] = job["runtime_s"]
        (run_dir / "result.json").write_text(json.dumps(job["result"]), encoding="utf-8")
        job["status"] = "done"
    except Exception as exc:  # surfaced to the UI
        job["status"], job["error"] = "error", str(exc)


def summarise(run_dir: Path) -> dict:
    """Turn the pipeline exports into what the UI shows: tracks, identities, merges and accuracy."""
    rows = [json.loads(line) for line in (run_dir / "annotated_reid.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    cap = cv2.VideoCapture(str(run_dir / "pitch.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or (max((r["frame"] for r in rows), default=0) + 1)
    cap.release()

    tracks: dict[int, dict] = {}
    for r in rows:
        t = tracks.setdefault(int(r["track_id"]), {"track_id": int(r["track_id"]), "start": r["frame"], "end": r["frame"],
                                                    "n": 0, "reid_id": r.get("reid_id"), "team": r.get("team") or r.get("pitch_team")})
        t["start"], t["end"], t["n"] = min(t["start"], r["frame"]), max(t["end"], r["frame"]), t["n"] + 1
    identities: dict[int, list[int]] = defaultdict(list)
    for t in tracks.values():
        if t["reid_id"] is not None:
            identities[int(t["reid_id"])].append(t["track_id"])

    merges = []
    report = run_dir / "annotated_reid_timeline_report.csv"
    if report.exists():
        with report.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("merge_event"):
                    merges.append({"reid_id": int(row["reid_id"]), "tracks": row["active_tracklet_ids"], "team": row["team"],
                                   "evidence": row["merge_event"]})

    result = {
        "fps": fps, "n_frames": n_frames, "n_detections": len(rows),
        "tracks": sorted(tracks.values(), key=lambda t: (t["reid_id"] or 0, t["start"])),
        "identities": [{"reid_id": k, "tracks": sorted(v), "team": tracks[v[0]]["team"]} for k, v in sorted(identities.items())],
        "merges": merges,
    }
    truth_file = run_dir / "ground_truth.json"
    if truth_file.exists():
        result["accuracy"] = score(json.loads(truth_file.read_text(encoding="utf-8")), result["identities"])
    return result


def score(truth: dict[str, list[int]], identities: list[dict]) -> dict:
    """Pairwise precision/recall of 'these two track IDs are the same person'."""
    def pairs(groups):
        return {(a, b) for g in groups for i, a in enumerate(sorted(g)) for b in sorted(g)[i + 1:]}
    true_pairs, pred_pairs = pairs(truth.values()), pairs(i["tracks"] for i in identities)
    hit = len(true_pairs & pred_pairs)
    return {"players": len(truth), "true_links": len(true_pairs), "predicted_links": len(pred_pairs), "correct_links": hit,
            "precision": round(hit / len(pred_pairs), 3) if pred_pairs else 1.0,
            "recall": round(hit / len(true_pairs), 3) if true_pairs else 1.0}


def _start(kind: str, run_dir: Path, run_id: str) -> dict:
    with _lock:
        _jobs[run_id] = {"id": run_id, "kind": kind, "status": "running", "stage": "Queued"}
    threading.Thread(target=_run, args=(run_id, run_dir), daemon=True).start()
    return _jobs[run_id]


# ── routes ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.post("/api/runs/demo")
def run_demo(fresh: bool = False):
    run_dir = RUNS / "demo"
    job = _jobs.get("demo")
    if job and job["status"] == "running":
        return job
    if not fresh and (run_dir / "result.json").exists() and (run_dir / "annotated.webm").exists():
        _jobs["demo"] = {"id": "demo", "kind": "demo", "status": "done",
                         "result": json.loads((run_dir / "result.json").read_text(encoding="utf-8"))}
        return _jobs["demo"]
    if fresh and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return _start("demo", run_dir, "demo")


@app.post("/api/runs")
async def run_upload(video: UploadFile = File(...), detections: UploadFile = File(...)):
    run_id = uuid.uuid4().hex[:10]
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True)
    limit = MAX_UPLOAD_MB * 1024 * 1024
    for upload, name in ((video, "pitch.mp4"), (detections, "tracks.jsonl")):
        size = 0
        with (run_dir / name).open("wb") as f:
            while chunk := await upload.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    shutil.rmtree(run_dir, ignore_errors=True)
                    raise HTTPException(413, f"{upload.filename} is larger than {MAX_UPLOAD_MB} MB")
                f.write(chunk)
    try:  # validate the detections before spending time on the pipeline
        lines = [ln for ln in (run_dir / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        first = json.loads(lines[0])
        missing = {"frame", "track_id", "x1", "y1", "x2", "y2"} - first.keys()
        if missing:
            raise ValueError(f"missing fields {sorted(missing)}")
    except Exception as exc:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(400, f"The detections file is not valid JSONL: {exc}")
    cap = cv2.VideoCapture(str(run_dir / "pitch.mp4"))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(400, "OpenCV could not read the video")
    return _start("upload", run_dir, run_id)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    if run_id not in _jobs:
        raise HTTPException(404, "Unknown run")
    return _jobs[run_id]


@app.get("/api/runs/{run_id}/video/{which}")
def get_video(run_id: str, which: str):
    if which not in {"original", "annotated"} or not run_id.isalnum():
        raise HTTPException(404)
    path = RUNS / run_id / f"{which}.webm"
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="video/webm")


@app.get("/api/runs/{run_id}/file/{name}")
def get_export(run_id: str, name: str):
    allowed = {"annotated_reid.jsonl", "annotated_shared_reid_groups.csv", "annotated_reid_timeline_report.csv", "pipeline.log"}
    if name not in allowed or not run_id.isalnum() or not (RUNS / run_id / name).exists():
        raise HTTPException(404)
    return FileResponse(RUNS / run_id / name, filename=name)


@app.get("/api/sample/tracks.jsonl")
def sample_tracks():
    """The demo detections, as a format example for uploads."""
    path = RUNS / "demo" / "tracks.jsonl"
    if not path.exists():
        raise HTTPException(404, "Run the demo once first")
    return FileResponse(path, filename="tracks.jsonl")
