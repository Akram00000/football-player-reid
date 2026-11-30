# Football Player Re-Identification

A computer vision pipeline that links fragmented player tracks in football broadcast footage. Trackers lose players when they leave the frame, get occluded or the camera cuts, and hand them a new ID when they come back. This pipeline extracts appearance features from the player crops and combines them with team, role and timing evidence to associate those fragments into long-lived identities.

It comes with a web interface: run the bundled demo or upload your own clip with tracked detections, then compare the input and re-identified videos side by side, inspect the identity timeline and the evidence behind each merge, and download the exports.

This repository is part of my football video analytics work. Camera calibration, detection, tracking and team separation are described in the [calibration](https://portfolio-main-akram00000s-projects.vercel.app/work/broadcast-calibration) and [tracking](https://portfolio-main-akram00000s-projects.vercel.app/work/football-video-engine) case studies, and the re-identification work in [its own case study](https://portfolio-main-akram00000s-projects.vercel.app/work/football-player-reid).

## Quick start

Python 3.10 or newer, CPU only, no model weights needed.

```sh
python -m pip install -r requirements.txt
python -m uvicorn webapp.app:app --port 8000
```

Open http://localhost:8000. The demo runs on first load (about 3 seconds) and is cached afterwards; shift-click **Run the demo** to run it again from scratch.

Or with Docker:

```sh
docker build -t player-reid .
docker run -p 8000:8000 player-reid
```

## The demo

`examples/make_demo.py` draws an 8-second clip with six players, three per team. Each player looks slightly different (shorts, socks, skin and hair tone). Three of them disappear for one to two seconds and come back under a new tracker ID, so the tracker hands the pipeline 9 IDs for 6 people.

The generator also writes the ground truth, so the interface scores the result: on the demo the pipeline links all three fragment pairs (#1 + #11, #3 + #13, #5 + #15) and keeps the other three players separate. That is 100% pairwise precision and recall.

The demo is controlled and synthetic, so treat it as a walkthrough of the workflow, not a benchmark. Real broadcast footage has look-alike teammates, motion blur and long occlusions; that is what the learned appearance backends and the conditioner stages below are for.

## How it works

1. Load tracked detections and build tracklets with appearance and spatial summaries.
2. Use team and role evidence to constrain which tracklets can describe the same person.
3. Associate compatible tracklets using graph matching, with re-ranking and conflict checks across time.
4. Render identity overlays and a pitch mini-map, and export frame-level assignments, shared groups and identity timelines.

The web interface uses HSV appearance histograms so it runs anywhere. The pipeline also supports learned appearance backends (DINOv2, OSNet and BFAP), which have their own model and runtime requirements.

## Input and output

The detections file is JSONL with one bounding box per line in video pixel coordinates. Each row needs a zero-based `frame`, a `track_id`, and `x1`, `y1`, `x2`, `y2`. Add `cls_name` and `pitch_team` when available. Pitch coordinates (`pitch_x`, `pitch_y`, in metres, either centred or from the corner flag) and a `speed_kmh` estimate help with short tracks and the sideline-staff filter. The interface links an example file, and the demo generator shows how one is built.

Each run writes:

| File | Content |
| --- | --- |
| `annotated.mp4` | the video with identity overlays and the pitch mini-map |
| `annotated_reid.jsonl` | every detection with its `reid_id`, team and role |
| `annotated_shared_reid_groups.csv` | which tracker IDs were linked into each identity |
| `annotated_reid_timeline_report.csv` | one row per identity, with the merge evidence |

## Command line

The interface runs the same command you can run yourself:

```sh
python examples/make_demo.py --output-dir demo
cd demo
python ../player_reid_pipeline.py --video pitch.mp4 --detections tracks.jsonl --output annotated.mp4 \
  --embedder histogram --no-squad --no-checkpoint --no-debug --no-probe --export-jsonl
```

Run `python player_reid_pipeline.py --help` for all options, including the learned embedders and optional roster assignment with your own squad lists.

## Tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

The tests run the demo through the real pipeline, check that every fragment is re-linked, exercise the upload path and its validation, and check the served videos and exports.

The public release ships with generated demo inputs only. Match footage, original detections, rosters, model weights and experimental runs are stored separately.
