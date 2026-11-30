# Football Player Re-Identification

## Demo

Replay hand-labelled identities on a real broadcast clip and compare a naive tracker with re-identification. This repository is part of my football video analytics work; camera calibration, detection, tracking and team separation are described in the [calibration](https://portfolio-main-akram00000s-projects.vercel.app/work/broadcast-calibration) and [tracking](https://portfolio-main-akram00000s-projects.vercel.app/work/football-video-engine) case studies.

[Open the case study and interactive demo](https://portfolio-main-akram00000s-projects.vercel.app/work/football-player-reid)

A computer vision pipeline that links fragmented player tracks in football broadcast footage. It takes a video and tracked detections, extracts appearance features from the corresponding crops, and uses team, role and temporal evidence to associate tracklets into longer-lived identities.

## How it works

1. Load tracked detections and build tracklets with appearance and spatial summaries.
2. Use team and role evidence to constrain which tracklets can describe the same person.
3. Associate compatible tracklets using graph matching. Check for conflicting assignments across time.
4. Render player identity overlays and export frame-level assignments, shared groups and identity timelines.

The repository contains the core research pipeline and a CPU demo. The demo uses HSV appearance histograms and synthetic tracking data. It runs without model weights. The pipeline also has optional learned appearance backends, including DINOv2, OSNet and BFAP, which have separate model and runtime requirements. The demo shows the workflow on controlled inputs. Its result is specific to the synthetic clip.

## Run the demo

Install the CPU demo requirements with Python 3.10 or newer.

```sh
python -m pip install -r requirements.txt
python examples/make_demo.py
cd demo
python ../player_reid_pipeline.py --video pitch.mp4 --detections tracks.jsonl --output annotated.mp4 --embedder histogram --no-squad --no-checkpoint --no-debug --no-probe --export-jsonl
```

Open `demo/annotated.mp4` to see the overlays. The clip has two synthetic players and three input track IDs. The pipeline merges IDs `1` and `7`, which belong to the same player before and after a gap. ID `2` remains separate. The corresponding assignments appear in `demo/annotated_reid.jsonl` and `demo/annotated_shared_reid_groups.csv`.

## Input and output

The input JSONL has one bounding box per line in video pixel coordinates. Each row supplies a zero-based `frame`, `track_id`, `x1`, `y1`, `x2` and `y2`. Provide `cls_name` and `pitch_team` when available. For short tracks, valid pitch coordinates or a `speed_kmh` estimate help the pipeline retain on-pitch players during the sideline-staff filter. See [the demo generator](examples/make_demo.py) for an example.

Supply tracked detections from an upstream tracker. For optional roster assignment, use the CLI's squad arguments to supply your own rosters. Run `python player_reid_pipeline.py --help` for the full set of options.

The public release ships with generated demo inputs only. Match footage, original detections, match rosters, model weights and experimental runs are stored separately.
