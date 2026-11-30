"""
player_reid_pipeline.py  — v12.2-refactored
============================================
Football Player Re-Identification Pipeline.

This file is the SLIM main orchestrator.  All heavy logic lives in
the secondary modules listed below — paste one of them if Claude asks.

┌─────────────────────────────────────────────────────────────────────┐
│  MODULE MAP                                                          │
│  pipeline_tracklet.py     Tracklet class, GK confidence, role       │
│                           finalisation, zoom-handoff, intra-split   │
│  pipeline_gallery.py      Embedders, gallery extraction, pitch       │
│                           coord detection, body-part features       │
│  pipeline_reliability.py  Tracklet quality, merge confidence,       │
│                           cluster confidence, density penalty       │
│  pipeline_matching.py     Pair scoring, graph matching,             │
│                           agglomerative pass, re-ranking, absorb    │
│  pipeline_validation.py   Collision fix, timeline check,            │
│                           overcrowding, role recalibration          │
│  pipeline_score_utils.py  cosine, bank_sim, team/position/dim score │
│  pipeline_export_utils.py write_csv, export_jsonl, shared groups    │
│  pipeline_render_utils.py TEAM_COLORS, pick_color, draw_box         │
└─────────────────────────────────────────────────────────────────────┘

Architecture
------------
  [COORD DETECT]  scan JSONL for median pitch_x → decide shift
       ↓
  [LOAD DETECTIONS + INJECT COORDS]
       ↓
  [GALLERY]  Embedder + body-part features
       ↓
  [ZOOM-AWARE INTRA-SPLIT]  (no GK role inheritance)
       ↓
  [IDENTITY GRAPH CONDITIONER]
       ↓
  [GRAPH MATCH → AGGLOM → RERANK → ABSORB]
       ↓
  [VALIDATE + ROLE RE-CALIBRATION]
       ↓
  [SQUAD REGISTRY / ASSIGNMENT]
       ↓
  [RENDER + EXPORT]
"""

import argparse
import hashlib
import importlib
import json
import math
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import cv2
import numpy as np

# ── External project deps ─────────────────────────────────────────────────────
from overlay_pitch_zones_video import draw_minimap, overlay_minimap
from identity_conditioner import (
    collect_jersey_histograms,
    run_identity_conditioner,
)
from body_part_features import (
    extract_body_part_features,
    extract_body_part_crops,
    attempt_jersey_number_hint,
    BODY_FEAT_DIM,
    ZONES,
    set_body_crop_min_variance,
)
from gk_diagnostics import (
    color_override_penalty,
    cross_segment_drift,
    dominant_color_stability,
    fusion_attribution,
    gk_failure_replay,
    identity_persistence_score,
    patch_jersey_descriptor,
    patch_jersey_similarity,
    tracklet_info_quality,
    write_dominant_color_csv,
    write_drift_analysis_csv,
    write_info_quality_csv,
    GKPrototypeBank,
)
from reid_squad_data import JS_KABYLIE_SQUAD, OLYMPIQUE_AKBOU_SQUAD, POSITION_ZONES
from reid_checkpoint import Checkpoint
from reid_squad_registry import SquadRegistry
from reid_debug_logger import DebugLogger

# ── Utility modules (see MODULE MAP above) ────────────────────────────────────
from pipeline_score_utils import (
    cosine,
    cosine_np,
    bank_sim,
    dominant_team_fraction as _dominant_team_frac_psu,
    team_score as _team_score_psu,
    position_score,
    dimension_score,
    group_position_ok,
    groups_overlap,
    box_iou,
    det_area,
)
from pipeline_export_utils import (
    write_csv,
    export_jsonl as _export_jsonl_ext,
    export_shared_reid_groups as _export_shared_reid_groups_ext,
    export_body_part_samples as _export_body_part_samples_ext,
    export_reid_timeline_report as _export_reid_timeline_report_ext,
)
from pipeline_render_utils import (
    TEAM_COLORS,
    ROLE_MARKER,
    pick_color,
    draw_box as _draw_box_ext,
)

# ── Backward-compat aliases used by DebugLogger ───────────────────────────────
_cosine_np = cosine_np
_write_csv = write_csv

def _is_zoom_fragment(t):
    """Backward-compat: delegates to pipeline_tracklet._is_zoom_fragment."""
    from pipeline_tracklet import _is_zoom_fragment as _izf
    return _izf(t)

def _pitch_team_vote_counts(t):
    """Backward-compat: delegates to pipeline_tracklet._pitch_team_vote_counts."""
    from pipeline_tracklet import _pitch_team_vote_counts as _ptvc
    return _ptvc(t)

def _team_vote_from_dets(t):
    """Backward-compat: delegates to pipeline_tracklet._team_vote_from_dets."""
    from pipeline_tracklet import _team_vote_from_dets as _tvfd
    return _tvfd(t)

def _normalize_pitch_x(px):
    """Backward-compat: delegates to pipeline_tracklet._normalize_pitch_x."""
    from pipeline_tracklet import _normalize_pitch_x as _npx
    return _npx(px)

def _pf(val):
    """Backward-compat: delegates to pipeline_tracklet._pf."""
    from pipeline_tracklet import _pf as _pf_fn
    return _pf_fn(val)

def pair_score(tA, tB, fps, return_details=False):
    """Backward-compat: delegates to pipeline_matching.pair_score."""
    from pipeline_matching import pair_score as _ps
    return _ps(tA, tB, fps, return_details=return_details)

def _groups_overlap(ga, gb):
    """Backward-compat: delegates to pipeline_exclusions._groups_overlap."""
    from pipeline_exclusions import _groups_overlap as _go
    return _go(ga, gb)

def _group_position_ok(ga, gb, fps):
    """Backward-compat: delegates to pipeline_exclusions._group_position_ok."""
    from pipeline_exclusions import _group_position_ok as _gpo
    return _gpo(ga, gb, fps)

# ── Optional heavy deps ───────────────────────────────────────────────────────
TORCHREID_AVAILABLE = False
DINO_AVAILABLE      = False
try:
    import torch, torchreid
    from torchreid.utils import FeatureExtractor
    TORCHREID_AVAILABLE = True
    print("[ok] torchreid imported")
except Exception:
    print("[warn] torchreid not available")
try:
    import torch
    from transformers import AutoProcessor, AutoModel
    DINO_AVAILABLE = True
    print("[ok] transformers / DINOv2 available")
except Exception:
    pass


# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

PITCH_HALF_LENGTH_M = 52.5
PITCH_WIDTH_M       = 68.0
PITCH_HALF_WIDTH_M  = 34.0
_COORD_DETECT_SAMPLE = 20_000

POSITION_MAX_PER_TEAM: Dict[str, int] = {
    "GK": 1, "CB": 4, "RB": 2, "LB": 2, "DM": 3, "CM": 3,
    "AM": 2, "RW": 3, "LW": 3, "ST": 3, "Unknown": 99,
}

TEAM_A  = 'team_a'
TEAM_B  = 'team_b'
REFEREE = 'referee'
UNKNOWN = 'unknown'

CLS_NAME_ROLE = {
    'goalkeeper': 'goalkeeper',
    'referee':    'referee',
    'player':     'player',
}


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════

class Config:
    CROP_W, CROP_H           = 128, 256
    MIN_CROP_SIDE            = 20
    EMBEDDER_BATCH_SIZE      = 32
    EMA_ALPHA                = 0.08
    GALLERY_FRAME_STRIDE     = 3
    MIN_STRIDE1_FRAMES       = 30
    MIN_TRACKLET_FRAMES      = 10
    OSNET_MODEL              = 'osnet_x1_0'
    OSNET_WEIGHTS            = None
    GALLERY_MAXSIZE          = 80
    GALLERY_BANK_STRIDE      = 2
    N_TEAMS                  = 2
    ZOOM_AREA_RATIO_THRESH   = 4.0
    ZOOM_GAP_FRAMES          = 30
    ZOOM_MIN_AREA_PIXELS     = 400
    ZOOM_HANDOFF_MAX_GAP     = 45
    ZOOM_HANDOFF_MIN_SIM     = 0.42
    ZOOM_FRAGMENT_MIN_BBOX_H = 0.28
    INTRA_SPLIT_THRESHOLD    = 0.60
    INTRA_SPLIT_MIN_FRAMES   = 15
    INTRA_SPLIT_MIN_BANK     = 5
    INTRA_SPLIT_WINDOW       = 8
    INTRA_SPLIT_MEDIAN_K     = 3
    INTRA_MAX_DRIFT_PER_S    = 0.12
    INTRA_MAX_DRIFT_M_PER_S  = 12.0
    # ── FIX: merge floor guard (Task 3) ───────────────────────────────────
    ENABLE_MERGE_FLOOR_GUARD = True
    MERGE_GUARD_UPPER_BOUND  = 0.55   # old MERGE_THRESHOLD — pairs in [0.48, 0.55) need extra signals
    AGGLOM_GUARD_UPPER_BOUND = 0.65   # old AGGLOM_THRESHOLD — pairs in [0.55, 0.65) need extra signals
    MERGE_GUARD_TORSO_MIN    = 0.55   # min torso_color_hist HISTCMP_CORREL for guarded merges
    MERGE_GUARD_POSITION_MIN = 0.25   # min position_score for guarded merges
    MERGE_THRESHOLD          = 0.48   # was 0.55 — guarded by torso+position+team signals
    MAX_REID_GAP_FRAMES      = 2700
    TEMPORAL_DECAY_PER_S     = 0.97
    GTA_BLOCK_SIZE           = 500
    W_EMBEDDING              = 0.60
    W_TEAM                   = 0.25
    W_POSITION               = 0.10
    W_DIMENSION              = 0.05
    # ── BFAP (trained soccer ReID model) ──────────────────────────────────
    # BFAP_CHECKPOINT: path to bfap_last.pt.  Set automatically from
    # --bfap-checkpoint; defaults to ./bfap_last.pt if the file exists.
    BFAP_CHECKPOINT          = None        # resolved at startup in main()
    # BFAP_POSE: 'auto' (try MoveNet Thunder), 'none' (appearance-only).
    BFAP_POSE                = 'auto'
    # BFAP_W_EMBEDDING: W_EMBEDDING override used when --embedder bfap is
    # chosen.  Higher than the OSNet default (0.60) because the BFAP model
    # was explicitly trained for soccer ReID and produces better-calibrated
    # cosine similarities.
    BFAP_W_EMBEDDING         = 0.75
    # BFAP_EMBEDDER_BATCH_SIZE: crops per GPU batch for BFAP+MoveNet.
    # Larger than the generic 32 because ResNet-50 is efficient at larger
    # batches; 64 fills a 6-8 GB GPU well.  Reduce if you hit OOM.
    BFAP_EMBEDDER_BATCH_SIZE = 64
    # ── Embedding similarity calibration (Task C) ─────────────────────────
    # When set to (alpha, beta), every embedding cosine similarity s is
    # transformed as:  s' = clip(alpha * s + beta, -1.0, 1.0).
    # Default None = no calibration (identity; OSNet unaffected).
    # For BFAP, main() sets (1.7, -0.22) which maps BFAP different~0.31→0.30
    # and BFAP same~0.60→0.80, placing it in OSNet's operating range so all
    # existing thresholds work unchanged.
    EMB_SIM_CALIBRATION      = None   # type: Optional[Tuple[float, float]]
    USE_PITCH                = True
    GK_PITCH_X_THRESHOLD     = 42.0
    # ── FIX: position drift penalty fix (Task 1) ──────────────────────────
    ENABLE_POSITION_DRIFT_FIX    = True
    POSITION_MAX_DRIFT_PER_S    = 0.12
    POSITION_MAX_DRIFT_M_PER_S  = 7      # was 3 — normal running 20-77m over 10s gap
    POSITION_MAX_DRIFT_CAP_M    = 70.0   # was 20 — cap scales with gap: min(gap_s*7, 80)
    POSITION_WAIVER_EMB_SIM     = 0.62   # waive position penalty when emb_sim >= this AND same-team
    POSITION_VETO_GAP_FRAMES    = 450
    POSITION_VETO_MAX_SCORE     = 0.02
    POSITION_VETO_MIN_GAP_FRAMES = 30
    POSITION_VETO_SOFT_PENALTY  = 0.10
    PHYSICS_VETO_MAX_SPEED_M_S  = 35.0
    PHYSICS_VETO_ENABLED        = True
    RERANK_ENABLED           = True
    RERANK_K                 = 5
    RERANK_LAMBDA            = 0.25
    RERANK_MAX_GROUPS        = 600
    SHORT_ABSORB_FRAMES      = 20
    SHORT_ABSORB_THRESH      = 0.70
    SMOOTH_WINDOW_FRAMES     = 15
    SMOOTH_ENABLED           = True
    AGGLOM_THRESHOLD         = 0.55   # was 0.65 — guarded by team+position checks
    AGGLOM_MAX_PASSES        = 3
    IOU_EXCLUSION_THRESHOLD  = 0.05
    MAX_PLAYERS_PER_TEAM     = 11
    OVERCROWD_WINDOW_FRAMES  = 300
    BOX_THICKNESS            = 2
    FONT_SCALE               = 0.55
    FONT_THICKNESS           = 2
    LABEL_BG_ALPHA           = 0.6
    ZONE_MINIMAP_ENABLED     = True
    ZONE_MINIMAP_WIDTH       = 360
    ZONE_MINIMAP_HEIGHT      = 220
    ZONE_MINIMAP_POSITION    = 'top_right'
    ZONE_MINIMAP_MARGIN      = 12
    PROBE_FRAMES             = 500
    RENDER_LOG_INTERVAL_S    = 20.0
    RENDER_SHOW_POSITION     = True   # draw pitch_x/pitch_y below each reid label
    # ── Task 1b: render-time GK source of truth ────────────────────────────
    # The [GK] marker / GK label in render_video must come ONLY from the
    # squad-assigned goalkeeper (assignments[rid]['position']=='GK'), never
    # from the noisy per-tracklet trk.role=='goalkeeper' flag.  This flag
    # exists for completeness / quick disable; it should normally stay True.
    RENDER_GK_FROM_ASSIGNMENT_ONLY = True
    # ── Task 2: dynamic tactical position (derived from live pitch coords) ──
    # Maps a detection's CURRENT (pitch_x, pitch_y) to one of
    # {GK, RB, CB, LB, DM, CM, AM, RW, LW, ST} every frame, instead of using
    # the static roster position.  Thirds are measured along attack-relative
    # rel_x (own goal = -52.5 ... opp goal = +52.5); lanes along
    # attack-relative rel_y (half-width 34).
    RENDER_DYNAMIC_POSITION_ENABLED = True
    RENDER_POS_FLIP_LR           = False  # flip left/right lane assignment if it looks mirrored
    RENDER_POS_DEF_THIRD_X       = 17.5   # rel_x < -this  → defensive third
    RENDER_POS_ATT_THIRD_X       = 17.5   # rel_x >= +this → attacking third
    RENDER_POS_LANE_HALF_WIDTH   = 11.0   # |rel_y| <= this → central lane
    RENDER_POS_DM_X               = -5.0  # central midfield: rel_x < this → DM
    RENDER_POS_AM_X               = 8.0   # central midfield: rel_x >= this → AM
    RENDER_POS_SMOOTH_WINDOW     = 20     # rolling majority-vote window (frames) per reid
    # ── Conditioner knobs ──────────────────────────────────────────────────
    CONDITIONER_ENABLED           = True
    CONDITIONER_JERSEY_HISTS      = True
    CONDITIONER_JERSEY_HIST_STRIDE = 6
    CONDITIONER_PROTO_MIN_DETS    = 10
    CONDITIONER_INFER_MIN_MARGIN  = 0.04
    CONDITIONER_JERSEY_WEIGHT     = 0.40
    CONDITIONER_PRELIM_SIM        = 0.74
    CONDITIONER_PRELIM_MAX_GAP    = 270
    CONDITIONER_PROP_CONF         = 0.65
    CONDITIONER_PROP_MIN_VOTES    = 2
    CONDITIONER_GK_SPATIAL        = 46.5
    CONDITIONER_GK_MERGE_SIM      = 0.45
    CONDITIONER_MAX_REFEREES      = 4
    CONDITIONER_MIN_REF_DUR       = 45
    CONDITIONER_SECOND_PASS       = True
    # ── Body-part feature knobs ────────────────────────────────────────────
    BODY_FEAT_ALPHA              = 0.20
    BODY_FEAT_EMA_ALPHA          = 0.10
    BODY_FEAT_BANK_MAXSIZE       = 60
    MIN_BODY_FEAT_HEIGHT         = 64
    BODY_CROP_MIN_VARIANCE       = 15.0
    # M1: Primary foreground mask method.
    # 'grabcut' (structural two-stage, colour-agnostic, default) |
    # 'border_cc' (cheap, legacy) | 'hsv' (flat HSV) | 'none'
    BODY_MASK_METHOD             = 'grabcut'    # re-enabled; mask shared across calls (Task 2)
    # GrabCut downscale before segmentation (Task 3).
    # When True, crops whose larger side exceeds GRABCUT_MAX_SIDE are resized
    # down (INTER_AREA) before GrabCut runs, then the mask is upsampled back
    # (INTER_NEAREST). Keeps quality while cutting GrabCut cost ~4x.
    GRABCUT_DOWNSCALE            = True
    GRABCUT_MAX_SIDE             = 96           # px; larger side is scaled to this
    # GrabCut iteration count per stage (Task 5).
    # Hard-coded 3 replaced by this knob; 2 is sufficient for small crops.
    GRABCUT_ITER                 = 2
    # Torso descriptor subsampling (Task 4).
    # Only call masked_torso_descriptor every TORSO_COLOR_STRIDE-th processed
    # crop per tracklet; stop once the tracklet has TORSO_COLOR_MAX_SAMPLES.
    TORSO_COLOR_STRIDE           = 4            # sample 1 in 4 crops
    TORSO_COLOR_MAX_SAMPLES      = 30           # cap per tracklet
    # M1/M2: Sanity bounds on the foreground-mask pixel ratio.
    # If the mask keeps < MASK_MIN_FG_RATIO or > MASK_MAX_FG_RATIO of pixels,
    # it is discarded and the raw crop is used instead.
    MASK_MIN_FG_RATIO            = 0.05
    MASK_MAX_FG_RATIO            = 0.98
    EMBED_CROP_QUALITY_GATE      = True   # skip composite crops before OSNet
    # ── Multi-signal GK detection ──────────────────────────────────────────
    GK_MULTI_CONFIDENCE_THRESHOLD = 0.50
    # CHANGE 2 — Color-based GK detection weight and threshold.
    # GK_COLOR_WEIGHT is the contribution of the jersey-colour dissimilarity
    # signal.  The other four weights below are pre-scaled by
    # (1 - GK_COLOR_WEIGHT) = 0.80 so that all five weights sum to 1.0:
    #   original: position=0.45, movement=0.20, persistence=0.20, appearance=0.15 (sum=1.0)
    #   scaled:   each × 0.80  → position=0.36, movement=0.16, persistence=0.16, appearance=0.12
    #   + color=0.20  → total = 0.36+0.16+0.16+0.12+0.20 = 1.00  ✓
    GK_COLOR_WEIGHT              = 0.20
    # GK_COLOR_DISSIMILARITY_THRESHOLD: if a tracklet's max histogram correlation
    # against any known prototype (team_a, team_b, referee) is below this value,
    # it receives a positive color_score (GK-like distinct jersey).
    GK_COLOR_DISSIMILARITY_THRESHOLD = 0.30
    GK_POSITION_WEIGHT           = 0.45 * (1.0 - 0.20)   # 0.36
    GK_MOVEMENT_WEIGHT           = 0.20 * (1.0 - 0.20)   # 0.16
    GK_PERSISTENCE_WEIGHT        = 0.20 * (1.0 - 0.20)   # 0.16
    GK_APPEARANCE_WEIGHT         = 0.15 * (1.0 - 0.20)   # 0.12
    GK_MIN_PERSISTENCE_FRAMES    = 90
    GK_MAX_LATERAL_VARIANCE_M    = 8.0
    GK_SPATIAL_THRESHOLD_M              = 46.5
    GK_RECALIB_SPATIAL_THRESHOLD_M       = 42.0
    # ── Role re-calibration ────────────────────────────────────────────────
    ROLE_RECALIBRATE_ENABLED     = True
    # ── Task B: body_sim suppression gate ─────────────────────────────────
    # When True (default), body_sim is only suppressed when BOTH tracklets
    # have body_feat_mean_variance below BODY_CROP_MIN_VARIANCE (not either).
    BODY_SIM_MIN_BOTH_LOW        = True
    # ── Task C: coarse pitch-zone occupancy prior ──────────────────────────
    # W_ZONE_PRIOR: weight added to the pair_score weighted sum for same-team
    # pairs proportional to their zone-histogram intersection.  0.0 disables.
    W_ZONE_PRIOR                 = 0.12
    # ZONE_PRIOR_SKIP_VETO: if zone_overlap_sim >= this value, the soft
    # position veto is skipped (positionally consistent player not penalised).
    ZONE_PRIOR_SKIP_VETO         = 0.50
    # ── Task J: soft position veto waiver thresholds ───────────────────────
    # When emb_sim >= VETO_WAIVE_EMB AND body_sim >= VETO_WAIVE_BODY AND
    # same known team, the soft position veto is skipped entirely (no penalty).
    VETO_WAIVE_EMB               = 0.70
    VETO_WAIVE_BODY              = 0.85
    # ── Task E: hard GK position gate ──────────────────────────────────────
    # A tracklet is GK-eligible only if abs(pitch_x) >= GK_DEEP_X_M for at
    # least GK_DEEP_FRACTION of its dets with valid pitch coordinates.
    # Applied identically in compute_gk_confidence, consolidate_goalkeepers,
    # and the recalibrate GK candidate selection.
    GK_DEEP_X_M                  = 40.0
    # ── Task G/H: goal-side GK binding + frozen team/role ──────────────────
    # GK_SIDE_EXCLUSIVITY: when True, exactly one GK identity is selected per
    # goal side and all other GK candidates on that side are demoted.
    GK_SIDE_EXCLUSIVITY          = True
    GK_DEEP_FRACTION             = 0.60
    # GK_COLOR_MAX_DIST: maximum histogram correlation distance (1 - corr)
    # between a candidate GK's jersey histogram and the closest known team
    # prototype for it to be considered jersey-distinct enough to be a GK.
    # Tune: 0.40 means the GK jersey must correlate < 0.60 with all known
    # outfield team prototypes and the referee prototype.
    GK_COLOR_MAX_DIST            = 0.40
    # GK_LOCK_ENABLED: once a cluster is flagged GK by the deterministic
    # colour+position pass, it cannot be demoted by later stages.
    GK_LOCK_ENABLED              = True
        # ── cls_name="goalkeeper" authoritative gate ──────────────────────────────
    # When GK_CLS_NAME_ENABLED=True, any tracklet/cluster whose goalkeeper-
    # labelled detection fraction >= GK_CLS_NAME_MIN_FRACTION AND whose raw
    # goalkeeper detection count >= GK_CLS_NAME_MIN_COUNT is promoted to GK
    # unconditionally, bypassing the deep/sat/band heuristic gates entirely.
    # Outfielders receive only sparse spurious GK labels (frac < 0.10, count < 5)
    # and are excluded.  The heuristic path remains as a fallback when no
    # cls-confirmed GK exists.
    GK_CLS_NAME_ENABLED          = True
    GK_CLS_NAME_MIN_FRACTION     = 0.50   # goalkeeper-vote frac >= this (was 0.20 — tightened, Task 1c)
    GK_CLS_NAME_MIN_COUNT        = 15     # AND at least this many goalkeeper dets (was 5 — tightened, Task 1c)
    # GK_CLS_NAME_REQUIRE_DEEP / GK_CLS_NAME_DEEP_X_M (Task 1c): the cls_name
    # gate above is necessary but not sufficient — a tracklet must ALSO sit
    # deep near a goal (abs(median_pitch_x) >= GK_CLS_NAME_DEEP_X_M) to be
    # cls-confirmed as GK.  This rejects outfield tracklets that pick up
    # enough spurious "goalkeeper" cls_name votes to clear the count/fraction
    # bars but never actually play in the goal area.  Defaults to the
    # existing GK_DEEP_X_M (40.0 m) when unset.
    GK_CLS_NAME_REQUIRE_DEEP     = True
    GK_CLS_NAME_DEEP_X_M         = 40.0
    # ── Task C: GK torso-colour merge threshold for forced-merge sets ────
    # Minimum HISTCMP_CORREL between two GK tracklets' torso_color_hist to
    # consider them the same keeper (used in _build_forced_merges).
    GK_TORSO_MERGE_MIN_CORR      = 0.70
    # ── Task 1: saturation hard gate for GK eligibility ────────────────────
    # Applied at ALL GK-assigning sites (pipeline_gk, pipeline_recalibrate,
    # pipeline_validation, identity_conditioner step 6).
    # torso_color_hist layout (TORSO_HIST_DIM = 32):
    #   bins  0-23: hue, 24 bins over [0, 180) -- each bin = 7.5 deg
    #   bins 24-31: saturation, 8 bins over [0, 256) -- each bin = 32 units
    # Mean sat bin index = weighted_mean(sat_bins, weights=bin_indices) in [0,8).
    # Values are on the 8-bin torso_color_hist scale (bins 24-31), NOT the
    # 16-bin gk_diagnostics scale.  Empirical (8-bin): outfield ~1.6-2.7 (mid-
    # pitch); real keepers ~3.1-5.0.  Gate at 3.0 separates them cleanly.
    # Gate is SKIPPED when torso_color_hist is None (no body feature yet).
    GK_SAT_GATE_ENABLED          = True
    GK_SAT_MIN                   = 3.0   # 8-bin scale [0,8); keepers ~3.1-5.0, outfield ~1.6-2.7
    # ── Zone-purity: deep<->midfield merge guard (keeper pollution protection) ─
    # A tracklet whose |median_pitch_x| >= GK_DEEP_X_M (40 m, goal zone) must
    # NOT be merged with a tracklet whose |median_pitch_x| <= GK_ZONE_PURITY_MID_X_M
    # (25 m, midfield zone).  The 25-40 m band is left unconstrained so
    # legitimately drifting defenders remain mergeable.
    GK_ZONE_PURITY_ENABLED       = True   # forbid deep<->midfield merges (keeper protection)
    # ── FIX: zone-purity soften for same-team outfield (Task 2) ──────────
    ENABLE_ZONE_PURITY_SOFT      = True   # when True, same-team outfield deep<->mid is a SOFT penalty, not hard exclusion
    GK_ZONE_PURITY_MID_X_M       = 25.0  # |px| <= this is "midfield"; deep is |px| >= GK_DEEP_X_M
    # ── Roaming (sweeper) keeper support ──────────────────────────────────────
    # A sweeper-keeper can sit at |median_px| in the 34-40 m band, just inside
    # the strict GK_DEEP_X_M=40 gate, with only MODERATE torso saturation.  The
    # 8-bin saturation gate misses him, but his torso HUE/COLOR is distinct from
    # both outfield kits.  These flags add an additive escape hatch: a cluster in
    # [GK_GK_BAND_X_M, GK_DEEP_X_M) qualifies as a GK candidate when its torso
    # histogram is GK-distinct (correlation to the nearest outfield team torso
    # prototype <= GK_TORSO_GK_MAX_OUTFIELD_CORR), bypassing the saturation gate.
    # Outfielders who roam to 35-39 m score HIGH outfield correlation, so they are
    # NOT promoted.  GK_ZONE_PURITY_DEEP_X_M lowers the zone-purity "deep" anchor
    # to the band floor so deep(>=34)<->mid(<=25) merges are forbidden, keeping
    # roaming-keeper fragments out of midfield clusters.
    GK_GK_BAND_X_M                = 34.0  # roaming-keeper band floor [34, GK_DEEP_X_M)
    GK_TORSO_GK_MAX_OUTFIELD_CORR = 0.60  # torso corr to nearest outfield proto: <= => GK-like
    GK_ZONE_PURITY_DEEP_X_M       = 34.0  # zone-purity "deep" anchor (was implicitly GK_DEEP_X_M=40)
    # ── Task A: role-purity merge exclusion ──────────────────────────────────
    # When True (default), any pair where one tracklet has role='goalkeeper'
    # and the other does not receives a hard exclusion — no reid may contain
    # both GK-role and outfield-role tracklets.
    ENABLE_GK_ROLE_PURITY_EXCLUSION = True
    # ── Task 2: exactly one GK per team ───────────────────────────────────
    # Changed from hard-coded 2.  Among eligible candidates per team, the
    # single highest-scoring one is kept; all others are demoted to outfield.
    MAX_GK_PER_TEAM              = 1
    # ── Task 3: lock GK team to defensive side ────────────────────────────
    # When GK_SIDE_TEAM_LOCK_ENABLED=True, each GK cluster's team label is
    # overridden based on which pitch half its median_pitch_x falls in.
    # A team that attacks right defends the negative-x (left) half:
    #   left GK (px < 0)  -> team_a if TEAM_A_ATTACKS_RIGHT=True else team_b
    #   right GK (px > 0) -> team_b if TEAM_A_ATTACKS_RIGHT=True else team_a
    # Set TEAM_A_ATTACKS_RIGHT=None to auto-detect from outfield cluster data.
    # This lock runs inside recalibrate_roles (Stage 7), before squad
    # assignment (Stage 9), satisfying the ordering requirement.
    GK_SIDE_TEAM_LOCK_ENABLED    = True
    TEAM_A_ATTACKS_RIGHT         = None   # True | False | None (auto-detect)
    # ── Task 4: torso-colour team prototypes in identity conditioner ───────
    # When True, build per-team mean torso_color_hist from confident outfield
    # tracklets (non-GK, team != unknown) and use histogram similarity as an
    # additional vote in infer_unknown_teams (weight TORSO_COLOR_TEAM_WEIGHT).
    # Keepers are excluded from prototypes (their colour is distinct).
    TORSO_COLOR_TEAM_ENABLED     = True
    TORSO_COLOR_TEAM_WEIGHT      = 0.30   # weight alongside jersey & emb votes
    # ── Constraint cap ─────────────────────────────────────────────────────
    CONSTRAINT_MAX_PER_TRACKLET  = 15    # was 20 — cap exclusion density to avoid over-fragmentation
    # ── Identity Reliability Scoring ───────────────────────────────────────
    RELIABILITY_ENABLED             = True
    TRACKLET_Q_W_AREA_STABILITY      = 0.15
    TRACKLET_Q_W_EMBEDDING_CONSISTENCY = 0.25
    TRACKLET_Q_W_BODY_CONSISTENCY    = 0.10
    TRACKLET_Q_W_DURATION            = 0.15
    TRACKLET_Q_W_OCCLUSION           = 0.10
    TRACKLET_Q_W_ZOOM_EXPOSURE       = 0.10
    TRACKLET_Q_W_MOTION_PLAUSIBILITY = 0.10
    TRACKLET_Q_W_EDGE_PROXIMITY      = 0.05
    TRACKLET_Q_DURATION_REF_FRAMES   = 300.0
    MERGE_CONF_W_EMBEDDING        = 0.30
    MERGE_CONF_W_BODY             = 0.10
    MERGE_CONF_W_TEMPORAL         = 0.15
    MERGE_CONF_W_POSITION         = 0.10
    MERGE_CONF_W_TRACKLET_QUALITY = 0.20
    MERGE_CONF_W_ZOOM_PENALTY     = 0.05
    MERGE_CONF_W_ROLE_CERTAINTY   = 0.05
    MERGE_CONF_W_TEAM_CERTAINTY   = 0.05
    MERGE_HIGH_CONFIDENCE_MIN       = 0.75
    MERGE_MEDIUM_CONFIDENCE_MIN     = 0.50
    MERGE_LOW_CONFIDENCE_MAX        = 0.50
    CLUSTER_CONF_INITIAL           = 0.90
    CLUSTER_CONF_FREEZE_THRESHOLD  = 0.30
    CLUSTER_CONF_STRICT_THRESHOLD  = 0.55
    CLUSTER_CONF_STRICT_MULTIPLIER = 1.25
    OVERCROWD_PENALTY_ENABLED       = True
    OVERCROWD_PENALTY_WINDOW_FRAMES = 300
    OVERCROWD_PENALTY_MAX_PLAYERS   = 11
    OVERCROWD_PENALTY_STRENGTH      = 0.15
    LOCAL_CONFLICT_RESOLUTION_ENABLED = True
    LOCAL_CONFLICT_MAX_SPLITS         = 10
    LOCAL_CONFLICT_EDGE_MIN_SCORE     = 0.25
    ZOOM_UNCERTAINTY_PENALTY_ENABLED = True
    ZOOM_UNCERTAINTY_BASE_PENALTY    = 0.10
    ZOOM_UNCERTAINTY_SCALE_PENALTY   = 0.20
    # ── GK diagnostics & colour override ──────────────────────────────────
    GK_DIAGNOSTICS_ENABLED           = True
    GK_FAILURE_REPLAY_ENABLED        = True
    COLOR_OVERRIDE_ENABLED           = True
    COLOR_DISAGREEMENT_THRESHOLD     = 0.30
    COLOR_OVERRIDE_PENALTY_STRENGTH  = 0.30
    FUSION_ATTRIBUTION_ENABLED       = True
    PATCH_JERSEY_ENABLED             = True
    JERSEY_PATCH_GRID                = (3, 3)
    TRACKLET_INFO_QUALITY_ENABLED    = True
    BODY_SIM_RESCUE_THRESHOLD        = 0.85
    BODY_SIM_RESCUE_EMB_MIN          = 0.60
    BODY_SIM_RESCUE_SCORE_BONUS      = 0.06
    ZOOM_UNCERTAINTY_NON_FRAGMENT_SCALE = 0.40
    TEAM_VOTE_NOISE_FLOOR            = 0.10
    COLOUR_SWAP_MIN_JS_DIVERGENCE     = 0.12
    COLOUR_SWAP_MIN_SCORE_MARGIN      = 0.20
    COLOUR_SWAP_MIN_SAT_DELTA         = 15.0
    CONDITIONER_USE_2D_HIST           = True
    MIN_ASSIGNMENT_SCORE              = 0.18
    ARMS_ZONE_MIN_VALID_COUNT         = 3
    LOCAL_CONFLICT_OCCLUSION_MIN_SPAN    = 120
    LOCAL_CONFLICT_OCCLUSION_MIN_QUALITY = 0.65
    # ── FIX: temporal overlap IoU gate (Task 4) ──────────────────────────
    ENABLE_TEMPORAL_OVERLAP_IOU       = True
    TEMPORAL_OVERLAP_IOU_THRESHOLD    = 0.50  # mean bbox IoU above this => double-detection, skip exclusion
    TEMPORAL_OVERLAP_MAX_FRAMES_GRAPH  = 5     # was 0 — require >5 overlapping frames before excluding
    TEMPORAL_OVERLAP_MAX_FRAMES_AGGLOM = 3
    # ── Fix: strict overlap tolerance for consolidation merges ────────────
    # Dedicated zero-tolerance for consolidate_reids_by_assignment,
    # _attach_orphan_reids, and _collapse_referee_reids.  Must be 0 so
    # merging two tracklets that co-occur on even 1 frame is rejected.
    CONSOLIDATE_OVERLAP_MAX_FRAMES = 0
    SQUAD_JERSEY_NUMBER_BONUS         = 0.08
    SQUAD_JERSEY_NUMBER_MIN_LIKELIHOOD = 0.35
    # ── Long-gap identity reconnection (reconnect_long_gap_identities) ─────────
    # LONG_GAP_DECAY_FLOOR: emb_sim is never decayed below this fraction of its
    # raw value, preventing a 2-minute gap from crushing a strong embedding match
    # to near-zero. Applied in pair_score, agglomerative_pass, and
    # apply_reranking_bonus. Default 0.35 means a 2-min gap still retains at
    # least 35% of raw embedding discriminability.
    LONG_GAP_DECAY_FLOOR              = 0.45
    # W_LONGGAP_*: weights for the long-gap reconnection score (must sum to 1.0).
    # EMB: decayed centroid cosine similarity (floored).
    # ZONE: pitch-zone occupancy histogram intersection (0–1).
    # TEAM: team-match bonus (1.0 same team, 0.5 unknown/mixed).
    W_LONGGAP_EMB                     = 0.55
    W_LONGGAP_ZONE                    = 0.35
    W_LONGGAP_TEAM                    = 0.10
    # LONGGAP_RECONNECT_THRESHOLD: minimum long_gap_score to merge two groups.
    # Lowered from 0.60 → 0.68 now that half-aware mirroring removes false positives
    # caused by side-switching; we don't need to over-tighten the threshold on top.
    LONGGAP_RECONNECT_THRESHOLD       = 0.68
    # LONGGAP_MIN_GROUP_FRAMES / _TRACKLETS: a group must meet at least one of
    # these to be considered a "long-lived" group eligible to absorb short ones.
    # The new pass only merges short/single-tracklet groups INTO long-lived ones,
    # never the reverse, to avoid fragmenting confident existing groups.
    LONGGAP_MIN_GROUP_FRAMES          = 300   # ~10s at 30fps
    LONGGAP_MIN_GROUP_TRACKLETS       = 3
    # LONGGAP_MIN_EMB_SIM: hard pre-filter — pairs with raw centroid cosine
    # similarity below this value are rejected before the weighted score is
    # computed.  Prevents zone_sim + team_match from rescuing a weak embedding.
    LONGGAP_MIN_EMB_SIM               = 0.45
    # LONGGAP_MAX_MERGED_SPAN_FRAMES: applied PER-HALF (not total).  If a merge
    # would create a group whose within-half span exceeds this value, it is
    # rejected as suspiciously broad.  Merges that span BOTH halves are not
    # penalised (expected for a real player in a full-match run).
    # 36 000 f @ 25 fps ≈ 24 min — catches implausible within-half mega-merges.
    LONGGAP_MAX_MERGED_SPAN_FRAMES    = 36_000
    # ── Half-time awareness ────────────────────────────────────────────────────
    # FULL_MATCH_DURATION_THRESHOLD_S: if the processed segment is shorter than
    # this (in seconds) it is treated as a single-half clip and half-time logic
    # is NOT applied (HALF_TIME_SPLIT_FRAME stays None → behaviour unchanged).
    FULL_MATCH_DURATION_THRESHOLD_S   = 3_000   # 50 minutes
    # HALF_DOMINANCE_THRESHOLD: fraction of a reid-group's detections that must
    # fall in one half for that group to be considered "predominantly in half N".
    HALF_DOMINANCE_THRESHOLD          = 0.70
    # ── Iteration 5: global consolidation + appearance-aware squad assignment ──
    CONSOLIDATE_BY_ASSIGNMENT     = True   # collapse reids by assigned (team, jersey)
    SQUAD_APPEARANCE_COST         = True   # fold emb + torso colour into squad scores
    SQUAD_W_POSITION              = 0.40
    SQUAD_W_EMBEDDING             = 0.40
    SQUAD_W_COLOR                 = 0.20
    GK_SLOT_ENFORCED              = True   # exactly one GK per team in the ILP
    GK_COLOR_MIN                  = 0.45   # min torso-colour corr to be GK-eligible
    FORCE_ONPITCH_COVERAGE        = True   # no Unknown for reids inside the touchline
    TOUCHLINE_HALF_WIDTH          = 34.0
    OUTSIDER_FRAC                 = 0.80


CFG = Config()


# ══════════════════════════════════════════════════════════════════════════════
#  BOOT — inject globals into sub-modules after CFG is ready
# ══════════════════════════════════════════════════════════════════════════════

def _boot_submodules():
    """Push CFG and team-label constants into every sub-module that needs them.
    Must be called once, after CFG is (optionally) modified by CLI args.
    [player_reid_pipeline.py]
    """
    import pipeline_tracklet as _pt
    import pipeline_gallery as _pg
    import pipeline_reliability as _pr
    import pipeline_matching as _pm
    import pipeline_validation as _pv

    _pt._init_globals(CFG, TEAM_A, TEAM_B, REFEREE, UNKNOWN,
                      PITCH_HALF_LENGTH_M, PITCH_HALF_WIDTH_M)
    _pg._init_globals(CFG, TORCHREID_AVAILABLE, DINO_AVAILABLE,
                      PITCH_HALF_LENGTH_M, PITCH_HALF_WIDTH_M, _COORD_DETECT_SAMPLE)
    _pr._init_globals(CFG, TEAM_A, TEAM_B, REFEREE, UNKNOWN)
    _pm._init_globals(CFG, TEAM_A, TEAM_B, REFEREE, UNKNOWN)
    _pv._init_globals(CFG, TEAM_A, TEAM_B, REFEREE, UNKNOWN)

    import pipeline_render_utils as _pru
    _pru.RENDER_SHOW_POSITION = CFG.RENDER_SHOW_POSITION

    # M1/M2: push mask method and ratio bounds into body_part_features.
    from body_part_features import (set_body_mask_method, set_mask_fg_ratio,
                                    set_grabcut_config)
    set_body_mask_method(CFG.BODY_MASK_METHOD)
    set_mask_fg_ratio(
        getattr(CFG, 'MASK_MIN_FG_RATIO', 0.05),
        getattr(CFG, 'MASK_MAX_FG_RATIO', 0.98),
    )
    set_grabcut_config(
        enabled  = getattr(CFG, 'GRABCUT_DOWNSCALE', True),
        max_side = getattr(CFG, 'GRABCUT_MAX_SIDE',  96),
        n_iter   = getattr(CFG, 'GRABCUT_ITER',       2),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SMALL HELPERS (kept here because they're used in main() directly)
# ══════════════════════════════════════════════════════════════════════════════

def _fmt(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def _pitch_zone(pitch_x, pitch_y, cx=None, cy=None) -> str:
    """Map pitch / pixel coords to a zone label.  [player_reid_pipeline.py]"""
    if CFG.USE_PITCH and pitch_x is not None and pitch_y is not None:
        px = max(-PITCH_HALF_LENGTH_M, min(PITCH_HALF_LENGTH_M, float(pitch_x)))
        py = max(-PITCH_HALF_WIDTH_M,  min(PITCH_HALF_WIDTH_M,  float(pitch_y)))
        v  = 'top' if px <= -CFG.GK_PITCH_X_THRESHOLD else (
             'bottom' if px >= CFG.GK_PITCH_X_THRESHOLD else 'mid')
        h  = ('left'   if py < -PITCH_HALF_WIDTH_M / 3 else
              'right'  if py >  PITCH_HALF_WIDTH_M / 3 else 'center')
        return f"{v}_{h}"
    if cx is None or cy is None:
        return 'mid_center'
    h = 'left' if cx < 0.33 else ('right' if cx > 0.67 else 'center')
    v = 'top'  if cy < 0.33 else ('bottom' if cy > 0.67 else 'mid')
    return f"{v}_{h}"


def export_shared_reid_groups(tracklets, tid_to_reid, out_path, fps, assignments=None):
    """Wrapper: passes pitch_zone_fn through to export utility.
    [player_reid_pipeline.py]
    """
    return _export_shared_reid_groups_ext(
        tracklets, tid_to_reid, out_path, fps,
        pitch_zone_fn=_pitch_zone, assignments=assignments)


def export_reid_timeline_report(tracklets, tid_to_reid, by_frame,
                                 start_frame, end_frame, fps, out_path,
                                 merge_edge_map=None, longgap_pairs=None,
                                 assignments=None):
    """Wrapper: passes pitch_zone_fn through to export utility.
    [player_reid_pipeline.py]
    """
    return _export_reid_timeline_report_ext(
        tracklets, tid_to_reid, by_frame, start_frame, end_frame, fps, out_path,
        window_frames=CFG.OVERCROWD_WINDOW_FRAMES,
        merge_edge_map=merge_edge_map,
        longgap_pairs=longgap_pairs,
        assignments=assignments,
        pitch_zone_fn=_pitch_zone)


def export_body_part_samples(cap, by_frame, tracklets, tid_to_reid, debug_dir,
                              max_pairs=6, sample_size=128):
    """Wrapper: delegates to pipeline_export_utils.  [player_reid_pipeline.py]"""
    return _export_body_part_samples_ext(
        cap, by_frame, tracklets, tid_to_reid, debug_dir,
        body_part_zones=ZONES,
        body_feat_dim=BODY_FEAT_DIM,
        extract_body_part_crops_fn=extract_body_part_crops,
        max_pairs=max_pairs,
        sample_size=sample_size)


def export_jsonl(by_frame, tid_to_reid, tracklets, out_path,
                 start_frame, end_frame, smoothed_labels=None, assignments=None):
    """Wrapper: delegates to pipeline_export_utils.  [player_reid_pipeline.py]"""
    return _export_jsonl_ext(by_frame, tid_to_reid, tracklets, out_path,
                             start_frame, end_frame,
                             unknown_label=UNKNOWN,
                             smoothed_labels=smoothed_labels,
                             assignments=assignments)


def _sha256_file(path):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_tracklet_bfap_gallery(
    tracklets,
    output_dir,
    *,
    embedder_name,
    checkpoint_path=None,
    pose_mode=None,
    calibration=None,
    start_frame=None,
    end_frame=None,
    args_dict=None,
    include_provenance=True,
):
    """Export BFAP banks already present on runtime tracklet objects.

    This performs no additional extraction and does not mutate tracklet state.
    """
    if embedder_name != "bfap":
        raise ValueError("tracklet gallery export is BFAP-only")
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    if not checkpoint_sha256:
        raise ValueError("BFAP checkpoint hash is required for gallery export")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vectors = []
    index_rows = []
    crop_rows = []
    for tid in sorted(tracklets):
        trk = tracklets[tid]
        bank = getattr(trk, "feat_bank", None) or []
        frames = list(getattr(trk, "feat_bank_frames", []) or [])
        for bank_index, vec in enumerate(bank):
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                continue
            vector_index = len(vectors)
            vectors.append(arr)
            frame = frames[bank_index] if bank_index < len(frames) else ""
            index_rows.append({
                "tracklet_id": tid,
                "track_id": tid,
                "vector_index": vector_index,
                "bank_index": bank_index,
                "frame": frame,
                "feature_key": "bfap",
                "dimension": int(arr.size),
                "norm": float(np.linalg.norm(arr)),
            })
            crop_rows.append({
                "tracklet_id": tid,
                "bank_index": bank_index,
                "frame": frame,
                "source": "runtime_tracklet_feat_bank",
            })
    if vectors:
        dim = int(vectors[0].size)
        if any(int(v.size) != dim for v in vectors):
            raise ValueError("ambiguous BFAP bank dimensions")
        matrix = np.vstack(vectors).astype(np.float32)
    else:
        dim = 0
        matrix = np.zeros((0, 0), dtype=np.float32)
    np.savez_compressed(
        output_dir / "tracklet_bfap_banks.npz",
        bfap=matrix,
        feature_key=np.array(["bfap"]),
        checkpoint_sha256=np.array([checkpoint_sha256]),
    )
    write_csv(output_dir / "tracklet_bfap_bank_index.csv", index_rows)
    write_csv(output_dir / "tracklet_bfap_crop_manifest.csv", crop_rows)
    config_hash = hashlib.sha256(
        json.dumps(args_dict or {}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    provenance = {
        "embedder": "bfap",
        "feature_key": "bfap",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "pose_mode": pose_mode,
        "calibration": calibration,
        "feature_dimension": dim,
        "normalization": "runtime_feat_bank_as_stored",
        "model_class": "pipeline_gallery.BFAPEmbedder",
        "preprocessing_fingerprint": "runtime_pipeline_bfap_preprocessing",
        "segment_start_frame": start_frame,
        "segment_end_frame": end_frame,
        "tracklet_key_semantics": "runtime/exported stable tracklet id",
        "config_hash": config_hash,
    }
    if include_provenance:
        (output_dir / "tracklet_bfap_feature_provenance.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
    summary = {
        "tracklet_count": len(tracklets),
        "tracklets_with_vectors": len({r["tracklet_id"] for r in index_rows}),
        "vector_count": len(index_rows),
        "dimension": dim,
        "feature_key": "bfap",
        "checkpoint_sha256": checkpoint_sha256,
        "mutates_runtime_objects": False,
    }
    (output_dir / "tracklet_bfap_export_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _resolve_football_position(
    rid: int,
    role: str,
    assignment: Optional[dict],
) -> Optional[str]:
    """Return the football position string to display in the second label line.

    Resolution priority (first match wins):
      1. assignment['position'] if confidence != 'unassigned' and position
         is not None / 'Unknown' → e.g. 'CB', 'LW', 'ST', 'GK'
      2. role == 'goalkeeper'  → 'GK'
      3. role == 'referee'     → 'REF'
      4. Otherwise             → None  (second line is omitted)

    The assignment dict is the per-reid-id entry produced by
    SquadRegistry.assign_players(), which always includes the keys
    'position', 'confidence'.  Unassigned groups get confidence='unassigned'
    and position='GK' (if is_gk) or 'Unknown'.
    [player_reid_pipeline.py]
    """
    if not CFG.RENDER_SHOW_POSITION:
        return None
    if assignment is not None:
        conf = assignment.get('confidence', 'unassigned')
        pos  = assignment.get('position', '')
        if conf != 'unassigned' and pos and pos != 'Unknown':
            return pos          # e.g. 'CB', 'LW', 'GK', 'ST' …
    # Fallback: role-based label for goalkeepers and referees even when
    # squad assignment failed — their role is certain from the tracker.
    if role == 'goalkeeper':
        return 'GK'
    if role == 'referee':
        return 'REF'
    return None   # regular unassigned outfield player — omit second line


def _team_attack_directions(tracklets: dict, gk_reids: set,
                            rid_to_tids: Dict[int, List[int]]) -> Dict[str, float]:
    """Resolve each team's attack sign (+1.0 → attacks +x, -1.0 → attacks -x).

    Determined from that team's goalkeeper's median_pitch_x (the keeper sits
    in their own goal, so the team attacks the OPPOSITE side).  Falls back to
    TEAM_A=+x / TEAM_B=-x when no GK tracklet has a usable median_pitch_x.
    [player_reid_pipeline.py — Task 2]
    """
    directions = {TEAM_A: 1.0, TEAM_B: -1.0}  # fallback default
    for rid in gk_reids:
        tids = rid_to_tids.get(rid, [])
        pxs = [tracklets[tid].median_pitch_x for tid in tids
               if tid in tracklets and tracklets[tid].median_pitch_x is not None]
        if not pxs:
            continue
        gk_team = None
        for tid in tids:
            trk = tracklets.get(tid)
            if trk is not None and trk.team in (TEAM_A, TEAM_B):
                gk_team = trk.team
                break
        if gk_team is None:
            continue
        gk_x = float(np.median(pxs))
        # Keeper sits in own goal at gk_x → team attacks the opposite side.
        directions[gk_team] = -1.0 if gk_x > 0 else 1.0
    return directions


def _classify_tactical_position(pitch_x, pitch_y, team: str,
                                attack_dir: float) -> Optional[str]:
    """Map a single detection's CURRENT (pitch_x, pitch_y) to one of
    {RB, CB, LB, DM, CM, AM, RW, LW, ST} using attack-relative coordinates.

    Caller is responsible for handling GK / REF / None-coordinate cases
    before calling this — this function only classifies outfield players.
    [player_reid_pipeline.py — Task 2]
    """
    if pitch_x is None or pitch_y is None:
        return None

    rel_x = pitch_x * attack_dir
    rel_y = pitch_y * attack_dir
    if CFG.RENDER_POS_FLIP_LR:
        rel_y = -rel_y

    def_x   = -CFG.RENDER_POS_DEF_THIRD_X
    att_x   =  CFG.RENDER_POS_ATT_THIRD_X
    lane_hw =  CFG.RENDER_POS_LANE_HALF_WIDTH

    if rel_x < def_x:
        third = 'DEF'
    elif rel_x >= att_x:
        third = 'ATT'
    else:
        third = 'MID'

    if abs(rel_y) <= lane_hw:
        lane = 'C'
    elif rel_y > lane_hw:
        lane = 'R'
    else:
        lane = 'L'

    if third == 'DEF':
        return {'C': 'CB', 'R': 'RB', 'L': 'LB'}[lane]
    if third == 'ATT':
        return {'C': 'ST', 'R': 'RW', 'L': 'LW'}[lane]
    # MID
    if lane == 'C':
        if rel_x < CFG.RENDER_POS_DM_X:
            return 'DM'
        if rel_x >= CFG.RENDER_POS_AM_X:
            return 'AM'
        return 'CM'
    if lane == 'R':
        return 'RB' if rel_x < 0 else 'RW'
    return 'LB' if rel_x < 0 else 'LW'   # lane == 'L'


def _dynamic_football_position(rid: int, pitch_x, pitch_y, team: str,
                               role: str, gk_reids: set,
                               attack_dirs: Dict[str, float],
                               smooth_state: Dict[int, deque]) -> Optional[str]:
    """Per-frame dynamic tactical position label, majority-smoothed per reid.

    Resolution order: GK (squad-assigned only) > REF > coordinate-derived
    outfield position.  Smoothing keeps a rolling deque of the last
    CFG.RENDER_POS_SMOOTH_WINDOW raw classifications per rid and displays
    the majority vote, so the label doesn't flicker frame to frame.
    [player_reid_pipeline.py — Task 2]
    """
    if not CFG.RENDER_DYNAMIC_POSITION_ENABLED:
        return None
    if rid in gk_reids:
        return 'GK'
    if role == 'referee':
        return 'REF'

    attack_dir = attack_dirs.get(team, 1.0 if team == TEAM_A else -1.0)
    raw = _classify_tactical_position(pitch_x, pitch_y, team, attack_dir)
    if raw is None:
        return None

    dq = smooth_state.get(rid)
    if dq is None:
        dq = deque(maxlen=max(1, CFG.RENDER_POS_SMOOTH_WINDOW))
        smooth_state[rid] = dq
    dq.append(raw)
    return Counter(dq).most_common(1)[0][0]


def draw_box(frame, det, reid_id, team=UNKNOWN, tracklet=None, assignment=None):
    """Wrapper: delegates to pipeline_render_utils.  [player_reid_pipeline.py]"""
    from pipeline_tracklet import _role_from_det
    role = tracklet.role if tracklet else _role_from_det(det)

    # Resolve football position label for the second label line.
    # Priority: assigned roster position > role-based fallback > None (omit line).
    football_pos = _resolve_football_position(rid=reid_id, role=role, assignment=assignment)

    return _draw_box_ext(frame, det, reid_id,
                         box_thickness=CFG.BOX_THICKNESS,
                         font_scale=CFG.FONT_SCALE,
                         font_thickness=CFG.FONT_THICKNESS,
                         label_bg_alpha=CFG.LABEL_BG_ALPHA,
                         team=team, role=role, assignment=assignment,
                         football_position=football_pos)


# ══════════════════════════════════════════════════════════════════════════════
#  VIDEO RENDERING  (kept in main — needs CFG + submodule imports)
# ══════════════════════════════════════════════════════════════════════════════

def render_video(cap, by_frame, tid_to_reid, tracklets, output_path,
                 start_frame, end_frame, fps,
                 smoothed_labels=None, assignments=None,
                 shift_x=0.0, shift_y=0.0,
                 map_w=None, map_h=None, map_position=None):
    """Render annotated video with reid boxes, minimap, and optional assignments.
    [player_reid_pipeline.py]
    """
    from pipeline_tracklet import _team_from_det
    map_w = map_w or CFG.ZONE_MINIMAP_WIDTH
    map_h = map_h or CFG.ZONE_MINIMAP_HEIGHT
    map_position = map_position or CFG.ZONE_MINIMAP_POSITION

    # ── Task 1b: render-time GK source of truth ─────────────────────────────
    # A detection is treated as a goalkeeper ONLY if its reid is squad-
    # assigned to position 'GK' — never from the noisy per-tracklet
    # trk.role=='goalkeeper' flag (~37k spurious cls_name="goalkeeper"
    # detections make that flag unreliable for on-screen labelling).
    gk_reids: Set[int] = set()
    if assignments:
        gk_reids = {rid for rid, a in assignments.items()
                   if a.get('position') == 'GK'}

    # ── Task 2 setup: reid → tracklet-ids map, attack directions, smoothing ─
    rid_to_tids: Dict[int, List[int]] = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        rid_to_tids[rid].append(tid)
    attack_dirs = _team_attack_directions(tracklets, gk_reids, rid_to_tids)
    pos_smooth_state: Dict[int, deque] = {}

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # The default minimap size targets 1080p broadcast frames; keep it under ~30% of smaller frames.
    if map_w > 0.3 * w:
        scale = 0.3 * w / map_w
        map_w, map_h = max(60, int(map_w * scale)), max(40, int(map_h * scale))
    writer   = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    total    = end_frame - start_frame
    last_log = time.time()
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    DUP_COLOR = (255, 0, 255)  # magenta for duplicate reid boxes

    for fi in range(start_frame, end_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        if time.time() - last_log > CFG.RENDER_LOG_INTERVAL_S:
            if getattr(render_video, '_verbose_progress', False):
                print(f"  [render] frame {fi} ({(fi-start_frame)/max(total,1)*100:.1f}%)")
            last_log = time.time()

        dets = by_frame.get(fi, [])

        # Pass 1: resolve reid / team / quality per detection
        frame_reid_info: List[dict] = []
        for d in dets:
            tid = d['track_id']
            det_team = _team_from_det(d)
            if smoothed_labels:
                sm   = smoothed_labels.get((fi, tid))
                rid  = sm[0] if sm else tid_to_reid.get(tid, tid)
                team = (sm[1] if (sm and sm[1] != UNKNOWN) else
                        (tracklets[tid].team if tid in tracklets and tracklets[tid].team != UNKNOWN
                         else det_team))
            else:
                rid  = tid_to_reid.get(tid, tid)
                trk  = tracklets.get(tid)
                team = trk.team if trk and trk.team != UNKNOWN else det_team
            trk  = tracklets.get(tid)
            qual = getattr(trk, 'quality_score', 0.5) if trk else 0.5
            frame_reid_info.append({'d': d, 'tid': tid, 'rid': rid,
                                    'team': team, 'trk': trk, 'quality': qual})

        # Pass 2: best-quality member per reid_id
        rid_best: Dict[int, int] = {}
        for idx, info in enumerate(frame_reid_info):
            rid = info['rid']
            if rid not in rid_best or info['quality'] > frame_reid_info[rid_best[rid]]['quality']:
                rid_best[rid] = idx

        overlay    = frame.copy()
        text_items = []
        drawn_reids: Set[int] = set()

        for idx, info in enumerate(frame_reid_info):
            d = info['d']; rid = info['rid']; team = info['team']; trk = info['trk']
            is_dup  = rid in drawn_reids;  drawn_reids.add(rid)
            is_best = (rid_best.get(rid) == idx)
            x1, y1, x2, y2 = int(d['x1']), int(d['y1']), int(d['x2']), int(d['y2'])

            if is_dup or not is_best:
                color_box = DUP_COLOR; label = f"?{rid}"
            else:
                color_box = pick_color(rid, team)
                role = trk.role if trk else 'player'
                # Task 1b: GK marker comes ONLY from gk_reids (squad-assigned),
                # never from trk.role=='goalkeeper'. Referees still use role.
                if rid in gk_reids:
                    marker = ROLE_MARKER.get('goalkeeper', '')
                elif role == 'referee':
                    marker = ROLE_MARKER.get('referee', '')
                else:
                    marker = ''
                asgn   = assignments.get(rid) if assignments else None
                if asgn and asgn.get('confidence', '') != 'unassigned':
                    jersey = asgn.get('jersey', ''); pname = asgn.get('name', '')
                    pos    = asgn.get('position', '')
                    ps     = pname[:10] if pname else ''
                    # Task 3: primary label shows stable player identity
                    # (jersey + short name) instead of the raw reid number,
                    # so multiple reid fragments of the same player read as
                    # one identity on screen.
                    label  = (f"#{jersey} {ps}" if jersey and ps else
                              f"#{jersey}" if jersey else
                              f"#{rid} {pos}" if pos and pos != 'Unknown' else f"#{rid}")
                    label += marker
                else:
                    label = f"#{rid}{marker}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color_box, CFG.BOX_THICKNESS)
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                            CFG.FONT_SCALE, CFG.FONT_THICKNESS)
            line_h = th + bl + 4

            # Optional football-position line (second label line above the box).
            # Only shown for non-duplicate, best-quality detections.
            # When RENDER_DYNAMIC_POSITION_ENABLED, this is the LIVE
            # coordinate-derived tactical position (Task 2); otherwise it
            # falls back to the static roster/role-based resolution.
            pos_label = None
            if not (is_dup or not is_best):
                _role = trk.role if trk else 'player'
                if CFG.RENDER_DYNAMIC_POSITION_ENABLED:
                    pos_label = _dynamic_football_position(
                        rid, d.get('pitch_x'), d.get('pitch_y'), team, _role,
                        gk_reids, attack_dirs, pos_smooth_state)
                else:
                    asgn_for_pos = assignments.get(rid) if assignments else None
                    pos_label = _resolve_football_position(rid, _role, asgn_for_pos)

            if pos_label is not None:
                (pw, ph), pbl = cv2.getTextSize(
                    pos_label, cv2.FONT_HERSHEY_SIMPLEX, CFG.FONT_SCALE, CFG.FONT_THICKNESS)
                total_label_w = max(tw, pw) + 6
                total_label_h = line_h + ph + pbl + 2
            else:
                total_label_w = tw + 6
                total_label_h = line_h

            lx1 = x1
            cv2.rectangle(overlay, (lx1, max(0, y1 - total_label_h)),
                          (lx1 + total_label_w, y1), color_box, -1)
            # Primary label baseline
            text_items.append((label, lx1 + 3, y1 - bl,
                               CFG.FONT_SCALE, CFG.FONT_THICKNESS, (255, 255, 255)))
            # Position line baseline (sits above the primary label)
            if pos_label is not None:
                pos_y = y1 - bl - line_h
                text_items.append((pos_label, lx1 + 3, pos_y,
                                   CFG.FONT_SCALE, CFG.FONT_THICKNESS, (255, 255, 255)))

        cv2.addWeighted(overlay, CFG.LABEL_BG_ALPHA, frame, 1 - CFG.LABEL_BG_ALPHA, 0, frame)
        for label, x, y, fsc, fth, color in text_items:
            cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        fsc, color, fth, cv2.LINE_AA)

        if CFG.ZONE_MINIMAP_ENABLED:
            # inject_pitch_coords() has already centred pitch_x/pitch_y in place,
            # so passing shift_x/shift_y here would subtract the offset twice.
            minimap, _ = draw_minimap(dets, {}, 0.0, 0.0,
                                      CFG.GK_PITCH_X_THRESHOLD, map_w, map_h)
            overlay_minimap(frame, minimap, map_position)

        info_str = f"frame {fi}  |  {_fmt(fi/fps)}  |  {len(dets)} detections"
        cv2.putText(frame, info_str, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (30, 30, 30), 3, cv2.LINE_AA)   # dark outline
        cv2.putText(frame, info_str, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)

    writer.release()
    print(f"[render] saved → {output_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  SQUAD COLOUR AUTO-DETECT  (kept in main — uses jersey_hists + tracklets)
# ══════════════════════════════════════════════════════════════════════════════

def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence between two probability distributions.
    [player_reid_pipeline.py]
    """
    p = p / (p.sum() + 1e-9); q = q / (q.sum() + 1e-9); m = 0.5 * (p + q)
    def _kl(a, b):
        mask = a > 1e-10
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def auto_detect_team_swap(jersey_hists: dict, tracklets: dict,
                           squad_registry) -> bool:
    """Return True if team_a / team_b jersey colours appear swapped vs JSK/OA.
    Mutates squad_registry and tracklet team labels if a swap is detected.
    [player_reid_pipeline.py]
    """
    if not jersey_hists:
        print("[squad] colour probe: jersey_hists not available, skipping auto-detect")
        return False

    sample_hist = next(iter(jersey_hists.values()))
    flat_len    = int(np.array(sample_hist).size)
    h_bins      = max(1, flat_len // 2)

    team_hue_acc    = {TEAM_A: np.zeros(h_bins, np.float32),
                       TEAM_B: np.zeros(h_bins, np.float32)}
    team_hue_counts = {TEAM_A: 0, TEAM_B: 0}

    for tid, hist in jersey_hists.items():
        t = tracklets.get(tid)
        if t is None or t.team not in team_hue_acc:
            continue
        hist_arr = np.array(hist, np.float32)
        hue_hist = hist_arr.sum(axis=1) if hist_arr.ndim == 2 else hist_arr.ravel()[:h_bins]
        s = float(hue_hist.sum())
        if s < 1e-6: continue
        team_hue_acc[t.team]    += hue_hist / s
        team_hue_counts[t.team] += 1

    # Saturation-weighted accumulation (if 2D histograms available)
    sample_arr = np.array(sample_hist)
    if sample_arr.ndim == 2:
        n_sat = sample_arr.shape[1]
        sat_w = np.linspace(0.5, 1.0, n_sat)
        team_hue_sat = {TEAM_A: np.zeros(h_bins, np.float32),
                        TEAM_B: np.zeros(h_bins, np.float32)}
        for tid, hist in jersey_hists.items():
            t = tracklets.get(tid)
            if t is None or t.team not in team_hue_sat: continue
            ha = np.array(hist, np.float32)
            hue_hist = (ha * sat_w[None, :]).sum(axis=1) if ha.ndim == 2 else ha.ravel()[:h_bins]
            s = float(hue_hist.sum())
            if s < 1e-6: continue
            team_hue_sat[t.team] += hue_hist / s
        team_hue_acc = team_hue_sat

    if team_hue_counts[TEAM_A] == 0 or team_hue_counts[TEAM_B] == 0:
        print("[squad] colour probe: insufficient team data, skipping")
        return False

    js_div = _js_divergence(team_hue_acc[TEAM_A], team_hue_acc[TEAM_B])
    print(f"[squad] colour JS-divergence: {js_div:.4f}")
    if js_div < CFG.COLOUR_SWAP_MIN_JS_DIVERGENCE:
        print(f"[squad] histograms too similar (JS={js_div:.4f}), skipping swap")
        return False

    # Saturation delta check
    sat_delta = None
    sat_a_list, sat_b_list = [], []
    for tid, hist in jersey_hists.items():
        t = tracklets.get(tid)
        if t is None: continue
        ha = np.array(hist, np.float32)
        sat_profile = ha.sum(axis=0) if ha.ndim == 2 else ha.ravel()[h_bins:]
        sat_peak = float(np.argmax(sat_profile) * (256.0 / max(len(sat_profile), 1)))
        if t.team == TEAM_A: sat_a_list.append(sat_peak)
        elif t.team == TEAM_B: sat_b_list.append(sat_peak)
    if sat_a_list and sat_b_list:
        sat_delta = abs(float(np.median(sat_a_list)) - float(np.median(sat_b_list)))
        print(f"[squad] sat_delta={sat_delta:.1f} (min={CFG.COLOUR_SWAP_MIN_SAT_DELTA})")
        if sat_delta < CFG.COLOUR_SWAP_MIN_SAT_DELTA:
            print("[squad] saturation too similar, skipping swap")
            return False

    bin_width  = 180.0 / h_bins
    centers    = (np.arange(h_bins) + 0.5) * bin_width
    jsk_mask   = (centers > 10) & (centers < 80)
    opp_mask   = (centers > 85) & (centers < 135)

    def _bands(acc):
        total = float(acc.sum())
        if total <= 1e-6: return 0.0, 0.0
        p = acc / total
        return float(p[jsk_mask].sum()), float(p[opp_mask].sum())

    jsk_a, opp_a = _bands(team_hue_acc[TEAM_A])
    jsk_b, opp_b = _bands(team_hue_acc[TEAM_B])
    h_a = (int(np.argmax(team_hue_acc[TEAM_A])) + 0.5) * bin_width
    h_b = (int(np.argmax(team_hue_acc[TEAM_B])) + 0.5) * bin_width
    print(f"[squad] team_a peak_hue={h_a:.1f}°  team_b peak_hue={h_b:.1f}°")
    print(f"[squad] team_a jsk={jsk_a:.2f} opp={opp_a:.2f} | "
          f"team_b jsk={jsk_b:.2f} opp={opp_b:.2f}")

    need_swap  = False
    score_a    = jsk_a - opp_a
    score_b    = jsk_b - opp_b
    margin     = CFG.COLOUR_SWAP_MIN_SCORE_MARGIN
    if (not (jsk_a > opp_a)) and (jsk_b > opp_b):
        need_swap = True
        print(f"[squad] team_a not JSK, team_b is → swapping")
    elif (opp_a > jsk_a) and not (jsk_b > opp_b):
        need_swap = True
        print(f"[squad] team_a is OA → swapping")
    elif score_b > score_a + margin:
        need_swap = True
        print(f"[squad] team_b more JSK by score ({score_a:.2f} vs {score_b:.2f}) → swapping")
    else:
        print(f"[squad] no swap needed (score_a={score_a:.2f}, score_b={score_b:.2f})")

    if need_swap:
        for t in tracklets.values():
            if t.team == TEAM_A: t.team = TEAM_B
            elif t.team == TEAM_B: t.team = TEAM_A
        squad_registry.team_a_squad,    squad_registry.team_b_squad    = (
            squad_registry.team_b_squad,    squad_registry.team_a_squad)
        squad_registry.team_a_by_jersey, squad_registry.team_b_by_jersey = (
            squad_registry.team_b_by_jersey, squad_registry.team_a_by_jersey)
        squad_registry.team_a_name,      squad_registry.team_b_name      = (
            squad_registry.team_b_name,      squad_registry.team_a_name)
    return need_swap


# ══════════════════════════════════════════════════════════════════════════════
#  SEGMENT / CLI
# ══════════════════════════════════════════════════════════════════════════════

def resolve_segment(args, fps, total_frames):
    end_frame = total_frames - 1
    if args.start_min is not None:
        start_sec   = args.start_min * 60.0
        start_frame = max(0, int(start_sec * fps))
        if args.duration_min is not None:
            end_frame = min(total_frames-1, int((start_sec+args.duration_min*60)*fps))
        elif args.duration_sec is not None:
            end_frame = min(total_frames-1, int((start_sec+args.duration_sec)*fps))
    elif args.start_sec is not None:
        start_frame = max(0, int(args.start_sec * fps))
        if args.end_sec is not None:
            end_frame = min(total_frames-1, int(args.end_sec*fps))
        elif args.duration_sec is not None:
            end_frame = min(total_frames-1, int((args.start_sec+args.duration_sec)*fps))
    elif args.start_frame is not None:
        start_frame = max(0, args.start_frame)
        if args.end_frame is not None:
            end_frame = min(total_frames-1, args.end_frame)
    else:
        start_frame = 0
    return start_frame, end_frame


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Football Re-ID pipeline v12.2-refactored',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--video',      required=True)
    p.add_argument('--detections', required=True)
    p.add_argument('--output',     default=None)

    s = p.add_argument_group('Segment')
    s.add_argument('--start-min',    type=float, default=None)
    s.add_argument('--duration-min', type=float, default=None)
    s.add_argument('--duration-sec', type=float, default=None)
    s.add_argument('--start-sec',    type=float, default=None)
    s.add_argument('--end-sec',      type=float, default=None)
    s.add_argument('--start-frame',  type=int,   default=None)
    s.add_argument('--end-frame',    type=int,   default=None)

    e = p.add_argument_group('Embedder')
    e.add_argument('--embedder',      choices=['dino','osnet','histogram','bfap'],
                   default='osnet')
    e.add_argument('--osnet-model',   default=CFG.OSNET_MODEL)
    e.add_argument('--osnet-weights', default=None)
    e.add_argument('--bfap-checkpoint', default=None,
                   help='Path to bfap_last.pt checkpoint '
                        '(auto-detected from ./bfap_last.pt when not set).')
    e.add_argument('--bfap-pose',     choices=['auto', 'movenet', 'none'], default='none',
                   help='Pose estimator for BFAP: auto=try MoveNet, movenet=require MoveNet, '
                        'none=appearance-only (default, avoids 3h CPU runtime).')
    e.add_argument('--bfap-w-embedding', type=float, default=None,
                   help='W_EMBEDDING override when --embedder bfap is used '
                        f'(default: CFG.BFAP_W_EMBEDDING = {CFG.BFAP_W_EMBEDDING}).')
    e.add_argument('--bfap-batch-size', type=int, default=None,
                   help='Crops per GPU batch for BFAP+MoveNet '
                        f'(default: CFG.BFAP_EMBEDDER_BATCH_SIZE = {CFG.BFAP_EMBEDDER_BATCH_SIZE}). '
                        'Reduce if you hit GPU OOM.')
    e.add_argument('--bfap-sim-calib', default=None, metavar='ALPHA,BETA',
                   help='Override the BFAP embedding similarity affine calibration. '
                        'Format: "alpha,beta" e.g. "1.7,-0.22". '
                        'Applied as s\' = clip(alpha*s + beta, -1, 1). '
                        'Default when --embedder bfap: "1.7,-0.22".')
    e.add_argument('--bfap-no-calib', action='store_true',
                   help='Disable BFAP similarity calibration entirely '
                        '(use raw cosine similarities, expects degraded merging).')
    e.add_argument('--body-mask-method', choices=['border_cc','grabcut','hsv','none'],
                   default=CFG.BODY_MASK_METHOD)
    e.add_argument('--export-tracklet-gallery', action='store_true',
                   help='Disabled-by-default BFAP-only export of runtime tracklet feature banks.')
    e.add_argument('--tracklet-gallery-output-dir', default=None,
                   help='Output directory for --export-tracklet-gallery.')
    e.add_argument('--tracklet-gallery-include-provenance', action='store_true',
                   help='Write detailed BFAP gallery provenance metadata.')

    pm = p.add_argument_group('Pitch')
    pm.add_argument('--no-pitch',             action='store_true')
    pm.add_argument('--gk-pitch-x-threshold', type=float, default=CFG.GK_PITCH_X_THRESHOLD)

    t = p.add_argument_group('Matching')
    t.add_argument('--merge-threshold',     type=float, default=CFG.MERGE_THRESHOLD)
    t.add_argument('--agglom-threshold',    type=float, default=CFG.AGGLOM_THRESHOLD)
    t.add_argument('--max-gap-frames',      type=int,   default=CFG.MAX_REID_GAP_FRAMES)
    t.add_argument('--min-tracklet-frames', type=int,   default=CFG.MIN_TRACKLET_FRAMES)
    t.add_argument('--gallery-stride',      type=int,   default=CFG.GALLERY_FRAME_STRIDE)
    t.add_argument('--iou-exclusion',       type=float, default=CFG.IOU_EXCLUSION_THRESHOLD)

    mt = p.add_argument_group('Provisional micro-tracklets')
    mt.add_argument('--enable-provisional-microtracklets', action='store_true',
                    help='Analysis-only: allow high-quality short fragments to attach to existing stable ReIDs.')
    mt.add_argument('--microtracklet-min-frames', type=int, default=1)
    mt.add_argument('--microtracklet-max-frames', type=int, default=9)
    mt.add_argument('--microtracklet-max-gap-frames', type=int, default=90)
    mt.add_argument('--microtracklet-min-role-purity', type=float, default=0.8)
    mt.add_argument('--microtracklet-min-detection-confidence', type=float, default=0.25)
    mt.add_argument('--microtracklet-min-crop-height', type=float, default=32.0)
    mt.add_argument('--microtracklet-min-bfap-reliability', type=float, default=0.15)
    mt.add_argument('--microtracklet-min-assignment-margin', type=float, default=0.08)
    mt.add_argument('--microtracklet-debug-dir', default=None)

    sp = p.add_argument_group('Intra-split')
    sp.add_argument('--intra-split-threshold',  type=float, default=CFG.INTRA_SPLIT_THRESHOLD)
    sp.add_argument('--intra-split-min-frames', type=int,   default=CFG.INTRA_SPLIT_MIN_FRAMES)
    sp.add_argument('--no-intra-split',         action='store_true')

    zm = p.add_argument_group('Zoom detection')
    zm.add_argument('--zoom-area-ratio',   type=float, default=CFG.ZOOM_AREA_RATIO_THRESH)
    zm.add_argument('--zoom-gap-frames',   type=int,   default=CFG.ZOOM_GAP_FRAMES)
    zm.add_argument('--no-zoom-detection', action='store_true')

    cond = p.add_argument_group('Identity Conditioner')
    cond.add_argument('--no-conditioner',        action='store_true')
    cond.add_argument('--no-jersey-hists',        action='store_true')
    cond.add_argument('--jersey-hist-stride',     type=int,   default=CFG.CONDITIONER_JERSEY_HIST_STRIDE)
    cond.add_argument('--cond-proto-min-dets',    type=int,   default=CFG.CONDITIONER_PROTO_MIN_DETS)
    cond.add_argument('--cond-infer-min-margin',  type=float, default=CFG.CONDITIONER_INFER_MIN_MARGIN)
    cond.add_argument('--cond-jersey-weight',     type=float, default=CFG.CONDITIONER_JERSEY_WEIGHT)
    cond.add_argument('--cond-prelim-sim',        type=float, default=CFG.CONDITIONER_PRELIM_SIM)
    cond.add_argument('--cond-prelim-max-gap',    type=int,   default=CFG.CONDITIONER_PRELIM_MAX_GAP)
    cond.add_argument('--cond-prop-conf',         type=float, default=CFG.CONDITIONER_PROP_CONF)
    cond.add_argument('--cond-prop-min-votes',    type=int,   default=CFG.CONDITIONER_PROP_MIN_VOTES)
    cond.add_argument('--cond-gk-spatial',        type=float, default=CFG.CONDITIONER_GK_SPATIAL)
    cond.add_argument('--cond-gk-merge-sim',      type=float, default=CFG.CONDITIONER_GK_MERGE_SIM)
    cond.add_argument('--cond-max-referees',      type=int,   default=CFG.CONDITIONER_MAX_REFEREES)
    cond.add_argument('--cond-min-ref-dur',       type=int,   default=CFG.CONDITIONER_MIN_REF_DUR)
    cond.add_argument('--no-cond-second-pass',    action='store_true')
    cond.add_argument('--conditioner-debug-dir',  default=None)

    rr = p.add_argument_group('Re-ranking')
    rr.add_argument('--rerank-k',      type=int,   default=CFG.RERANK_K)
    rr.add_argument('--rerank-lambda', type=float, default=CFG.RERANK_LAMBDA)
    rr.add_argument('--no-rerank',     action='store_true')

    ab = p.add_argument_group('Absorption')
    ab.add_argument('--absorb-frames', type=int,   default=CFG.SHORT_ABSORB_FRAMES)
    ab.add_argument('--absorb-thresh', type=float, default=CFG.SHORT_ABSORB_THRESH)
    ab.add_argument('--no-absorb',     action='store_true')

    sm = p.add_argument_group('Smoothing')
    sm.add_argument('--smooth-window', type=int, default=CFG.SMOOTH_WINDOW_FRAMES)
    sm.add_argument('--no-smooth',     action='store_true')

    sq = p.add_argument_group('Squad')
    sq.add_argument('--squad-kabylie', default=None)
    sq.add_argument('--squad-akbou',   default=None)
    sq.add_argument('--team-a-name',   default='JS Kabylie')
    sq.add_argument('--team-b-name',   default='Olympique Akbou')
    sq.add_argument('--no-squad',      action='store_true')
    sq.add_argument('--squad-swap',    action='store_true')

    m = p.add_argument_group('Minimap')
    m.add_argument('--minimap-width',    type=int, default=CFG.ZONE_MINIMAP_WIDTH)
    m.add_argument('--minimap-height',   type=int, default=CFG.ZONE_MINIMAP_HEIGHT)
    m.add_argument('--minimap-position',
                   choices=['top_left','top_right','bottom_left','bottom_right'],
                   default=CFG.ZONE_MINIMAP_POSITION)

    c = p.add_argument_group('Checkpoint')
    c.add_argument('--checkpoint-dir', default=None)
    c.add_argument('--no-checkpoint',  action='store_true')
    c.add_argument('--resume',         action='store_true')

    d = p.add_argument_group('Debug')
    d.add_argument('--debug-dir', default=None)
    d.add_argument('--no-debug',  action='store_true')
    d.add_argument('--verbose-progress', action='store_true',
                   help='Print per-frame gallery/match/render progress lines '
                        'and per-pair debug lines (default: suppressed)')
    d.add_argument('--trace-role', default=None,
                   help='Optional disabled-by-default continuity trace role filter.')
    d.add_argument('--trace-track-id', default=None,
                   help='Optional disabled-by-default continuity trace tracklet/raw track filter.')
    d.add_argument('--trace-reid-id', default=None,
                   help='Optional disabled-by-default continuity trace ReID filter.')
    d.add_argument('--trace-output-dir', default=None,
                   help='Optional trace output directory. No trace is written unless a trace filter is set.')
    d.add_argument('--trace-continuity-only', action='store_true',
                   help='When tracing is enabled, restrict logs to continuity decisions.')

    ht = p.add_argument_group('Half-time')
    ht.add_argument('--half-time-frame', type=int, default=None,
                    help='Frame index of the half-time split.  When set, '
                         'long-gap zone comparison mirrors pitch_x for groups '
                         'from opposite halves.  Auto-estimated for full-match '
                         'segments when not provided.')

    p.add_argument('--no-probe',     action='store_true')
    p.add_argument('--export-jsonl', action='store_true')
    return p.parse_args(argv)


# ══════════════════════════════════════════════════════════════════════════════
#  IMPORT SMOKE-TEST
# ══════════════════════════════════════════════════════════════════════════════

def _verify_imports():
    """Smoke-test sub-module symbols before starting the heavy pipeline.
    [player_reid_pipeline.py]
    """
    required = {
        'pipeline_score_utils':  ['cosine', 'cosine_np', 'bank_sim',
                                   'team_score', 'position_score',
                                   'dimension_score', 'group_position_ok',
                                   'groups_overlap', 'box_iou', 'det_area'],
        'pipeline_export_utils': ['write_csv', 'export_jsonl',
                                   'export_shared_reid_groups',
                                   'export_body_part_samples'],
        'pipeline_render_utils': ['pick_color', 'draw_box'],
        'pipeline_tracklet':     ['Tracklet', 'compute_tracklet_spatial',
                                   'finalise_tracklet_role',
                                   'intra_tracklet_stability_pass'],
        'pipeline_gallery':      ['extract_gallery', 'load_detections',
                                   'build_embedder'],
        'pipeline_matching':     ['pair_score', 'run_graph_matching',
                                   'agglomerative_pass'],
        'pipeline_validation':   ['validate_and_fix_reid', 'recalibrate_roles'],
        'pipeline_reliability':  ['compute_tracklet_quality',
                                   'compute_merge_confidence'],
    }
    for mod_name, symbols in required.items():
        mod = importlib.import_module(mod_name)
        for sym in symbols:
            if not hasattr(mod, sym):
                raise ImportError(
                    f"[startup] MISSING: {mod_name}.{sym} — "
                    f"check for renamed/removed functions after refactor")
    print("[startup] import smoke-test passed")


def consolidate_reids_by_assignment(tracklets, tid_to_reid, assignments):
    """Iteration 5 Task A: collapse reid groups the squad assignment mapped to
    the same (team, jersey) into a single canonical reid_id, so the final
    identity count reflects the roster (~22 + 2 GK + refs) instead of the
    fragmented bottom-up clustering.  Temporally-overlapping reids are never
    merged (a player cannot be in two places at once).
    [player_reid_pipeline.py]
    """
    from collections import defaultdict as _dd
    key_to_reids = _dd(list)
    for rid, a in assignments.items():
        if a.get('confidence') == 'unassigned':
            continue
        jersey = a.get('jersey')
        if jersey is None:
            continue
        key_to_reids[(a.get('team'), jersey)].append(rid)

    reid_to_tids = _dd(list)
    for tid, rid in tid_to_reid.items():
        reid_to_tids[rid].append(tid)

    _cons_tol = getattr(CFG, 'CONSOLIDATE_OVERLAP_MAX_FRAMES', 0)

    def _intervals(rid):
        ivs = []
        for tid in reid_to_tids.get(rid, []):
            t = tracklets.get(tid)
            if t is not None and t.start_frame is not None and t.end_frame is not None:
                ivs.append((int(t.start_frame), int(t.end_frame)))
        return ivs

    def _pairs_overlap(ivs_a, ivs_b):
        """Return True if ANY pair (a in ivs_a, b in ivs_b) overlaps by more
        than _cons_tol frames."""
        for s1, e1 in ivs_a:
            for s2, e2 in ivs_b:
                if min(e1, e2) - max(s1, s2) > _cons_tol:
                    return True
        return False

    n_rejected = 0
    remap = {}
    for key, rids in key_to_reids.items():
        if len(rids) < 2:
            continue
        rids_sorted = sorted(rids)
        canonical = rids_sorted[0]
        canon_ivs = _intervals(canonical)
        for rid in rids_sorted[1:]:
            ivs = _intervals(rid)
            # ALL-PAIRS check: merge is only safe if the candidate has zero
            # overlap with EVERY member already merged (not just the canonical
            # representative).
            if _pairs_overlap(canon_ivs, ivs):
                n_rejected += 1
                print(f"[consolidate] reject merge rid={rid} -> canonical={canonical} "
                      f"for player={key} (overlap > {_cons_tol}f)")
                continue
            remap[rid] = canonical
            canon_ivs = canon_ivs + ivs

    if not remap:
        print(f"[consolidate] no reids merged by assignment (rejected={n_rejected})")
        return tid_to_reid

    before = len(set(tid_to_reid.values()))
    new_map = {tid: remap.get(rid, rid) for tid, rid in tid_to_reid.items()}
    after = len(set(new_map.values()))
    print(f"[consolidate] reids {before} -> {after} ({len(remap)} groups merged, "
          f"{n_rejected} rejected for overlap)")
    return new_map


def remove_overcrowded_assignments(
    assignments, tracklets, tid_to_reid, by_frame,
    start_frame, end_frame, CFG,
    team_a='team_a', team_b='team_b', unknown='unknown',
):
    """Remove marginal assignments from overcrowded windows.

    Improvements over the inline block in main():
      - Also removes 'em_medium' when window count > MAX + OVERCROWD_MEDIUM_GRACE
      - Removes 'propagated' assignments (lowest priority) before em_medium
      - Sorts removal candidates by score ascending so weakest go first
      - Stops removing once the window count is at or below the cap
    [player_reid_pipeline.py — drop-in for inline overcrowding block]
    """
    frame_list = sorted(fi for fi in by_frame if start_frame <= fi <= end_frame)
    hard_cap   = CFG.MAX_PLAYERS_PER_TEAM
    # How many em_medium may remain over cap before we remove them too
    medium_grace = getattr(CFG, 'OVERCROWD_MEDIUM_GRACE', 1)

    n_removed = 0
    for idx in range(0, len(frame_list), CFG.OVERCROWD_WINDOW_FRAMES):
        window = frame_list[idx:idx + CFG.OVERCROWD_WINDOW_FRAMES]
        if not window:
            continue
        seen_a, seen_b = set(), set()
        for fi in window:
            for d in by_frame.get(fi, []):
                tid  = d['track_id']
                rid  = tid_to_reid.get(tid, tid)
                t    = tracklets.get(tid)
                team = t.team if t else unknown
                if team == team_a:
                    seen_a.add(rid)
                elif team == team_b:
                    seen_b.add(rid)

        for team, seen in ((team_a, seen_a), (team_b, seen_b)):
            if len(seen) <= hard_cap:
                continue
            excess = len(seen) - hard_cap

            # Rank candidates by removal priority (propagated first, then em_weak,
            # then em_medium if still over cap + grace).  Within each tier sort
            # by score ascending (weakest first).
            def _priority(rid):
                a = assignments.get(rid, {})
                conf  = a.get('confidence', '')
                score = a.get('score_winner', 0.0)
                if conf == 'propagated':
                    return (0, score)
                if conf == 'em_weak':
                    return (1, score)
                if conf in ('LOW', 'unassigned'):
                    return (2, score)
                if conf == 'em_medium':
                    return (3, score)
                return (99, score)

            candidates = sorted(
                [rid for rid in seen
                 if rid in assignments
                 and assignments[rid].get('confidence') not in (
                     'unassigned', 'em_high', 'HIGH')],
                key=_priority,
            )

            removed_this = 0
            for rid in candidates:
                if removed_this >= excess:
                    break
                a    = assignments[rid]
                conf = a.get('confidence', '')
                # Always remove propagated / em_weak / LOW
                if conf in ('propagated', 'em_weak', 'LOW'):
                    a['confidence']    = 'unassigned'
                    a['position']      = 'Unknown'
                    a['justification'] += '; overcrowded_removed'
                    removed_this += 1
                    n_removed    += 1
                # Remove em_medium only if still over cap + grace
                elif conf == 'em_medium':
                    remaining_excess = (
                        len(seen) - hard_cap - medium_grace - removed_this)
                    if remaining_excess > 0:
                        a['confidence']    = 'unassigned'
                        a['position']      = 'Unknown'
                        a['justification'] += '; overcrowded_removed_medium'
                        removed_this += 1
                        n_removed    += 1

    if n_removed:
        print(f"[fix] overcrowding: removed {n_removed} marginal assignments")
    return n_removed


def _attach_orphan_reids(tracklets, tid_to_reid, assignments):
    """Task D: merge unassigned/removed reids into nearest compatible
    same-team identity (embedding similarity + temporal non-overlap)."""
    from collections import defaultdict as _dd
    rid_to_tids = _dd(list)
    for tid, rid in tid_to_reid.items():
        rid_to_tids[rid].append(tid)

    orphan_rids = [rid for rid, a in assignments.items()
                   if a.get('confidence') == 'unassigned']
    if not orphan_rids:
        return

    def _centroid(tids):
        feats = [tracklets[t].mean_feat for t in tids
                 if t in tracklets and tracklets[t].mean_feat is not None]
        if not feats:
            return None
        c = np.mean(feats, axis=0)
        n = np.linalg.norm(c)
        return c / n if n > 1e-8 else None

    def _intervals(tids):
        ivs = []
        for tid in tids:
            t = tracklets.get(tid)
            if t is not None and t.start_frame is not None and t.end_frame is not None:
                ivs.append((t.start_frame, t.end_frame))
        return ivs

    n_attached = 0
    for rid in orphan_rids:
        tids = rid_to_tids.get(rid, [])
        if not tids:
            continue
        team = assignments[rid].get('team')
        if team not in (TEAM_A, TEAM_B):
            continue

        orphan_c = _centroid(tids)
        if orphan_c is None:
            continue

        best_score, best_target = -1.0, None
        for target_rid, target_a in assignments.items():
            if target_rid == rid or target_a.get('confidence') == 'unassigned':
                continue
            if target_a.get('team') != team:
                continue
            target_tids = rid_to_tids.get(target_rid, [])
            target_c = _centroid(target_tids)
            if target_c is None:
                continue
            sim = float(orphan_c @ target_c)
            if sim > best_score:
                best_score, best_target = sim, target_rid

        if best_score >= 0.50 and best_target is not None:
            _cons_tol = getattr(CFG, 'CONSOLIDATE_OVERLAP_MAX_FRAMES', 0)
            orphan_ivs = _intervals(tids)
            target_tids_all = rid_to_tids.get(best_target, [])
            target_ivs = _intervals(target_tids_all)
            # Check orphan against EVERY member of the target identity,
            # not just a representative centroid/interval.
            overlap = any(
                min(e1, e2) - max(s1, s2) > _cons_tol
                for s1, e1 in orphan_ivs for s2, e2 in target_ivs
            )
            if not overlap:
                for tid in tids:
                    tid_to_reid[tid] = best_target
                n_attached += 1

    if n_attached:
        after = len(set(tid_to_reid.values()))
        print(f"[attach] merged {n_attached} orphan reids; total reids={after}")


def _collapse_referee_reids(tracklets, tid_to_reid):
    """Task D: merge over-split referee reids into one canonical."""
    from collections import defaultdict as _dd
    rid_to_tids = _dd(list)
    for tid, rid in tid_to_reid.items():
        rid_to_tids[rid].append(tid)

    ref_rids = set()
    for rid, tids in rid_to_tids.items():
        if any(tracklets.get(tid) and (tracklets[tid].team == REFEREE or
               tracklets[tid].role == 'referee') for tid in tids):
            ref_rids.add(rid)

    if len(ref_rids) < 2:
        return tid_to_reid

    def _duration(rid):
        total = 0
        for tid in rid_to_tids.get(rid, []):
            t = tracklets.get(tid)
            if t and t.start_frame is not None and t.end_frame is not None:
                total += t.end_frame - t.start_frame
        return total

    sorted_rids = sorted(ref_rids, key=_duration, reverse=True)
    canonical = sorted_rids[0]

    def _intervals(rid):
        ivs = []
        for tid in rid_to_tids.get(rid, []):
            t = tracklets.get(tid)
            if t and t.start_frame is not None and t.end_frame is not None:
                ivs.append((t.start_frame, t.end_frame))
        return ivs

    _cons_tol = getattr(CFG, 'CONSOLIDATE_OVERLAP_MAX_FRAMES', 0)

    def _pairs_overlap(ivs_a, ivs_b):
        for s1, e1 in ivs_a:
            for s2, e2 in ivs_b:
                if min(e1, e2) - max(s1, s2) > _cons_tol:
                    return True
        return False

    canon_ivs = _intervals(canonical)
    n_rejected = 0
    remap = {}
    for rid in sorted_rids[1:]:
        ivs = _intervals(rid)
        if _pairs_overlap(canon_ivs, ivs):
            n_rejected += 1
            print(f"[referee] reject merge rid={rid} -> canonical={canonical} "
                  f"(overlap > {_cons_tol}f)")
            continue
        remap[rid] = canonical
        canon_ivs.extend(ivs)

    if not remap:
        return tid_to_reid

    before = len(set(tid_to_reid.values()))
    new_map = {tid: remap.get(rid, rid) for tid, rid in tid_to_reid.items()}
    after = len(set(new_map.values()))
    print(f"[referee] collapsed {len(remap)} over-split referee reids: "
          f"{before} -> {after} ({n_rejected} rejected for overlap)")
    return new_map


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # Progress messages contain arrows and accents; avoid crashes on legacy Windows consoles (cp1252).
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    _verify_imports()
    args = parse_args()

    # ── Apply CLI overrides to CFG ─────────────────────────────────────────
    CFG.OSNET_MODEL             = args.osnet_model
    CFG.OSNET_WEIGHTS           = args.osnet_weights
    # ── BFAP knobs ───────────────────────────────────────────────────────
    if args.embedder == 'bfap':
        import os as _os
        # Resolve checkpoint path: CLI > ./bfap_last.pt
        _bfap_ckpt = args.bfap_checkpoint
        if _bfap_ckpt is None:
            _default = str(Path(args.video).parent / 'bfap_last.pt')
            _local   = str(Path('bfap_last.pt').resolve())
            for _cand in (_local, _default):
                if _os.path.exists(_cand):
                    _bfap_ckpt = _cand
                    print(f"[bfap] auto-detected checkpoint: {_bfap_ckpt}")
                    break
        if _bfap_ckpt is None:
            print("[warn] --embedder bfap: no checkpoint found; "
                  "pass --bfap-checkpoint path/to/bfap_last.pt")
        CFG.BFAP_CHECKPOINT = _bfap_ckpt
        # TASK A: default pose='none' (appearance-only) to avoid 3h MoveNet CPU runtime.
        # User can override with --bfap-pose auto or movenet.
        CFG.BFAP_POSE       = getattr(args, 'bfap_pose', 'none') or 'none'
        # Use larger batch size for GPU saturation
        if getattr(args, 'bfap_batch_size', None) is not None:
            CFG.EMBEDDER_BATCH_SIZE = args.bfap_batch_size
        else:
            CFG.EMBEDDER_BATCH_SIZE = CFG.BFAP_EMBEDDER_BATCH_SIZE
        print(f"[bfap] EMBEDDER_BATCH_SIZE set to {CFG.EMBEDDER_BATCH_SIZE}")
        # TASK C: Revert W_EMBEDDING to 0.60 (correct default); the affine
        # calibration (not a higher weight) is what handles the scale difference.
        _w_emb = (args.bfap_w_embedding
                  if getattr(args, 'bfap_w_embedding', None) is not None
                  else 0.60)          # fixed: was 0.75 which over-weighted a low-scale signal
        _delta  = _w_emb - CFG.W_EMBEDDING          # surplus vs default
        CFG.W_EMBEDDING  = _w_emb
        # Redistribute the surplus proportionally across the other cues so
        # the four weights still sum to 1.0
        _others = CFG.W_TEAM + CFG.W_POSITION + CFG.W_DIMENSION
        if _others > 1e-6:
            _scale = (1.0 - _w_emb) / _others
            CFG.W_TEAM      = round(CFG.W_TEAM      * _scale, 4)
            CFG.W_POSITION  = round(CFG.W_POSITION  * _scale, 4)
            CFG.W_DIMENSION = round(CFG.W_DIMENSION * _scale, 4)
        print(f"[bfap] fusion weights: W_EMBEDDING={CFG.W_EMBEDDING:.2f} "
              f"W_TEAM={CFG.W_TEAM:.4f} "
              f"W_POSITION={CFG.W_POSITION:.4f} "
              f"W_DIMENSION={CFG.W_DIMENSION:.4f}")
        # TASK C: affine calibration maps BFAP cosine space → OSNet's operating range.
        # Starting affine (1.7, -0.22): BFAP different~0.31→0.30, same~0.60→0.80.
        # Override with --bfap-sim-calib "alpha,beta" or disable with --bfap-no-calib.
        if getattr(args, 'bfap_no_calib', False):
            CFG.EMB_SIM_CALIBRATION = None
            print("[bfap] similarity calibration DISABLED (--bfap-no-calib)")
        else:
            _calib_str = getattr(args, 'bfap_sim_calib', None)
            if _calib_str:
                try:
                    _ca, _cb = [float(x) for x in _calib_str.split(',')]
                    CFG.EMB_SIM_CALIBRATION = (_ca, _cb)
                    print(f"[bfap] similarity calibration from CLI: alpha={_ca}, beta={_cb}")
                except Exception as _exc:
                    print(f"[warn] --bfap-sim-calib parse error ({_exc}); "
                          "using default (1.7, -0.22)")
                    CFG.EMB_SIM_CALIBRATION = (1.7, -0.22)
            else:
                CFG.EMB_SIM_CALIBRATION = (1.7, -0.22)
                print("[bfap] similarity calibration: alpha=1.7, beta=-0.22 "
                      "(maps BFAP same~0.60→0.80, diff~0.31→0.30; "
                      "override with --bfap-sim-calib alpha,beta or --bfap-no-calib)")
    CFG.MERGE_THRESHOLD         = args.merge_threshold
    CFG.AGGLOM_THRESHOLD        = args.agglom_threshold
    CFG.MAX_REID_GAP_FRAMES     = args.max_gap_frames
    CFG.MIN_TRACKLET_FRAMES     = args.min_tracklet_frames
    CFG.GALLERY_FRAME_STRIDE    = args.gallery_stride
    CFG.IOU_EXCLUSION_THRESHOLD = args.iou_exclusion
    CFG.INTRA_SPLIT_THRESHOLD   = args.intra_split_threshold
    CFG.INTRA_SPLIT_MIN_FRAMES  = args.intra_split_min_frames
    CFG.ZOOM_AREA_RATIO_THRESH  = args.zoom_area_ratio
    CFG.ZOOM_GAP_FRAMES         = args.zoom_gap_frames
    CFG.RERANK_K                = args.rerank_k
    CFG.RERANK_LAMBDA           = args.rerank_lambda
    CFG.RERANK_ENABLED          = not args.no_rerank
    CFG.SHORT_ABSORB_FRAMES     = args.absorb_frames
    CFG.SHORT_ABSORB_THRESH     = args.absorb_thresh
    CFG.SMOOTH_WINDOW_FRAMES    = args.smooth_window
    CFG.SMOOTH_ENABLED          = not args.no_smooth
    CFG.USE_PITCH               = not args.no_pitch
    CFG.GK_PITCH_X_THRESHOLD    = args.gk_pitch_x_threshold
    CFG.BODY_MASK_METHOD        = args.body_mask_method
    CFG.ZONE_MINIMAP_WIDTH      = args.minimap_width
    CFG.ZONE_MINIMAP_HEIGHT     = args.minimap_height
    CFG.ZONE_MINIMAP_POSITION   = args.minimap_position
    CFG.CONDITIONER_ENABLED                = not args.no_conditioner
    CFG.CONDITIONER_JERSEY_HISTS           = not args.no_jersey_hists
    CFG.CONDITIONER_JERSEY_HIST_STRIDE     = args.jersey_hist_stride
    CFG.CONDITIONER_PROTO_MIN_DETS         = args.cond_proto_min_dets
    CFG.CONDITIONER_INFER_MIN_MARGIN       = args.cond_infer_min_margin
    CFG.CONDITIONER_JERSEY_WEIGHT          = args.cond_jersey_weight
    CFG.CONDITIONER_PRELIM_SIM             = args.cond_prelim_sim
    CFG.CONDITIONER_PRELIM_MAX_GAP         = args.cond_prelim_max_gap
    CFG.CONDITIONER_PROP_CONF              = args.cond_prop_conf
    CFG.CONDITIONER_PROP_MIN_VOTES         = args.cond_prop_min_votes
    CFG.CONDITIONER_GK_SPATIAL             = args.cond_gk_spatial
    CFG.CONDITIONER_GK_MERGE_SIM           = args.cond_gk_merge_sim
    CFG.CONDITIONER_MAX_REFEREES           = args.cond_max_referees
    CFG.CONDITIONER_MIN_REF_DUR            = args.cond_min_ref_dur
    CFG.CONDITIONER_SECOND_PASS            = not args.no_cond_second_pass
    CFG.TRACE_ROLE              = getattr(args, 'trace_role', None)
    CFG.TRACE_TRACK_ID          = getattr(args, 'trace_track_id', None)
    CFG.TRACE_REID_ID           = getattr(args, 'trace_reid_id', None)
    CFG.TRACE_OUTPUT_DIR        = getattr(args, 'trace_output_dir', None)
    CFG.TRACE_CONTINUITY_ONLY   = bool(getattr(args, 'trace_continuity_only', False))
    CFG.TRACE_ENABLED           = bool(
        CFG.TRACE_OUTPUT_DIR and (CFG.TRACE_ROLE or CFG.TRACE_TRACK_ID or CFG.TRACE_REID_ID)
    )
    if args.no_zoom_detection:
        CFG.ZOOM_AREA_RATIO_THRESH = 1e9

    # ── Boot sub-modules with updated CFG ─────────────────────────────────
    _boot_submodules()
    set_body_crop_min_variance(CFG.BODY_CROP_MIN_VARIANCE)
    from body_part_features import set_body_mask_method
    set_body_mask_method(CFG.BODY_MASK_METHOD)
    _ds_note = (f"downscale=True max_side={CFG.GRABCUT_MAX_SIDE}"
                if getattr(CFG, 'GRABCUT_DOWNSCALE', True) else "downscale=False")
    print(f"[mask] method={CFG.BODY_MASK_METHOD}  {_ds_note}"
          f"  iter={getattr(CFG, 'GRABCUT_ITER', 2)}"
          f"  torso_stride={getattr(CFG, 'TORSO_COLOR_STRIDE', 4)}"
          f"  torso_max_samples={getattr(CFG, 'TORSO_COLOR_MAX_SAMPLES', 30)}")

    # ── Late imports (after _boot_submodules) ──────────────────────────────
    from pipeline_tracklet import (
        Tracklet, compute_tracklet_spatial, finalise_tracklet_role,
        inherit_team_across_zoom_handoff, intra_tracklet_stability_pass,
        suppress_coaches, override_gk_team_from_spatial_consistency,
    )
    from pipeline_gallery import (
        load_detections, detect_pitch_coord_system, inject_pitch_coords,
        probe_camera_motion, build_embedder, extract_gallery,
    )
    from pipeline_reliability import (
        compute_tracklet_quality, compute_zoom_uncertainty,
    )
    from pipeline_matching import (
        build_cooccurrence_exclusion, run_graph_matching,
        agglomerative_pass, apply_reranking_bonus, absorb_short_tracklets,
        reconnect_long_gap_identities,
        build_smoothed_frame_labels,
    )
    from pipeline_validation import (
        validate_and_fix_reid, check_timeline_conflicts,
        check_team_overcrowding, recalibrate_roles,
    )

    # ── Validate inputs ────────────────────────────────────────────────────
    for path in (args.video, args.detections):
        if not Path(path).exists():
            sys.exit(f"[error] not found: {path}")

    # ── Squad registry ─────────────────────────────────────────────────────
    squad_registry = None
    if not args.no_squad:
        ka = JS_KABYLIE_SQUAD
        ak = OLYMPIQUE_AKBOU_SQUAD
        if args.squad_kabylie and Path(args.squad_kabylie).exists():
            ka = json.loads(Path(args.squad_kabylie).read_text(encoding='utf-8'))
        if args.squad_akbou and Path(args.squad_akbou).exists():
            ak = json.loads(Path(args.squad_akbou).read_text(encoding='utf-8'))
        if args.squad_swap:
            ka, ak = ak, ka
            args.team_a_name, args.team_b_name = args.team_b_name, args.team_a_name
        squad_registry = SquadRegistry(ka, ak, args.team_a_name, args.team_b_name)

    # ── Video open ────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"[error] cannot open video: {args.video}")
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[video] {args.video}  |  {total_frames} frames  |  "
          f"{fps:.2f} fps  |  {_fmt(total_frames/fps)}")

    start_frame, end_frame = resolve_segment(args, fps, total_frames)
    if start_frame >= end_frame:
        sys.exit(f"[error] start_frame ({start_frame}) >= end_frame ({end_frame})")

    # ── Half-time split detection ──────────────────────────────────────────────
    seg_duration_s = (end_frame - start_frame) / max(fps, 1.0)
    HALF_TIME_SPLIT_FRAME: Optional[int] = None
    if getattr(args, 'half_time_frame', None) is not None:
        HALF_TIME_SPLIT_FRAME = args.half_time_frame
        print(f"[half-time] split at frame {HALF_TIME_SPLIT_FRAME} (provided via --half-time-frame)")
    elif seg_duration_s >= CFG.FULL_MATCH_DURATION_THRESHOLD_S:
        HALF_TIME_SPLIT_FRAME = start_frame + (end_frame - start_frame) // 2
        print(f"[half-time] split at frame {HALF_TIME_SPLIT_FRAME} (estimated — "
              f"segment {seg_duration_s:.0f}s ≥ threshold {CFG.FULL_MATCH_DURATION_THRESHOLD_S}s)")
    else:
        print(f"[half-time] single-half segment ({seg_duration_s:.0f}s < "
              f"{CFG.FULL_MATCH_DURATION_THRESHOLD_S}s threshold), no split applied")

    stem     = Path(args.video).stem
    seg_desc = (f"frames {start_frame}-{end_frame} "
                f"[{_fmt(start_frame/fps)} → {_fmt(end_frame/fps)}] "
                f"({(end_frame-start_frame)/fps:.1f}s)")
    print(f"[segment] {seg_desc}")

    if args.output is None:
        sm = int(start_frame/fps)//60; ss = int(start_frame/fps)%60
        args.output = f"{stem}_{sm:02d}m{ss:02d}s_reid_v12_2.mp4"

    ckpt = (None if args.no_checkpoint
            else Checkpoint(Path(args.checkpoint_dir or f"{stem}_ckpt_v12_2")))
    if ckpt and args.resume and not ckpt.check_segment_match(start_frame, end_frame):
        print("[ckpt] segment mismatch — starting fresh"); args.resume = False

    debug = debug_dir = None
    if not args.no_debug:
        debug_dir = Path(args.debug_dir or f"{stem}_debug_v12_2")
        debug = DebugLogger(debug_dir, fps)

    t_total  = time.time()
    by_frame = load_detections(args.detections)

    # ── Pitch coordinate system ────────────────────────────────────────────
    shift_x = shift_y = 0.0
    if CFG.USE_PITCH:
        shift_x, shift_y = detect_pitch_coord_system(args.detections)
        if debug:
            debug.summary['pitch_shift_x'] = shift_x
            debug.summary['pitch_shift_y'] = shift_y
        n_pitch = inject_pitch_coords(by_frame, shift_x, shift_y)
        print(f"[pitch] {n_pitch:,} detections have pitch coords")
        if n_pitch == 0:
            CFG.USE_PITCH = False
            print("[pitch] no pitch coords found — falling back to pixel space")

    if not args.no_probe:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        probe_camera_motion(cap, n_frames=min(CFG.PROBE_FRAMES, total_frames-start_frame))

    # ─────────────────────────────────────────────────────────────────────
    #  STAGE 1 — Gallery extraction
    # ─────────────────────────────────────────────────────────────────────
    if args.resume and ckpt and ckpt.has_gallery():
        tracklets = ckpt.load_gallery()
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        for t in tracklets.values():
            compute_tracklet_spatial(t, frame_w, frame_h)
            finalise_tracklet_role(t)
        inherit_team_across_zoom_handoff(tracklets, debug=debug)
        if not args.no_intra_split:
            tracklets = intra_tracklet_stability_pass(tracklets, debug=debug)
            inherit_team_across_zoom_handoff(tracklets, debug=debug)
    else:
        embedder  = build_embedder(args.embedder)
        t0        = time.time()
        tracklets = extract_gallery(cap, by_frame, embedder, start_frame, end_frame, debug=debug)
        print(f"[gallery] done in {time.time()-t0:.1f}s")
        tracklets = suppress_coaches(tracklets, fps)
        inherit_team_across_zoom_handoff(tracklets, debug=debug)
        if not args.no_intra_split:
            tracklets = intra_tracklet_stability_pass(tracklets, debug=debug)
            inherit_team_across_zoom_handoff(tracklets, debug=debug)

        if debug:
            n_body = sum(1 for t in tracklets.values() if t.mean_body_feat is not None)
            debug.log_gallery_coverage(tracklets)
            if CFG.RELIABILITY_ENABLED:
                for t in tracklets.values():
                    compute_tracklet_quality(t)
                    compute_zoom_uncertainty(t)
                debug.write_tracklet_quality(tracklets)
            n_jnl = sum(1 for t in tracklets.values()
                        if getattr(t, 'jersey_number_likelihood', 0.0) > CFG.SQUAD_JERSEY_NUMBER_MIN_LIKELIHOOD)
            debug.summary['n_jersey_number_hints'] = n_jnl
            debug.log_stage('gallery+intra', f'body_feat_coverage={n_body}/{len(tracklets)}')

        if ckpt:
            ckpt.save_meta(start_frame, end_frame, fps)
            ckpt.save_gallery(tracklets)

    # ── Reliability scores on resume ───────────────────────────────────────
    if args.resume and CFG.RELIABILITY_ENABLED and debug:
        for t in tracklets.values():
            if getattr(t, 'quality_score', 0.5) == 0.5:
                compute_tracklet_quality(t)
                compute_zoom_uncertainty(t)
        debug.write_tracklet_quality(tracklets)

    override_gk_team_from_spatial_consistency(tracklets)

    # ─────────────────────────────────────────────────────────────────────
    #  STAGE 3 — Identity Graph Conditioner
    # ─────────────────────────────────────────────────────────────────────
    extra_constraints: Set[Tuple[int,int]]  = set()
    forced_merges:     List[FrozenSet[int]] = []
    jersey_hists = None

    if CFG.CONDITIONER_ENABLED:
        if args.resume and ckpt and ckpt.has_conditioned():
            tracklets, extra_constraints, forced_merges = ckpt.load_conditioned()
            if debug:
                debug.summary.update({
                    'conditioner_enabled': True,
                    'conditioner_extra_constraints': len(extra_constraints),
                    'conditioner_forced_merges': len(forced_merges),
                })
        else:
            if CFG.CONDITIONER_JERSEY_HISTS:
                jersey_hists = collect_jersey_histograms(
                    cap, by_frame, tracklets, start_frame, end_frame,
                    sample_stride=CFG.CONDITIONER_JERSEY_HIST_STRIDE,
                    use_2d_hist=CFG.CONDITIONER_USE_2D_HIST,
                    mask_method=CFG.BODY_MASK_METHOD)
            cond_debug_dir = None
            if debug_dir is not None:
                cond_debug_dir = (Path(args.conditioner_debug_dir)
                                  if args.conditioner_debug_dir else debug_dir)
            t0 = time.time()
            tracklets, extra_constraints, forced_merges = run_identity_conditioner(
                tracklets, fps, jersey_hists=jersey_hists,
                debug_dir=cond_debug_dir,
                proto_min_dets=CFG.CONDITIONER_PROTO_MIN_DETS,
                infer_min_margin=CFG.CONDITIONER_INFER_MIN_MARGIN,
                jersey_infer_weight=CFG.CONDITIONER_JERSEY_WEIGHT,
                prelim_sim_thresh=CFG.CONDITIONER_PRELIM_SIM,
                prelim_max_gap=CFG.CONDITIONER_PRELIM_MAX_GAP,
                propagation_conf=CFG.CONDITIONER_PROP_CONF,
                propagation_min_votes=CFG.CONDITIONER_PROP_MIN_VOTES,
                gk_spatial_threshold=CFG.CONDITIONER_GK_SPATIAL,
                gk_merge_sim=CFG.CONDITIONER_GK_MERGE_SIM,
                max_real_referees=CFG.CONDITIONER_MAX_REFEREES,
                min_ref_duration=CFG.CONDITIONER_MIN_REF_DUR,
                second_pass=CFG.CONDITIONER_SECOND_PASS,
                constraint_max_per_tracklet=CFG.CONSTRAINT_MAX_PER_TRACKLET,
                constraint_emb_threshold=0.45)
            print(f"[conditioner] done in {time.time()-t0:.1f}s")
            if debug:
                debug.summary.update({
                    'conditioner_enabled': True,
                    'conditioner_extra_constraints': len(extra_constraints),
                    'conditioner_forced_merges': len(forced_merges),
                })
                debug.audit_forced_merges(tracklets, forced_merges)
                debug.log_stage('conditioner',
                                f'constraints={len(extra_constraints)} '
                                f'forced_sets={len(forced_merges)}')
            if ckpt:
                ckpt.save_conditioned(tracklets, extra_constraints, forced_merges)
    else:
        print("[conditioner] skipped (--no-conditioner)")
        if debug:
            debug.summary['conditioner_enabled'] = False

    # ─────────────────────────────────────────────────────────────────────
    #  STAGE 4 — Graph Matching
    # ─────────────────────────────────────────────────────────────────────
    merge_edges: dict = {}
    temporal_overlap_set: Set[Tuple[int, int]] = set()
    exclusion_sources: Optional[dict] = None

    if args.resume and ckpt and ckpt.has_reid():
        loaded = ckpt.load_reid()
        if isinstance(loaded, tuple):
            tid_to_reid, merge_edges, cluster_conf_map, temporal_overlap_set = loaded
        else:
            tid_to_reid = loaded; cluster_conf_map = None
        exclusions = build_cooccurrence_exclusion(by_frame, start_frame, end_frame,
                                                   tracklets=tracklets)
        if extra_constraints:
            exclusions |= extra_constraints
        exclusion_sources = {
            'iou': build_cooccurrence_exclusion(by_frame, start_frame, end_frame,
                                                tracklets=tracklets),
            'conditioner': set(extra_constraints) if extra_constraints else set(),
            'temporal': temporal_overlap_set or set(),
            'merged': exclusions,
        }
    else:
        t0 = time.time()
        result = run_graph_matching(
            tracklets, fps, by_frame, start_frame, end_frame,
            extra_constraints=extra_constraints,
            forced_merges=forced_merges, debug=debug)
        tid_to_reid, exclusions, merge_edges, cluster_conf_map, \
            temporal_overlap_set, exclusion_sources = result
        print(f"[match] done in {time.time()-t0:.1f}s")
        if debug and merge_edges:
            debug.write_merge_risk_audit(merge_edges)
        if ckpt:
            ckpt.save_reid(tid_to_reid, merge_edges=merge_edges,
                           cluster_conf_map=cluster_conf_map,
                           temporal_overlap_set=temporal_overlap_set)
        if debug:
            debug.build_miss_link_rows(
                tracklets, tid_to_reid, exclusions, fps,
                temporal_overlap_set=temporal_overlap_set,
                cluster_confidence_map=cluster_conf_map,
                exclusion_sources=exclusion_sources)

    # ─────────────────────────────────────────────────────────────────────
    #  STAGE 5 — Agglomerative + Rerank + Absorb
    # ─────────────────────────────────────────────────────────────────────
    if args.resume and ckpt and ckpt.has_agglom():
        tid_to_reid = ckpt.load_agglom()
    else:
        tid_to_reid = agglomerative_pass(tracklets, tid_to_reid, exclusions, fps, debug=debug)
        if debug:
            debug.write_agglom_gap_report(tid_to_reid, tracklets, fps)
        if CFG.RERANK_ENABLED:
            tid_to_reid = apply_reranking_bonus(tracklets, tid_to_reid, exclusions, fps, debug=debug)
        if not args.no_absorb:
            tid_to_reid = absorb_short_tracklets(tracklets, tid_to_reid, fps, debug=debug)
        # Long-gap identity reconnection: targets reid groups separated by gaps
        # larger than what graph-matching + agglomerative passes cover, using
        # pitch-zone occupancy profiles + floored embedding similarity. Runs here
        # so that any new merges (there should be none with temporal conflicts) are
        # still caught by validate_and_fix_reid in Stage 6.
        tid_to_reid = reconnect_long_gap_identities(
            tracklets, tid_to_reid, exclusions, fps,
            by_frame, start_frame, end_frame, debug=debug,
            half_time_split_frame=HALF_TIME_SPLIT_FRAME,
            verbose_progress=getattr(args, 'verbose_progress', False))
        if ckpt:
            ckpt.save_agglom(tid_to_reid)

    # ─────────────────────────────────────────────────────────────────────
    #  STAGE 6 — Validation
    # ─────────────────────────────────────────────────────────────────────
    tid_to_reid = validate_and_fix_reid(
        tid_to_reid, by_frame, start_frame, end_frame,
        merge_edges=merge_edges, tracklets=tracklets, debug=debug)
    if debug:
        debug.log_stage('validate_collisions',
                        f'collisions_fixed={debug.summary.get("n_collisions_fixed",0)} '
                        f'edges_removed={debug.summary.get("n_edges_removed_in_surgery",0)} '
                        f'identities_preserved={debug.summary.get("n_identities_preserved",0)}')
        debug.write_identity_stability(tracklets, tid_to_reid)
    n_conflicts = check_timeline_conflicts(tracklets, tid_to_reid, debug=debug)
    check_team_overcrowding(tracklets, tid_to_reid, by_frame, start_frame, end_frame, fps, debug=debug)

    # ─────────────────────────────────────────────────────────────────────
    #  STAGE 7 — Role Re-Calibration
    # ─────────────────────────────────────────────────────────────────────
    # CHANGE 2: build jersey_prototypes from conditioner's output so that
    # recalibrate_roles can pass the jersey subset to compute_gk_confidence.
    # jersey_hists is already in scope (set in Stage 3); prototypes are rebuilt
    # here using the same function the conditioner uses so they reflect the
    # final post-conditioner tracklet state.
    jersey_prototypes: Optional[dict] = None
    if jersey_hists:
        from identity_conditioner import build_team_prototypes as _build_protos
        _full_protos = _build_protos(tracklets, jersey_hists=jersey_hists)
        jersey_prototypes = _full_protos.get("jersey")   # {team_a/team_b/referee: hist}

    n_gk_calib, n_gk_demoted, gk_confs, role_ent = recalibrate_roles(
        tracklets, tid_to_reid, fps, debug=debug,
        jersey_hists=jersey_hists, jersey_prototypes=jersey_prototypes)
    if debug:
        debug.summary['n_goalkeeper']      = sum(1 for t in tracklets.values() if t.is_goalkeeper)
        debug.summary['n_gk_recalibrated'] = n_gk_calib
        debug.summary['n_gk_demoted']      = n_gk_demoted

    # WS-B: GK color score summary (printed by default when jersey hists available)
    if jersey_hists and jersey_prototypes:
        from pipeline_tracklet import compute_gk_confidence as _cgkc
        for _team_label, _team_str in ((TEAM_A, 'team_a'), (TEAM_B, 'team_b')):
            _cands = sorted(
                [(t.track_id, getattr(t, 'gk_confidence', 0.0),
                  getattr(t, 'median_pitch_x', None))
                 for t in tracklets.values()
                 if t.team == _team_label and not t.is_goalkeeper
                 and getattr(t, 'gk_confidence', 0.0) > 0.25],
                key=lambda x: x[1], reverse=True)[:3]
            _gks = [(t.track_id, t.gk_confidence, getattr(t, 'median_pitch_x', None))
                    for t in tracklets.values()
                    if t.team == _team_label and t.is_goalkeeper]
            _all = _gks + _cands
            if _all:
                _parts = [f"tid={tid} gk_conf={conf:.3f} px={f'{px:.1f}' if px else 'N/A'}"
                          for tid, conf, px in _all[:3]]
                print(f"[recalibrate] GK color scores: {_team_str} candidates=[{', '.join(_parts)}]")

    # ─────────────────────────────────────────────────────────────────────
    #  STAGE 8 — Temporal Smoothing
    # ─────────────────────────────────────────────────────────────────────
    smoothed_labels = {}
    if CFG.SMOOTH_ENABLED:
        smoothed_labels = build_smoothed_frame_labels(
            tracklets, tid_to_reid, by_frame, start_frame, end_frame, fps, debug=debug)

    # ─────────────────────────────────────────────────────────────────────
    #  STAGE 9 — Squad Assignment
    # ─────────────────────────────────────────────────────────────────────
    assignments = None
    if squad_registry is not None:
        if jersey_hists:
            auto_detect_team_swap(jersey_hists, tracklets, squad_registry)
        assignments = squad_registry.assign_players(tracklets, tid_to_reid, debug=debug)

        # ── Task D: consolidate BEFORE overcrowding removal ──────────────
        # Collapse reid groups mapped to the same (team, jersey) first.
        if getattr(CFG, 'CONSOLIDATE_BY_ASSIGNMENT', False):
            tid_to_reid = consolidate_reids_by_assignment(
                tracklets, tid_to_reid, assignments)

        # Overcrowding feedback — remove marginal assignments
        frame_list = sorted(fi for fi in by_frame if start_frame <= fi <= end_frame)
        remove_overcrowded_assignments(
       assignments, tracklets, tid_to_reid, by_frame,
     start_frame, end_frame, CFG)

        # Attach unassigned/removed reids to nearest compatible same-team identity
        if getattr(CFG, 'CONSOLIDATE_BY_ASSIGNMENT', False):
            _attach_orphan_reids(tracklets, tid_to_reid, assignments)

        # Collapse over-split referees
        tid_to_reid = _collapse_referee_reids(tracklets, tid_to_reid)

        # ── Re-run collision validation after consolidation ──────────────
        # Consolidation may merge tracklets that co-occur in the same frame
        # (the overlap guard catches the obvious cases; this pass splits any
        # residual).  Must run before Render so the output is clean.
        if getattr(CFG, 'CONSOLIDATE_OVERLAP_MAX_FRAMES', 0) == 0:
            tid_to_reid = validate_and_fix_reid(
                tid_to_reid, by_frame, start_frame, end_frame,
                merge_edges=merge_edges, tracklets=tracklets, debug=debug)
            n_post = check_timeline_conflicts(tracklets, tid_to_reid, debug=debug)
            print(f"[consolidate] post-consolidation collision check: "
                  f"{n_post} conflict(s) — target 0")

    if getattr(args, 'enable_provisional_microtracklets', False):
        if args.embedder != 'bfap':
            print("[microtracklet] skipped: provisional micro-tracklets require --embedder bfap")
        else:
            from pipeline_microtracklets import (
                build_microtracklets_from_by_frame,
                resolve_microtracklets,
            )
            mt_debug_dir = Path(args.microtracklet_debug_dir or (debug_dir / "microtracklets" if debug_dir else "microtracklet_debug"))
            mt_debug_dir.mkdir(parents=True, exist_ok=True)
            micros, mt_catalog = build_microtracklets_from_by_frame(
                by_frame, tracklets,
                min_frames=args.microtracklet_min_frames,
                max_frames=args.microtracklet_max_frames,
                min_role_purity=args.microtracklet_min_role_purity,
                min_detection_confidence=args.microtracklet_min_detection_confidence,
                min_crop_height=args.microtracklet_min_crop_height)
            write_csv(mt_debug_dir / "microtracklet_candidate_catalog.csv", mt_catalog)
            if 'embedder' not in locals():
                embedder = build_embedder(args.embedder)
            tid_to_reid, mt_summary, _mt_candidates, _mt_decisions = resolve_microtracklets(
                micros, tracklets, tid_to_reid, cap, embedder, fps, mt_debug_dir,
                max_gap_frames=args.microtracklet_max_gap_frames,
                min_conf=args.microtracklet_min_detection_confidence,
                min_crop_h=args.microtracklet_min_crop_height,
                min_bfap_reliability=args.microtracklet_min_bfap_reliability,
                min_assignment_margin=args.microtracklet_min_assignment_margin)
            print(f"[microtracklet] linked={mt_summary.get('linked',0)} "
                  f"ambiguous={mt_summary.get('ambiguous',0)} "
                  f"unresolved={mt_summary.get('unresolved',0)} "
                  f"noise={mt_summary.get('noise',0)}")
            if debug:
                debug.summary.update({
                    'microtracklet_total': mt_summary.get('total_provisional', 0),
                    'microtracklet_linked': mt_summary.get('linked', 0),
                    'microtracklet_ambiguous': mt_summary.get('ambiguous', 0),
                    'microtracklet_unresolved': mt_summary.get('unresolved', 0),
                    'microtracklet_noise': mt_summary.get('noise', 0),
                })

    # ─────────────────────────────────────────────────────────────────────
    #  STAGE 10 — Render + Export
    # ─────────────────────────────────────────────────────────────────────
    if getattr(args, 'export_tracklet_gallery', False):
        if args.embedder != 'bfap':
            raise SystemExit("--export-tracklet-gallery is available only with --embedder bfap")
        gallery_dir = args.tracklet_gallery_output_dir
        if not gallery_dir:
            raise SystemExit("--tracklet-gallery-output-dir is required with --export-tracklet-gallery")
        gallery_summary = export_tracklet_bfap_gallery(
            tracklets,
            gallery_dir,
            embedder_name=args.embedder,
            checkpoint_path=CFG.BFAP_CHECKPOINT,
            pose_mode=CFG.BFAP_POSE,
            calibration=CFG.EMB_SIM_CALIBRATION,
            start_frame=start_frame,
            end_frame=end_frame,
            args_dict=vars(args),
            include_provenance=args.tracklet_gallery_include_provenance,
        )
        print(f"[gallery-export] BFAP tracklet banks: "
              f"{gallery_summary.get('tracklets_with_vectors', 0)} tracklets, "
              f"{gallery_summary.get('vector_count', 0)} vectors -> {gallery_dir}")

    print(f"[render] writing {args.output} ...")
    t0 = time.time()
    render_video._verbose_progress = getattr(args, 'verbose_progress', False)
    render_video(cap, by_frame, tid_to_reid, tracklets, args.output,
                 start_frame, end_frame, fps,
                 smoothed_labels=smoothed_labels, assignments=assignments,
                 shift_x=shift_x, shift_y=shift_y,
                 map_w=args.minimap_width, map_h=args.minimap_height,
                 map_position=args.minimap_position)
    print(f"[render] done in {time.time()-t0:.1f}s")

    if args.export_jsonl:
        export_jsonl(by_frame, tid_to_reid, tracklets,
                     Path(args.output).stem + '_reid.jsonl',
                     start_frame, end_frame,
                     smoothed_labels=smoothed_labels, assignments=assignments)

    export_shared_reid_groups(
        tracklets, tid_to_reid,
        Path(args.output).stem + '_shared_reid_groups.csv',
        fps, assignments=assignments)

    # WS-D: Reid timeline report — runs AFTER squad assignment so squad info is populated
    _longgap_pairs = None
    if debug and 'longgap_pairs' in debug.summary:
        _longgap_pairs = debug.summary['longgap_pairs']
    export_reid_timeline_report(
        tracklets, tid_to_reid, by_frame, start_frame, end_frame, fps,
        Path(args.output).stem + '_reid_timeline_report.csv',
        merge_edge_map=merge_edges,
        longgap_pairs=_longgap_pairs,
        assignments=assignments)

    # ── Debug outputs ──────────────────────────────────────────────────────
    if debug:
        debug.summary['n_timeline_conflicts'] = n_conflicts
        miss_exclusions = build_cooccurrence_exclusion(by_frame, start_frame, end_frame,
                                                        tracklets=tracklets)
        if extra_constraints:
            miss_exclusions |= extra_constraints
        debug.write_identity_audit(tracklets, tid_to_reid)
        debug.write_tracklet_identity_profiles(tracklets, tid_to_reid)
        debug.write_reid_identity_profiles(tracklets, tid_to_reid)
        debug.write_reid_miss_links(tracklets, tid_to_reid, miss_exclusions, fps,
                                    temporal_overlap_set=temporal_overlap_set,
                                    cluster_confidence_map=cluster_conf_map,
                                    exclusion_sources=exclusion_sources)
        debug.write_tracklet_summary(tracklets, tid_to_reid)
        debug.write_reid_groups(tracklets, tid_to_reid)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)  # reset after render_video exhausted cap
        export_body_part_samples(cap, by_frame, tracklets, tid_to_reid, debug_dir)

        if CFG.GK_DIAGNOSTICS_ENABLED:
            from collections import defaultdict as _dd
            gk_diag_dir = debug_dir / "gk_diagnostics"
            gk_diag_dir.mkdir(parents=True, exist_ok=True)
            groups_tmp = _dd(list)
            for tid, rid in tid_to_reid.items():
                if tid in tracklets: groups_tmp[rid].append(tid)
            multi_segment = [(rid, tids) for rid, tids in groups_tmp.items()
                             if len(tids) >= 2]
            write_drift_analysis_csv(tracklets, multi_segment,
                                     gk_diag_dir / "drift_analysis.csv")
            write_dominant_color_csv(tracklets, gk_diag_dir / "dominant_colors.csv")
            write_info_quality_csv(tracklets, gk_diag_dir / "info_quality.csv")
            persistence_rows = []
            for rid, tids in multi_segment:
                ps = identity_persistence_score(tracklets, tids)
                ps["reid_id"] = rid
                persistence_rows.append(ps)
            if persistence_rows:
                write_csv(gk_diag_dir / "identity_persistence.csv", persistence_rows)
                print(f"[gk-diag] identity_persistence.csv ({len(persistence_rows)} groups)")
            if CFG.GK_FAILURE_REPLAY_ENABLED:
                gk_failure_replay(tracklets, tid_to_reid, gk_diag_dir)

        debug.log_stage('final',
                        f'reid_ids={len(set(tid_to_reid.values()))} '
                        f'timeline_conflicts={n_conflicts}')
        debug.write_problem_summary(tracklets, tid_to_reid, n_conflicts)
        debug.write_pipeline_summary({
            'version':                       'v12.2-refactored',
            'video':                         args.video,
            'segment':                       seg_desc,
            'embedder':                      args.embedder,
            'merge_threshold':               CFG.MERGE_THRESHOLD,
            'agglom_threshold':              CFG.AGGLOM_THRESHOLD,
            'pitch_enabled':                 CFG.USE_PITCH,
            'pitch_shift_x':                -shift_x,
            'pitch_shift_y':                -shift_y,
            'gk_threshold_m':                CFG.GK_PITCH_X_THRESHOLD,
            'gk_multi_confidence_threshold': CFG.GK_MULTI_CONFIDENCE_THRESHOLD,
            'conditioner_enabled':           CFG.CONDITIONER_ENABLED,
            'conditioner_jersey_hists':      CFG.CONDITIONER_JERSEY_HISTS,
            'conditioner_extra_constraints': len(extra_constraints),
            'conditioner_forced_merges':     len(forced_merges),
            'constraint_max_per_tracklet':   CFG.CONSTRAINT_MAX_PER_TRACKLET,
            'n_gk_recalibrated':             debug.summary.get('n_gk_recalibrated', 0),
            'n_gk_demoted':                  debug.summary.get('n_gk_demoted', 0),
            'role_recalibrate_enabled':      CFG.ROLE_RECALIBRATE_ENABLED,
            'total_runtime_s':               round(time.time()-t_total, 1),
            'output':                        args.output,
        })
        debug.write_detailed_tracklet_log(tracklets, tid_to_reid, assignments)
        debug.close()

    cap.release()

    n_raw  = len(tracklets)
    n_reid = len(set(tid_to_reid.values()))
    print()
    print("=" * 66)
    print(f"  Segment              : {seg_desc}")
    print(f"  Pitch coord shift    : x={-shift_x:.1f}m, y={-shift_y:.1f}m")
    print(f"  Raw track_ids        : {n_raw}")
    print(f"  Re-ID'd identities   : {n_reid}")
    print(f"  Goalkeepers          : "
          f"{sum(1 for t in tracklets.values() if t.is_goalkeeper)} (v12.1 multi-signal)")
    print(f"  Timeline conflicts   : {n_conflicts}")
    print(f"  Conditioner          : {'on' if CFG.CONDITIONER_ENABLED else 'off'} "
          f"| constraints={len(extra_constraints)} "
          f"| forced_merges={len(forced_merges)} "
          f"| max_per_node={CFG.CONSTRAINT_MAX_PER_TRACKLET}")
    print(f"  Output video         : {args.output}")
    if ckpt:  print(f"  Checkpoint dir       : {ckpt.ckpt_dir}/")
    if debug: print(f"  Debug logs           : {debug.debug_dir}/")
    print(f"  Total runtime        : {time.time()-t_total:.1f}s")
    print("=" * 66)


if __name__ == '__main__':
    main()
