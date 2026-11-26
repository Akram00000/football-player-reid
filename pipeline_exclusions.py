"""
pipeline_exclusions.py
 — Co-occurrence exclusions & scoring helpers
================================================
Contains: _box_iou, build_cooccurrence_exclusion,
          _bank_sim, _dominant_team_fraction, _team_score,
          _position_score, _group_position_ok, _groups_overlap,
          _dimension_score
Log prefix: [exclusion]

Modules: See player_reid_pipeline.py for the main orchestration.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Set, FrozenSet
from collections import defaultdict, Counter
from pathlib import Path
import math, json, time
import cv2
import numpy as np
from pipeline_score_utils import (cosine, bank_sim, box_iou,
    dominant_team_fraction, team_score, position_score, dimension_score,
    group_position_ok, groups_overlap)

# All references to CFG, Tracklet, helpers are resolved via player_reid_pipeline import:
from pipeline_core import (CFG, Tracklet, _pf, _normalize_pitch_x, _clamp_pitch_y,
    _fmt, _role_from_det, _team_from_pitch_team_label, _team_from_det,
    _pitch_zone, _pitch_team_vote_counts, _is_zoom_fragment,
    TEAM_A, TEAM_B, REFEREE, UNKNOWN, PITCH_HALF_LENGTH_M, PITCH_HALF_WIDTH_M)

# ══════════════════════════════════════════════════════════════════════════════
#  CO-OCCURRENCE EXCLUSION
# ══════════════════════════════════════════════════════════════════════════════

def _box_iou(d1: dict, d2: dict) -> float:
    """Delegate to pipeline_score_utils.box_iou."""
    return box_iou(d1, d2)


def build_cooccurrence_exclusion(by_frame, start_frame, end_frame,
                                  tracklets: Optional[dict] = None) -> Set[Tuple[int,int]]:
    print("[exclusion] building IoU-gated co-occurrence constraint set ...")
    exclusions: Set[Tuple[int,int]] = set()
    for fi, dets in by_frame.items():
        if fi < start_frame or fi > end_frame: continue
        for i in range(len(dets)):
            for j in range(i+1, len(dets)):
                if _box_iou(dets[i], dets[j]) > CFG.IOU_EXCLUSION_THRESHOLD:
                    exclusions.add((min(dets[i]['track_id'], dets[j]['track_id']),
                                    max(dets[i]['track_id'], dets[j]['track_id'])))
    # ── Fix 4: Zoom fragment temporal quarantine — add zoom fragments
    #    as exclusion against any temporally overlapping tracklet.
    n_zoom_excl = 0
    if tracklets is not None:
        # Build tid → (start_frame, end_frame) map
        tid_interval = {}
        for tid, t in tracklets.items():
            if t.start_frame is not None and t.end_frame is not None:
                tid_interval[tid] = (t.start_frame, t.end_frame)
        zoom_tids = [tid for tid, t in tracklets.items()
                     if _is_zoom_fragment(t) and tid in tid_interval]
        if zoom_tids:
            for ztid in zoom_tids:
                zs, ze = tid_interval[ztid]
                for otid, (os_, oe) in tid_interval.items():
                    if otid == ztid:
                        continue
                    pair = (min(ztid, otid), max(ztid, otid))
                    if pair in exclusions:
                        continue
                    if min(ze, oe) - max(zs, os_) > 0:  # any frame overlap
                        exclusions.add(pair)
                        n_zoom_excl += 1
            print(f"[fix] zoom fragment quarantine: {n_zoom_excl} zoom-vs-other "
                  f"exclusions added ({len(zoom_tids)} zoom fragments)")
    print(f"[exclusion] {len(exclusions):,} forbidden pairs")
    return exclusions


# ══════════════════════════════════════════════════════════════════════════════
#  MULTI-CUE SCORING
# ══════════════════════════════════════════════════════════════════════════════

def _bank_sim(bankA, bankB) -> float:
    """Delegate to pipeline_score_utils.bank_sim."""
    return bank_sim(bankA, bankB)


def _dominant_team_fraction(t: 'Tracklet') -> float:
    """Return the dominant-team purity ∈ [0,1] with noise floor.

    Delegates to pipeline_score_utils.dominant_team_fraction.
    """
    votes = _pitch_team_vote_counts(t)
    return _dominant_team_frac_psu(votes, noise_floor=CFG.TEAM_VOTE_NOISE_FLOOR)


def _team_score(tA: str, tB: str,
                gkA: bool = False, gkB: bool = False,
                gk_conf_a: float = 0.0, gk_conf_b: float = 0.0) -> float:
    """Delegate to pipeline_score_utils.team_score."""
    return _team_score_psu(tA, tB, unknown_label=UNKNOWN,
                           gk_a=gkA, gk_b=gkB,
                           gk_conf_a=gk_conf_a, gk_conf_b=gk_conf_b)


def _position_score(tA: Tracklet, tB: Tracklet, fps: float, gap: int) -> float:
    """Delegate to pipeline_score_utils.position_score."""
    gap_s = gap / max(fps, 1.0)
    return position_score(
        tA.median_pitch_x, tA.median_pitch_y, tA.median_cx, tA.median_cy,
        tB.median_pitch_x, tB.median_pitch_y, tB.median_cx, tB.median_cy,
        gap_s,
        use_pitch=CFG.USE_PITCH,
        max_drift_m_per_s=CFG.POSITION_MAX_DRIFT_M_PER_S,
        max_drift_cap_m=CFG.POSITION_MAX_DRIFT_CAP_M,
        max_drift_per_s=CFG.POSITION_MAX_DRIFT_PER_S,
    )


def _group_position_ok(ga: dict, gb: dict, fps: float) -> bool:
    """Delegate to pipeline_score_utils.group_position_ok."""
    return group_position_ok(ga, gb, fps,
                             max_drift_m_per_s=CFG.POSITION_MAX_DRIFT_M_PER_S,
                             max_drift_cap_m=CFG.POSITION_MAX_DRIFT_CAP_M)


def _groups_overlap(ga: dict, gb: dict) -> bool:
    """Delegate to pipeline_score_utils.groups_overlap."""
    return groups_overlap(ga, gb)


def _dimension_score(tA: Tracklet, tB: Tracklet) -> float:
    """Delegate to pipeline_score_utils.dimension_score."""
    return dimension_score(tA.median_aspect, tB.median_aspect)
