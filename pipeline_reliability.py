"""
pipeline_reliability.py
=======================
Identity Reliability Scoring (v12.2):
  - compute_tracklet_quality
  - compute_zoom_uncertainty
  - compute_merge_confidence
  - compute_cluster_confidence
  - compute_team_density_penalty
  - compute_cluster_purity
  - _diagnose_union_failure

File tag: [pipeline_reliability.py]
"""

from collections import Counter
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

# injected at startup by pipeline_tracklet._init_globals path
_CFG     = None
_UNKNOWN = 'unknown'
_REFEREE = 'referee'
_TEAM_A  = 'team_a'
_TEAM_B  = 'team_b'


def _init_globals(cfg, team_a, team_b, referee, unknown):
    global _CFG, _TEAM_A, _TEAM_B, _REFEREE, _UNKNOWN
    _CFG     = cfg
    _TEAM_A  = team_a
    _TEAM_B  = team_b
    _REFEREE = referee
    _UNKNOWN = unknown


# ── imported lazily to avoid circular imports ─────────────────────────────────
def _is_zoom_fragment(t):
    from pipeline_tracklet import _is_zoom_fragment as _izf
    return _izf(t)


# ══════════════════════════════════════════════════════════════════════════════
#  TRACKLET QUALITY
# ══════════════════════════════════════════════════════════════════════════════

def compute_tracklet_quality(t) -> float:
    """Compute per-tracklet reliability score ∈ [0,1].
    [pipeline_reliability.py]
    """
    c = _CFG
    scores: List[tuple] = []

    # 1. Area stability
    if len(t.dets) >= 3:
        areas = [(d['x2'] - d['x1']) * (d['y2'] - d['y1']) for d in t.dets
                 if d['x2'] > d['x1'] and d['y2'] > d['y1']]
        if areas:
            mean_a = np.mean(areas)
            cv_area = float(np.std(areas) / mean_a) if mean_a > 1e-4 else 0.0
            area_score = max(0.0, 1.0 - cv_area) if mean_a > 1e-4 else 0.5
        else:
            area_score = 0.3
    else:
        area_score = 0.4
    scores.append(('area', c.TRACKLET_Q_W_AREA_STABILITY, area_score))

    # 2. Embedding consistency
    if len(t.feat_bank) >= 4:
        bank = [v / (np.linalg.norm(v) + 1e-8) for v in t.feat_bank]
        w = min(4, len(bank) // 2)
        sims = []
        for i in range(len(bank) - w):
            m1 = np.mean(bank[i:i + w], axis=0)
            m2 = np.mean(bank[i + 1:i + 1 + w], axis=0)
            sims.append(float(np.dot(m1, m2)))
        if sims:
            emb_score = 0.5 * max(0.0, float(np.min(sims))) + 0.5 * float(np.mean(sims))
        else:
            emb_score = 0.5
    else:
        emb_score = 0.5
    scores.append(('emb', c.TRACKLET_Q_W_EMBEDDING_CONSISTENCY, emb_score))

    # 3. Body-feat consistency
    if t.mean_body_feat is not None and len(t.body_feat_bank) >= 3:
        bbank = [v / (np.linalg.norm(v) + 1e-8) for v in t.body_feat_bank]
        body_sims = [float(np.dot(bbank[i], bbank[i + 1]))
                     for i in range(len(bbank) - 1)]
        body_score = float(np.mean(body_sims)) if body_sims else 0.5
    elif t.mean_body_feat is not None:
        body_score = 0.6
    else:
        body_score = 0.3
    scores.append(('body', c.TRACKLET_Q_W_BODY_CONSISTENCY, body_score))

    # 4. Duration
    dur = ((t.end_frame or 0) - (t.start_frame or 0) + 1)
    dur_score = min(1.0, dur / max(c.TRACKLET_Q_DURATION_REF_FRAMES, 1.0))
    scores.append(('dur', c.TRACKLET_Q_W_DURATION, dur_score))

    # 5. Occlusion suspicion
    if t.start_frame is not None and t.end_frame is not None and len(t.dets) >= 3:
        det_frames = sorted(d.get('frame', 0) for d in t.dets if d.get('frame') is not None)
        if len(det_frames) >= 2:
            span = det_frames[-1] - det_frames[0] + 1
            gap_frac = max(0.0, (span - len(det_frames)) / max(span, 1))
            occ_score = max(0.0, 1.0 - gap_frac * 3.0)
        else:
            occ_score = 0.5
    else:
        occ_score = 0.4
    t.occlusion_ratio = 1.0 - occ_score
    scores.append(('occ', c.TRACKLET_Q_W_OCCLUSION, occ_score))

    # 6. Zoom distortion
    is_zoom = _is_zoom_fragment(t)
    zoom_score = 0.35 if is_zoom else 1.0
    scores.append(('zoom', c.TRACKLET_Q_W_ZOOM_EXPOSURE, zoom_score))

    # 7. Motion plausibility
    speeds = [d.get('speed_kmh', 0) for d in t.dets if d.get('speed_kmh') is not None]
    if len(speeds) >= 3:
        mean_speed = float(np.mean(speeds))
        if mean_speed > 0.5:
            cv_speed = float(np.std(speeds) / mean_speed)
            motion_score = max(0.0, 1.0 - cv_speed * 0.5)
        else:
            motion_score = 0.5
    else:
        motion_score = 0.4
    scores.append(('motion', c.TRACKLET_Q_W_MOTION_PLAUSIBILITY, motion_score))

    # 8. Edge-of-frame ratio
    if t.median_cx is not None:
        edge_prox = min(abs(t.median_cx - 0.5) * 2.0,
                        abs(t.median_cy - 0.5) * 2.0)
        edge_score = 0.3 + 0.7 * edge_prox
    else:
        edge_score = 0.5
    t.edge_ratio = 1.0 - edge_score
    scores.append(('edge', c.TRACKLET_Q_W_EDGE_PROXIMITY, edge_score))

    quality = sum(w * s for _, w, s in scores)
    t.quality_score = max(0.0, min(1.0, quality))
    return t.quality_score


def compute_zoom_uncertainty(t) -> float:
    """Compute zoom-exposure uncertainty penalty ∈ [0,1].
    [pipeline_reliability.py]
    """
    if not _CFG.ZOOM_UNCERTAINTY_PENALTY_ENABLED:
        return 0.0
    penalty = 0.0
    is_zoom = _is_zoom_fragment(t)
    if not is_zoom and t.n_zoom_events == 0:
        return 0.0
    if is_zoom:
        penalty += _CFG.ZOOM_UNCERTAINTY_BASE_PENALTY
    if t.n_zoom_events > 0:
        penalty += min(0.3, t.n_zoom_events * 0.05)
    if len(t.dets) >= 5:
        hs = [(d['y2'] - d['y1']) for d in t.dets if d['y2'] > d['y1']]
        if hs and np.mean(hs) > 0:
            cv_h = float(np.std(hs) / np.mean(hs))
            if cv_h > 0.5:
                penalty += _CFG.ZOOM_UNCERTAINTY_SCALE_PENALTY
    t.zoom_uncertainty = min(0.85, penalty)
    return t.zoom_uncertainty


# ══════════════════════════════════════════════════════════════════════════════
#  MERGE CONFIDENCE
# ══════════════════════════════════════════════════════════════════════════════

def compute_merge_confidence(
    tA, tB,
    emb_sim: float, body_sim: Optional[float],
    pos_score: float, team_score: float,
    gap_frames: int, fps: float,
) -> Tuple[float, float, str]:
    """Compute merge confidence and risk for a candidate merge.
    Returns (merge_confidence, merge_risk, risk_reason).
    [pipeline_reliability.py]
    """
    c = _CFG
    components: List[Tuple[str, float, float]] = []

    components.append(('emb', c.MERGE_CONF_W_EMBEDDING, emb_sim))

    body_conf = body_sim if body_sim is not None else 0.5
    components.append(('body', c.MERGE_CONF_W_BODY, body_conf))

    gap_sec = gap_frames / max(fps, 1.0)
    if gap_sec <= 1.0:      temp_conf = 1.0
    elif gap_sec <= 5.0:    temp_conf = 0.9
    elif gap_sec <= 15.0:   temp_conf = 0.75
    elif gap_sec <= 30.0:   temp_conf = 0.55
    elif gap_sec <= 60.0:   temp_conf = 0.35
    else:                   temp_conf = 0.15
    components.append(('temp', c.MERGE_CONF_W_TEMPORAL, temp_conf))

    components.append(('pos', c.MERGE_CONF_W_POSITION, pos_score))

    qA = getattr(tA, 'quality_score', 0.5)
    qB = getattr(tB, 'quality_score', 0.5)
    q_combined = float(np.sqrt(qA * qB))
    components.append(('qual', c.MERGE_CONF_W_TRACKLET_QUALITY, q_combined))

    zuA = getattr(tA, 'zoom_uncertainty', 0.0)
    zuB = getattr(tB, 'zoom_uncertainty', 0.0)
    scaleA = 1.0 if _is_zoom_fragment(tA) else c.ZOOM_UNCERTAINTY_NON_FRAGMENT_SCALE
    scaleB = 1.0 if _is_zoom_fragment(tB) else c.ZOOM_UNCERTAINTY_NON_FRAGMENT_SCALE
    zoom_combined = max(zuA * scaleA, zuB * scaleB)
    zoom_conf = 1.0 - zoom_combined
    components.append(('zoom', c.MERGE_CONF_W_ZOOM_PENALTY, zoom_conf))

    if tA.role == tB.role:
        if tA.role == 'goalkeeper':    role_conf = 0.95
        elif tA.role == 'referee':     role_conf = 0.90
        else:                          role_conf = 0.70
    else:
        role_conf = 0.0
    components.append(('role', c.MERGE_CONF_W_ROLE_CERTAINTY, role_conf))

    if tA.team == tB.team and tA.team not in (_UNKNOWN, _REFEREE):
        team_conf = 1.0
    elif tA.team == tB.team and tA.team == _REFEREE:
        team_conf = 0.95
    elif tA.team == _UNKNOWN or tB.team == _UNKNOWN:
        team_conf = 0.45
    else:
        team_conf = 0.0
    components.append(('team', c.MERGE_CONF_W_TEAM_CERTAINTY, team_conf))

    merge_confidence = max(0.0, min(1.0, sum(w * v for _, w, v in components)))

    risk_factors = []
    if merge_confidence < c.MERGE_LOW_CONFIDENCE_MAX:
        risk_factors.append('low_confidence')
    if q_combined < 0.4:
        risk_factors.append('low_quality_tracklets')
    if temp_conf < 0.4:
        risk_factors.append('large_temporal_gap')
    if zoom_combined > 0.3:
        risk_factors.append('zoom_uncertainty')
    if pos_score < 0.3:
        risk_factors.append('position_jump')
    if tA.team == _UNKNOWN or tB.team == _UNKNOWN:
        risk_factors.append('unknown_team')

    merge_risk = min(1.0, len(risk_factors) * 0.18)
    risk_reason = ';'.join(risk_factors) if risk_factors else 'none'
    return merge_confidence, merge_risk, risk_reason


# ══════════════════════════════════════════════════════════════════════════════
#  CLUSTER CONFIDENCE
# ══════════════════════════════════════════════════════════════════════════════

def compute_cluster_confidence(
    prev_conf: float,
    merge_conf: float,
    cluster_purity: float,
    temporal_overlap: int,
    n_members: int,
) -> float:
    """Update cluster confidence after a merge.
    [pipeline_reliability.py]
    """
    overlap_penalty = 1.0 if temporal_overlap == 0 else max(0.0, 1.0 - temporal_overlap * 0.02)
    new_conf = (0.40 * prev_conf
                + 0.35 * merge_conf
                + 0.15 * cluster_purity
                + 0.10 * overlap_penalty)
    if n_members >= 3:
        new_conf = min(1.0, new_conf + 0.03)
    return max(0.0, min(1.0, new_conf))


def compute_cluster_purity(comp_tids: set, tracklets: dict) -> float:
    """Compute team+role purity of a cluster ∈ [0,1].
    [pipeline_reliability.py]
    """
    if not comp_tids:
        return 1.0
    teams = [tracklets[tid].team for tid in comp_tids if tid in tracklets]
    roles = [tracklets[tid].role for tid in comp_tids if tid in tracklets]
    if not teams:
        return 1.0
    team_purity = Counter(teams).most_common(1)[0][1] / len(teams)
    role_purity = Counter(roles).most_common(1)[0][1] / len(roles)
    return 0.6 * team_purity + 0.4 * role_purity


# ══════════════════════════════════════════════════════════════════════════════
#  TEAM DENSITY PENALTY
# ══════════════════════════════════════════════════════════════════════════════

def compute_team_density_penalty(
    comp_tids: set, tracklets: dict, by_frame: dict,
    start_frame: int, end_frame: int,
) -> float:
    """Check if merging would cause team overcrowding.
    Returns penalty ∈ [0,1].
    [pipeline_reliability.py]
    """
    if not _CFG.OVERCROWD_PENALTY_ENABLED:
        return 0.0

    from collections import defaultdict
    team_tids_per_frame: Dict[str, Dict[int, set]] = defaultdict(lambda: defaultdict(set))
    for tid in comp_tids:
        t = tracklets.get(tid)
        if t is None or t.team in (_UNKNOWN, _REFEREE):
            continue
        for d in t.dets:
            fi = d.get('frame')
            if fi is None:
                continue
            team_tids_per_frame[t.team][fi].add(tid)

    if not any(d for d in team_tids_per_frame.values() if d):
        return 0.0

    max_excess = 0
    for team, frame_map in team_tids_per_frame.items():
        sorted_frames = sorted(frame_map.keys())
        for fi in sorted_frames:
            unique_in_window: set = set()
            for f2 in sorted_frames:
                if abs(f2 - fi) <= _CFG.OVERCROWD_PENALTY_WINDOW_FRAMES // 2:
                    unique_in_window |= frame_map[f2]
            excess = max(0, len(unique_in_window) - _CFG.OVERCROWD_PENALTY_MAX_PLAYERS)
            max_excess = max(max_excess, excess)

    return min(1.0, max_excess * _CFG.OVERCROWD_PENALTY_STRENGTH)


# ══════════════════════════════════════════════════════════════════════════════
#  UNION FAILURE DIAGNOSIS
# ══════════════════════════════════════════════════════════════════════════════

def _diagnose_union_failure(
    tA, tB,
    exclusions: Set[Tuple[int, int]],
    cluster_conf_a: float, cluster_conf_b: float,
    fps: float,
    idx_of: Optional[Dict[int, int]] = None,
    parent: Optional[List[int]] = None,
    comp: Optional[List[FrozenSet[int]]] = None,
    tracklets: Optional[dict] = None,
    by_frame: Optional[dict] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
) -> str:
    """Diagnose why union() would fail for a high-scoring pair.
    [pipeline_reliability.py]
    """
    def _find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    if idx_of is not None and parent is not None:
        tid_a_idx = idx_of.get(tA.track_id)
        tid_b_idx = idx_of.get(tB.track_id)
        if tid_a_idx is not None and tid_b_idx is not None:
            if _find(tid_a_idx) == _find(tid_b_idx):
                return "already_merged"

    pair = (min(tA.track_id, tB.track_id), max(tA.track_id, tB.track_id))
    if pair in exclusions:
        return "exclusion_set"

    if idx_of is not None and parent is not None and comp is not None:
        idx_a = idx_of.get(tA.track_id)
        idx_b = idx_of.get(tB.track_id)
        if idx_a is not None and idx_b is not None:
            root_a = _find(idx_a)
            root_b = _find(idx_b)
            for ta in comp[root_a]:
                for tb in comp[root_b]:
                    if (min(ta, tb), max(ta, tb)) in exclusions:
                        return "exclusion_set"

    min_conf = min(cluster_conf_a, cluster_conf_b)
    if min_conf < _CFG.CLUSTER_CONF_FREEZE_THRESHOLD:
        return "frozen_cluster"

    if (_CFG.OVERCROWD_PENALTY_ENABLED
            and comp is not None and tracklets is not None
            and by_frame is not None
            and idx_of is not None and parent is not None):
        try:
            idx_a = idx_of.get(tA.track_id)
            idx_b = idx_of.get(tB.track_id)
            if idx_a is not None and idx_b is not None:
                root_a = _find(idx_a)
                root_b = _find(idx_b)
                combined = comp[root_a] | comp[root_b]
                penalty = compute_team_density_penalty(
                    combined, tracklets, by_frame, start_frame, end_frame)
                if penalty > 0.3:
                    return "overcrowd_penalty"
        except Exception:
            pass

    return "unknown_veto"
