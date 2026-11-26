"""
pipeline_tracklet.py
====================
Tracklet dataclass, GK-confidence, spatial, role-finalisation helpers,
zoom-handoff, coach suppression, and intra-tracklet stability split.

File tag: [pipeline_tracklet.py]
"""

import math
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── filled by player_reid_pipeline at import time ────────────────────────────
# These globals are injected once main Config is instantiated (see pipeline).
_CFG          = None   # Config singleton
_TEAM_A       = 'team_a'
_TEAM_B       = 'team_b'
_REFEREE      = 'referee'
_UNKNOWN      = 'unknown'
_PITCH_HALF_L = 52.5
_PITCH_HALF_W = 34.0


def _init_globals(cfg, team_a, team_b, referee, unknown, half_l, half_w):
    """Called once from pipeline main to inject runtime config."""
    global _CFG, _TEAM_A, _TEAM_B, _REFEREE, _UNKNOWN, _PITCH_HALF_L, _PITCH_HALF_W
    _CFG          = cfg
    _TEAM_A       = team_a
    _TEAM_B       = team_b
    _REFEREE      = referee
    _UNKNOWN      = unknown
    _PITCH_HALF_L = half_l
    _PITCH_HALF_W = half_w


# ══════════════════════════════════════════════════════════════════════════════
#  SMALL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _pf(val) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _normalize_pitch_x(pitch_x) -> Optional[float]:
    if pitch_x is None:
        return None
    try:
        return max(-_PITCH_HALF_L, min(_PITCH_HALF_L, float(pitch_x)))
    except (TypeError, ValueError):
        return None


def _clamp_pitch_y(pitch_y) -> Optional[float]:
    if pitch_y is None:
        return None
    try:
        return max(-_PITCH_HALF_W, min(_PITCH_HALF_W, float(pitch_y)))
    except (TypeError, ValueError):
        return None


def _role_from_det(d: dict) -> str:
    """Extract role from detection dict using cls_name.

    cls_name='goalkeeper' is now the AUTHORITATIVE GK signal — the detector
    is far more reliable than position/saturation heuristics, especially for
    a roaming sweeper-keeper whose kit is visually identical to outfield.
    [pipeline_tracklet.py]
    """
    raw = (d.get('cls_name') or '').lower().strip()
    if raw == 'referee':
        return 'referee'
    if raw == 'goalkeeper':
        return 'goalkeeper'
    return 'player'


def _team_from_pitch_team_label(raw: str) -> Optional[str]:
    """Map JSONL pitch_team strings to internal team id.
    [pipeline_tracklet.py]
    """
    if not raw:
        return None
    r = raw.strip().lower().replace(' ', '_')
    if 'ref' in r:
        return _REFEREE
    if r in ('team_a', 'teama', 'team1', 'a', 'home', 'left', 'js_kabylie', 'jsk'):
        return _TEAM_A
    if r in ('team_b', 'teamb', 'team2', 'b', 'away', 'right', 'akbou', 'oajsk'):
        return _TEAM_B
    return None


def _team_from_det(d: dict) -> str:
    """Per-detection team for rendering (uses live pitch_team from tracker).
    [pipeline_tracklet.py]
    """
    team = _team_from_pitch_team_label(d.get('pitch_team') or '')
    return team if team is not None else _UNKNOWN


def _team_vote_from_dets(t: 'Tracklet') -> Optional[str]:
    """[pipeline_tracklet.py]"""
    counts: Counter = Counter()
    for d in t.dets:
        tm = _team_from_pitch_team_label(d.get('pitch_team') or '')
        if tm is not None:
            counts[tm] += 1
    return counts.most_common(1)[0][0] if counts else None


def _pitch_team_vote_counts(t: 'Tracklet') -> dict:
    """[pipeline_tracklet.py]"""
    counts: Counter = Counter()
    for d in t.dets:
        tm = _team_from_pitch_team_label(d.get('pitch_team') or '')
        if tm is not None:
            counts[tm] += 1
    return dict(counts)


# ══════════════════════════════════════════════════════════════════════════════
#  TRACKLET DATACLASS
# ══════════════════════════════════════════════════════════════════════════════

class Tracklet:
    """[pipeline_tracklet.py]"""
    __slots__ = [
        'track_id', 'dets', 'mean_feat', 'feat_bank', 'feat_bank_frames',
        'start_frame', 'end_frame', 'reid_id',
        'team', 'role',
        'intra_min_sim', 'parent_tid',
        'median_cx', 'median_cy', 'median_pitch_x', 'median_pitch_y',
        'median_bbox_w', 'median_bbox_h', 'median_aspect',
        'is_goalkeeper', 'intra_split_reason', 'n_zoom_events',
        'mean_body_feat', 'body_feat_bank', 'body_feat_valid_count',
        'body_feat_total_count', 'body_feat_valid_ratio',
        'body_feat_mean_variance',
        'team_zoom_locked',
        'gk_confidence',
        'quality_score',
        'zoom_uncertainty',
        'edge_ratio',
        'occlusion_ratio',
        'body_zone_valid_counts',
        'jersey_number_likelihood',
        'zone_occupancy_hist',   # Task C: coarse 6x3 pitch-zone histogram (np.ndarray|None)
        'torso_color_hist',      # M2: masked-torso HSV hue+sat histogram (np.ndarray|None)
        'frozen_role',           # role recalibrate freeze target ('goalkeeper'|'referee'|'player'|None)
        'frozen_team',           # team recalibrate freeze target (TEAM_A|TEAM_B|REFEREE|None)
    ]

    def __init__(self, track_id: int):
        self.track_id          = track_id
        self.dets              = []
        self.mean_feat         = None
        self.feat_bank         = []
        self.feat_bank_frames  = []
        self.start_frame       = None
        self.end_frame         = None
        self.reid_id           = None
        self.team              = _UNKNOWN
        self.role              = 'player'
        self.intra_min_sim     = 1.0
        self.parent_tid        = None
        self.median_cx         = 0.5
        self.median_cy         = 0.5
        self.median_pitch_x    = None
        self.median_pitch_y    = None
        self.median_bbox_w     = 0.05
        self.median_bbox_h     = 0.15
        self.median_aspect     = 3.0
        self.is_goalkeeper     = False
        self.intra_split_reason = 'none'
        self.n_zoom_events     = 0
        self.mean_body_feat        = None
        self.body_feat_bank        = []
        self.body_feat_valid_count = 0
        self.body_feat_total_count = 0
        self.body_feat_valid_ratio = 0.0
        self.body_feat_mean_variance = 0.0
        self.body_zone_valid_counts = {}
        self.jersey_number_likelihood = 0.0
        self.team_zoom_locked = False
        self.gk_confidence    = 0.0
        self.quality_score    = 0.5
        self.zoom_uncertainty = 0.0
        self.edge_ratio       = 0.0
        self.occlusion_ratio  = 0.0
        self.zone_occupancy_hist = None   # Task C: lazy-computed on first pair_score call
        self.torso_color_hist    = None   # M2: masked-torso HSV descriptor (EMA-updated)
        self.frozen_role         = None   # set once by recalibrate(); prevents downstream role flips
        self.frozen_team         = None   # set once by recalibrate(); prevents downstream team flips


# ══════════════════════════════════════════════════════════════════════════════
#  SPATIAL + ZOOM
# ══════════════════════════════════════════════════════════════════════════════

def _is_zoom_fragment(t: Tracklet) -> bool:
    """[pipeline_tracklet.py]"""
    return t.median_bbox_h >= _CFG.ZOOM_FRAGMENT_MIN_BBOX_H


def compute_tracklet_spatial(t: Tracklet, frame_w: int, frame_h: int):
    """[pipeline_tracklet.py]"""
    if not t.dets:
        return
    cxs, cys, ws, hs, pxs, pys = [], [], [], [], [], []
    fw, fh = max(frame_w, 1), max(frame_h, 1)
    for d in t.dets:
        w  = d['x2'] - d['x1']
        h  = d['y2'] - d['y1']
        cx = (d['x1'] + d['x2']) / 2.0
        cy = (d['y1'] + d['y2']) / 2.0
        cxs.append(cx / fw); cys.append(cy / fh)
        ws.append(w / fw);   hs.append(h / fh)
        px = _normalize_pitch_x(d.get('pitch_x'))
        py = _pf(d.get('pitch_y'))
        if px is not None and py is not None:
            pxs.append(px); pys.append(float(py))
    t.median_cx      = float(np.median(cxs))
    t.median_cy      = float(np.median(cys))
    t.median_bbox_w  = float(np.median(ws))
    t.median_bbox_h  = float(np.median(hs))
    t.median_aspect  = float(np.median([h / max(w, 1e-4) for h, w in zip(hs, ws)]))
    t.median_pitch_x = float(np.median(pxs)) if pxs else None
    t.median_pitch_y = float(np.median(pys)) if pys else None


# ══════════════════════════════════════════════════════════════════════════════
#  GK CONFIDENCE
# ══════════════════════════════════════════════════════════════════════════════

def _gk_color_dissimilarity_score(
    tid: int,
    jersey_hists: Optional[dict],
    jersey_prototypes: Optional[dict],
    threshold: float,
) -> float:
    """Color-based GK dissimilarity score ∈ [0, 1].

    A GK wears a different jersey from both teams and the referee.
    If this tracklet's jersey histogram is MORE dissimilar than *threshold*
    from ALL known prototypes, it gets a positive score (GK-like colour).

    Parameters
    ----------
    tid : int
        Track ID to look up in jersey_hists.
    jersey_hists : dict or None
        {track_id: HSV histogram (numpy array)} — from identity_conditioner.
    jersey_prototypes : dict or None
        {'team_a': hist, 'team_b': hist, 'referee': hist} — the jersey subset
        of the ``prototypes["jersey"]`` dict returned by build_team_prototypes.
    threshold : float
        GK_COLOR_DISSIMILARITY_THRESHOLD from Config.

    Returns
    -------
    float
        0.0 when data is unavailable (graceful no-op), or when the tracklet's
        jersey matches a known prototype closely enough (max_corr >= threshold).
        Linear ramp from 1.0 (max_corr=0) to 0.0 (max_corr=threshold) when
        the tracklet is dissimilar to all prototypes.
    [pipeline_tracklet.py]
    """
    import cv2 as _cv2
    if jersey_hists is None or tid not in jersey_hists:
        return 0.0
    if not jersey_prototypes:
        return 0.0

    tracklet_hist = jersey_hists[tid]
    max_corr = -1.0
    for key in ('team_a', 'team_b', 'referee'):
        proto = jersey_prototypes.get(key)
        if proto is None or proto.size == 0:
            continue
        try:
            corr = float(_cv2.compareHist(
                tracklet_hist.astype(np.float32),
                proto.astype(np.float32),
                _cv2.HISTCMP_CORREL,
            ))
        except Exception:
            continue
        if corr > max_corr:
            max_corr = corr

    if max_corr < 0:
        # No prototype available — no-op
        return 0.0

    if max_corr < threshold:
        # Linear ramp: 1.0 when max_corr=0, 0.0 when max_corr=threshold
        return 1.0 - (max_corr / threshold)
    return 0.0


def compute_gk_confidence(
    t: Tracklet,
    jersey_hists: Optional[dict] = None,
    jersey_prototypes: Optional[dict] = None,
) -> float:
    """Multi-signal GK confidence ∈ [0, 1].

    CHANGE 2: added *jersey_prototypes* parameter (default None → old call
    sites keep working bit-for-bit).  When both jersey_hists and
    jersey_prototypes are supplied, a color-dissimilarity component is blended
    in with weight GK_COLOR_WEIGHT; the other four weights are pre-scaled by
    (1 - GK_COLOR_WEIGHT) in the Config class so all five sum to 1.0.
    [pipeline_tracklet.py]
    """
    if (t.start_frame is None or t.end_frame is None
            or t.median_pitch_x is None or t.median_pitch_y is None
            or len(t.dets) < 5):
        return 0.0

    dur = t.end_frame - t.start_frame + 1

    n_deep = 0
    pys = []
    for d in t.dets:
        px = _normalize_pitch_x(d.get('pitch_x'))
        py = _pf(d.get('pitch_y'))
        if px is not None and abs(px) >= _CFG.GK_SPATIAL_THRESHOLD_M:
            n_deep += 1
        if py is not None:
            pys.append(py)
    pitch_score = n_deep / max(len(t.dets), 1)

    move_score = 0.0
    if len(pys) >= 5:
        y_var = float(np.var(pys))
        move_score = max(0.0, 1.0 - y_var / max(_CFG.GK_MAX_LATERAL_VARIANCE_M**2, 1.0))

    persist_score = min(1.0, dur / max(_CFG.GK_MIN_PERSISTENCE_FRAMES, 1))

    appear_score = 0.5
    pt_votes = _pitch_team_vote_counts(t)
    if pt_votes:
        total_votes = sum(pt_votes.values())
        if total_votes >= 5:
            team_votes_only = {k: v for k, v in pt_votes.items()
                               if k not in ('referee', _REFEREE)}
            dominant = max(team_votes_only.values()) if team_votes_only else 0
            dominant_frac = dominant / max(total_votes, 1)
            non_dom = 1.0 - dominant_frac
            ref_frac = (pt_votes.get('referee', 0) + pt_votes.get(_REFEREE, 0)) / max(total_votes, 1)
            appear_score = 0.5 + 0.35 * min(1.0, non_dom / 0.40)
            if ref_frac > 0.08:
                appear_score = min(1.0, appear_score + 0.15)
            if t.median_pitch_x is not None and abs(t.median_pitch_x) >= 35.0 and non_dom > 0.20:
                appear_score = min(1.0, appear_score + 0.10)

    # CHANGE 2: color signal — uses pre-scaled weights from Config.
    # GK_POSITION_WEIGHT, GK_MOVEMENT_WEIGHT, GK_PERSISTENCE_WEIGHT, and
    # GK_APPEARANCE_WEIGHT are already multiplied by (1 - GK_COLOR_WEIGHT)
    # in the Config class, so all five weights sum to 1.0.
    color_score = _gk_color_dissimilarity_score(
        t.track_id, jersey_hists, jersey_prototypes,
        _CFG.GK_COLOR_DISSIMILARITY_THRESHOLD,
    )

    confidence = (
        _CFG.GK_POSITION_WEIGHT    * pitch_score
        + _CFG.GK_MOVEMENT_WEIGHT  * move_score
        + _CFG.GK_PERSISTENCE_WEIGHT * persist_score
        + _CFG.GK_APPEARANCE_WEIGHT  * appear_score
        + _CFG.GK_COLOR_WEIGHT       * color_score
    )

    near_goal = (t.median_pitch_x is not None
                 and 30.0 <= abs(t.median_pitch_x) <= 55.0)
    if near_goal and appear_score >= 0.75:
        confidence = max(confidence, 0.50)

    if dur < _CFG.GK_MIN_PERSISTENCE_FRAMES * 0.5:
        confidence = min(confidence, 0.4)
    if pitch_score < 0.3 and appear_score < 0.70:
        confidence = min(confidence, 0.5)

    return confidence


# ══════════════════════════════════════════════════════════════════════════════
#  ROLE FINALISATION
# ══════════════════════════════════════════════════════════════════════════════

def finalise_tracklet_role(
    t: Tracklet,
    jersey_hists: Optional[dict] = None,
    jersey_prototypes: Optional[dict] = None,
):
    """Determine role and team from detection votes.

    CHANGE 2: added *jersey_prototypes* parameter (default None).  When
    None (all pre-conditioner call sites), behaviour is bit-for-bit identical
    to before this change.

    CHANGE 3 (cls_name authoritative gate): if the tracklet has enough
    cls_name='goalkeeper' detections (count >= GK_CLS_NAME_MIN_COUNT and
    fraction >= GK_CLS_NAME_MIN_FRACTION), it is promoted to GK
    unconditionally, bypassing the heuristic deep/sat gates.  The heuristic
    path is kept as a fallback for tracklets that do not meet the cls threshold.
    [pipeline_tracklet.py]
    """
    n_dets = max(len(t.dets), 1)

    # ── Referee check (unchanged) ─────────────────────────────────────────────
    team_counts: Counter = Counter()
    for d in t.dets:
        team = _team_from_pitch_team_label(d.get('pitch_team') or '')
        if team is not None:
            team_counts[team] += 1

    ref_by_pitch = (team_counts.get(_REFEREE, 0) / n_dets) >= 0.40

    ref_votes  = sum(1 for d in t.dets
                     if (d.get('cls_name') or '').lower().strip() == 'referee')
    ref_by_cls = (ref_votes / n_dets) >= 0.40

    if ref_by_pitch or ref_by_cls:
        t.role          = 'referee'
        t.team          = _REFEREE
        t.is_goalkeeper = False
        t.gk_confidence = 0.0
        return

    t.role = 'player'

    # ── cls_name authoritative GK gate ───────────────────────────────────────
    # Count goalkeeper-labelled detections for this tracklet.
    gk_votes = sum(1 for d in t.dets
                   if (d.get('cls_name') or '').lower().strip() == 'goalkeeper')

    cls_enabled  = getattr(_CFG, 'GK_CLS_NAME_ENABLED', True)
    cls_min_cnt  = getattr(_CFG, 'GK_CLS_NAME_MIN_COUNT', 15)
    cls_min_frac = getattr(_CFG, 'GK_CLS_NAME_MIN_FRACTION', 0.50)

    # FIX (Task 1c): the cls_name="goalkeeper" stream is noisy (~37k spurious
    # outfield detections labelled "goalkeeper" across the match), so the
    # authoritative gate now ALSO requires the tracklet to sit deep near a
    # goal — abs(median_pitch_x) >= GK_CLS_NAME_DEEP_X_M — before it is
    # trusted.  A tracklet with no median_pitch_x (no valid pitch coords
    # yet) cannot pass this gate and falls through to the heuristic path.
    deep_gate_enabled = getattr(_CFG, 'GK_CLS_NAME_REQUIRE_DEEP', True)
    deep_x_m           = getattr(_CFG, 'GK_CLS_NAME_DEEP_X_M',
                                 getattr(_CFG, 'GK_DEEP_X_M', 40.0))
    is_deep = (t.median_pitch_x is not None and abs(t.median_pitch_x) >= deep_x_m)

    if (cls_enabled
            and gk_votes >= cls_min_cnt
            and (gk_votes / n_dets) >= cls_min_frac
            and (not deep_gate_enabled or is_deep)):
        # Authoritative cls-confirmed goalkeeper.  Set role + flag now.
        # Team assignment still falls through to the vote logic below so that
        # the team label is set correctly; do NOT return early here.
        t.role          = 'goalkeeper'
        t.is_goalkeeper = True
        t.gk_confidence = max(getattr(t, 'gk_confidence', 0.0),
                              getattr(_CFG, 'GK_MULTI_CONFIDENCE_THRESHOLD', 0.50))
        # Skip the heuristic path entirely for this tracklet.
        non_ref = {k: v for k, v in team_counts.items() if k != _REFEREE}
        if non_ref:
            t.team = max(non_ref, key=non_ref.get)
        return

    # ── Heuristic GK path (fallback when cls gate does not fire) ─────────────
    gk_conf         = compute_gk_confidence(t, jersey_hists, jersey_prototypes)
    t.gk_confidence = gk_conf

    pitch_xs = [abs(_normalize_pitch_x(d.get('pitch_x')) or 0) for d in t.dets
                if d.get('pitch_x') is not None]
    if pitch_xs:
        frac_in_goal = sum(1 for x in pitch_xs
                           if x >= _CFG.GK_SPATIAL_THRESHOLD_M) / len(pitch_xs)
        is_in_goal_zone = frac_in_goal >= 0.60
    else:
        is_in_goal_zone = False

    # Only promote via heuristic if not already cls-confirmed.
    if not t.is_goalkeeper:
        t.is_goalkeeper = (gk_conf >= _CFG.GK_MULTI_CONFIDENCE_THRESHOLD
                           and is_in_goal_zone)
    if t.is_goalkeeper:
        t.role = 'goalkeeper'

    non_ref = {k: v for k, v in team_counts.items() if k != _REFEREE}
    if non_ref:
        t.team = max(non_ref, key=non_ref.get)


def override_gk_team_from_spatial_consistency(tracklets: dict, max_gap_frames: int = 300):
    """Override GK team labels based on spatial consistency.
    [pipeline_tracklet.py]
    """
    tlist = sorted(
        [t for t in tracklets.values()
         if t.is_goalkeeper and t.start_frame is not None],
        key=lambda t: t.start_frame)
    if not tlist:
        return 0

    side_last: Dict[str, Tuple[str, int]] = {}
    n_overridden = 0

    for t in tlist:
        if t.median_pitch_x is None:
            continue
        side = 'right' if t.median_pitch_x > 0 else 'left'

        if side in side_last:
            prev_team, prev_end = side_last[side]
            gap = (t.start_frame or 0) - prev_end
            if (0 < gap <= max_gap_frames
                    and prev_team in (_TEAM_A, _TEAM_B)
                    and t.team in (_TEAM_A, _TEAM_B)
                    and t.team != prev_team
                    and not t.team_zoom_locked):
                t.team = prev_team
                n_overridden += 1
                continue

        if t.team in (_TEAM_A, _TEAM_B):
            side_last[side] = (t.team, t.end_frame or t.start_frame or 0)

    if n_overridden:
        print(f"[gk-override] spatially overrode {n_overridden} GK team labels "
              f"(max gap {max_gap_frames}f)")
    return n_overridden


# ══════════════════════════════════════════════════════════════════════════════
#  COACH SUPPRESSION
# ══════════════════════════════════════════════════════════════════════════════

def suppress_coaches(tracklets: dict, fps: float) -> dict:
    """Remove tracklets that are almost certainly sideline staff / coaches.
    [pipeline_tracklet.py]
    """
    SPEED_THRESH_KMH    = 8.0
    MAX_DURATION_FRAMES = 600
    PITCH_Y_MARGIN      = 1.0

    to_remove: set = set()
    for tid, trk in tracklets.items():
        if not trk.dets:
            continue
        dur = ((trk.end_frame or 0) - (trk.start_frame or 0))
        if dur >= MAX_DURATION_FRAMES:
            continue
        inside_pitch = False
        for d in trk.dets:
            py = _pf(d.get('pitch_y'))
            px = _normalize_pitch_x(d.get('pitch_x'))
            if (py is not None and px is not None
                    and abs(py) < _PITCH_HALF_W - PITCH_Y_MARGIN
                    and abs(px) < _PITCH_HALF_L):
                inside_pitch = True
                break
        if inside_pitch:
            continue
        speeds = [d.get('speed_kmh', 0) for d in trk.dets if d.get('speed_kmh') is not None]
        if speeds and float(np.median(speeds)) >= SPEED_THRESH_KMH:
            continue
        to_remove.add(tid)

    for tid in to_remove:
        del tracklets[tid]

    if to_remove:
        print(f"[suppress] removed {len(to_remove)} coach/staff tracklets "
              f"({len(tracklets)} remaining)")
    return tracklets


# ══════════════════════════════════════════════════════════════════════════════
#  ZOOM TEAM HANDOFF
# ══════════════════════════════════════════════════════════════════════════════

def _apply_zoom_team_handoff(t_new: Tracklet, t_old: Tracklet, gap: int, sim: float,
                              debug=None, phase: str = 'enter_zoom') -> bool:
    """[pipeline_tracklet.py]"""
    if t_old.team in (_UNKNOWN, _REFEREE):
        return False
    if t_new.team == t_old.team and t_new.team_zoom_locked:
        return False
    prev_team = t_new.team
    t_new.team = t_old.team
    t_new.team_zoom_locked = True
    if debug and hasattr(debug, 'log_zoom_handoff'):
        debug.log_zoom_handoff(
            t_old.track_id, t_new.track_id, gap, sim, prev_team, t_old.team, phase)
    return True


def inherit_team_across_zoom_handoff(tracklets: dict, debug=None) -> int:
    """Two-pass team continuity across broadcast zoom boundaries.
    [pipeline_tracklet.py]
    """
    from pipeline_score_utils import cosine
    tlist = sorted(tracklets.values(), key=lambda t: t.start_frame or 0)
    n_enter = n_exit = 0

    for t_new in tlist:
        if t_new.start_frame is None or t_new.mean_feat is None:
            continue
        if not _is_zoom_fragment(t_new):
            continue
        best_pred, best_score, best_gap, best_cos = None, -1.0, 10**9, 0.0
        for t_old in tlist:
            if t_old.track_id == t_new.track_id:
                continue
            if t_old.end_frame is None or t_old.mean_feat is None:
                continue
            gap = t_new.start_frame - t_old.end_frame
            if gap < 0 or gap > _CFG.ZOOM_HANDOFF_MAX_GAP:
                continue
            cos = cosine(t_old.mean_feat, t_new.mean_feat)
            if cos < _CFG.ZOOM_HANDOFF_MIN_SIM:
                continue
            score = cos + (0.05 if t_old.team not in (_UNKNOWN, _REFEREE) else 0)
            score += (0.05 if t_old.team_zoom_locked else 0)
            score += (0.03 if _pitch_team_vote_counts(t_old) else 0)
            if score > best_score or (abs(score - best_score) < 1e-6 and gap < best_gap):
                best_score, best_gap, best_pred, best_cos = score, gap, t_old, cos
        if best_pred and _apply_zoom_team_handoff(
                t_new, best_pred, best_gap, best_cos, debug, 'enter_zoom'):
            n_enter += 1

    for t_new in tlist:
        if t_new.start_frame is None or t_new.mean_feat is None:
            continue
        if _is_zoom_fragment(t_new):
            continue
        best_pred, best_score, best_gap, best_cos = None, -1.0, 10**9, 0.0
        for t_old in tlist:
            if t_old.track_id == t_new.track_id:
                continue
            if t_old.end_frame is None or t_old.mean_feat is None:
                continue
            if not _is_zoom_fragment(t_old):
                continue
            if not (t_old.team_zoom_locked or t_old.team not in (_UNKNOWN, _REFEREE)):
                continue
            gap = t_new.start_frame - t_old.end_frame
            if gap < 0 or gap > _CFG.ZOOM_HANDOFF_MAX_GAP:
                continue
            cos = cosine(t_old.mean_feat, t_new.mean_feat)
            if cos < _CFG.ZOOM_HANDOFF_MIN_SIM:
                continue
            score = cos + (0.08 if t_old.team_zoom_locked else 0)
            if score > best_score or (abs(score - best_score) < 1e-6 and gap < best_gap):
                best_score, best_gap, best_pred, best_cos = score, gap, t_old, cos
        if best_pred and _apply_zoom_team_handoff(
                t_new, best_pred, best_gap, best_cos, debug, 'exit_zoom'):
            n_exit += 1

    if n_enter or n_exit:
        print(f"[zoom-handoff] enter={n_enter} exit={n_exit} team inheritances")
    return n_enter + n_exit


# ══════════════════════════════════════════════════════════════════════════════
#  INTRA-TRACKLET STABILITY SPLIT
# ══════════════════════════════════════════════════════════════════════════════

def _det_area(d: dict) -> float:
    return max(0.0, (d['x2'] - d['x1']) * (d['y2'] - d['y1']))


def _is_zoom_event(d1: dict, d2: dict, gap: int) -> Tuple[bool, float]:
    """[pipeline_tracklet.py]"""
    if gap > _CFG.ZOOM_GAP_FRAMES:
        return False, 1.0
    a1, a2 = _det_area(d1), _det_area(d2)
    if a1 < _CFG.ZOOM_MIN_AREA_PIXELS or a2 < _CFG.ZOOM_MIN_AREA_PIXELS:
        return False, 1.0
    ratio = max(a1, a2) / max(min(a1, a2), 1.0)
    return ratio >= _CFG.ZOOM_AREA_RATIO_THRESH, ratio


def _jump_dist_and_limit(d1: dict, d2: dict, gap: int):
    """[pipeline_tracklet.py]"""
    if _CFG.USE_PITCH:
        px1 = _normalize_pitch_x(d1.get('pitch_x'))
        px2 = _normalize_pitch_x(d2.get('pitch_x'))
        py1 = _clamp_pitch_y(d1.get('pitch_y'))
        py2 = _clamp_pitch_y(d2.get('pitch_y'))
        if all(v is not None for v in (px1, px2, py1, py2)):
            dist        = ((px2-px1)**2 + (py2-py1)**2)**0.5
            max_allowed = _CFG.INTRA_MAX_DRIFT_M_PER_S * (gap / 30.0)
            return dist, max_allowed
    cx1 = (d1.get('x1', 0)+d1.get('x2', 1))/2
    cy1 = (d1.get('y1', 0)+d1.get('y2', 1))/2
    cx2 = (d2.get('x1', 0)+d2.get('x2', 1))/2
    cy2 = (d2.get('y1', 0)+d2.get('y2', 1))/2
    dist        = (((cx2-cx1)/1920)**2 + ((cy2-cy1)/1080)**2)**0.5
    max_allowed = _CFG.INTRA_MAX_DRIFT_PER_S * (gap / 30.0)
    return dist, max_allowed


def intra_tracklet_stability_pass(tracklets: dict, debug=None) -> dict:
    """Zoom-aware intra-tracklet split pass.
    [pipeline_tracklet.py]
    """
    from pipeline_score_utils import cosine_np
    print(f"[stability] intra-split "
          f"(sim_thresh={_CFG.INTRA_SPLIT_THRESHOLD}, "
          f"jump_cap={_CFG.INTRA_MAX_DRIFT_M_PER_S:.0f} m/s)")

    n_alarm = n_split = n_zoom_avoided = 0
    next_id  = max(tracklets.keys()) + 10_000
    to_add: dict = {}; to_remove: set = set()

    cand_frames: dict = {}
    from collections import defaultdict
    cand_frames = defaultdict(int)
    for tid, t in tracklets.items():
        if not t.dets:
            continue
        sd = sorted(t.dets, key=lambda d: d.get('frame', 0))
        for i in range(len(sd)-1):
            d1, d2 = sd[i], sd[i+1]
            gap = d2.get('frame', 0) - d1.get('frame', 0)
            if 0 < gap <= 90 and not _is_zoom_event(d1, d2, gap)[0]:
                dist, maxd = _jump_dist_and_limit(d1, d2, gap)
                if dist > maxd * 2.0:
                    cand_frames[d2.get('frame', 0)] += 1

    ZOOM_SYNC_MIN = 3
    sync_zoom = {f for f, cnt in cand_frames.items() if cnt >= ZOOM_SYNC_MIN}
    if sync_zoom:
        print(f"[stability] {len(sync_zoom)} synchronised-zoom frames")

    ZOOM_LOG_COOLDOWN = 90

    for tid, t in list(tracklets.items()):
        bank   = t.feat_bank
        frames = t.feat_bank_frames
        min_req = _CFG.INTRA_SPLIT_WINDOW*2 + _CFG.INTRA_SPLIT_MIN_BANK
        if len(bank) < min_req:
            t.intra_min_sim = 1.0
            if debug:
                debug.log_intra_drift(tid, 1.0, 1.0, len(bank), False, False, 'none')
            continue

        order    = sorted(range(len(bank)), key=lambda i: frames[i])
        s_feats  = [bank[i]   for i in order]
        s_frames = [frames[i] for i in order]
        w        = _CFG.INTRA_SPLIT_WINDOW
        sims     = [cosine_np(np.mean(s_feats[i:i+w], axis=0),
                              np.mean(s_feats[i+1:i+1+w], axis=0))
                    for i in range(len(s_feats)-w)]
        k = _CFG.INTRA_SPLIT_MEDIAN_K
        fsims = ([float(np.median(sims[max(0, i-k//2):i+k//2+1])) for i in range(len(sims))]
                 if len(sims) >= k else sims)

        min_sim  = float(min(fsims)) if fsims else 1.0
        mean_sim = float(np.mean(fsims)) if fsims else 1.0
        t.intra_min_sim = min_sim

        split_point  = None
        split_reason = 'none'
        for i, sim in enumerate(fsims):
            if sim < _CFG.INTRA_SPLIT_THRESHOLD:
                split_point = s_frames[i + w]; split_reason = 'low_sim'; break

        zoom_detected   = False
        last_zoom_frame = None
        if split_point is None and t.dets:
            ds = sorted(t.dets, key=lambda d: d.get('frame', 0))
            for i in range(len(ds)-1):
                d1, d2 = ds[i], ds[i+1]
                gap    = d2.get('frame', 0) - d1.get('frame', 0)
                if gap == 0 or gap > 90:
                    continue
                is_zoom, ratio = _is_zoom_event(d1, d2, gap)
                frame2 = d2.get('frame', 0)
                if not is_zoom and frame2 in sync_zoom:
                    is_zoom = True; ratio = 0.0
                if is_zoom:
                    t.n_zoom_events += 1
                    if debug and (last_zoom_frame is None
                                  or (frame2-last_zoom_frame) >= ZOOM_LOG_COOLDOWN):
                        last_zoom_frame = frame2
                        debug.summary['n_zoom_events_detected'] = \
                            debug.summary.get('n_zoom_events_detected', 0) + 1
                    zoom_detected = True
                    continue
                dist, maxd = _jump_dist_and_limit(d1, d2, gap)
                if dist > maxd * 2.0:
                    split_point = frame2; split_reason = 'high_jump'; break

        alarm = min_sim < _CFG.INTRA_SPLIT_THRESHOLD or split_point is not None
        if alarm:
            n_alarm += 1
        if zoom_detected and split_point is None:
            n_zoom_avoided += 1

        split_performed = False
        if alarm and split_point is not None:
            db = [d for d in t.dets if d.get('frame', 0) <  split_point]
            da = [d for d in t.dets if d.get('frame', 0) >= split_point]
            bi = [i for i, f in enumerate(s_frames) if f <  split_point]
            ai = [i for i, f in enumerate(s_frames) if f >= split_point]
            orig_bi = [order[i] for i in bi]
            orig_ai = [order[i] for i in ai]

            if (len(db) >= _CFG.INTRA_SPLIT_MIN_FRAMES and len(da) >= _CFG.INTRA_SPLIT_MIN_FRAMES
                    and len(bi) >= _CFG.INTRA_SPLIT_MIN_BANK and len(ai) >= _CFG.INTRA_SPLIT_MIN_BANK):

                def _make_sub(new_tid, dets, bank_idx, orig_bank_idx):
                    st = Tracklet(new_tid)
                    st.dets               = dets
                    st.start_frame        = min(d['frame'] for d in dets)
                    st.end_frame          = max(d['frame'] for d in dets)
                    st.team               = t.team
                    st.role               = t.role
                    st.parent_tid         = tid
                    st.intra_split_reason = split_reason
                    st.feat_bank          = [s_feats[i] for i in bank_idx]
                    st.feat_bank_frames   = [s_frames[i] for i in bank_idx]
                    if st.feat_bank:
                        st.mean_feat = np.mean(st.feat_bank, axis=0)
                    if t.body_feat_bank and orig_bank_idx:
                        st.body_feat_bank = [t.body_feat_bank[i]
                                             for i in orig_bank_idx
                                             if i < len(t.body_feat_bank)]
                        if st.body_feat_bank:
                            st.mean_body_feat = np.mean(st.body_feat_bank, axis=0)
                    for attr in ('median_cx', 'median_cy', 'median_pitch_x', 'median_pitch_y',
                                 'median_bbox_w', 'median_bbox_h', 'median_aspect',
                                 'body_feat_mean_variance'):
                        setattr(st, attr, getattr(t, attr, None))
                    finalise_tracklet_role(st)
                    # CHANGE 2: jersey_hists and jersey_prototypes are not
                    # passed here (pre-conditioner pass); both default to None
                    # → compute_gk_confidence behaves bit-for-bit as before.
                    # Role is refined later in recalibrate_roles (post-conditioner).
                    if len(st.dets) < max(5, len(t.dets) * 0.1):
                        if st.role != t.role or st.team != t.team:
                            st.role          = t.role
                            st.team          = t.team
                            st.is_goalkeeper = t.is_goalkeeper
                            st.gk_confidence = getattr(t, 'gk_confidence', 0.0)
                    return st

                tA = _make_sub(tid, db, bi, orig_bi)
                new_tid = next_id; next_id += 1
                tB = _make_sub(new_tid, da, ai, orig_ai)

                to_remove.add(tid)
                to_add[tid] = tA; to_add[new_tid] = tB
                split_performed = True; n_split += 1

        if debug:
            debug.log_intra_drift(tid, min_sim, mean_sim, len(bank),
                                   alarm, split_performed, split_reason,
                                   zoom_detected=zoom_detected)

    for tid in to_remove:
        del tracklets[tid]
    tracklets.update(to_add)
    if debug:
        debug.summary['n_zoom_splits_avoided'] = n_zoom_avoided

    print(f"[stability] {n_alarm} alarm(s) | {n_split} split(s) | "
          f"{n_zoom_avoided} zoom-false-splits avoided | {len(tracklets)} tracklets")
    return tracklets
