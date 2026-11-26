"""
pipeline_matching.py
====================
Multi-cue pair scoring, graph matching (union-find), agglomerative
post-pass, k-reciprocal re-ranking, short tracklet absorption, and
label smoothing.

File tag: [pipeline_matching.py]
"""

import math
import time
from collections import Counter, defaultdict
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import cv2
import numpy as np

# injected at startup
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


# ── Embedding similarity calibration (Task C) ────────────────────────────────
def _calibrate_sim(s: float) -> float:
    """Apply affine calibration to a single embedding cosine similarity.

    When CFG.EMB_SIM_CALIBRATION is set to (alpha, beta), transforms:
        s' = clip(alpha * s + beta, -1.0, 1.0)
    Returns s unchanged when CFG.EMB_SIM_CALIBRATION is None (default for
    osnet/dino/histogram — calibration only activates for --embedder bfap).

    IMPORTANT: call this ONLY on embedding similarities (mean_sim, bank_sim,
    emb_sim).  Do NOT call on body_sim or any other cosine use.
    [pipeline_matching.py]
    """
    calib = getattr(_CFG, 'EMB_SIM_CALIBRATION', None)
    if calib is None:
        return s
    alpha, beta = calib
    return float(np.clip(alpha * s + beta, -1.0, 1.0))


# ── lazy helpers ──────────────────────────────────────────────────────────────
def _cosine(a, b):
    from pipeline_score_utils import cosine
    return cosine(a, b)

def _bank_sim(bA, bB):
    from pipeline_score_utils import bank_sim
    return bank_sim(bA, bB)

def _is_zoom_fragment(t):
    from pipeline_tracklet import _is_zoom_fragment as _izf
    return _izf(t)

def _label_miss_link_block_reason(
    tid_a: int,
    tid_b: int,
    iou_excl: set,
    cond_excl: set,
    temporal_excl: set,
    temporal_overlap: set,
) -> str:
    """Return the primary block reason for a high-sim pair that wasn't merged.
    Priority order: temporal_overlap > iou > conditioner > temporal > unknown.
    [pipeline_matching.py]
    """
    pair = (min(tid_a, tid_b), max(tid_a, tid_b))
    if pair in temporal_overlap:
        return 'temporal_overlap'
    if pair in iou_excl:
        return 'iou_exclusion'
    if pair in cond_excl:
        return 'conditioner_exclusion'
    if pair in temporal_excl:
        return 'temporal_exclusion'
    return 'soft_score_miss'

def _dominant_team_fraction(t):
    from pipeline_tracklet import _pitch_team_vote_counts
    from pipeline_score_utils import dominant_team_fraction as _dtf
    votes = _pitch_team_vote_counts(t)
    return _dtf(votes, noise_floor=_CFG.TEAM_VOTE_NOISE_FLOOR)

def _team_score(tA_team, tB_team, gkA=False, gkB=False, gk_conf_a=0.0, gk_conf_b=0.0):
    from pipeline_score_utils import team_score
    return team_score(tA_team, tB_team, unknown_label=_UNKNOWN,
                      gk_a=gkA, gk_b=gkB,
                      gk_conf_a=gk_conf_a, gk_conf_b=gk_conf_b)

def _position_score(tA, tB, fps, gap):
    from pipeline_score_utils import position_score
    gap_s = gap / max(fps, 1.0)
    return position_score(
        tA.median_pitch_x, tA.median_pitch_y, tA.median_cx, tA.median_cy,
        tB.median_pitch_x, tB.median_pitch_y, tB.median_cx, tB.median_cy,
        gap_s,
        use_pitch=_CFG.USE_PITCH,
        max_drift_m_per_s=_CFG.POSITION_MAX_DRIFT_M_PER_S,
        max_drift_cap_m=_CFG.POSITION_MAX_DRIFT_CAP_M,
        max_drift_per_s=_CFG.POSITION_MAX_DRIFT_PER_S,
    )

def _dimension_score(tA, tB):
    from pipeline_score_utils import dimension_score
    return dimension_score(tA.median_aspect, tB.median_aspect)

def _group_position_ok(ga, gb, fps):
    from pipeline_score_utils import group_position_ok
    return group_position_ok(ga, gb, fps,
                             max_drift_m_per_s=_CFG.POSITION_MAX_DRIFT_M_PER_S,
                             max_drift_cap_m=_CFG.POSITION_MAX_DRIFT_CAP_M)

def _groups_overlap(ga, gb):
    from pipeline_score_utils import groups_overlap
    return groups_overlap(ga, gb)


# ══════════════════════════════════════════════════════════════════════════════
#  CO-OCCURRENCE EXCLUSION
# ══════════════════════════════════════════════════════════════════════════════

def build_cooccurrence_exclusion(by_frame, start_frame, end_frame,
                                  tracklets: Optional[dict] = None) -> Set[Tuple[int, int]]:
    """Build IoU-gated co-occurrence exclusion set.
    [pipeline_matching.py]
    """
    from pipeline_score_utils import box_iou
    print("[exclusion] building IoU-gated co-occurrence constraint set ...")
    exclusions: Set[Tuple[int, int]] = set()
    for fi, dets in by_frame.items():
        if fi < start_frame or fi > end_frame:
            continue
        for i in range(len(dets)):
            for j in range(i+1, len(dets)):
                if box_iou(dets[i], dets[j]) > _CFG.IOU_EXCLUSION_THRESHOLD:
                    exclusions.add((min(dets[i]['track_id'], dets[j]['track_id']),
                                    max(dets[i]['track_id'], dets[j]['track_id'])))

    n_zoom_excl = 0
    if tracklets is not None:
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
                    if min(ze, oe) - max(zs, os_) > 0:
                        exclusions.add(pair)
                        n_zoom_excl += 1
            print(f"[fix] zoom fragment quarantine: {n_zoom_excl} zoom-vs-other "
                  f"exclusions added ({len(zoom_tids)} zoom fragments)")
    print(f"[exclusion] {len(exclusions):,} forbidden pairs")
    return exclusions


# ══════════════════════════════════════════════════════════════════════════════
#  TASK C -- Coarse pitch-zone occupancy histogram helpers
# ══════════════════════════════════════════════════════════════════════════════

_ZONE_BINS_X: int = 6   # longitudinal bins over [-52.5, 52.5]
_ZONE_BINS_Y: int = 3   # lateral bins over [-34.0, 34.0]


def compute_zone_occupancy_hist(t) -> np.ndarray:
    """Build and cache a normalised 6x3 pitch-zone occupancy histogram on t.

    The result is stored as t.zone_occupancy_hist (shape (_ZONE_BINS_X * _ZONE_BINS_Y,))
    and returned.  Subsequent calls return the cached value immediately.
    [pipeline_matching.py]
    """
    # Return cached value if already computed.
    cached = getattr(t, 'zone_occupancy_hist', None)
    if cached is not None:
        return cached

    from pipeline_core import PITCH_HALF_LENGTH_M, PITCH_HALF_WIDTH_M
    hist = np.zeros(_ZONE_BINS_X * _ZONE_BINS_Y, dtype=np.float32)
    n_valid = 0
    for d in t.dets:
        px = d.get('pitch_x')
        py = d.get('pitch_y')
        try:
            px = float(px); py = float(py)
        except (TypeError, ValueError):
            continue
        bx = int((px + PITCH_HALF_LENGTH_M) / (2.0 * PITCH_HALF_LENGTH_M) * _ZONE_BINS_X)
        by = int((py + PITCH_HALF_WIDTH_M)  / (2.0 * PITCH_HALF_WIDTH_M)  * _ZONE_BINS_Y)
        bx = max(0, min(_ZONE_BINS_X - 1, bx))
        by = max(0, min(_ZONE_BINS_Y - 1, by))
        hist[bx * _ZONE_BINS_Y + by] += 1.0
        n_valid += 1

    if n_valid > 0:
        hist /= n_valid   # normalise to sum-to-1 probability mass

    # Cache on the tracklet (safe because Tracklet uses __slots__ only with
    # named attrs; we fall back to object.__setattr__ if slot not present).
    try:
        t.zone_occupancy_hist = hist
    except AttributeError:
        pass   # slot not present in this version -- hist will be recomputed
    return hist


def zone_overlap_sim(tA, tB) -> float:
    """Histogram intersection between the two tracklets' zone occupancy histograms.

    Returns a value in [0, 1].  Two tracklets that always occupy the same
    pitch zones score 1.0; completely disjoint zones score 0.0.
    [pipeline_matching.py]
    """
    ha = compute_zone_occupancy_hist(tA)
    hb = compute_zone_occupancy_hist(tB)
    if ha is None or hb is None:
        return 0.0
    return float(np.minimum(ha, hb).sum())


# ══════════════════════════════════════════════════════════════════════════════
#  PAIR SCORING
# ══════════════════════════════════════════════════════════════════════════════

def pair_score(tA, tB, fps: float, return_details: bool = False):
    """Score a candidate merge (tA must end before tB starts).
    [pipeline_matching.py]
    """
    from body_part_features import BODY_FEAT_DIM, ZONES
    from pipeline_reliability import compute_merge_confidence
    from gk_diagnostics import color_override_penalty, fusion_attribution

    details: dict = {'reject_reason': ''}

    if (tA.end_frame is None or tB.start_frame is None
            or tA.end_frame >= tB.start_frame
            or tA.mean_feat is None or tB.mean_feat is None):
        details['reject_reason'] = 'invalid_order_or_missing_feat'
        return (0., 0., 0., 0., -np.inf, details) if return_details else (0., 0., 0., 0., -np.inf)

    gap = tB.start_frame - tA.end_frame
    details['gap_frames'] = gap
    if gap > _CFG.MAX_REID_GAP_FRAMES:
        details['reject_reason'] = 'gap_too_large'
        return (0., 0., 0., 0., -np.inf, details) if return_details else (0., 0., 0., 0., -np.inf)

    if tA.role != tB.role:
        if (getattr(tA, 'is_goalkeeper', False) or getattr(tB, 'is_goalkeeper', False)
                or (getattr(tA, 'gk_confidence', 0) >= 0.40
                    and getattr(tB, 'gk_confidence', 0) >= 0.40)):
            pass
        else:
            details['reject_reason'] = 'role_mismatch'
            return (0., 0., 0., 0., -np.inf, details) if return_details else (0., 0., 0., 0., -np.inf)

    # Physics hard veto
    if ((_CFG.PHYSICS_VETO_ENABLED and _CFG.USE_PITCH)
            and tA.median_pitch_x is not None and tA.median_pitch_y is not None
            and tB.median_pitch_x is not None and tB.median_pitch_y is not None):
        gap_s = gap / max(fps, 1.0)
        if gap_s > 0:
            dist_m = math.hypot(
                tB.median_pitch_x - tA.median_pitch_x,
                tB.median_pitch_y - tA.median_pitch_y,
            )
            implied_speed = dist_m / gap_s
            if implied_speed > _CFG.PHYSICS_VETO_MAX_SPEED_M_S:
                details['reject_reason'] = 'physics_veto'
                details['implied_speed_m_s'] = round(implied_speed, 1)
                return (0., 0., 0., 0., -np.inf, details) if return_details else (0., 0., 0., 0., -np.inf)

    mean_sim = _calibrate_sim(_cosine(tA.mean_feat, tB.mean_feat))
    bank_sim_val = (_calibrate_sim(_bank_sim(tA.feat_bank, tB.feat_bank))
                    if tA.feat_bank and tB.feat_bank else mean_sim)
    emb_sim = (0.70 * bank_sim_val + 0.30 * mean_sim)
    # LONG_GAP_DECAY_FLOOR: emb_sim is never decayed below this fraction of
    # its raw value, preventing a 2-minute gap from crushing a strong embedding
    # match to near-zero regardless of its discriminative quality.
    _decay_factor = max(
        getattr(_CFG, 'LONG_GAP_DECAY_FLOOR', 0.35),
        _CFG.TEMPORAL_DECAY_PER_S ** (gap / max(fps, 1.0)),
    )
    emb_sim *= _decay_factor
    details.update({'mean_sim': mean_sim, 'bank_sim': bank_sim_val, 'emb_sim': emb_sim})

    body_sim = None
    body_weight_eff = 0.0
    if tA.mean_body_feat is not None and tB.mean_body_feat is not None:
        arms_valid_a = tA.body_zone_valid_counts.get('arms', 0) >= _CFG.ARMS_ZONE_MIN_VALID_COUNT
        arms_valid_b = tB.body_zone_valid_counts.get('arms', 0) >= _CFG.ARMS_ZONE_MIN_VALID_COUNT
        # Task B: suppress arms zone per-tracklet independently; only zero the
        # arms slice for the side that lacks valid arm observations, leaving
        # other zones unaffected on both sides.
        a_feat = tA.mean_body_feat.copy()
        b_feat = tB.mean_body_feat.copy()
        _BZ = BODY_FEAT_DIM // len(ZONES)
        arms_range = slice(2 * _BZ, 3 * _BZ)
        arms_suppressed = False
        if not arms_valid_a:
            a_feat[arms_range] = 0.0
            arms_suppressed = True
        if not arms_valid_b:
            b_feat[arms_range] = 0.0
            arms_suppressed = True
        body_sim = _cosine(a_feat, b_feat)
        details['body_sim'] = body_sim
        if arms_suppressed:
            details['body_sim_arms_suppressed'] = True

        if body_sim is not None:
            body_info_a = getattr(tA, 'body_feat_mean_variance', 0.0)
            body_info_b = getattr(tB, 'body_feat_mean_variance', 0.0)
            # Task B: BODY_SIM_MIN_BOTH_LOW flag -- suppress only when BOTH
            # sides have insufficient crop variance (not either).
            _both_low_gate = getattr(_CFG, 'BODY_SIM_MIN_BOTH_LOW', True)
            _low_a = body_info_a < _CFG.BODY_CROP_MIN_VARIANCE
            _low_b = body_info_b < _CFG.BODY_CROP_MIN_VARIANCE
            _suppress_variance = (_low_a and _low_b) if _both_low_gate else (_low_a or _low_b)
            if _suppress_variance:
                details['body_sim_suppressed'] = True
                details['body_sim_suppress_reason'] = 'low_crop_variance'
                details['body_sim'] = None
                body_sim = None

        if body_sim is not None:
            def _body_weight(trk) -> float:
                qs = getattr(trk, 'quality_score', 0.5)
                zu = getattr(trk, 'zoom_uncertainty', 0.0)
                bw = qs * (1.0 - zu)
                if trk.body_feat_bank:
                    norms = [float(np.linalg.norm(v)) for v in trk.body_feat_bank]
                    mean_norm = sum(norms) / len(norms)
                    if mean_norm < 1e-6:
                        bw = 0.0
                else:
                    bw = 0.0
                return max(0.0, min(1.0, bw))

            body_weight_A = _body_weight(tA)
            body_weight_B = _body_weight(tB)
            body_weight_eff = max(0.0, min(1.0, min(body_weight_A, body_weight_B)))
            details['body_weight_eff'] = round(body_weight_eff, 4)

            if body_weight_eff < 0.1:
                details['body_sim_suppressed'] = True
            else:
                body_alpha = _CFG.BODY_FEAT_ALPHA * body_weight_eff
                emb_sim = ((1.0 - body_alpha) * emb_sim + body_alpha * body_sim)
                details['emb_sim'] = emb_sim
        details['emb_sim'] = emb_sim

    ts = _team_score(tA.team, tB.team,
                     gkA=tA.is_goalkeeper, gkB=tB.is_goalkeeper,
                     gk_conf_a=getattr(tA, 'gk_confidence', 0),
                     gk_conf_b=getattr(tB, 'gk_confidence', 0))
    ps = _position_score(tA, tB, fps, gap)
    ds = _dimension_score(tA, tB)
    details['pos_score'] = ps

    # Task C: zone occupancy overlap -- positive prior for same-team pairs.
    zos = zone_overlap_sim(tA, tB)
    details['zone_overlap_sim'] = round(zos, 4)

    position_veto_applied = False
    if gap < _CFG.POSITION_VETO_MIN_GAP_FRAMES:
        pass
    elif (gap <= _CFG.POSITION_VETO_GAP_FRAMES and ps <= _CFG.POSITION_VETO_MAX_SCORE):
        # TASK J + K: the zone-overlap veto-skip is removed (TASK K).
        # Instead apply a waiver: if embedding + body sim are both strong AND
        # same-team, skip the veto entirely (no penalty).
        # Otherwise apply only the soft penalty -- never set reject_reason here
        # so downstream merge logic does not treat this as a hard rejection.
        _waive_emb  = getattr(_CFG, 'VETO_WAIVE_EMB',  0.70)
        _waive_body = getattr(_CFG, 'VETO_WAIVE_BODY', 0.85)
        _same_team  = (tA.team == tB.team
                       and tA.team not in (_UNKNOWN, _REFEREE))
        _waived = (
            _same_team
            and emb_sim >= _waive_emb
            and body_sim is not None
            and body_sim >= _waive_body
        )
        if _waived:
            details['position_veto_waived'] = True
        else:
            # ── FIX TASK 1: additional waiver — emb_sim >= POSITION_WAIVER_EMB_SIM AND same team
            _pos_fix_enabled = getattr(_CFG, 'ENABLE_POSITION_DRIFT_FIX', True)
            _waiver_emb      = getattr(_CFG, 'POSITION_WAIVER_EMB_SIM', 0.62)
            if (_pos_fix_enabled and _same_team and emb_sim >= _waiver_emb):
                position_veto_applied = False
                details['position_drift_waived'] = True
                details['position_drift_waiver_reason'] = \
                    f"emb_sim={emb_sim:.3f} >= {_waiver_emb}, same_team"
            else:
                position_veto_applied = True
            # Note: reject_reason is intentionally NOT set here so the pair
            # remains a valid candidate in the merge loop (ws stays finite).

    if (tA.team not in (_UNKNOWN, _REFEREE) and tB.team not in (_UNKNOWN, _REFEREE)
            and tA.team != tB.team):
        gk_pass = (getattr(tA, 'is_goalkeeper', False) or getattr(tB, 'is_goalkeeper', False)
                   or (getattr(tA, 'gk_confidence', 0) >= 0.40
                       and getattr(tB, 'gk_confidence', 0) >= 0.40))
        dom_a = _dominant_team_fraction(tA)
        dom_b = _dominant_team_fraction(tB)
        noise_floor_pass = (dom_a >= 1.0 or dom_b >= 1.0)
        if not (gk_pass or noise_floor_pass):
            details['reject_reason'] = 'cross_team'
            return (emb_sim, ts, ps, ds, -np.inf, details) if return_details else (emb_sim, ts, ps, ds, -np.inf)

    weighted = ((_CFG.W_EMBEDDING * emb_sim)
                + (_CFG.W_TEAM     * ts)
                + (_CFG.W_POSITION * ps)
                + (_CFG.W_DIMENSION * ds))

    # Task C: add zone occupancy prior for same-team (or unknown-team) pairs.
    # Cross-team block is enforced before we reach here, so ts==0.0 only for
    # confirmed cross-team pairs which are already returned early.
    _w_zone_prior = getattr(_CFG, 'W_ZONE_PRIOR', 0.0)
    if _w_zone_prior > 0.0 and ts > 0.0:
        weighted += _w_zone_prior * zos
        details['zone_prior_bonus'] = round(_w_zone_prior * zos, 4)

    merge_conf, merge_risk, risk_reason = compute_merge_confidence(
        tA, tB, emb_sim, body_sim, ps, ts, gap, fps)
    details['merge_confidence'] = merge_conf
    details['merge_risk']       = merge_risk
    details['risk_reason']      = risk_reason

    if (body_sim is not None
            and body_sim >= _CFG.BODY_SIM_RESCUE_THRESHOLD
            and emb_sim >= _CFG.BODY_SIM_RESCUE_EMB_MIN):
        weighted = min(1.0, weighted + _CFG.BODY_SIM_RESCUE_SCORE_BONUS)
        details['body_sim_rescue'] = True
        details['weighted_after_rescue'] = round(weighted, 4)

    if position_veto_applied:
        weighted = max(0.0, weighted - _CFG.POSITION_VETO_SOFT_PENALTY)
        details['position_veto_penalty'] = round(_CFG.POSITION_VETO_SOFT_PENALTY, 2)
        details['weighted_after_veto'] = round(weighted, 4)

    # ── FIX TASK 3: guarded merge floor — pairs between new and old thresholds need extra signals
    if getattr(_CFG, 'ENABLE_MERGE_FLOOR_GUARD', True):
        _old_thresh = getattr(_CFG, 'MERGE_GUARD_UPPER_BOUND', 0.55)
        if _old_thresh > 0 and weighted < _old_thresh:
            _guard_ok = True
            # Require same known team
            if tA.team in (_UNKNOWN, _REFEREE) or tB.team in (_UNKNOWN, _REFEREE) or tA.team != tB.team:
                _guard_ok = False
            # Require torso-colour similarity (HISTCMP_CORREL)
            if _guard_ok:
                _th_a = getattr(tA, 'torso_color_hist', None)
                _th_b = getattr(tB, 'torso_color_hist', None)
                if _th_a is not None and _th_b is not None:
                    _torso_sim = float(cv2.compareHist(
                        np.asarray(_th_a, dtype=np.float32),
                        np.asarray(_th_b, dtype=np.float32),
                        cv2.HISTCMP_CORREL))
                    details['guard_torso_sim'] = round(_torso_sim, 3)
                    if _torso_sim < getattr(_CFG, 'MERGE_GUARD_TORSO_MIN', 0.55):
                        _guard_ok = False
            # Require position continuity
            if _guard_ok:
                if ps < getattr(_CFG, 'MERGE_GUARD_POSITION_MIN', 0.25):
                    _guard_ok = False
            if not _guard_ok:
                weighted = max(0.0, weighted - 0.20)  # push below threshold
                details['merge_guard_blocked'] = True

    if _CFG.COLOR_OVERRIDE_ENABLED:
        patch_sim = 0.5
        color_penalty, color_reason = color_override_penalty(tA, tB, body_sim, patch_sim)
        if color_penalty > 0:
            weighted -= color_penalty * _CFG.COLOR_OVERRIDE_PENALTY_STRENGTH
            details['color_override_penalty'] = round(color_penalty, 4)
            details['color_override_reason'] = color_reason

    if _CFG.FUSION_ATTRIBUTION_ENABLED and return_details:
        details['fusion_attribution'] = fusion_attribution(
            emb_sim, body_sim, ps, ts, weighted,
            tA.team, tB.team, tA.role, tB.role,
            tA.is_goalkeeper, tB.is_goalkeeper,
        )

    if return_details:
        return emb_sim, ts, ps, ds, weighted, details
    return emb_sim, ts, ps, ds, weighted


# ══════════════════════════════════════════════════════════════════════════════
#  GRAPH MATCHING
# ══════════════════════════════════════════════════════════════════════════════

def run_graph_matching(
    tracklets, fps, by_frame, start_frame, end_frame,
    extra_constraints: Optional[Set[Tuple[int, int]]] = None,
    forced_merges: Optional[List[FrozenSet[int]]] = None,
    debug=None,
) -> Tuple[dict, Set, dict, dict, Set, dict]:
    """Graph-matching stage — conditioner-aware.
    [pipeline_matching.py]
    """
    from pipeline_reliability import (
        compute_cluster_confidence, compute_cluster_purity,
        compute_team_density_penalty, _diagnose_union_failure,
    )

    iou_exclusions         = build_cooccurrence_exclusion(by_frame, start_frame, end_frame, tracklets=tracklets)
    conditioner_exclusions = set(extra_constraints) if extra_constraints else set()
    temporal_exclusions    = set()
    exclusions             = set(iou_exclusions)

    if extra_constraints:
        before = len(exclusions)
        exclusions |= extra_constraints
        print(f"[match] conditioner added {len(exclusions)-before:,} extra exclusion pairs "
              f"(total {len(exclusions):,})")

    eligible   = {tid: t for tid, t in tracklets.items()
                  if t.dets and len(t.dets) >= _CFG.MIN_TRACKLET_FRAMES}
    skipped    = len(tracklets) - len(eligible)
    print(f"[match] {skipped} short tracklets skipped  ({len(eligible)} eligible)")

    # Temporal overlap exclusion
    temporal_ov = 0
    n_double_detections = 0
    temporal_overlap_pairs = []
    for tid_a, tA in list(eligible.items()):
        if tA.start_frame is None or tA.end_frame is None:
            continue
        for tid_b, tB in list(eligible.items()):
            if tid_a >= tid_b:
                continue
            if tB.start_frame is None or tB.end_frame is None:
                continue
            pair = (min(tid_a, tid_b), max(tid_a, tid_b))
            if pair in exclusions:
                continue
            overlap = (min(tA.end_frame, tB.end_frame)
                       - max(tA.start_frame, tB.start_frame))
            if overlap > _CFG.TEMPORAL_OVERLAP_MAX_FRAMES_GRAPH:
                # ── FIX TASK 4: double-detection check via bbox IoU — same player double-boxed
                #    should NOT trigger a hard exclusion.
                _is_dd = False
                if getattr(_CFG, 'ENABLE_TEMPORAL_OVERLAP_IOU', True) and overlap > 5:
                    _iou_thresh = getattr(_CFG, 'TEMPORAL_OVERLAP_IOU_THRESHOLD', 0.50)
                    _ov_start = max(tA.start_frame, tB.start_frame)
                    _ov_end = min(tA.end_frame, tB.end_frame)
                    _iou_samples = []
                    for _fi in range(_ov_start, min(_ov_start + 10, _ov_end + 1)):
                        _dets = by_frame.get(_fi, [])
                        _dA = [d for d in _dets if d['track_id'] == tid_a]
                        _dB = [d for d in _dets if d['track_id'] == tid_b]
                        if _dA and _dB:
                            from pipeline_score_utils import box_iou as _box_iou
                            _i = _box_iou(_dA[0], _dB[0])
                            _iou_samples.append(_i)
                            if len(_iou_samples) >= 5:
                                break
                    if _iou_samples:
                        _mean_iou = sum(_iou_samples) / len(_iou_samples)
                        if _mean_iou >= _iou_thresh:
                            _is_dd = True
                            n_double_detections += 1
                if not _is_dd:
                    gk_a = sum(1 for _t in [eligible.get(tid_a)]
                               if _t and getattr(_t, 'gk_confidence', 0) >= 0.40)
                    gk_b = sum(1 for _t in [eligible.get(tid_b)]
                               if _t and getattr(_t, 'gk_confidence', 0) >= 0.40)
                    if gk_a >= 1 and gk_b >= 1:
                        continue
                    exclusions.add(pair)
                    temporal_exclusions.add(pair)
                    temporal_ov += 1
                dur_a = (tA.end_frame - tA.start_frame + 1)
                dur_b = (tB.end_frame - tB.start_frame + 1)
                shorter_dur = min(dur_a, dur_b)
                overlap_frac = overlap / max(shorter_dur, 1)
                emb_sim_val = (_calibrate_sim(_cosine(tA.mean_feat, tB.mean_feat))
                               if tA.mean_feat is not None and tB.mean_feat is not None
                               else None)
                temporal_overlap_pairs.append((
                    tid_a, tid_b, overlap, shorter_dur, overlap_frac,
                    tA.start_frame, tA.end_frame,
                    tB.start_frame, tB.end_frame,
                    tA.team, tB.team, emb_sim_val,
                ))
    if temporal_ov or n_double_detections:
        print(f"[fix] temporal overlap: {temporal_ov} excluded, "
              f"{n_double_detections} double-detections skipped "
              f"(max {_CFG.TEMPORAL_OVERLAP_MAX_FRAMES_GRAPH}f overlap, "
              f"IoU ≥ {getattr(_CFG, 'TEMPORAL_OVERLAP_IOU_THRESHOLD', 0.50)})")
        if debug:
            debug.write_temporal_overlap_exclusions_csv(temporal_overlap_pairs)
    if debug:
        debug.summary.update({'n_raw_tracklets': len(tracklets),
                               'n_short_skipped': skipped,
                               'n_eligible': len(eligible),
                               'n_temporal_overlap_excluded': temporal_ov,
                               'n_double_detections_skipped': n_double_detections})

    tlist  = sorted(eligible.values(), key=lambda t: t.start_frame or 0)
    n      = len(tlist)
    idx_of = {t.track_id: i for i, t in enumerate(tlist)}
    parent = list(range(n))
    comp   = [frozenset({t.track_id}) for t in tlist]
    cluster_conf       = [_CFG.CLUSTER_CONF_INITIAL] * n
    cluster_merge_count = [0] * n
    merge_edge_map: Dict[Tuple[int, int], dict] = {}

    # CHANGE 1: per-component interval lists for transitive same-frame collision check.
    # Each entry is a list of (start_frame, end_frame) intervals — one per tracklet in
    # that component.  Intervals with None start/end are skipped (treated as no-constraint).
    comp_intervals: Dict[int, list] = {}
    for i, t in enumerate(tlist):
        if t.start_frame is not None and t.end_frame is not None:
            comp_intervals[i] = [(t.start_frame, t.end_frame)]
        else:
            comp_intervals[i] = []   # no interval → contributes no constraint

    n_hard_overlap_blocks = 0   # counts merges blocked by the transitive interval check

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(x, y, mconf=0.5, forced=False):
        nonlocal n_hard_overlap_blocks   # CHANGE 1: counter lives in run_graph_matching scope
        rx, ry = find(x), find(y)
        if rx == ry:
            return False

        # CHANGE 1 — Hard same-frame-collision guard (transitive).
        # This MUST be the very first check — it overrides forced=True, GK merges,
        # and every other gate below.  Two components whose tracklet intervals overlap
        # by >0 frames (i.e. min(e1,e2) - max(s1,s2) > 0) represent the same player
        # in two places at once and can never be merged.
        ivs_rx = comp_intervals.get(rx, [])
        ivs_ry = comp_intervals.get(ry, [])
        if ivs_rx and ivs_ry:
            for (s1, e1) in ivs_rx:
                for (s2, e2) in ivs_ry:
                    if min(e1, e2) - max(s1, s2) > 0:
                        n_hard_overlap_blocks += 1
                        return False
        gk_count_a = sum(1 for tid in comp[rx]
                         if getattr(tracklets.get(tid), 'gk_confidence', 0) >= 0.40)
        gk_count_b = sum(1 for tid in comp[ry]
                         if getattr(tracklets.get(tid), 'gk_confidence', 0) >= 0.40)
        any_gk_a = gk_count_a >= max(1, len(comp[rx]) * 0.5)
        any_gk_b = gk_count_b >= max(1, len(comp[ry]) * 0.5)
        if not (forced and any_gk_a and any_gk_b):
            for ta in comp[rx]:
                for tb in comp[ry]:
                    if (min(ta, tb), max(ta, tb)) in exclusions:
                        return False
        elif debug:
            debug.summary.setdefault('gk_exclusion_skips', 0)
            debug.summary['gk_exclusion_skips'] += 1

        min_conf = min(cluster_conf[rx], cluster_conf[ry])
        if min_conf < _CFG.CLUSTER_CONF_STRICT_THRESHOLD:
            pass  # threshold handled externally
        if min_conf < _CFG.CLUSTER_CONF_FREEZE_THRESHOLD:
            return False

        if _CFG.OVERCROWD_PENALTY_ENABLED:
            combined = comp[rx] | comp[ry]
            gk_count = sum(1 for tid in combined
                           if getattr(tracklets.get(tid), 'gk_confidence', 0) >= 0.40)
            any_gk_combined = gk_count >= max(1, len(combined) * 0.5)
            if not (forced and any_gk_combined):
                penalty = compute_team_density_penalty(combined, tracklets, by_frame, start_frame, end_frame)
                if penalty > 0.3:
                    if debug:
                        debug.summary.setdefault('gk_overcrowd_blocks', 0)
                        debug.summary['gk_overcrowd_blocks'] += 1
                    return False

        if len(comp[rx]) >= len(comp[ry]):
            parent[ry] = rx
            comp[rx] = comp[rx] | comp[ry]
            purity = compute_cluster_purity(comp[rx], tracklets)
            cluster_conf[rx] = compute_cluster_confidence(
                cluster_conf[rx], mconf, purity, 0, len(comp[rx]))
            cluster_merge_count[rx] += 1
            # CHANGE 1: merge interval lists into the new root (rx wins)
            comp_intervals[rx] = comp_intervals.get(rx, []) + comp_intervals.get(ry, [])
            comp_intervals.pop(ry, None)
        else:
            parent[rx] = ry
            comp[ry] = comp[ry] | comp[rx]
            purity = compute_cluster_purity(comp[ry], tracklets)
            cluster_conf[ry] = compute_cluster_confidence(
                cluster_conf[ry], mconf, purity, 0, len(comp[ry]))
            cluster_merge_count[ry] += 1
            # CHANGE 1: merge interval lists into the new root (ry wins)
            comp_intervals[ry] = comp_intervals.get(ry, []) + comp_intervals.get(rx, [])
            comp_intervals.pop(rx, None)
        return True

    # Pre-apply forced merges
    n_forced = 0
    if forced_merges:
        print(f"[match] pre-applying {len(forced_merges)} forced-merge sets ...")
        for fset in forced_merges:
            valid = [tid for tid in fset if tid in idx_of]
            if len(valid) < 2:
                continue
            root_i = idx_of[valid[0]]
            for tid in valid[1:]:
                j = idx_of[tid]
                if union(root_i, j, forced=True):
                    n_forced += 1
                    ta = tlist[root_i].track_id
                    tb = tlist[j].track_id
                    merge_edge_map[(min(ta, tb), max(ta, tb))] = {
                        'merge_conf': 1.0, 'merge_risk': 0.0,
                        'risk_reason': 'forced_gk_merge',
                        'weighted': 0.999, 'emb_sim': 0.9,
                        'gap_frames': abs(
                            (tracklets.get(ta).start_frame or 0)
                            - (tracklets.get(tb).end_frame or 0)),
                    }
        print(f"[match] {n_forced} forced-merge unions applied")

    merged = 0; last_log = time.time()
    soft_veto_log: List[dict] = []
    _silent_rejection_counts: dict = {}   # WS-B: aggregate instead of per-pair print
    # WS-B: track emb_sim for merged pairs and high-score-but-rejected pairs
    _merged_emb_sims: List[float] = []
    _nearmiss_emb_sims: List[float] = []
    for j in range(1, n):
        tB = tlist[j]
        if tB.start_frame is None:
            continue
        candidates = []
        for i in range(j-1, max(j-_CFG.GTA_BLOCK_SIZE, -1), -1):
            tA = tlist[i]
            if tA.end_frame is None:
                continue
            if (tB.start_frame - tA.end_frame) > _CFG.MAX_REID_GAP_FRAMES:
                break
            if debug:
                emb, ts, ps, ds, ws, det = pair_score(tA, tB, fps, return_details=True)
            else:
                emb, ts, ps, ds, ws = pair_score(tA, tB, fps)
                det = None
            if ws > -1e9:
                candidates.append((i, tA, emb, ts, ps, ds, ws, det))
                if det and det.get('position_veto_penalty') is not None:
                    soft_veto_log.append({
                        'tid_a': tA.track_id, 'tid_b': tB.track_id,
                        'gap_frames': tB.start_frame - tA.end_frame, 'ws': ws,
                    })
            elif debug and det and det.get('reject_reason'):
                gap_f = tB.start_frame - tA.end_frame
                if gap_f <= 900 and det['reject_reason'] in (
                        'cross_team', 'role_mismatch', 'position_veto',
                        'gap_too_large',
                        'invalid_order_or_missing_feat', 'physics_veto'):
                    debug.log_pair_reject(tA, tB, det['reject_reason'], det,
                                          weighted=ws if ws > -1e8 else -1.0,
                                          team_score=ts, pos_score=ps)
        if time.time() - last_log > 5:
            if debug:  # only emit progress when debug logger is active (proxy for verbose)
                print(f"  [match] {j}/{n} ...")
            last_log = time.time()
        if not candidates:
            continue
        ranked = sorted(candidates, key=lambda c: c[6], reverse=True)
        bi, tA, emb, ts, ps, ds, ws, det = ranked[0]
        mconf  = (det or {}).get('merge_confidence', 0.5)
        mrisk  = (det or {}).get('merge_risk', 0.0)
        risk_r = (det or {}).get('risk_reason', '')

        ri = find(bi); rj = find(j)
        effective_threshold = _CFG.MERGE_THRESHOLD
        min_cluster_conf = min(cluster_conf[ri], cluster_conf[rj])
        strict = False
        if min_cluster_conf < _CFG.CLUSTER_CONF_FREEZE_THRESHOLD:
            continue
        if min_cluster_conf < _CFG.CLUSTER_CONF_STRICT_THRESHOLD:
            effective_threshold = _CFG.MERGE_THRESHOLD * _CFG.CLUSTER_CONF_STRICT_MULTIPLIER
            strict = True

        if debug:
            debug.log_match_candidates(
                tB, [(c[1], c[2], c[3], c[4], c[5], c[6], c[7]) for c in ranked],
                merged=False)
        ok = False
        blocked_reason = None
        if ws >= effective_threshold:
            root_bi = find(bi); root_j = find(j)
            any_gk_comp = any(
                getattr(tracklets.get(tid), 'gk_confidence', 0) >= 0.40
                for tid in (comp[root_bi] | comp[root_j]))
            tB_is_gk = getattr(tB, 'gk_confidence', 0) >= 0.40
            tA_is_gk = getattr(tlist[bi], 'gk_confidence', 0) >= 0.40
            if any_gk_comp and not (tA_is_gk or tB_is_gk):
                blocked_reason = 'gk_hitchhiker'
                if debug:
                    jst_block = f"blocked_gk_hitchhiker; tA_gk={tA_is_gk} tB_gk={tB_is_gk}"
                    debug.log_merge(tlist[bi], tB, emb, ts, ps, ds, ws,
                                    'blocked_gk_hitchhiker', jst_block, details=det)
            else:
                ok = union(bi, j, mconf)
                if not ok:
                    ri2 = find(bi); rj2 = find(j)
                    cf_a = cluster_conf[ri2] if ri2 < len(cluster_conf) else 0
                    cf_b = cluster_conf[rj2] if rj2 < len(cluster_conf) else 0
                    blocked_reason = _diagnose_union_failure(
                        tlist[bi], tB, exclusions, cf_a, cf_b, fps,
                        idx_of=idx_of, parent=parent,
                        comp=comp, tracklets=tracklets, by_frame=by_frame,
                        start_frame=start_frame, end_frame=end_frame)
                    if ws >= _CFG.MERGE_THRESHOLD:
                        if not det:
                            det = {}
                        det['reject_reason'] = blocked_reason
                        if blocked_reason not in ('already_merged',):
                            _silent_rejection_counts[blocked_reason] = \
                                _silent_rejection_counts.get(blocked_reason, 0) + 1
            jst = (f"emb_sim={emb:.3f}; team_score={ts:.2f}; pos_score={ps:.2f}; "
                   f"dim_score={ds:.2f}; weighted={ws:.3f} ≥ {effective_threshold:.3f}"
                   + (" (strict)" if strict else "") + f"; "
                   f"gap={tB.start_frame-tA.end_frame}f; merge_conf={mconf:.3f}; "
                   f"{'MERGED' if ok else 'BLOCKED_EXCLUSION'}"
                   + (f"; reason={blocked_reason}" if blocked_reason else ""))
            if debug:
                debug.log_merge(tA, tB, emb, ts, ps, ds, ws,
                                 'merged' if ok else 'blocked_exclusion', jst, details=det)
                debug.log_match_candidates(
                    tB, [(c[1], c[2], c[3], c[4], c[5], c[6], c[7]) for c in ranked],
                    merged=ok)
            if ok:
                merged += 1
                _merged_emb_sims.append(emb)   # WS-B
                merge_edge_map[(min(tA.track_id, tB.track_id),
                                max(tA.track_id, tB.track_id))] = {
                    'merge_conf': mconf, 'merge_risk': mrisk,
                    'risk_reason': risk_r, 'weighted': ws,
                    'emb_sim': emb, 'gap_frames': tB.start_frame - tA.end_frame,
                }
        elif debug and ws >= _CFG.MERGE_THRESHOLD * 0.80:
            _nearmiss_emb_sims.append(emb)   # WS-B
            debug.log_merge(tA, tB, emb, ts, ps, ds, ws, 'near_miss',
                            f"near_miss: ws={ws:.3f} < {_CFG.MERGE_THRESHOLD}", details=det)

    if soft_veto_log:
        short_gap_vetoes = sum(1 for r in soft_veto_log if r['gap_frames'] < _CFG.POSITION_VETO_MIN_GAP_FRAMES)
        long_gap_vetoes  = sum(1 for r in soft_veto_log if r['gap_frames'] >= _CFG.POSITION_VETO_MIN_GAP_FRAMES)
        print(f"[fix] position veto: {short_gap_vetoes} short-gap, {long_gap_vetoes} long-gap penalties applied")

    # WS-B: Aggregate silent rejection summary (replaces per-pair prints)
    if _silent_rejection_counts:
        total_rej = sum(_silent_rejection_counts.values())
        breakdown = ', '.join(f"{r}: {c}" for r, c in sorted(_silent_rejection_counts.items()))
        print(f"[fix] {total_rej} silent rejections ({breakdown})")

    # WS-B: Embedding quality summary for merged pairs and high-score near-misses
    if _merged_emb_sims:
        _a = np.array(_merged_emb_sims)
        print(f"[quality] emb_sim distribution for merged pairs: "
              f"min={_a.min():.3f} mean={_a.mean():.3f} "
              f"median={float(np.median(_a)):.3f} max={_a.max():.3f} (n={len(_a)})")
    if _nearmiss_emb_sims:
        _b = np.array(_nearmiss_emb_sims)
        print(f"[quality] emb_sim distribution for REJECTED high-score pairs "
              f"(ws>={_CFG.MERGE_THRESHOLD*0.8:.3f} but not merged): "
              f"min={_b.min():.3f} mean={_b.mean():.3f} max={_b.max():.3f} (n={len(_b)})")

    # CHANGE 1: report hard same-frame-overlap blocks (mirrors the pairwise report above)
    print(f"[fix] hard same-frame-overlap blocks: {n_hard_overlap_blocks} merges rejected")
    if debug:
        debug.summary['n_hard_overlap_blocks'] = n_hard_overlap_blocks

    root_to_reid: dict = {}; reid_counter = 1; tid_to_reid: dict = {}
    for i, t in enumerate(tlist):
        root = find(i)
        if root not in root_to_reid:
            root_to_reid[root] = reid_counter; reid_counter += 1
        tid_to_reid[t.track_id] = root_to_reid[root]
    for tid in tracklets:
        if tid not in tid_to_reid:
            tid_to_reid[tid] = reid_counter; reid_counter += 1

    n_unique = len(set(tid_to_reid.values()))
    n_eligible = len([t for t in tracklets.values() if len(t.dets) >= _CFG.MIN_TRACKLET_FRAMES])
    print(f"[match] merged {merged} pairs + {n_forced} forced → {n_unique} reid_ids "
          f"(from {n_eligible} eligible tracklets)")

    # Team-purity split
    n_split_purity = 0
    comp_tid_to_root: Dict[int, int] = {}
    root_to_tids: Dict[int, list] = {}
    for i, t in enumerate(tlist):
        r = find(i)
        comp_tid_to_root[t.track_id] = r
        root_to_tids.setdefault(r, []).append(t.track_id)
    root_rid: Dict[int, int] = {}
    for tid, rid in tid_to_reid.items():
        if tid in comp_tid_to_root:
            r = comp_tid_to_root[tid]
            if r not in root_rid:
                root_rid[r] = rid
    for r, tids in root_to_tids.items():
        if len(tids) < 3:
            continue
        teams = [getattr(tracklets.get(tid), 'team', _UNKNOWN) for tid in tids]
        team_counts = Counter(t for t in teams if t not in (_UNKNOWN,))
        if not team_counts:
            continue
        dominant_team, dominant_count = team_counts.most_common(1)[0]
        total = sum(team_counts.values())
        if _REFEREE in team_counts and any(t not in (_REFEREE, _UNKNOWN) for t in teams):
            n_split_ref = 0
            for tid in tids:
                tt = tracklets.get(tid)
                if tt is None:
                    continue
                if getattr(tt, 'team', _UNKNOWN) == _REFEREE:
                    tid_to_reid[tid] = reid_counter
                    n_split_ref += 1
            if n_split_ref > 0:
                reid_counter += 1
                n_split_purity += n_split_ref
            continue
        purity = dominant_count / max(total, 1)
        if purity >= 0.80:
            continue
        in_goal_count = sum(1 for tid in tids if
            abs(getattr(tracklets.get(tid), 'median_pitch_x', 0) or 0) >= _CFG.GK_SPATIAL_THRESHOLD_M
            and getattr(tracklets.get(tid), 'median_pitch_x', None) is not None)
        in_goal = in_goal_count >= max(2, len(tids) * 0.5)
        if in_goal:
            continue
        minority_team = next((t for t in team_counts if t != dominant_team and t not in (_UNKNOWN, _REFEREE)), None)
        minority_count = sum(1 for tid2 in tids
                             if (tracklets.get(tid2) is not None
                                 and getattr(tracklets.get(tid2), 'team', _UNKNOWN) == minority_team))
        if minority_count <= 1:
            continue
        for tid in tids:
            tt = tracklets.get(tid)
            if tt is None or len(tt.dets) < 15:
                continue
            t_team = getattr(tt, 'team', _UNKNOWN)
            if t_team in (_UNKNOWN, _REFEREE):
                continue
            if t_team != dominant_team:
                trk_purity = _dominant_team_fraction(tt)
                if trk_purity >= 0.85:
                    continue
                tid_to_reid[tid] = reid_counter
                n_split_purity += 1
        if n_split_purity > 0:
            reid_counter += 1
    if n_split_purity > 0:
        n_unique = len(set(tid_to_reid.values()))
        print(f"[match] team-purity split: {n_split_purity} tracklets re-labelled "
              f"(→ {n_unique} unique reid_ids)")

    temporal_overlap_set: Set[Tuple[int, int]] = set()
    for (ta, tb, *_rest) in temporal_overlap_pairs:
        temporal_overlap_set.add((min(ta, tb), max(ta, tb)))
    # FIX 3: expose both sets under distinct keys so the debug logger can
    # label 'temporal_overlap' (frame-overlap-blocked) vs 'temporal_exclusion'
    # (the IoU-gated frame-overlap superset) separately.
    exclusion_sources = {
        'iou':              iou_exclusions,
        'conditioner':      conditioner_exclusions,
        'temporal':         temporal_exclusions,
        'temporal_overlap': temporal_overlap_set,   # FIX 3: new key
        'merged':           exclusions,
    }
    cluster_confidence_map: Dict[int, float] = {}
    if debug:
        debug.summary['n_reid_ids'] = n_unique
        root_set = {find(i) for i in range(n)}
        for i in range(n):
            root = find(i)
            cluster_confidence_map[tlist[i].track_id] = cluster_conf[root]
        n_low = sum(1 for c in cluster_conf if c < _CFG.CLUSTER_CONF_STRICT_THRESHOLD)
        n_frozen = sum(1 for c in cluster_conf if c < _CFG.CLUSTER_CONF_FREEZE_THRESHOLD)
        debug.summary['n_low_conf_clusters'] = n_low
        debug.summary['n_frozen_clusters'] = n_frozen
        debug.summary['mean_cluster_confidence'] = round(float(np.mean(cluster_conf[:n])), 4)
        if forced_merges:
            debug.audit_forced_merges(tracklets, forced_merges)
        debug.write_graph_components(tracklets, tid_to_reid)
        debug.write_cluster_confidence(cluster_conf, tlist)
        debug.log_stage('graph_matching',
                        f'merged={merged} forced_unions={n_forced} '
                        f'exclusions={len(exclusions)} '
                        f'low_conf_clusters={n_low} frozen={n_frozen}')
    else:
        for i in range(n):
            root = find(i)
            cluster_confidence_map[tlist[i].track_id] = cluster_conf[root]

    return tid_to_reid, exclusions, merge_edge_map, cluster_confidence_map, temporal_overlap_set, exclusion_sources


# ══════════════════════════════════════════════════════════════════════════════
#  AGGLOMERATIVE PASS
# ══════════════════════════════════════════════════════════════════════════════

def agglomerative_pass(tracklets, tid_to_reid, exclusions, fps, debug=None) -> dict:
    """Post-merge agglomerative grouping.
    [pipeline_matching.py]  — FIX 1 applied
    """
    print(f"[agglom] up to {_CFG.AGGLOM_MAX_PASSES} post-merge passes ...")
    total_merges = 0

    for pass_num in range(1, _CFG.AGGLOM_MAX_PASSES + 1):
        # Rebuild gdata fresh from tid_to_reid every pass (already done in original)
        groups: dict = defaultdict(list)
        for tid, rid in tid_to_reid.items():
            if tid in tracklets:
                groups[rid].append(tracklets[tid])

        gdata = {}
        for rid, tlist in groups.items():
            feats = [t.mean_feat for t in tlist if t.mean_feat is not None]
            if not feats:
                continue
            centroid = np.mean(feats, axis=0)
            norm = np.linalg.norm(centroid)
            centroid = centroid / norm if norm > 1e-8 else centroid
            frames = (
                [t.start_frame for t in tlist if t.start_frame is not None]
                + [t.end_frame   for t in tlist if t.end_frame   is not None]
            )
            teams   = [t.team for t in tlist]
            roles   = [t.role for t in tlist]
            pxs     = [t.median_pitch_x for t in tlist if t.median_pitch_x is not None]
            pys     = [t.median_pitch_y for t in tlist if t.median_pitch_y is not None]
            q_scores = [getattr(t, 'quality_score',    0.5) for t in tlist]
            zoom_pen = [getattr(t, 'zoom_uncertainty', 0.0) for t in tlist]
            gdata[rid] = {
                'centroid':           centroid,
                'start':              min(frames) if frames else 0,
                'end':                max(frames) if frames else 0,
                'intervals':          [(t.start_frame, t.end_frame) for t in tlist
                                       if t.start_frame is not None
                                       and t.end_frame is not None],
                'member_tids':        {t.track_id for t in tlist},
                'team':               Counter(teams).most_common(1)[0][0],
                'role':               Counter(roles).most_common(1)[0][0],
                'n_feats':            len(feats),
                'median_pitch_x':     float(np.median(pxs)) if pxs else None,
                'median_pitch_y':     float(np.median(pys)) if pys else None,
                # FIX 1a: store as mutable scalars so in-pass merges update them
                'mean_quality':       float(np.mean(q_scores))  if q_scores else 0.5,
                'max_zoom_uncertainty': float(max(zoom_pen))    if zoom_pen  else 0.0,
                # FIX 1b: track weighted frame counts for quality blending
                'total_frames':       sum(
                    (t.end_frame - t.start_frame + 1)
                    for t in tlist
                    if t.start_frame is not None and t.end_frame is not None
                ) or 1,
            }

        rids = sorted(gdata.keys())
        reassign: dict = {}

        def resolve(r):
            while r in reassign:
                r = reassign[r]
            return r

        n_this = 0
        for i in range(len(rids)):
            for j in range(i + 1, len(rids)):
                ra, rb = resolve(rids[i]), resolve(rids[j])
                if ra == rb or ra not in gdata or rb not in gdata:
                    continue
                ga, gb = gdata[ra], gdata[rb]

                # Overlap check
                # CHANGE 1 — confirmed: this is a TRUE hard skip.  If max_ov >
                # TEMPORAL_OVERLAP_MAX_FRAMES_AGGLOM (currently 3), the loop
                # continues immediately with no path that bypasses the `continue`.
                # The "[agglom] relaxed-overlap merge" path only fires when
                # 0 < max_ov <= TEMPORAL_OVERLAP_MAX_FRAMES_AGGLOM AND
                # centroid_sim >= AGGLOM_THRESHOLD + 0.05 — both extra guards must
                # pass before the merge proceeds.
                max_ov = 0
                for s1, e1 in ga.get('intervals', ()):
                    for s2, e2 in gb.get('intervals', ()):
                        ov = min(e1, e2) - max(s1, s2)
                        if ov > max_ov:
                            max_ov = ov
                if max_ov > _CFG.TEMPORAL_OVERLAP_MAX_FRAMES_AGGLOM:
                    continue

                centroid_sim = (
                    float(np.dot(ga['centroid'], gb['centroid']))
                    if ga.get('centroid') is not None and gb.get('centroid') is not None
                    else 0.0
                )
                if max_ov > 0 and centroid_sim < _CFG.AGGLOM_THRESHOLD + 0.05:
                    continue
                # NOTE: relaxed-overlap print moved to after all guards (below)

                if ga['role'] != gb['role']:
                    continue
                if (ga['team'] not in (_UNKNOWN, _REFEREE)
                        and gb['team'] not in (_UNKNOWN, _REFEREE)
                        and ga['team'] != gb['team']):
                    continue
                excluded = any(
                    (min(ta, tb), max(ta, tb)) in exclusions
                    for ta in ga['member_tids']
                    for tb in gb['member_tids']
                )
                if excluded:
                    continue
                if not _group_position_ok(ga, gb, fps):
                    continue

                gap_f = (
                    gb['start'] - ga['end'] if gb['start'] > ga['end']
                    else ga['start'] - gb['end']
                )
                # LONG_GAP_DECAY_FLOOR: same floor as pair_score so that
                # long-gap centroid similarity isn't crushed to near-zero.
                _agglom_decay = max(
                    getattr(_CFG, 'LONG_GAP_DECAY_FLOOR', 0.35),
                    _CFG.TEMPORAL_DECAY_PER_S ** (gap_f / max(fps, 1.0)),
                )
                sim = (
                    float(np.dot(ga['centroid'], gb['centroid']))
                    * _agglom_decay
                )

                # FIX 1c: use the CURRENT (possibly merged) quality/zoom values
                # from gdata rather than re-reading from tlist, so the threshold
                # is stable across passes for unchanged groups.
                zoom_penalty = max(
                    ga.get('max_zoom_uncertainty', 0.0),
                    gb.get('max_zoom_uncertainty', 0.0),
                )
                sim -= zoom_penalty * 0.15

                min_qual = min(
                    ga.get('mean_quality', 0.5),
                    gb.get('mean_quality', 0.5),
                )
                if min_qual < 0.35:
                    continue
                effective_threshold = _CFG.AGGLOM_THRESHOLD
                if min_qual < 0.55:
                    effective_threshold = _CFG.AGGLOM_THRESHOLD * 1.15

                # ── FIX TASK 3: guarded floor for agglomerative merges — require same team
                if getattr(_CFG, 'ENABLE_MERGE_FLOOR_GUARD', True):
                    _ag_old = getattr(_CFG, 'AGGLOM_GUARD_UPPER_BOUND', 0.65)
                    if sim < _ag_old:
                        if (ga['team'] in (_UNKNOWN, _REFEREE)
                                or gb['team'] in (_UNKNOWN, _REFEREE)
                                or ga['team'] != gb['team']):
                            continue

                if sim >= effective_threshold:
                    # Print ONLY when the merge actually fires, so passes 2+3
                    # don't show stale candidates that are blocked by guards above
                    if max_ov > 0:
                        print(f"[agglom] relaxed-overlap merge: "
                              f"rid_a={ra} rid_b={rb} overlap={max_ov}f sim={centroid_sim:.3f}")
                    if debug:
                        debug.log_agglomerative(
                            pass_num, ra, rb, sim, gap_f, True,
                            relaxed_overlap=(max_ov > 0))
                    reassign[rb] = ra
                    na, nb = ga['n_feats'], gb['n_feats']
                    mc   = (ga['centroid'] * na + gb['centroid'] * nb) / (na + nb)
                    norm = np.linalg.norm(mc)

                    # FIX 1d: blend quality and zoom so merged node carries the
                    # correct combined values for the remainder of this pass and
                    # all subsequent passes (prevents threshold drift).
                    fa  = ga.get('total_frames', 1)
                    fb  = gb.get('total_frames', 1)
                    f_total = fa + fb
                    blended_quality = (
                        (ga['mean_quality'] * fa + gb['mean_quality'] * fb) / f_total
                    )
                    blended_zoom = max(
                        ga.get('max_zoom_uncertainty', 0.0),
                        gb.get('max_zoom_uncertainty', 0.0),
                    )

                    gdata[ra].update({
                        'centroid':    mc / norm if norm > 1e-8 else mc,
                        'start':       min(ga['start'], gb['start']),
                        'end':         max(ga['end'],   gb['end']),
                        'intervals':   ga['intervals'] + gb['intervals'],
                        'member_tids': ga['member_tids'] | gb['member_tids'],
                        'n_feats':     na + nb,
                        # FIX 1d continued: write back blended scalars
                        'mean_quality':         blended_quality,
                        'max_zoom_uncertainty': blended_zoom,
                        'total_frames':         f_total,
                    })
                    del gdata[rb]
                    n_this += 1

        for tid in tid_to_reid:
            tid_to_reid[tid] = resolve(tid_to_reid[tid])

        total_merges += n_this
        n_unique = len(set(tid_to_reid.values()))
        print(f"  [agglom] pass {pass_num}: {n_this} merges → {n_unique} reid_ids")
        if n_this == 0:
            break

    if debug:
        debug.summary['n_reid_ids'] = len(set(tid_to_reid.values()))
        debug.log_stage('agglomerative', f'total_merges={total_merges}')
    return tid_to_reid


# ══════════════════════════════════════════════════════════════════════════════
#  K-RECIPROCAL RE-RANKING
# ══════════════════════════════════════════════════════════════════════════════

def apply_reranking_bonus(tracklets, tid_to_reid, exclusions, fps, debug=None) -> dict:
    """[pipeline_matching.py]"""
    if not _CFG.RERANK_ENABLED:
        return tid_to_reid
    groups: dict = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        if tid in tracklets:
            groups[rid].append(tracklets[tid])
    if len(groups) > _CFG.RERANK_MAX_GROUPS:
        print(f"[rerank] skipped — {len(groups)} groups > limit")
        return tid_to_reid

    gdata = {}
    for rid, tlist in groups.items():
        feats = [t.mean_feat for t in tlist if t.mean_feat is not None]
        if not feats:
            continue
        c = np.mean(feats, axis=0); norm = np.linalg.norm(c)
        c = c/norm if norm > 1e-8 else c
        frames = ([t.start_frame for t in tlist if t.start_frame is not None]
                  + [t.end_frame for t in tlist if t.end_frame is not None])
        teams = [t.team for t in tlist]; roles = [t.role for t in tlist]
        pxs = [t.median_pitch_x for t in tlist if t.median_pitch_x is not None]
        pys = [t.median_pitch_y for t in tlist if t.median_pitch_y is not None]
        gdata[rid] = {'centroid': c, 'start': min(frames) if frames else 0,
                      'end': max(frames) if frames else 0,
                      'intervals': [(t.start_frame, t.end_frame) for t in tlist
                                    if t.start_frame is not None and t.end_frame is not None],
                      'member_tids': {t.track_id for t in tlist},
                      'team': Counter(teams).most_common(1)[0][0],
                      'role': Counter(roles).most_common(1)[0][0],
                      'n_feats': len(feats),
                      'median_pitch_x': float(np.median(pxs)) if pxs else None,
                      'median_pitch_y': float(np.median(pys)) if pys else None}

    rids = list(gdata.keys()); nt = len(rids)
    if nt < 2:
        return tid_to_reid
    centroids = np.stack([gdata[r]['centroid'] for r in rids])
    sim_mat   = centroids @ centroids.T
    top_k = {}
    for i, rid in enumerate(rids):
        row = sim_mat[i].copy(); row[i] = -1.0
        top_k[rid] = set(rids[j] for j in np.argsort(row)[-_CFG.RERANK_K:][::-1])

    reassign: dict = {}

    def resolve(r):
        while r in reassign:
            r = reassign[r]
        return r

    n_bonuses = 0
    for i in range(nt):
        for j in range(i+1, nt):
            ra, rb = resolve(rids[i]), resolve(rids[j])
            if ra == rb or ra not in gdata or rb not in gdata:
                continue
            ga, gb = gdata[ra], gdata[rb]
            # CHANGE 1 — confirmed: _groups_overlap (pipeline_score_utils.groups_overlap)
            # uses `s1 <= e2 and s2 <= e1`, which for integer frame indices is equivalent
            # to overlap >= 1 frame (i.e. >0 frames).  Any shared frame → reject.
            # This is the correct hard-zero-tolerance check for apply_reranking_bonus.
            if _groups_overlap(ga, gb):
                continue
            if ga['role'] != gb['role']:
                continue
            if (ga['team'] not in (_UNKNOWN, _REFEREE) and gb['team'] not in (_UNKNOWN, _REFEREE)
                    and ga['team'] != gb['team']):
                continue
            excluded = any((min(ta, tb), max(ta, tb)) in exclusions
                           for ta in ga['member_tids'] for tb in gb['member_tids'])
            if excluded:
                continue
            if not _group_position_ok(ga, gb, fps):
                continue
            if not (rids[i] in top_k.get(rids[j], set()) and rids[j] in top_k.get(rids[i], set())):
                continue
            gap_f = (gb['start']-ga['end'] if gb['start']>ga['end'] else ga['start']-gb['end'])
            # LONG_GAP_DECAY_FLOOR: same floor as pair_score and agglomerative_pass.
            _rerank_decay = max(
                getattr(_CFG, 'LONG_GAP_DECAY_FLOOR', 0.35),
                _CFG.TEMPORAL_DECAY_PER_S ** (gap_f / max(fps, 1.0)),
            )
            base  = (float(np.dot(ga['centroid'], gb['centroid'])) * _rerank_decay)
            final = base + _CFG.RERANK_LAMBDA
            if debug:
                debug.log_rerank_bonus(ra, rb, base, _CFG.RERANK_LAMBDA, final,
                                       final >= _CFG.AGGLOM_THRESHOLD)
            if final >= _CFG.AGGLOM_THRESHOLD:
                reassign[rb] = ra
                na, nb = ga['n_feats'], gb['n_feats']
                mc = (ga['centroid']*na + gb['centroid']*nb)/(na+nb)
                norm = np.linalg.norm(mc)
                gdata[ra].update({'centroid': mc/norm if norm > 1e-8 else mc,
                                  'start': min(ga['start'], gb['start']),
                                  'end':   max(ga['end'],   gb['end']),
                                  'intervals': ga['intervals'] + gb['intervals'],
                                  'member_tids': ga['member_tids'] | gb['member_tids'],
                                  'n_feats': na+nb})
                del gdata[rb]; n_bonuses += 1

    for tid in tid_to_reid:
        r = tid_to_reid[tid]
        while r in reassign:
            r = reassign[r]
        tid_to_reid[tid] = r

    n_unique = len(set(tid_to_reid.values()))
    print(f"[rerank] {n_bonuses} reciprocal merges → {n_unique} reid_ids")
    if debug:
        debug.summary['n_reid_ids'] = n_unique
    return tid_to_reid


# ══════════════════════════════════════════════════════════════════════════════
#  SHORT TRACKLET ABSORPTION
# ══════════════════════════════════════════════════════════════════════════════

def absorb_short_tracklets(tracklets, tid_to_reid, fps, debug=None) -> dict:
    """[pipeline_matching.py]"""
    print("[absorb] absorbing short tracklets ...")
    reid_intervals: Dict[int, list] = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        t = tracklets.get(tid)
        if t and t.start_frame is not None and t.end_frame is not None:
            reid_intervals[rid].append((t.start_frame, t.end_frame, tid))

    def _overlaps(rid, s, e):
        return any(a <= e and b >= s for a, b, _ in reid_intervals.get(rid, []))

    short_tids = [tid for tid, t in tracklets.items()
                  if t.start_frame is not None and t.end_frame is not None
                  and (t.end_frame-t.start_frame) < _CFG.SHORT_ABSORB_FRAMES
                  and t.mean_feat is not None]
    long_tids  = [tid for tid, t in tracklets.items()
                  if t.start_frame is not None and t.end_frame is not None
                  and (t.end_frame-t.start_frame) >= _CFG.SHORT_ABSORB_FRAMES
                  and t.mean_feat is not None]
    if not short_tids or not long_tids:
        print(f"[absorb] nothing to absorb ({len(short_tids)} short, {len(long_tids)} long)")
        return tid_to_reid

    n_absorbed = 0
    for s_tid in short_tids:
        st = tracklets[s_tid]
        best_sim, best_long = -1.0, None
        for l_tid in long_tids:
            lt = tracklets[l_tid]
            if lt.mean_feat is None:
                continue
            if st.role != lt.role:
                continue
            gap = min(abs((st.start_frame or 0)-(lt.end_frame or 0)),
                      abs((lt.start_frame or 0)-(st.end_frame or 0)))
            if gap > _CFG.MAX_REID_GAP_FRAMES:
                continue
            if (st.team not in (_UNKNOWN, _REFEREE) and lt.team not in (_UNKNOWN, _REFEREE)
                    and st.team != lt.team):
                continue
            sim = _cosine(st.mean_feat, lt.mean_feat)
            if sim > best_sim:
                best_sim = sim; best_long = l_tid

        if best_long is not None and best_sim >= _CFG.SHORT_ABSORB_THRESH:
            old_rid = tid_to_reid.get(s_tid, s_tid)
            new_rid = tid_to_reid.get(best_long, best_long)
            if (st.start_frame is not None and st.end_frame is not None
                    and _overlaps(new_rid, st.start_frame, st.end_frame)):
                continue
            if old_rid != new_rid:
                tid_to_reid[s_tid] = new_rid
                reid_intervals[new_rid].append((st.start_frame, st.end_frame, s_tid))
                n_absorbed += 1
                if debug:
                    debug.log_short_absorb(s_tid, best_long,
                                           (st.end_frame or 0)-(st.start_frame or 0),
                                           best_sim, old_rid, new_rid)

    n_unique = len(set(tid_to_reid.values()))
    print(f"[absorb] absorbed {n_absorbed} → {n_unique} reid_ids")
    if debug:
        debug.summary['n_short_absorbed'] = n_absorbed
        debug.summary['n_reid_ids']       = n_unique
    return tid_to_reid



# ══════════════════════════════════════════════════════════════════════════════
#  LONG-GAP IDENTITY RECONNECTION
# ══════════════════════════════════════════════════════════════════════════════

def reconnect_long_gap_identities(
    tracklets: dict,
    tid_to_reid: dict,
    exclusions: Set[Tuple[int, int]],
    fps: float,
    by_frame: dict,
    start_frame: int,
    end_frame: int,
    debug=None,
    half_time_split_frame: Optional[int] = None,
    verbose_progress: bool = False,
) -> dict:
    """Additional reconciliation pass targeting long-range identity drift.

    Runs AFTER agglomerative_pass + apply_reranking_bonus + absorb_short_tracklets.
    Specifically targets reid groups separated by gaps larger than what the
    normal graph-matching and agglomerative passes consider, using a decoupled
    scoring approach that includes pitch-zone occupancy profiles.

    Hard temporal-overlap constraint (same as comp_intervals in run_graph_matching
    and groups_overlap in apply_reranking_bonus) is enforced with ZERO tolerance:
    any pair of groups whose tracklet intervals share ≥ 1 frame is unconditionally
    blocked.  This is consistent with the same-frame-collision rule from the
    previous session.

    half_time_split_frame: when set, zone comparison mirrors pitch_x for groups
    whose detections fall predominantly in opposite halves (side-switch awareness).

    [pipeline_matching.py]
    """
    if not getattr(_CFG, 'LONG_GAP_DECAY_FLOOR', None):
        # Config not updated — skip silently rather than crash
        print("[longgap] skipped — LONG_GAP_DECAY_FLOOR not in Config")
        return tid_to_reid

    print("[longgap] starting long-gap identity reconnection pass ...")

    # ── Step 1: Build per-reid group data ─────────────────────────────────────
    # Import _pitch_zone from the orchestrator (player_reid_pipeline).
    # It lives there (not in pipeline_tracklet) — see the file-read notes.
    try:
        from player_reid_pipeline import _pitch_zone as _pz
    except ImportError:
        # Fallback: define a minimal inline version in case of circular import
        def _pz(px, py, cx=None, cy=None):
            _HL = 52.5; _HW = 34.0; _GK = getattr(_CFG, 'GK_PITCH_X_THRESHOLD', 42.0)
            if px is not None and py is not None:
                px = max(-_HL, min(_HL, float(px)))
                py = max(-_HW, min(_HW, float(py)))
                v = 'top' if px <= -_GK else ('bottom' if px >= _GK else 'mid')
                h = ('left' if py < -_HW/3 else 'right' if py > _HW/3 else 'center')
                return f"{v}_{h}"
            if cx is None or cy is None:
                return 'mid_center'
            h = 'left' if cx < 0.33 else ('right' if cx > 0.67 else 'center')
            v = 'top'  if cy < 0.33 else ('bottom' if cy > 0.67 else 'mid')
            return f"{v}_{h}"

    # Group tracklets by reid_id
    groups: dict = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        if tid in tracklets:
            groups[rid].append(tracklets[tid])

    # Build group-level metadata: centroid, intervals, team, role, zone profile,
    # tracklet count, total frame span.
    gdata: dict = {}
    zone_profile: dict = {}   # rid → {zone_str: fraction}
    team_profile: dict = {}   # rid → dominant team string
    half_dominance: dict = {} # rid → {h1_frac, h2_frac, zone_h1, zone_h2}

    for rid, tlist in groups.items():
        feats = [t.mean_feat for t in tlist if t.mean_feat is not None]
        if not feats:
            continue
        centroid = np.mean(feats, axis=0)
        norm = np.linalg.norm(centroid)
        centroid = centroid / norm if norm > 1e-8 else centroid

        frames = ([t.start_frame for t in tlist if t.start_frame is not None]
                  + [t.end_frame   for t in tlist if t.end_frame   is not None])
        if not frames:
            continue

        intervals = [(t.start_frame, t.end_frame) for t in tlist
                     if t.start_frame is not None and t.end_frame is not None]

        teams = [t.team for t in tlist]
        roles = [t.role for t in tlist]

        n_tracklets = len(tlist)
        total_frames = sum(
            (t.end_frame - t.start_frame + 1)
            for t in tlist
            if t.start_frame is not None and t.end_frame is not None
        ) or 1

        # Zone occupancy profile: iterate over all detections in all tracklets
        # WS-A: split into half1 / half2 if half_time_split_frame is set.
        zone_counts:   Counter = Counter()
        zone_counts_h1: Counter = Counter()
        zone_counts_h2: Counter = Counter()
        n_h1 = n_h2 = 0
        for t in tlist:
            for d in t.dets:
                px = d.get('pitch_x')
                py = d.get('pitch_y')
                cx = ((d.get('x1', 0) + d.get('x2', 1)) / 2.0) / max(1920, 1)
                cy = ((d.get('y1', 0) + d.get('y2', 1)) / 2.0) / max(1080, 1)
                try:
                    px = float(px) if px is not None else None
                    py = float(py) if py is not None else None
                except (TypeError, ValueError):
                    px = py = None
                zone = _pz(px, py, cx, cy)
                zone_counts[zone] += 1
                # Half split
                if half_time_split_frame is not None:
                    frame_idx = d.get('frame', 0)
                    if frame_idx < half_time_split_frame:
                        zone_counts_h1[zone] += 1
                        n_h1 += 1
                    else:
                        zone_counts_h2[zone] += 1
                        n_h2 += 1

        total_z = max(sum(zone_counts.values()), 1)
        zone_profile[rid] = {z: c / total_z for z, c in zone_counts.items()}

        # Store per-half fractions for half-dominance check in scoring
        _total_dets = n_h1 + n_h2
        half_dominance[rid] = {
            'h1_frac': n_h1 / max(_total_dets, 1),
            'h2_frac': n_h2 / max(_total_dets, 1),
            'zone_h1': ({z: c / max(n_h1, 1) for z, c in zone_counts_h1.items()}
                        if n_h1 > 0 else {}),
            'zone_h2': ({z: c / max(n_h2, 1) for z, c in zone_counts_h2.items()}
                        if n_h2 > 0 else {}),
        }

        dom_team = Counter(t for t in teams if t not in (_UNKNOWN, _REFEREE))
        team_profile[rid] = (dom_team.most_common(1)[0][0]
                             if dom_team else Counter(teams).most_common(1)[0][0])

        gdata[rid] = {
            'centroid':    centroid,
            'start':       min(frames),
            'end':         max(frames),
            'intervals':   intervals,
            'member_tids': {t.track_id for t in tlist},
            'team':        Counter(teams).most_common(1)[0][0],
            'role':        Counter(roles).most_common(1)[0][0],
            'n_feats':     len(feats),
            'n_tracklets': n_tracklets,
            'total_frames': total_frames,
        }

    if len(gdata) < 2:
        print("[longgap] too few groups — skipping")
        return tid_to_reid

    # Config values (with safe getattr fallbacks)
    LONGGAP_FLOOR     = getattr(_CFG, 'LONG_GAP_DECAY_FLOOR', 0.35)
    W_EMB             = getattr(_CFG, 'W_LONGGAP_EMB', 0.55)
    W_ZONE            = getattr(_CFG, 'W_LONGGAP_ZONE', 0.35)
    W_TEAM            = getattr(_CFG, 'W_LONGGAP_TEAM', 0.10)
    THRESHOLD         = getattr(_CFG, 'LONGGAP_RECONNECT_THRESHOLD', 0.68)
    MIN_FRAMES        = getattr(_CFG, 'LONGGAP_MIN_GROUP_FRAMES', 300)
    MIN_TRACKLETS     = getattr(_CFG, 'LONGGAP_MIN_GROUP_TRACKLETS', 3)
    MAX_GAP           = getattr(_CFG, 'MAX_REID_GAP_FRAMES', 2700)
    LONGGAP_MIN_GAP   = getattr(_CFG, 'GTA_BLOCK_SIZE', 500)  # frames
    MIN_EMB_SIM       = getattr(_CFG, 'LONGGAP_MIN_EMB_SIM', 0.45)
    MAX_SPAN_PER_HALF = getattr(_CFG, 'LONGGAP_MAX_MERGED_SPAN_FRAMES', 36_000)
    HALF_DOM_THRESH   = getattr(_CFG, 'HALF_DOMINANCE_THRESHOLD', 0.70)

    rids = list(gdata.keys())

    # ── Step 2: Enumerate candidate pairs and score them ──────────────────────
    candidates = []

    for i in range(len(rids)):
        for j in range(i + 1, len(rids)):
            ra, rb = rids[i], rids[j]
            ga, gb = gdata[ra], gdata[rb]

            # Determine temporal order: ga must end before gb starts (or vice versa)
            if ga['end'] < gb['start']:
                g_early, g_late, rid_early, rid_late = ga, gb, ra, rb
            elif gb['end'] < ga['start']:
                g_early, g_late, rid_early, rid_late = gb, ga, rb, ra
            else:
                # Intervals overlap — HARD BLOCK (zero tolerance, consistent with
                # comp_intervals guard in run_graph_matching and groups_overlap in
                # apply_reranking_bonus).
                # Check: s1 <= e2 and s2 <= e1 means any shared frame → skip.
                # Equivalently: NOT (g_early['end'] < g_late['start']).
                continue

            gap_frames = g_late['start'] - g_early['end']

            # Only target gaps in the range (LONGGAP_MIN_GAP, MAX_GAP].
            # Gaps at or below LONGGAP_MIN_GAP were already handled by earlier passes.
            if gap_frames <= LONGGAP_MIN_GAP or gap_frames > MAX_GAP:
                continue

            # HARD TEMPORAL-OVERLAP CHECK (transitive, across all member intervals):
            # For each interval in g_early, for each in g_late — if any pair
            # overlaps by even 1 frame, block unconditionally.
            overlap_found = False
            for (s1, e1) in g_early['intervals']:
                for (s2, e2) in g_late['intervals']:
                    if s1 <= e2 and s2 <= e1:   # same condition as groups_overlap
                        overlap_found = True
                        break
                if overlap_found:
                    break
            if overlap_found:
                continue

            # Role match
            if g_early['role'] != g_late['role']:
                continue

            # Cross-team guard (identical to agglomerative_pass)
            team_e = team_profile.get(rid_early, g_early['team'])
            team_l = team_profile.get(rid_late,  g_late['team'])
            if (team_e not in (_UNKNOWN, _REFEREE)
                    and team_l not in (_UNKNOWN, _REFEREE)
                    and team_e != team_l):
                continue

            # Exclusion check: any member-tid pair in the exclusion set
            excluded = any(
                (min(ta, tb), max(ta, tb)) in exclusions
                for ta in g_early['member_tids']
                for tb in g_late['member_tids']
            )
            if excluded:
                continue

            # Prioritise merging into long-lived groups FROM short ones:
            # never merge a large/stable group INTO a tiny one.
            is_early_long = (g_early['n_tracklets'] >= MIN_TRACKLETS
                             or g_early['total_frames'] >= MIN_FRAMES)
            is_late_long  = (g_late['n_tracklets']  >= MIN_TRACKLETS
                             or g_late['total_frames']  >= MIN_FRAMES)
            if not is_early_long and not is_late_long:
                # Both groups are small — skip; not the target case.
                continue

            # ── Scoring ────────────────────────────────────────────────────
            # Embedding similarity with LONG_GAP_DECAY_FLOOR applied.
            raw_emb_sim = float(np.dot(g_early['centroid'], g_late['centroid']))

            # WS-A HARD GATE: reject before scoring if embedding is too weak
            if raw_emb_sim < MIN_EMB_SIM:
                continue

            gap_sec     = gap_frames / max(fps, 1.0)
            decay       = max(
                LONGGAP_FLOOR,
                _CFG.TEMPORAL_DECAY_PER_S ** gap_sec,
            )
            emb_sim_floored = raw_emb_sim * decay

            # WS-A: Half-aware zone similarity
            # Check whether each group is predominantly in one half.
            hd_e = half_dominance.get(rid_early, {})
            hd_l = half_dominance.get(rid_late,  {})
            e_h1 = hd_e.get('h1_frac', 0.5)
            e_h2 = hd_e.get('h2_frac', 0.5)
            l_h1 = hd_l.get('h1_frac', 0.5)
            l_h2 = hd_l.get('h2_frac', 0.5)

            # Groups are "predominantly in different halves" if one is mostly H1
            # and the other is mostly H2 (or vice versa).
            early_in_h1 = (e_h1 >= HALF_DOM_THRESH)
            early_in_h2 = (e_h2 >= HALF_DOM_THRESH)
            late_in_h1  = (l_h1 >= HALF_DOM_THRESH)
            late_in_h2  = (l_h2 >= HALF_DOM_THRESH)
            should_mirror = (
                half_time_split_frame is not None
                and ((early_in_h1 and late_in_h2) or (early_in_h2 and late_in_h1))
            )

            if should_mirror:
                # Use per-half zone profiles with pitch_x mirrored for the
                # group that is in the opposite half.  Mirroring = swap
                # 'top_*' ↔ 'bottom_*' zone labels (since top = px < -GK and
                # bottom = px >= +GK in _pitch_zone; switching ends swaps these).
                def _mirror_zones(zp: dict) -> dict:
                    out: dict = {}
                    for z, v in zp.items():
                        parts = z.split('_', 1)
                        if parts[0] == 'top':
                            out['bottom_' + parts[1]] = v
                        elif parts[0] == 'bottom':
                            out['top_' + parts[1]] = v
                        else:
                            out[z] = v
                    return out

                # Use the per-half profile of the group in its own half,
                # then mirror it before comparing.
                zp_e_raw = (hd_e.get('zone_h1', {}) if early_in_h1
                            else hd_e.get('zone_h2', {}))
                zp_l_raw = (hd_l.get('zone_h2', {}) if late_in_h2
                            else hd_l.get('zone_h1', {}))
                # Mirror the half-2 group so coordinates match half-1 frame
                if early_in_h1 and late_in_h2:
                    zp_e_cmp = zp_e_raw
                    zp_l_cmp = _mirror_zones(zp_l_raw)
                else:
                    zp_e_cmp = _mirror_zones(zp_e_raw)
                    zp_l_cmp = zp_l_raw
                if verbose_progress:
                    print(f"[longgap] mirrored zone comparison for "
                          f"rid_a={rid_early} rid_b={rid_late} (different halves)")
            else:
                zp_e_cmp = zone_profile.get(rid_early, {})
                zp_l_cmp = zone_profile.get(rid_late,  {})

            all_zones = set(zp_e_cmp) | set(zp_l_cmp)
            zone_sim = sum(min(zp_e_cmp.get(z, 0.0), zp_l_cmp.get(z, 0.0))
                           for z in all_zones)

            # Team match score
            if team_e == _UNKNOWN or team_l == _UNKNOWN:
                team_match = 0.5
            elif team_e == team_l and team_e not in (_UNKNOWN, _REFEREE):
                team_match = 1.0
            else:
                team_match = 0.5  # referee–referee or one-side unknown

            long_gap_score = (W_EMB  * emb_sim_floored
                              + W_ZONE * zone_sim
                              + W_TEAM * team_match)

            candidates.append((long_gap_score, rid_early, rid_late,
                                gap_frames, emb_sim_floored, zone_sim, team_match))

    if not candidates:
        n_unique = len(set(tid_to_reid.values()))
        print(f"[longgap] 0 reconnections → {n_unique} reid_ids")
        if debug:
            debug.summary['n_longgap_reconnections'] = 0
        return tid_to_reid

    # Sort by descending score and apply greedily
    candidates.sort(key=lambda c: c[0], reverse=True)

    # Track which rids have been reassigned in this pass
    reassign: dict = {}

    def resolve(r):
        while r in reassign:
            r = reassign[r]
        return r

    n_reconnections = 0
    for (score, rid_e, rid_l, gap_f, emb_s, zone_s, team_s) in candidates:
        if score < THRESHOLD:
            break  # sorted descending, no more can qualify

        ra = resolve(rid_e)
        rb = resolve(rid_l)
        if ra == rb:
            continue  # already merged this pair transitively
        if ra not in gdata or rb not in gdata:
            continue

        ga, gb = gdata[ra], gdata[rb]

        # Re-check hard overlap after any transitive merges in this pass
        overlap_found = False
        for (s1, e1) in ga['intervals']:
            for (s2, e2) in gb['intervals']:
                if s1 <= e2 and s2 <= e1:
                    overlap_found = True
                    break
            if overlap_found:
                break
        if overlap_found:
            continue

        # Union by size: merge smaller into larger
        na, nb = ga['n_feats'], gb['n_feats']
        if na >= nb:
            r_keep, r_drop = ra, rb
        else:
            r_keep, r_drop = rb, ra

        g_keep = gdata[r_keep]
        g_drop = gdata[r_drop]

        # WS-A: Per-half span gate — only check within-half span, not total.
        # A merge spanning BOTH halves is expected for a real identity; only
        # flag spans that are large within a single half as suspicious.
        if half_time_split_frame is not None and MAX_SPAN_PER_HALF > 0:
            def _half_span(g: dict) -> int:
                """Largest within-half frame span for this group."""
                h1_frames = [f for iv in g['intervals']
                              for f in (iv[0], iv[1])
                              if f < half_time_split_frame]
                h2_frames = [f for iv in g['intervals']
                              for f in (iv[0], iv[1])
                              if f >= half_time_split_frame]
                span_h1 = (max(h1_frames) - min(h1_frames)) if len(h1_frames) >= 2 else 0
                span_h2 = (max(h2_frames) - min(h2_frames)) if len(h2_frames) >= 2 else 0
                return max(span_h1, span_h2)
            # Merged span would combine both
            merged_ivs = g_keep['intervals'] + g_drop['intervals']
            merged_mock = {'intervals': merged_ivs}
            if _half_span(merged_mock) > MAX_SPAN_PER_HALF:
                continue  # reject: within-half span too large

        mc = (g_keep['centroid'] * g_keep['n_feats']
              + g_drop['centroid'] * g_drop['n_feats'])
        nf = g_keep['n_feats'] + g_drop['n_feats']
        mc = mc / nf
        norm_mc = np.linalg.norm(mc)
        mc = mc / norm_mc if norm_mc > 1e-8 else mc

        gdata[r_keep].update({
            'centroid':    mc,
            'start':       min(g_keep['start'], g_drop['start']),
            'end':         max(g_keep['end'],   g_drop['end']),
            'intervals':   g_keep['intervals'] + g_drop['intervals'],
            'member_tids': g_keep['member_tids'] | g_drop['member_tids'],
            'n_feats':     nf,
            'n_tracklets': g_keep['n_tracklets'] + g_drop['n_tracklets'],
            'total_frames': g_keep['total_frames'] + g_drop['total_frames'],
        })
        # Merge zone profiles (weighted by detection count)
        nz_keep = sum(zone_profile.get(r_keep, {}).values())
        nz_drop = sum(zone_profile.get(r_drop, {}).values())
        merged_zones: dict = {}
        for z in set(zone_profile.get(r_keep, {})) | set(zone_profile.get(r_drop, {})):
            merged_zones[z] = (zone_profile.get(r_keep, {}).get(z, 0.0) * nz_keep
                               + zone_profile.get(r_drop, {}).get(z, 0.0) * nz_drop)
        total_mz = sum(merged_zones.values()) or 1
        zone_profile[r_keep] = {z: v / total_mz for z, v in merged_zones.items()}

        del gdata[r_drop]
        reassign[r_drop] = r_keep
        n_reconnections += 1

        # WS-B: per-merge terminal log line (printed by default for all actual merges)
        _keep_team = team_profile.get(r_keep, '?')
        _span_h1 = _span_h2 = 0
        if half_time_split_frame is not None:
            _merged_ivs_log = g_keep['intervals']  # already updated above
            _h1f = [f for iv in _merged_ivs_log for f in (iv[0], iv[1])
                    if f < half_time_split_frame]
            _h2f = [f for iv in _merged_ivs_log for f in (iv[0], iv[1])
                    if f >= half_time_split_frame]
            _span_h1 = (max(_h1f)-min(_h1f)) if len(_h1f) >= 2 else 0
            _span_h2 = (max(_h2f)-min(_h2f)) if len(_h2f) >= 2 else 0
        print(f"[longgap] merged rid={r_keep} <- rid={r_drop} | "
              f"emb_sim={emb_s:.3f} zone_sim={zone_s:.3f} team={_keep_team} "
              f"gap={gap_f}f span_h1={_span_h1}f span_h2={_span_h2}f")

        if debug:
            debug.summary.setdefault('longgap_pairs', []).append({
                'rid_keep': r_keep, 'rid_drop': r_drop,
                'gap_frames': gap_f, 'score': round(score, 4),
                'emb_sim': round(emb_s, 4), 'zone_sim': round(zone_s, 4),
                'team_match': team_s,
            })

    # Apply reassignments to tid_to_reid
    for tid in tid_to_reid:
        r = tid_to_reid[tid]
        while r in reassign:
            r = reassign[r]
        tid_to_reid[tid] = r

    n_unique = len(set(tid_to_reid.values()))
    print(f"[longgap] {n_reconnections} reconnections → {n_unique} reid_ids")
    if debug:
        debug.summary['n_longgap_reconnections'] = n_reconnections
        debug.summary['n_reid_ids'] = n_unique
    return tid_to_reid




def build_smoothed_frame_labels(tracklets, tid_to_reid, by_frame,
                                 start_frame, end_frame, fps, debug=None) -> dict:
    """[pipeline_matching.py]"""
    if not _CFG.SMOOTH_ENABLED:
        return {}
    print(f"[smooth] window=±{_CFG.SMOOTH_WINDOW_FRAMES} frames ...")
    tid_timeline: dict = defaultdict(list)
    for fi, dets in by_frame.items():
        if fi < start_frame or fi > end_frame:
            continue
        for d in dets:
            tid  = d['track_id']
            rid  = tid_to_reid.get(tid, tid)
            team = tracklets[tid].team if tid in tracklets else _UNKNOWN
            tid_timeline[tid].append((fi, rid, team))
    for tid in tid_timeline:
        tid_timeline[tid].sort(key=lambda x: x[0])

    smoothed: dict = {}; W = _CFG.SMOOTH_WINDOW_FRAMES; n_changed = 0
    for tid, timeline in tid_timeline.items():
        for idx, (fi, raw_rid, raw_team) in enumerate(timeline):
            wr = [tl[1] for tl in timeline if abs(tl[0]-fi) <= W]
            wt = [tl[2] for tl in timeline if abs(tl[0]-fi) <= W]
            sr = Counter(wr).most_common(1)[0][0] if wr else raw_rid
            st = Counter(wt).most_common(1)[0][0] if wt else raw_team
            smoothed[(fi, tid)] = (sr, st)
            if sr != raw_rid or st != raw_team:
                n_changed += 1

    print(f"[smooth] {n_changed} frame-level corrections")
    if debug:
        debug.summary['n_smooth_changes'] = n_changed
    return smoothed
