"""
pipeline_score_utils.py — Similarity and scoring helpers for the Re-ID pipeline
================================================================================

Pure (or near-pure) functions that compute pairwise tracklet similarity scores
used by ``pair_score()``, ``run_graph_matching()``, ``agglomerative_pass()``,
and related stages in ``player_reid_pipeline.py``.

These helpers are extracted to keep the main pipeline file focused on
stage-level control flow.  Functions that are tightly coupled to many
``Config`` values (e.g. ``compute_merge_confidence``) remain in
``player_reid_pipeline.py``.

All functions avoid importing from ``player_reid_pipeline`` to prevent
circular imports — any configuration-dependent behaviour is controlled by
keyword arguments with defaults matching the canonical ``Config`` settings.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
#  Cosine similarity
# ══════════════════════════════════════════════════════════════════════════════

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D arrays.  Returns 0.0 if either is
    near-zero in norm."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 1e-8 and nb > 1e-8 else 0.0


def cosine_np(a, b) -> float:
    """Alias for ``cosine`` preserved for callers that use ``_cosine_np``.
    Identical implementation — kept as a separate name for backward
    compatibility with ``reid_debug_logger`` and intra-tracklet stability."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 1e-8 and nb > 1e-8 else 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  Bank-level similarity
# ══════════════════════════════════════════════════════════════════════════════

def bank_sim(bankA: list, bankB: list) -> float:
    """Maximum-mean cosine similarity between two embedding banks.

    For every vector in bankA, takes the best-matching vector in bankB
    (highest cosine), then returns the mean of those best matches.
    Returns 0.0 if either bank is empty.
    """
    if not bankA or not bankB:
        return 0.0
    A = np.stack(bankA)
    B = np.stack(bankB)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return float((A @ B.T).max(axis=1).mean())


# ══════════════════════════════════════════════════════════════════════════════
#  Dominant-team fraction
# ══════════════════════════════════════════════════════════════════════════════

def dominant_team_fraction(
    pitch_team_votes: dict,
    noise_floor: float = 0.10,
) -> float:
    """Return the dominant-team purity ∈ [0, 1] with noise floor.

    If the minority vote fraction is below ``noise_floor``, treat the
    tracklet as fully confirmed for its dominant team (returns 1.0).

    Parameters
    ----------
    pitch_team_votes : dict
        Mapping of team label → vote count (from ``_pitch_team_vote_counts``).
    noise_floor : float
        Minority fraction below which the tracklet is considered pure.
    """
    if not pitch_team_votes:
        return 0.0
    total = sum(pitch_team_votes.values())
    if total == 0:
        return 0.0
    dominant = max(pitch_team_votes.values())
    minority_frac = 1.0 - dominant / total
    if minority_frac < noise_floor:
        return 1.0
    return dominant / total


# ══════════════════════════════════════════════════════════════════════════════
#  Team score
# ══════════════════════════════════════════════════════════════════════════════

def team_score(
    team_a: str,
    team_b: str,
    unknown_label: str = 'unknown',
    gk_a: bool = False,
    gk_b: bool = False,
    gk_conf_a: float = 0.0,
    gk_conf_b: float = 0.0,
) -> float:
    """Scalar team-agreement score for a candidate merge.

    - Same known team → 1.0
    - Different known teams → 0.0
    - Either is ``unknown_label`` → 0.5 (neutral)
    - GK candidate on either side → 0.5 (neutral — MOT trackers often flip
      GK team labels due to the GK's distinct jersey colour).

    Parameters
    ----------
    team_a, team_b : str
        Team labels of the two tracklets.
    unknown_label : str
        The label used for unknown teams.
    gk_a, gk_b : bool
        Whether the tracklet is flagged as a goalkeeper.
    gk_conf_a, gk_conf_b : float
        Goalkeeper confidence scores [0, 1].
    """
    if team_a == unknown_label or team_b == unknown_label:
        return 0.5
    if gk_a or gk_b or gk_conf_a >= 0.40 or gk_conf_b >= 0.40:
        return 0.5
    return 1.0 if team_a == team_b else 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  Position score
# ══════════════════════════════════════════════════════════════════════════════

def position_score(
    median_px_a: Optional[float],
    median_py_a: Optional[float],
    median_cx_a: float,
    median_cy_a: float,
    median_px_b: Optional[float],
    median_py_b: Optional[float],
    median_cx_b: float,
    median_cy_b: float,
    gap_sec: float,
    use_pitch: bool = True,
    max_drift_m_per_s: float = 3.0,
    max_drift_cap_m: float = 12.0,
    max_drift_per_s: float = 0.12,
) -> float:
    """Position continuity score ∈ [0, 1].

    Uses pitch coordinates when available and ``use_pitch`` is True,
    otherwise falls back to normalised image coordinates.

    A tracklet pair is rewarded for spatial proximity (score → 1.0) and
    penalised when the implied drift exceeds the allowed rate (score → 0.0).

    Parameters
    ----------
    median_px_a, median_py_a : Optional[float]
        Median pitch coordinates of tracklet A (metres).
    median_cx_a, median_cy_a : float
        Median normalised image coordinates of tracklet A.
    median_px_b, median_py_b : Optional[float]
        Median pitch coordinates of tracklet B (metres).
    median_cx_b, median_cy_b : float
        Median normalised image coordinates of tracklet B.
    gap_sec : float
        Temporal gap between the two tracklets in seconds.
    use_pitch : bool
        Whether pitch coordinates are available and enabled.
    max_drift_m_per_s : float
        Maximum plausible drift speed in metres per second (pitch space).
    max_drift_cap_m : float
        Absolute cap on plausible travel distance in metres.
    max_drift_per_s : float
        Maximum plausible drift in normalised image space per second.
    """
    if use_pitch and median_px_a is not None and median_py_a is not None \
            and median_px_b is not None and median_py_b is not None:
        max_drift = min(max_drift_m_per_s * gap_sec, max_drift_cap_m)
        dist = ((median_px_a - median_px_b) ** 2
                + (median_py_a - median_py_b) ** 2) ** 0.5
    else:
        max_drift = min(max_drift_per_s * gap_sec, 0.35)
        dist = ((median_cx_a - median_cx_b) ** 2
                + (median_cy_a - median_cy_b) ** 2) ** 0.5
    if dist <= max_drift:
        return 1.0
    return max(0.0, 1.0 - (dist - max_drift) / max(max_drift, 1e-4))


# ══════════════════════════════════════════════════════════════════════════════
#  Dimension score
# ══════════════════════════════════════════════════════════════════════════════

def dimension_score(median_aspect_a: float, median_aspect_b: float) -> float:
    """Bounding-box aspect-ratio agreement ∈ [0, 1].

    Two views of the same player should have similar h/w aspect ratios.
    """
    return max(0.0, 1.0 - abs(median_aspect_a - median_aspect_b))


# ══════════════════════════════════════════════════════════════════════════════
#  Det-area and IoU
# ══════════════════════════════════════════════════════════════════════════════

def det_area(d: dict) -> float:
    """Bounding-box area from detection dict."""
    return (max(0.0, d.get('x2', 0) - d.get('x1', 0))
            * max(0.0, d.get('y2', 0) - d.get('y1', 0)))


def box_iou(d1: dict, d2: dict) -> float:
    """Intersection-over-Union of two detection bounding boxes."""
    ix1 = max(d1['x1'], d2['x1'])
    iy1 = max(d1['y1'], d2['y1'])
    ix2 = min(d1['x2'], d2['x2'])
    iy2 = min(d1['y2'], d2['y2'])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    a1 = (d1['x2'] - d1['x1']) * (d1['y2'] - d1['y1'])
    a2 = (d2['x2'] - d2['x1']) * (d2['y2'] - d2['y1'])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  Group-level overlap and position guards (for agglomerative / rerank)
# ══════════════════════════════════════════════════════════════════════════════

def groups_overlap(ga: dict, gb: dict) -> bool:
    """Return True if any tracklet interval in *ga* overlaps any in *gb*.

    Each dict is expected to have an ``'intervals'`` key whose value is an
    iterable of ``(start_frame, end_frame)`` tuples.

    CHANGE 1 — confirmed tolerance: for integer frame indices the condition
    ``s1 <= e2 and s2 <= e1`` fires only when the two intervals share at
    least one frame (overlap ≥ 1 frame, i.e. >0 frames).  This is the
    correct hard-zero-tolerance check used by ``apply_reranking_bonus``.
    ``_group_position_ok`` (agglomerative pass) uses its own separate
    distance guard and is unaffected.
    """
    for s1, e1 in ga.get('intervals', ()):
        for s2, e2 in gb.get('intervals', ()):
            if s1 <= e2 and s2 <= e1:
                return True
    return False


def group_position_ok(
    ga: dict,
    gb: dict,
    fps: float,
    max_drift_m_per_s: float = 3.0,
    max_drift_cap_m: float = 12.0,
) -> bool:
    """Pitch-distance guard for group-level merges.

    Returns True when the spatial gap between two re-id groups is plausible
    given the temporal separation, or when pitch coordinates are unavailable.
    """
    if ga.get('median_pitch_x') is None or gb.get('median_pitch_x') is None:
        return True
    gap_f = (gb['start'] - ga['end']
             if gb['start'] > ga['end']
             else ga['start'] - gb['end'])
    gap_s = gap_f / max(fps, 1.0)
    max_drift = min(max_drift_m_per_s * gap_s, max_drift_cap_m)
    dist = ((ga['median_pitch_x'] - gb['median_pitch_x']) ** 2
            + (ga['median_pitch_y'] - gb['median_pitch_y']) ** 2) ** 0.5
    return dist <= max_drift


# ══════════════════════════════════════════════════════════════════════════════
#  Kalman gate score (thin shim — delegates to pipeline_motion)
# ══════════════════════════════════════════════════════════════════════════════

def kalman_gate_score(tA, tB, gap_frames: int, fps: float) -> float:
    """Mahalanobis-distance-based positional plausibility score ∈ [0, 1].

    Delegates to ``pipeline_motion.kalman_gate_score`` so that the Kalman
    filter logic stays in one place.  Returns 0.5 (neutral) if
    ``pipeline_motion`` is not yet initialised or has no state for either
    tracklet.

    See ``pipeline_motion.kalman_gate_score`` for full documentation.
    """
    try:
        from pipeline_motion import kalman_gate_score as _kgs
        return _kgs(tA, tB, gap_frames, fps)
    except Exception:
        return 0.5
