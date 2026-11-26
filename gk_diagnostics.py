"""
gk_diagnostics.py — Goalkeeper Collapse Analysis & Jersey Diagnostics  v1.0
===========================================================================

Deep diagnostic module to explain WHY visually unique goalkeeper identities
still collapse despite graph-level fixes (v12.2).

Capabilities
------------
  Part A  — Cross-segment feature drift analysis
  Part B  — GK failure replay packs (per-identity debug dump)
  Part C  — Patch-level jersey matching
  Part D  — Dominant color stability tracking
  Part E  — Foreground-aware jersey extraction (saturation masking)
  Part F  — Fusion dominance analysis (per-signal attribution)
  Part G  — Color override safety mechanism
  Part H  — Identity persistence scoring
  Part I  — Tracklet information quality estimation
  Part J  — GK-specific prototype memory bank

Integration points (see player_reid_pipeline.py):
  1. After gallery extraction: tracklet_info_quality(), dominant_color_stability()
  2. During pair_score: fusion_attribution(), color_override_check()
  3. After reid: identity_persistence_score(), gk_failure_replay()
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

# --- Constants from player_reid_pipeline ----------------------------------
TEAM_A  = "team_a"
TEAM_B  = "team_b"
REFEREE = "referee"
UNKNOWN = "unknown"

N_H_BINS = 24
N_S_BINS = 16

# -- Dominant color cluster count --------------------------------------------
K_COLORS = 5

# -- Zoom detection (local copy to avoid circular import) --------------------
_ZOOM_FRAGMENT_MIN_BBOX_H = 0.28

def _is_zoom_fragment_local(t) -> bool:
    """Large on-screen bbox typical of broadcast zoom on one player."""
    return getattr(t, 'median_bbox_h', 0) >= _ZOOM_FRAGMENT_MIN_BBOX_H


# ==============================================================================
#  PART A — CROSS-SEGMENT FEATURE DRIFT ANALYSIS
# ==============================================================================

def cross_segment_drift(
    tracklets: dict,
    tid_a: int,
    tid_b: int,
    debug_dir: Optional[Path] = None,
) -> dict:
    """Compute per-feature drift between two tracklet segments.

    Returns dict with drift metrics for: OSNet, HSV body, torso-only,
    dominant color clusters, patch jersey.
    """
    result = {"tid_a": tid_a, "tid_b": tid_b}

    ta = tracklets.get(tid_a)
    tb = tracklets.get(tid_b)
    if ta is None or tb is None:
        result["error"] = "tracklet_not_found"
        return result

    # -- OSNet drift --------------------------------------------------------
    if ta.mean_feat is not None and tb.mean_feat is not None:
        fa = ta.mean_feat / (np.linalg.norm(ta.mean_feat) + 1e-8)
        fb = tb.mean_feat / (np.linalg.norm(tb.mean_feat) + 1e-8)
        result["osnet_cosine"] = round(float(fa @ fb), 4)

        # Bank-level drift
        if ta.feat_bank and tb.feat_bank:
            bank_a = np.stack([v / (np.linalg.norm(v) + 1e-8) for v in ta.feat_bank])
            bank_b = np.stack([v / (np.linalg.norm(v) + 1e-8) for v in tb.feat_bank])
            cross = bank_a @ bank_b.T
            result["osnet_bank_max"] = round(float(cross.max()), 4)
            result["osnet_bank_mean"] = round(float(cross.mean()), 4)
            result["osnet_bank_std"] = round(float(cross.std()), 4)

    # -- Body-feat drift ----------------------------------------------------
    if ta.mean_body_feat is not None and tb.mean_body_feat is not None:
        fa = ta.mean_body_feat / (np.linalg.norm(ta.mean_body_feat) + 1e-8)
        fb = tb.mean_body_feat / (np.linalg.norm(tb.mean_body_feat) + 1e-8)
        result["body_cosine"] = round(float(fa @ fb), 4)

        # Torso-only drift
        torso_dim = (N_H_BINS + N_S_BINS)
        ta_torso = fa[torso_dim:torso_dim * 2]  # torso is 2nd zone
        tb_torso = fb[torso_dim:torso_dim * 2]
        result["torso_cosine"] = round(float(ta_torso @ tb_torso), 4)

    # -- Dominant color cluster drift ---------------------------------------
    if ta.mean_body_feat is not None and tb.mean_body_feat is not None:
        # Reconstruct approximate dominant colors from top-K activated hue bins
        ta_colors = _top_hue_clusters(ta.mean_body_feat, K_COLORS)
        tb_colors = _top_hue_clusters(tb.mean_body_feat, K_COLORS)
        if ta_colors is not None and tb_colors is not None:
            result["color_cluster_drift"] = round(
                float(np.linalg.norm(ta_colors - tb_colors)), 4)
            result["color_cluster_overlap"] = round(
                float(len(set(map(tuple, ta_colors.round(1)))
                         & set(map(tuple, tb_colors.round(1)))) / K_COLORS), 4)

    # -- Temporal context ---------------------------------------------------
    if (ta.start_frame is not None and tb.start_frame is not None
            and ta.end_frame is not None and tb.end_frame is not None):
        result["gap_frames"] = tb.start_frame - ta.end_frame if tb.start_frame > ta.end_frame else 0
        result["dur_a"] = ta.end_frame - ta.start_frame + 1
        result["dur_b"] = tb.end_frame - tb.start_frame + 1

    result["team_a"] = ta.team
    result["team_b"] = tb.team
    result["role_a"] = ta.role
    result["role_b"] = tb.role
    result["is_gk_a"] = int(ta.is_goalkeeper)
    result["is_gk_b"] = int(tb.is_goalkeeper)
    result["gk_conf_a"] = getattr(ta, "gk_confidence", 0)
    result["gk_conf_b"] = getattr(tb, "gk_confidence", 0)

    return result


def _top_hue_clusters(feat: np.ndarray, k: int = 5) -> Optional[np.ndarray]:
    """Extract top-K dominant hue peaks from a body-part feature vector.

    Uses the torso zone (2nd zone in BODY_FEAT_DIM) hue histogram.
    Returns (k, 2) array of (hue_bin, activation) for top-K bins.
    """
    zone_dim = N_H_BINS + N_S_BINS
    if len(feat) < zone_dim * 2:
        return None
    torso = feat[zone_dim:zone_dim * 2]
    hue_hist = torso[:N_H_BINS]
    top_idx = np.argsort(hue_hist)[-k:]
    result = np.zeros((k, 2), dtype=np.float32)
    for i, idx in enumerate(top_idx):
        result[i, 0] = idx
        result[i, 1] = hue_hist[idx]
    return result


# ==============================================================================
#  PART C — PATCH-LEVEL JERSEY MATCHING
# ==============================================================================

def patch_jersey_descriptor(
    crop: np.ndarray,
    grid: Tuple[int, int] = (3, 3),
    torso_frac: Tuple[float, float] = (0.15, 0.50),
) -> Optional[np.ndarray]:
    """Extract patch-based jersey descriptor from a player crop.

    Divides the torso zone into a spatial grid (e.g., 3×3) and computes
    per-patch HSV histogram. Concatenates patches -> flat feature vector.

    This preserves spatial structure destroyed by global averaging.
    """
    h, w = crop.shape[:2]
    if h < 20 or w < 10:
        return None

    y1 = int(h * torso_frac[0])
    y2 = int(h * torso_frac[1])
    torso = crop[y1:y2, :]
    if torso.size == 0:
        return None

    th, tw = torso.shape[:2]
    gh, gw = grid
    patches = []
    for pi in range(gh):
        for pj in range(gw):
            py1 = int(th * pi / gh)
            py2 = int(th * (pi + 1) / gh)
            px1 = int(tw * pj / gw)
            px2 = int(tw * (pj + 1) / gw)
            patch = torso[py1:py2, px1:px2]
            if patch.size < 25:
                patches.append(np.zeros(N_H_BINS + N_S_BINS, dtype=np.float32))
                continue
            hsv = cv2.cvtColor(cv2.resize(patch, (16, 16)), cv2.COLOR_BGR2HSV)
            h_hist = cv2.calcHist([hsv], [0], None, [N_H_BINS], [0, 180]).ravel()
            s_hist = cv2.calcHist([hsv], [1], None, [N_S_BINS], [0, 256]).ravel()
            feat = np.concatenate([h_hist, s_hist]).astype(np.float32)
            norm = np.linalg.norm(feat)
            patches.append(feat / norm if norm > 1e-6 else feat)

    return np.concatenate(patches)


def patch_jersey_similarity(feat_a: np.ndarray, feat_b: np.ndarray,
                            grid: Tuple[int, int] = (3, 3)) -> float:
    """Compare two patch jersey descriptors, returning patch-wise cosine mean."""
    if feat_a is None or feat_b is None:
        return 0.0
    patch_dim = N_H_BINS + N_S_BINS
    n_patches = grid[0] * grid[1]
    if len(feat_a) < patch_dim * n_patches or len(feat_b) < patch_dim * n_patches:
        return 0.0
    sims = []
    for i in range(n_patches):
        start = i * patch_dim
        pa = feat_a[start:start + patch_dim]
        pb = feat_b[start:start + patch_dim]
        na, nb = np.linalg.norm(pa), np.linalg.norm(pb)
        if na > 1e-8 and nb > 1e-8:
            sims.append(float(pa @ pb))
    return float(np.mean(sims)) if sims else 0.0


# ==============================================================================
#  PART D — DOMINANT COLOR STABILITY TRACKING
# ==============================================================================

def dominant_color_stability(tracklet, grid_hsv: bool = True) -> dict:
    """Track dominant torso color clusters across a tracklet's detections.

    Returns: n_samples, mean_hue_peaks, hue_entropy, cluster_persistence,
             cluster_drift, n_significant_clusters.
    """
    result = {"track_id": tracklet.track_id, "n_samples": 0}
    if tracklet.mean_body_feat is None:
        result["error"] = "no_body_feat"
        return result

    zone_dim = N_H_BINS + N_S_BINS
    torso_zone = tracklet.mean_body_feat[zone_dim:zone_dim * 2]
    hue_hist = torso_zone[:N_H_BINS]
    result["n_samples"] = len(tracklet.dets)

    # -- Dominant hue peaks (top-K activated hue bins) ---------------------
    top_k = 3
    peak_idx = np.argsort(hue_hist)[-top_k:][::-1]
    result["hue_peaks"] = [{"bin": int(i), "value": round(float(hue_hist[i]), 4)}
                           for i in peak_idx]

    # -- Hue entropy: lower = more concentrated color -> unique jersey ------
    eps = 1e-8
    p = hue_hist / (hue_hist.sum() + eps)
    ent = -sum(v * math.log2(v + eps) for v in p if v > 0)
    result["hue_entropy"] = round(float(ent), 4)

    # -- Saturation concentration ------------------------------------------
    sat_hist = torso_zone[N_H_BINS:]
    sat_mean = float(np.dot(sat_hist, np.arange(N_S_BINS)) / max(sat_hist.sum(), 1))
    result["sat_mean"] = round(sat_mean, 2)

    # -- Color concentration score: low entropy × high saturation -> unique -
    result["color_concentration"] = round(float(1.0 - ent / math.log2(N_H_BINS)), 4)

    return result


# ==============================================================================
#  PART E — FOREGROUND-AWARE JERSEY EXTRACTION
# ==============================================================================

def saturation_mask_dominant(crop: np.ndarray, mask_frac: float = 0.50) -> np.ndarray:
    """Extract dominant-region jersey crop using saturation masking.

    Keeps the top mask_frac of pixels by saturation — this removes grass,
    shadows, and low-saturation background but preserves jersey fabric.
    Returns masked BGR crop (background pixels set to zero).
    """
    if crop.size == 0:
        return crop
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    h, w = sat.shape
    flat = sat.ravel()
    n_keep = max(1, int(len(flat) * mask_frac))
    thresh = np.partition(flat, -n_keep)[-n_keep]
    mask = (sat >= thresh).astype(np.uint8)
    masked = crop.copy()
    masked[mask == 0] = 0
    return masked


def torso_saturation_score(crop: np.ndarray,
                           torso_frac: Tuple[float, float] = (0.15, 0.50)) -> dict:
    """Score torso region for contamination (Part I).

    Returns: saturation_coverage, green_ratio, shadow_ratio, foreground_estimate.
    """
    h, w = crop.shape[:2]
    y1, y2 = int(h * torso_frac[0]), int(h * torso_frac[1])
    torso = crop[y1:y2, :]
    if torso.size == 0:
        return {"foreground_estimate": 0.0, "saturation_coverage": 0.0}

    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    hue = hsv[:, :, 0].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    total = sat.size

    # Saturated pixels (likely fabric)
    sat_pct = float((sat > 40).mean())

    # Green pixels (grass contamination, hue 35-85)
    green_mask = (hue > 35) & (hue < 85) & (sat > 30)
    green_pct = float(green_mask.mean())

    # Dark/shadow pixels
    dark_mask = val < 50
    shadow_pct = float(dark_mask.mean())

    # Foreground estimate: high sat, not green, not dark
    fg_mask = (sat > 40) & ~green_mask & ~dark_mask
    fg_pct = float(fg_mask.mean())

    return {
        "saturation_coverage": round(sat_pct, 4),
        "green_ratio": round(green_pct, 4),
        "shadow_ratio": round(shadow_pct, 4),
        "foreground_estimate": round(fg_pct, 4),
    }


# ==============================================================================
#  PART F — FUSION DOMINANCE ANALYSIS
# ==============================================================================

def fusion_attribution(
    emb_sim: float, body_sim: Optional[float],
    pos_score: float, team_score: float,
    weighted: float,
    tA_team: str, tB_team: str,
    tA_role: str, tB_role: str,
    is_gk_a: bool, is_gk_b: bool,
) -> dict:
    """Compute per-signal contribution to final weighted score."""
    contributions = {
        "emb_contribution": 0.60 * emb_sim,
        "body_contribution": 0.60 * 0.25 * (body_sim if body_sim else emb_sim),
        "pos_contribution": 0.10 * pos_score,
        "team_contribution": 0.25 * team_score,
        "weighted_total": round(weighted, 4) if weighted > -1e8 else None,
    }

    # Compute which signal dominated
    items = [(k, v) for k, v in contributions.items()
             if k != "weighted_total" and v is not None and isinstance(v, (int, float))]
    items.sort(key=lambda x: x[1], reverse=True)
    contributions["dominant_signal"] = items[0][0] if items else "none"
    contributions["secondary_signal"] = items[1][0] if len(items) > 1 else "none"

    # Team/role mismatch flag
    contributions["team_mismatch"] = int(
        tA_team != tB_team and tA_team not in (UNKNOWN, REFEREE)
        and tB_team not in (UNKNOWN, REFEREE))
    contributions["role_mismatch"] = int(tA_role != tB_role)
    contributions["gk_involved"] = int(is_gk_a or is_gk_b)

    return contributions


# ==============================================================================
#  PART G — COLOR OVERRIDE SAFETY MECHANISM
# ==============================================================================

def color_override_penalty(
    tA, tB, body_sim: Optional[float],
    patch_sim: float = 0.5,
) -> Tuple[float, str]:
    """If jersey color disagreement is extreme, penalize merge regardless of
    embedding similarity. Critical for GKs with unique kits.

    Returns (penalty ∈ [0,1], reason_string).
    """
    penalty = 0.0
    reasons = []

    # -- Torso color disagreement -----------------------------------------
    if body_sim is not None and body_sim < 0.30:
        penalty = max(penalty, 0.30)
        reasons.append(f"torso_disagree(body={body_sim:.3f})")
    elif body_sim is not None and body_sim < 0.45:
        penalty = max(penalty, 0.15)
        reasons.append(f"torso_weak(body={body_sim:.3f})")

    # -- Patch-level disagreement -----------------------------------------
    if patch_sim < 0.35:
        penalty = max(penalty, 0.25)
        reasons.append(f"patch_disagree(patch={patch_sim:.3f})")

    # -- Dominant color mismatch (different hue peaks) --------------------
    if (getattr(tA, "mean_body_feat", None) is not None
            and getattr(tB, "mean_body_feat", None) is not None):
        ca = _top_hue_clusters(tA.mean_body_feat, 3)
        cb = _top_hue_clusters(tB.mean_body_feat, 3)
        if ca is not None and cb is not None:
            overlap = len(set(int(i) for i in ca[:, 0])
                          & set(int(i) for i in cb[:, 0])) / 3
            if overlap == 0:
                penalty = max(penalty, 0.20)
                reasons.append("dominant_color_mismatch")

    # For GKs, amplify the penalty — their jersey is supposed to be unique
    if getattr(tA, "is_goalkeeper", False) or getattr(tB, "is_goalkeeper", False):
        penalty = min(0.60, penalty * 1.5)

    reason = ";".join(reasons) if reasons else "none"
    return penalty, reason


# ==============================================================================
#  PART H — IDENTITY PERSISTENCE SCORE
# ==============================================================================

def identity_persistence_score(
    tracklets: dict,
    tids: List[int],
    debug_dir: Optional[Path] = None,
) -> dict:
    """Score internal stability of a tracklet group across time.

    Returns: drift_max, drift_mean, color_consistency, temporal_coverage,
             prototype_stability, persistence_score.
    """
    tlist = [tracklets[tid] for tid in tids if tid in tracklets]
    if len(tlist) < 2:
        return {"persistence_score": 1.0, "n_segments": len(tlist)}

    result = {"n_segments": len(tlist)}

    # -- Sort by time ------------------------------------------------------
    tlist.sort(key=lambda t: t.start_frame or 0)

    # -- Embedding drift across consecutive segments -----------------------
    emb_drifts = []
    body_drifts = []
    for i in range(len(tlist) - 1):
        ta, tb = tlist[i], tlist[i + 1]
        if ta.mean_feat is not None and tb.mean_feat is not None:
            fa = ta.mean_feat / (np.linalg.norm(ta.mean_feat) + 1e-8)
            fb = tb.mean_feat / (np.linalg.norm(tb.mean_feat) + 1e-8)
            emb_drifts.append(float(fa @ fb))
        if ta.mean_body_feat is not None and tb.mean_body_feat is not None:
            fa = ta.mean_body_feat / (np.linalg.norm(ta.mean_body_feat) + 1e-8)
            fb = tb.mean_body_feat / (np.linalg.norm(tb.mean_body_feat) + 1e-8)
            body_drifts.append(float(fa @ fb))

    if emb_drifts:
        result["emb_drift_max"] = round(max(emb_drifts), 4)
        result["emb_drift_mean"] = round(float(np.mean(emb_drifts)), 4)
        result["emb_drift_min"] = round(min(emb_drifts), 4)
    if body_drifts:
        result["color_drift_mean"] = round(float(np.mean(body_drifts)), 4)

    # -- Color consistency (within-segment variance) -----------------------
    if tlist[0].mean_body_feat is not None:
        torso_dims = [(N_H_BINS + N_S_BINS, N_H_BINS + N_S_BINS * 2)]
        torso_feats = []
        for t in tlist:
            if t.mean_body_feat is not None:
                tf = t.mean_body_feat[torso_dims[0][0]:torso_dims[0][1]]
                torso_feats.append(tf / (np.linalg.norm(tf) + 1e-8))
        if len(torso_feats) >= 2:
            cross = np.stack(torso_feats)
            sims = (cross @ cross.T)[np.triu_indices(len(torso_feats), 1)]
            result["color_consistency"] = round(float(sims.mean()), 4)

    # -- Temporal coverage -------------------------------------------------
    if tlist[0].start_frame is not None and tlist[-1].end_frame is not None:
        span = tlist[-1].end_frame - tlist[0].start_frame + 1
        total_det_frames = sum((t.end_frame or 0) - (t.start_frame or 0) + 1
                               for t in tlist)
        result["temporal_coverage"] = round(total_det_frames / max(span, 1), 4)

    # -- Team/role purity --------------------------------------------------
    teams = Counter(t.team for t in tlist)
    roles = Counter(t.role for t in tlist)
    result["team_purity"] = round(teams.most_common(1)[0][1] / len(tlist), 3)
    result["role_purity"] = round(roles.most_common(1)[0][1] / len(tlist), 3)

    # -- Composite persistence score ---------------------------------------
    score = 1.0
    if "emb_drift_mean" in result:
        score *= max(0.0, result["emb_drift_mean"])
    if "color_drift_mean" in result:
        score *= max(0.0, result["color_drift_mean"])
    score *= result.get("temporal_coverage", 0.5)
    score *= 0.5 + 0.5 * result.get("team_purity", 0.5)
    score *= 0.5 + 0.5 * result.get("role_purity", 0.5)
    result["persistence_score"] = round(max(0.0, min(1.0, score)), 4)

    # -- Stability tier ----------------------------------------------------
    p = result["persistence_score"]
    result["stability_tier"] = ("stable" if p >= 0.70
                                else "fragile" if p >= 0.40
                                else "unstable")

    return result


# ==============================================================================
#  PART I — TRACKLET INFORMATION QUALITY
# ==============================================================================

def tracklet_info_quality(tracklet, cap_frames: Optional[int] = None) -> dict:
    """Estimate per-tracklet feature reliability and contamination.

    Uses: occlusion ratio, edge proximity, zoom exposure, torso saturation,
          crop size stability.
    """
    result = {"track_id": tracklet.track_id}

    # -- Bbox area CV (proxy for crop quality stability) --------------------
    areas = [(d["x2"] - d["x1"]) * (d["y2"] - d["y1"])
             for d in tracklet.dets if d["x2"] > d["x1"] and d["y2"] > d["y1"]]
    if len(areas) >= 3:
        result["area_cv"] = round(float(np.std(areas) / max(np.mean(areas), 1e-4)), 4)

    # -- Detection density --------------------------------------------------
    if tracklet.start_frame is not None and tracklet.end_frame is not None:
        span = tracklet.end_frame - tracklet.start_frame + 1
        result["det_density"] = round(len(tracklet.dets) / max(span, 1), 4)

    # -- Crop size ----------------------------------------------------------
    result["median_bbox_h"] = round(tracklet.median_bbox_h, 4)
    result["median_bbox_w"] = round(tracklet.median_bbox_w, 4)

    # -- Edge proximity (from tracklet quality) ----------------------------
    result["edge_ratio"] = round(getattr(tracklet, "edge_ratio", 0), 4)
    result["occlusion_ratio"] = round(getattr(tracklet, "occlusion_ratio", 0), 4)

    # -- Zoom exposure -----------------------------------------------------
    result["is_zoom_fragment"] = int(_is_zoom_fragment_local(tracklet))
    result["zoom_uncertainty"] = round(getattr(tracklet, "zoom_uncertainty", 0), 4)

    # -- Composite info quality score --------------------------------------
    quality = 1.0
    if "area_cv" in result:
        quality *= max(0.0, 1.0 - result["area_cv"])
    quality *= max(0.0, 1.0 - result["occlusion_ratio"])
    quality *= max(0.0, 1.0 - result["edge_ratio"] * 0.5)
    if result["is_zoom_fragment"]:
        quality *= 0.65  # zoom fragments inherently less reliable
    if result.get("det_density", 0) < 0.5:
        quality *= 0.5 + result.get("det_density", 0)
    result["info_quality_score"] = round(max(0.0, min(1.0, quality)), 4)

    result["role"] = tracklet.role
    result["team"] = tracklet.team
    result["is_gk"] = int(tracklet.is_goalkeeper)

    return result


# ==============================================================================
#  PART B — GK FAILURE REPLAY PACKS
# ==============================================================================

def gk_failure_replay(
    tracklets: dict,
    tid_to_reid: dict,
    debug_dir: Path,
    output_dir: Optional[Path] = None,
) -> dict:
    """Generate per-GK-involved-identity diagnostic dossier.

    For every reid group that contains a GK tracklet (or gk_conf ≥ 0.3):
      1. List all member tracklets with crops, colors, features
      2. Compute cross-segment drift between all pairs
      3. Track embedding/color/team over time
      4. Merge rationale for any GK-involved merges
      5. Rejection rationale for missed GK-GK merges
    """
    if output_dir is None:
        output_dir = debug_dir / "gk_failure_replays"
    output_dir.mkdir(parents=True, exist_ok=True)

    # -- Group tracklets by reid_id -----------------------------------------
    groups: Dict[int, List[int]] = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        groups[rid].append(tid)

    # -- Identify GK-involved groups ----------------------------------------
    gk_groups: Dict[int, List[int]] = {}
    for rid, tids in groups.items():
        has_gk = any(
            getattr(tracklets.get(tid), "is_goalkeeper", False)
            or getattr(tracklets.get(tid), "gk_confidence", 0) >= 0.40
            for tid in tids
        )
        if has_gk:
            gk_groups[rid] = tids

    if not gk_groups:
        return {"n_gk_groups": 0}

    report: dict = {"n_gk_groups": len(gk_groups), "groups": {}}

    for rid, tids in sorted(gk_groups.items()):
        tlist = [tracklets[tid] for tid in tids if tid in tracklets]
        if len(tlist) < 2:
            continue  # single-segment GK, no replay needed

        tlist.sort(key=lambda t: t.start_frame or 0)

        group_report = {
            "reid_id": rid,
            "n_segments": len(tlist),
            "segments": [],
            "drift_matrix": {},
            "persistence": identity_persistence_score(tracklets, tids),
        }

        # -- Per-segment data ----------------------------------------------
        for t in tlist:
            seg = {
                "track_id": t.track_id,
                "start_frame": t.start_frame,
                "end_frame": t.end_frame,
                "dur_frames": (t.end_frame or 0) - (t.start_frame or 0) + 1,
                "team": t.team,
                "role": t.role,
                "is_gk": t.is_goalkeeper,
                "gk_confidence": round(getattr(t, "gk_confidence", 0), 4),
                "pitch_x": round(t.median_pitch_x, 2) if t.median_pitch_x else None,
                "pitch_y": round(t.median_pitch_y, 2) if t.median_pitch_y else None,
                "quality_score": round(getattr(t, "quality_score", 0), 4),
            }
            # Dominant color info
            dc = dominant_color_stability(t)
            if "hue_peaks" in dc:
                seg["hue_peaks"] = dc["hue_peaks"]
                seg["hue_entropy"] = dc["hue_entropy"]
                seg["color_concentration"] = dc["color_concentration"]
            # Info quality
            iq = tracklet_info_quality(t)
            seg["info_quality"] = iq.get("info_quality_score", 0)
            seg["area_cv"] = iq.get("area_cv", 0)
            group_report["segments"].append(seg)

        # -- Pairwise drift matrix -----------------------------------------
        for i in range(len(tlist)):
            for j in range(i + 1, len(tlist)):
                key = f"{tlist[i].track_id}_{tlist[j].track_id}"
                drift = cross_segment_drift(
                    tracklets, tlist[i].track_id, tlist[j].track_id)
                group_report["drift_matrix"][key] = {
                    "osnet_cosine": drift.get("osnet_cosine"),
                    "torso_cosine": drift.get("torso_cosine"),
                    "body_cosine": drift.get("body_cosine"),
                    "color_cluster_drift": drift.get("color_cluster_drift"),
                    "gap_frames": drift.get("gap_frames"),
                }

        report["groups"][str(rid)] = group_report

    # -- Write report ------------------------------------------------------
    out_path = output_dir / "gk_failure_replay.json"
    out_path.write_text(json.dumps(report, indent=2, default=str),
                        encoding="utf-8")
    print(f"[gk-diag] GK failure replay -> {out_path} "
          f"({len(gk_groups)} GK-involved groups)")

    return report


# ==============================================================================
#  PART J — GK-SPECIFIC PROTOTYPE BANK
# ==============================================================================

class GKPrototypeBank:
    """Persistent memory for GK jersey prototypes across the entire segment.

    GKs are visually unique — their jersey prototypes should be stable even
    when the tracker flips their team label. This bank maintains per-side
    (left/right goal) jersey prototypes that survive identity resets.
    """

    def __init__(self, max_history: int = 10):
        self.left_proto: Optional[np.ndarray] = None   # negative pitch_x goal
        self.right_proto: Optional[np.ndarray] = None  # positive pitch_x goal
        self.left_colors: List[List[dict]] = []
        self.right_colors: List[List[dict]] = []
        self.max_history = max_history

    def register(self, tracklet, gk_confidence: float, pitch_x: float):
        """Register a GK tracklet into the appropriate side's bank."""
        if tracklet.mean_body_feat is None:
            return
        side = "right" if pitch_x > 0 else "left"
        feat = tracklet.mean_body_feat / (np.linalg.norm(tracklet.mean_body_feat) + 1e-8)
        alpha = 0.15  # slow EMA — GK jerseys don't change
        if side == "right":
            if self.right_proto is None:
                self.right_proto = feat.copy()
            else:
                self.right_proto = (1 - alpha) * self.right_proto + alpha * feat
                self.right_proto /= (np.linalg.norm(self.right_proto) + 1e-8)
        else:
            if self.left_proto is None:
                self.left_proto = feat.copy()
            else:
                self.left_proto = (1 - alpha) * self.left_proto + alpha * feat
                self.left_proto /= (np.linalg.norm(self.left_proto) + 1e-8)

    def gk_jersey_similarity(self, tracklet, pitch_x: float) -> float:
        """Compute torso cosine similarity to the GK prototype for this side."""
        if tracklet.mean_body_feat is None:
            return 0.5
        proto = self.right_proto if pitch_x > 0 else self.left_proto
        if proto is None:
            return 0.5
        zone_dim = N_H_BINS + N_S_BINS
        feat_torso = tracklet.mean_body_feat[zone_dim:zone_dim * 2]
        proto_torso = proto[zone_dim:zone_dim * 2]
        feat_torso = feat_torso / (np.linalg.norm(feat_torso) + 1e-8)
        proto_torso = proto_torso / (np.linalg.norm(proto_torso) + 1e-8)
        return float(feat_torso @ proto_torso)

    def has_prototype(self, pitch_x: float) -> bool:
        """Check if a GK prototype exists for this goal side."""
        proto = self.right_proto if pitch_x > 0 else self.left_proto
        return proto is not None


# ==============================================================================
#  WRITE DIAGNOSTIC CSV EXPORTS
# ==============================================================================

def write_drift_analysis_csv(
    tracklets: dict,
    reid_groups: List[Tuple[int, List[int]]],
    out_path: Path,
):
    """Export cross-segment drift analysis for all multi-segment reid groups."""
    rows = []
    for rid, tids in reid_groups:
        tlist = [tracklets[tid] for tid in tids if tid in tracklets]
        if len(tlist) < 2:
            continue
        tlist.sort(key=lambda t: t.start_frame or 0)
        for i in range(len(tlist)):
            for j in range(i + 1, len(tlist)):
                drift = cross_segment_drift(tracklets, tlist[i].track_id,
                                            tlist[j].track_id)
                rows.append({
                    "reid_id": rid,
                    "tid_a": tlist[i].track_id,
                    "tid_b": tlist[j].track_id,
                    "gap_frames": drift.get("gap_frames", ""),
                    "osnet_cosine": drift.get("osnet_cosine", ""),
                    "body_cosine": drift.get("body_cosine", ""),
                    "torso_cosine": drift.get("torso_cosine", ""),
                    "color_cluster_drift": drift.get("color_cluster_drift", ""),
                    "osnet_bank_max": drift.get("osnet_bank_max", ""),
                    "osnet_bank_mean": drift.get("osnet_bank_mean", ""),
                    "is_gk_a": drift.get("is_gk_a", 0),
                    "is_gk_b": drift.get("is_gk_b", 0),
                    "team_a": drift.get("team_a", ""),
                    "team_b": drift.get("team_b", ""),
                })
    if rows:
        header = list(rows[0].keys())
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(",".join(header) + "\n")
            for row in rows:
                f.write(",".join(str(row.get(k, "")) for k in header) + "\n")
        print(f"[gk-diag] drift_analysis.csv ({len(rows)} segment pairs)")


def write_dominant_color_csv(tracklets: dict, out_path: Path):
    """Export dominant color tracking per tracklet."""
    rows = []
    for tid, t in sorted(tracklets.items()):
        dc = dominant_color_stability(t)
        row = {"track_id": tid}
        row.update({k: v for k, v in dc.items() if k not in ("hue_peaks",)})
        if "hue_peaks" in dc:
            for i, peak in enumerate(dc["hue_peaks"][:3]):
                row[f"peak{i}_bin"] = peak["bin"]
                row[f"peak{i}_val"] = peak["value"]
        rows.append(row)
    if rows:
        header = list(rows[0].keys())
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(",".join(header) + "\n")
            for row in rows:
                f.write(",".join(str(row.get(k, "")) for k in header) + "\n")
        print(f"[gk-diag] dominant_colors.csv ({len(rows)} tracklets)")


def write_info_quality_csv(tracklets: dict, out_path: Path):
    """Export tracklet information quality per segment."""
    rows = []
    for tid, t in sorted(tracklets.items()):
        iq = tracklet_info_quality(t)
        rows.append(iq)
    if rows:
        header = list(rows[0].keys())
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(",".join(header) + "\n")
            for row in rows:
                f.write(",".join(str(row.get(k, "")) for k in header) + "\n")
        print(f"[gk-diag] info_quality.csv ({len(rows)} tracklets)")
