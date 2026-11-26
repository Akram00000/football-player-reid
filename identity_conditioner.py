"""
identity_conditioner.py — Identity Graph Conditioner  v1.0
===========================================================

Evidence inference and propagation stage inserted between the gallery
extraction / intra-split pass and large-scale Re-ID clustering.

Pipeline position
-----------------
  [GALLERY]
       ↓
  [ZOOM-AWARE INTRA-SPLIT]
       ↓
  ┌─────────────────────────────────┐
  │  IDENTITY GRAPH CONDITIONER     │  ← this module
  │  • jersey-colour prototypes     │
  │  • unknown-team inference       │
  │  • preliminary grouping         │
  │  • group-level propagation      │
  │  • goalkeeper consolidation     │
  │  • referee stabilisation        │
  │  • semantic hard constraints    │
  │  • forced GK merges             │
  └─────────────────────────────────┘
       ↓
  [GRAPH MATCH → AGGLOM → …]

No new model is trained.  All inference combines:
  • existing trusted labels            (pitch_team / cls_name)
  • OSNet embedding-space prototypes   (built from labeled tracklets)
  • HSV jersey-colour histograms       (optional second signal)
  • pitch-coordinate geometry          (GK zone anchoring)
  • temporal continuity                (preliminary grouping)
  • group-level consensus voting       (evidence accumulation)

Public API
----------
  jersey_hists = collect_jersey_histograms(cap, by_frame, tracklets,
                                            start_frame, end_frame)

  tracklets, extra_constraints, forced_merges = run_identity_conditioner(
      tracklets, fps,
      jersey_hists   = jersey_hists,    # optional
      debug_dir      = Path("..."),     # optional
  )

  Then in main():
      exclusions |= extra_constraints
      # pre-apply forced_merges to the graph-match union-find before scoring
"""

from __future__ import annotations

import csv
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import cv2
import numpy as np

from body_part_mask import compute_foreground_mask, apply_mask
from body_part_features import _GRASS_HSV_LO, _GRASS_HSV_HI

# ── Constants that mirror player_reid_pipeline.py ─────────────────────────────
TEAM_A  = "team_a"
TEAM_B  = "team_b"
REFEREE = "referee"
UNKNOWN = "unknown"

# ── Tunable defaults ───────────────────────────────────────────────────────────
_PROTO_MIN_DETS        = 10      # min detections for a tracklet to anchor a prototype
_INFER_MIN_MARGIN      = 0.04   # cosine-margin needed to assign an inferred team
_JERSEY_INFER_WEIGHT   = 0.40   # weight of HSV signal vs embedding signal (0 = embedding only)
_PRELIM_SIM_THRESH     = 0.74   # cosine threshold for preliminary grouping
_PRELIM_MAX_GAP        = 270    # max gap (frames) for preliminary link (9 s @ 30 fps)
_PROPAGATION_CONF      = 0.65   # fraction of group evidence needed to propagate label
_PROPAGATION_MIN_VOTES = 2      # minimum tracklet count to trigger propagation
_GK_SPATIAL_THRESHOLD  = 15.0   # |pitch_x| metres to classify as "near a goal"
_GK_MERGE_SIM          = 0.45   # cosine threshold to merge GK fragments
_MAX_REAL_REFEREES     = 4      # keep at most this many referee-role groups
_MIN_REF_DURATION      = 45     # frames; shorter referee tracklets get reclassified
_CROSS_TEAM_MIN_DETS   = 5      # need this many dets before enforcing cross-team constraint
_SECOND_PASS           = True   # run a second prototype→infer→propagate pass


def _team_from_pitch_team_label(raw: str) -> Optional[str]:
    if not raw:
        return None
    r = raw.strip().lower().replace(' ', '_')
    if 'ref' in r:
        return REFEREE
    if r in ('team_a', 'teama', 'team1', 'a', 'home', 'left'):
        return TEAM_A
    if r in ('team_b', 'teamb', 'team2', 'b', 'away', 'right'):
        return TEAM_B
    return None


def _team_vote_from_dets(tracklet) -> Optional[str]:
    """Majority pitch_team from JSONL (Team_A / Team_B / Referee)."""
    counts: Counter = Counter()
    for d in tracklet.dets:
        tm = _team_from_pitch_team_label(d.get('pitch_team') or '')
        if tm is not None:
            counts[tm] += 1
    if not counts:
        return None
    return counts.most_common(1)[0][0]


# ══════════════════════════════════════════════════════════════════════════════
#  JERSEY COLOUR HISTOGRAM COLLECTION  (optional, call during/after gallery)
# ══════════════════════════════════════════════════════════════════════════════


def force_assign_remaining_unknowns(
    tracklets: dict,
    gk_cluster_map: Dict[int, int],
    prototypes: Dict[str, Dict[str, np.ndarray]],
    jersey_hists: Optional[Dict[int, np.ndarray]] = None,
    jersey_infer_weight: float = _JERSEY_INFER_WEIGHT,
) -> int:
    """
    Hard-assign every remaining UNKNOWN tracklet to one of the five known
    identity classes:
        • referee       (role == 'referee')
        • goalkeeper-left  (cluster 0)
        • goalkeeper-right (cluster 1)
        • team_a player
        • team_b player

    Strategy (in priority order):
      1. Role == 'referee'  → team = REFEREE, done.
      2. is_goalkeeper AND in gk_cluster_map → team already set by
         consolidate_goalkeepers(); just ensure it isn't UNKNOWN.
         If still UNKNOWN, assign by cluster side (cluster 0 → whichever
         team occupies the left goal, cluster 1 → the other).
      3. All remaining unknowns → nearest team prototype (emb + jersey),
         no margin threshold — just take the best score.

    Returns number of tracklets updated.
    """
    emb_proto    = prototypes.get("emb", {})
    jersey_proto = prototypes.get("jersey", {})

    # Discover which team is on which GK side from labelled GKs / pitch_team votes
    side_to_team: Dict[int, str] = {}
    for tid, t in tracklets.items():
        if not t.is_goalkeeper or tid not in gk_cluster_map:
            continue
        cid = gk_cluster_map[tid]
        if cid < 0:
            continue
        tm = t.team if t.team != UNKNOWN else _team_vote_from_dets(t)
        if tm not in (TEAM_A, TEAM_B):
            continue
        side_to_team.setdefault(cid, tm)

    team_order = [t for t in (TEAM_A, TEAM_B) if t in emb_proto]

    def _nearest_team(t) -> str:
        """Return best-matching team using embedding (+ jersey) with no margin gate."""
        if not team_order or t.mean_feat is None:
            return TEAM_A if TEAM_A in emb_proto else (team_order[0] if team_order else UNKNOWN)
        f_emb = t.mean_feat / (np.linalg.norm(t.mean_feat) + 1e-8)
        scores: Dict[str, float] = {}
        for team in team_order:
            e = float(emb_proto[team] @ f_emb)
            if jersey_hists and t.track_id in jersey_hists and team in jersey_proto:
                f_j = jersey_hists[t.track_id]
                f_j = f_j / (np.linalg.norm(f_j) + 1e-8)
                j = float(jersey_proto[team] @ f_j)
                w = jersey_infer_weight
            else:
                j, w = e, 0.0
            scores[team] = (1.0 - w) * e + w * j
        return max(scores, key=scores.__getitem__)

    n_updated = 0
    for tid, t in tracklets.items():
        if t.team != UNKNOWN:
            continue
        if getattr(t, 'team_zoom_locked', False):
            continue

        # Priority 0: trust tracker pitch_team labels when present
        det_team = _team_vote_from_dets(t)
        if det_team is not None:
            t.team = det_team
            n_updated += 1
            continue

        # Priority 1: referee role
        if t.role == "referee":
            t.team = REFEREE
            n_updated += 1
            continue

        # Priority 2: goalkeeper with known cluster
        if t.is_goalkeeper and tid in gk_cluster_map:
            cid = gk_cluster_map[tid]
            if cid >= 0 and cid in side_to_team:
                t.team = side_to_team[cid]
                n_updated += 1
                continue
            # cluster known but team not yet resolved — fall through to nearest

        # Priority 3: nearest prototype (no threshold)
        t.team = _nearest_team(t)
        n_updated += 1

    return n_updated

def collect_jersey_histograms(
    cap: cv2.VideoCapture,
    by_frame: dict,
    tracklets: dict,
    start_frame: int,
    end_frame: int,
    sample_stride: int = 6,
    jersey_frac: float = 0.40,   # top fraction of bbox = jersey region
    n_bins: int = 32,
    use_2d_hist: bool = True,     # Fix 2A: use 2D hue-saturation (24×8 bins)
    mask_method: str = 'grabcut',   # M1: structural GrabCut is now the default
) -> Dict[int, np.ndarray]:
    """
    Re-scan the video segment to build per-tracklet HSV jersey histograms
    using only the upper `jersey_frac` of each bounding box.

    When *use_2d_hist* is True, produces a 2D hue-saturation joint histogram
    (24 hue × 8 saturation = 192 bins, L1-normalised, flattened) which is
    more discriminative for colour-based team identification.

    This is a lightweight pixel-only pass (no neural network).
    Returns {track_id: normalised HSV feature vector}.

    Call this immediately after extract_gallery() and pass the result to
    run_identity_conditioner().

    If you prefer to avoid the second video pass, omit this call and
    pass jersey_hists=None to run_identity_conditioner().
    """
    print(f"[conditioner] collecting jersey HSV histograms "
          f"(stride={sample_stride}) ...")
    t0 = time.time()
    tid_hist_acc: Dict[int, List[np.ndarray]] = defaultdict(list)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    for fi in range(start_frame, end_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        if (fi - start_frame) % sample_stride != 0:
            continue
        dets = by_frame.get(fi, [])
        if not dets:
            continue
        fh, fw = frame.shape[:2]
        for d in dets:
            tid = d["track_id"]
            if tid not in tracklets:
                continue
            x1 = max(0, int(d["x1"]))
            y1 = max(0, int(d["y1"]))
            x2 = min(fw, int(d["x2"]))
            y2 = min(fh, int(d["y2"]))
            h  = y2 - y1
            if h < 10 or x2 - x1 < 6:
                continue
            # Upper jersey_frac of the bounding box
            y_cut = y1 + max(1, int(h * jersey_frac))
            crop  = frame[y1:y_cut, x1:x2]
            if crop.size == 0:
                continue
            if mask_method in ('border_cc', 'grabcut', 'hsv'):
                _km, _ok = compute_foreground_mask(
                    crop, mask_method, _GRASS_HSV_LO, _GRASS_HSV_HI)
                if _ok:
                    crop = apply_mask(crop, _km)
            crop_rsz = cv2.resize(crop, (32, 32))
            hsv      = cv2.cvtColor(crop_rsz, cv2.COLOR_BGR2HSV)
            if use_2d_hist:
                # 2D hue-saturation joint histogram (24 hue × 8 sat = 192 bins)
                hs_hist = cv2.calcHist([hsv], [0, 1], None, [24, 8],
                                        [0, 180, 0, 256])
                feat = hs_hist.ravel().astype(np.float32)
                norm = feat.sum()  # L1 norm for 2D hist
                if norm > 1e-6:
                    tid_hist_acc[tid].append(feat / norm)
            else:
                h_hist   = cv2.calcHist([hsv], [0], None, [n_bins], [0, 180]).ravel()
                s_hist   = cv2.calcHist([hsv], [1], None, [n_bins], [0, 256]).ravel()
                feat     = np.concatenate([h_hist, s_hist]).astype(np.float32)
                norm     = np.linalg.norm(feat)
                if norm > 1e-6:
                    tid_hist_acc[tid].append(feat / norm)

    # Aggregate: mean histogram per tracklet
    jersey_hists: Dict[int, np.ndarray] = {}
    for tid, hists in tid_hist_acc.items():
        if not hists:
            continue
        agg  = np.mean(hists, axis=0)
        norm = np.linalg.norm(agg)
        jersey_hists[tid] = agg / norm if norm > 1e-6 else agg

    print(f"[conditioner] jersey histograms built for "
          f"{len(jersey_hists)} tracklets in {time.time()-t0:.1f}s")
    return jersey_hists


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — TEAM APPEARANCE PROTOTYPES
# ══════════════════════════════════════════════════════════════════════════════

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 1e-8 and nb > 1e-8 else 0.0


def build_team_prototypes(
    tracklets: dict,
    jersey_hists: Optional[Dict[int, np.ndarray]] = None,
    min_dets: int = _PROTO_MIN_DETS,
    jersey_weight: float = _JERSEY_INFER_WEIGHT,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Build appearance prototypes for each known team label.

    Returns
    -------
    {
        "emb":    {team_label: unit-norm centroid of mean OSNet embeddings},
        "jersey": {team_label: unit-norm centroid of HSV jersey histograms}
                  (empty dict if jersey_hists is None),
        "torso":  {team_label: L1-norm centroid of torso_color_hist}
                  (empty dict if no tracklet has torso_color_hist)
                  Only outfield (non-goalkeeper) tracklets contribute.
                  Guarded by TORSO_COLOR_TEAM_ENABLED (default True).
    }
    """
    emb_feats: Dict[str, List[np.ndarray]]    = defaultdict(list)
    jersey_feats: Dict[str, List[np.ndarray]] = defaultdict(list)
    torso_feats: Dict[str, List[np.ndarray]]  = defaultdict(list)

    # Task 4: read TORSO_COLOR_TEAM_ENABLED from CFG if available.
    try:
        from pipeline_core import CFG as _CFG_ic
        _torso_enabled = getattr(_CFG_ic, 'TORSO_COLOR_TEAM_ENABLED', True)
    except ImportError:
        _torso_enabled = True

    for tid, t in tracklets.items():
        if t.team == UNKNOWN or t.mean_feat is None:
            continue
        if len(t.dets) < min_dets:
            continue
        # Exclude GKs from team-colour prototypes -- their kit is distinct.
        _is_gk = getattr(t, 'is_goalkeeper', False)
        emb_feats[t.team].append(t.mean_feat.copy())
        if jersey_hists and tid in jersey_hists:
            jersey_feats[t.team].append(jersey_hists[tid])
        if _torso_enabled and not _is_gk:
            _th = getattr(t, 'torso_color_hist', None)
            if _th is not None and len(_th) >= 32:
                torso_feats[t.team].append(_th.astype(np.float32))

    def _centroid(feats: List[np.ndarray]) -> np.ndarray:
        c = np.mean(feats, axis=0)
        n = np.linalg.norm(c)
        return c / n if n > 1e-8 else c

    def _centroid_l1(feats: List[np.ndarray]) -> np.ndarray:
        """L1-normalised centroid -- appropriate for histogram prototypes."""
        c = np.mean(feats, axis=0)
        s = float(c.sum())
        return (c / s).astype(np.float32) if s > 1e-8 else c.astype(np.float32)

    emb_proto:    Dict[str, np.ndarray] = {}
    jersey_proto: Dict[str, np.ndarray] = {}
    torso_proto:  Dict[str, np.ndarray] = {}

    for team, feats in emb_feats.items():
        emb_proto[team] = _centroid(feats)
    for team, feats in jersey_feats.items():
        jersey_proto[team] = _centroid(feats)
    for team, feats in torso_feats.items():
        torso_proto[team] = _centroid_l1(feats)

    return {"emb": emb_proto, "jersey": jersey_proto, "torso": torso_proto}


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — UNKNOWN TEAM INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def infer_unknown_teams(
    tracklets: dict,
    prototypes: Dict[str, Dict[str, np.ndarray]],
    jersey_hists: Optional[Dict[int, np.ndarray]] = None,
    min_margin: float  = _INFER_MIN_MARGIN,
    jersey_weight: float = _JERSEY_INFER_WEIGHT,
) -> Dict[int, Tuple[str, float]]:
    """
    For each unknown-team tracklet, infer a team label by comparing its
    embedding (and optionally jersey histogram and torso colour) against
    the team prototypes.

    Task 4: when prototypes["torso"] is populated and
    CFG.TORSO_COLOR_TEAM_ENABLED is True, the torso-colour histogram
    similarity is included as an additional vote weighted by
    CFG.TORSO_COLOR_TEAM_WEIGHT (default 0.30).  GKs are excluded from
    prototypes in build_team_prototypes so their distinct colours do not
    contaminate the outfield signals.

    Returns {track_id: (inferred_team, confidence)}  where confidence in [0, 1].
    Only tracklets that exceed the margin threshold are included.
    """
    emb_proto    = prototypes.get("emb", {})
    jersey_proto = prototypes.get("jersey", {})
    torso_proto  = prototypes.get("torso", {})

    # Task 4: read feature flags from CFG.
    try:
        from pipeline_core import CFG as _CFG_ic
        _torso_enabled = getattr(_CFG_ic, 'TORSO_COLOR_TEAM_ENABLED', True)
        _torso_weight  = getattr(_CFG_ic, 'TORSO_COLOR_TEAM_WEIGHT', 0.30)
    except ImportError:
        _torso_enabled = True
        _torso_weight  = 0.30

    team_order = sorted(
        [t for t in (TEAM_A, TEAM_B, REFEREE) if t in emb_proto]
    )
    if len(team_order) < 2:
        return {}

    emb_mat    = np.stack([emb_proto[t] for t in team_order])       # (K, D_emb)
    has_jersey = bool(jersey_proto) and jersey_hists is not None
    if has_jersey:
        j_teams = [t for t in team_order if t in jersey_proto]
        j_mat   = np.stack([jersey_proto[t] for t in j_teams]) if j_teams else None
    else:
        j_teams = []
        j_mat   = None

    has_torso = _torso_enabled and bool(torso_proto)
    if has_torso:
        t_teams = [t for t in team_order if t in torso_proto]
    else:
        t_teams = []

    results: Dict[int, Tuple[str, float]] = {}

    for tid, t in tracklets.items():
        if t.team != UNKNOWN or t.mean_feat is None:
            continue

        # Embedding scores
        f_emb  = t.mean_feat / (np.linalg.norm(t.mean_feat) + 1e-8)
        emb_s  = emb_mat @ f_emb                                   # (K,)
        emb_scores = dict(zip(team_order, emb_s.tolist()))

        # Jersey scores (if available)
        j_scores: Dict[str, float] = {}
        if has_jersey and j_mat is not None and tid in jersey_hists:
            f_j   = jersey_hists[tid]
            f_j   = f_j / (np.linalg.norm(f_j) + 1e-8)
            js    = j_mat @ f_j
            j_scores = dict(zip(j_teams, js.tolist()))

        # Torso-colour scores (Task 4): histogram correlation against per-team
        # outfield torso prototypes.  GKs excluded from prototypes so this
        # signal is pure outfield kit colour.
        torso_scores: Dict[str, float] = {}
        if has_torso and t_teams:
            _th = getattr(t, 'torso_color_hist', None)
            if _th is not None and len(_th) >= 32:
                for _team in t_teams:
                    _proto = torso_proto[_team]
                    try:
                        corr = float(cv2.compareHist(
                            _th.astype(np.float32),
                            _proto.astype(np.float32),
                            cv2.HISTCMP_CORREL))
                        torso_scores[_team] = max(0.0, corr)
                    except Exception:
                        pass

        # Fuse: emb + jersey + torso.
        # If torso available, split jersey_weight between jersey and torso
        # proportionally; emb retains (1 - jersey_weight - torso_weight).
        fused: Dict[str, float] = {}
        _w_torso  = _torso_weight if torso_scores else 0.0
        _w_jersey = jersey_weight if j_scores else 0.0
        _w_emb    = max(0.0, 1.0 - _w_jersey - _w_torso)
        _total_w  = _w_emb + _w_jersey + _w_torso
        if _total_w < 1e-8:
            _total_w = 1.0
        for team in team_order:
            e = emb_scores.get(team, 0.0)
            j = j_scores.get(team, e)       # fall back to emb if no jersey
            tc = torso_scores.get(team, e)  # fall back to emb if no torso
            fused[team] = (_w_emb * e + _w_jersey * j + _w_torso * tc) / _total_w

        # Pick best with margin check
        sorted_items = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        best_team, best_score = sorted_items[0]
        second_score = sorted_items[1][1] if len(sorted_items) > 1 else 0.0
        margin = best_score - second_score

        if margin >= min_margin:
            # Scale margin -> confidence in [0, 1]
            conf = min(1.0, margin / (min_margin * 10.0 + 1e-8))
            results[tid] = (best_team, conf)

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — PRELIMINARY GROUPING (label-propagation substrate)
# ══════════════════════════════════════════════════════════════════════════════

def build_preliminary_groups(
    tracklets: dict,
    fps: float,
    high_sim_thresh: float = _PRELIM_SIM_THRESH,
    max_gap_frames: int    = _PRELIM_MAX_GAP,
    block_size: int        = 200,
) -> Dict[int, int]:
    """
    Light pre-clustering using a greedy union-find on consecutive tracklet
    pairs that are highly similar and temporally close.

    Uses a HIGHER threshold than the main graph matcher — the goal is to
    form preliminary groups for label propagation only, not to commit merges.

    Returns {track_id: group_id}.
    """
    tlist = sorted(
        tracklets.values(),
        key=lambda t: (t.start_frame or 0)
    )
    idx   = {t.track_id: i for i, t in enumerate(tlist)}
    n     = len(tlist)
    parent = list(range(n))

    def _find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def _union(a: int, b: int) -> bool:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    for j, tB in enumerate(tlist):
        if tB.mean_feat is None or tB.start_frame is None:
            continue
        fB = tB.mean_feat / (np.linalg.norm(tB.mean_feat) + 1e-8)

        best_sim, best_i = -1.0, -1
        for i in range(j - 1, max(j - block_size, -1), -1):
            tA = tlist[i]
            if tA.mean_feat is None or tA.end_frame is None:
                continue
            gap = tB.start_frame - tA.end_frame
            if gap > max_gap_frames:
                break
            if gap < 0:
                continue                    # overlapping → can't be sequential
            if tA.role != tB.role:
                continue                    # never link across roles

            fA  = tA.mean_feat / (np.linalg.norm(tA.mean_feat) + 1e-8)
            sim = float(fA @ fB)
            if sim > best_sim:
                best_sim, best_i = sim, i

        if best_i >= 0 and best_sim >= high_sim_thresh:
            _union(best_i, j)

    # Assign stable integer group IDs
    root_to_gid: Dict[int, int] = {}
    gid_ctr = 0
    result: Dict[int, int] = {}
    for i, t in enumerate(tlist):
        root = _find(i)
        if root not in root_to_gid:
            root_to_gid[root] = gid_ctr
            gid_ctr += 1
        result[t.track_id] = root_to_gid[root]

    return result


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — GROUP-LEVEL LABEL PROPAGATION
# ══════════════════════════════════════════════════════════════════════════════

def propagate_group_labels(
    tracklets: dict,
    tid_to_group: Dict[int, int],
    inferred: Dict[int, Tuple[str, float]],
    propagation_conf: float = _PROPAGATION_CONF,
    min_votes: int          = _PROPAGATION_MIN_VOTES,
) -> int:
    """
    Within each preliminary group:
      1. Accumulate weighted evidence (det-count × confidence) per team.
      2. If one team has a clear supermajority, assign that team to all
         unknown members of the group.

    Evidence weights:
      • Known label from JSONL      → full weight  (conf = 1.0)
      • Inferred label (Step 2)     → partial weight (conf × 0.6)

    Returns number of tracklets whose team was updated.
    """
    # --- Accumulate evidence per group ------------------------------------
    group_votes: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for tid, gid in tid_to_group.items():
        t = tracklets.get(tid)
        if t is None:
            continue
        w_base = float(len(t.dets))        # duration proxy

        if t.team != UNKNOWN:
            group_votes[gid][t.team] += w_base * 1.0
        elif tid in inferred:
            inf_team, conf = inferred[tid]
            group_votes[gid][inf_team] += w_base * conf * 0.6

    # --- Decide per group -------------------------------------------------
    gid_to_team: Dict[int, str] = {}
    for gid, votes in group_votes.items():
        if not votes:
            continue
        # Remove unknown from consideration
        clean = {k: v for k, v in votes.items() if k != UNKNOWN}
        if not clean:
            continue
        total     = sum(clean.values())
        top_team  = max(clean, key=clean.__getitem__)
        top_share = clean[top_team] / max(total, 1e-6)
        # Count how many distinct tracklets contributed a non-zero vote
        n_contributors = sum(
            1 for tid, g in tid_to_group.items()
            if g == gid and (
                (tracklets[tid].team == top_team) or
                (tid in inferred and inferred[tid][0] == top_team)
            )
        )
        if top_share >= propagation_conf and n_contributors >= min_votes:
            gid_to_team[gid] = top_team

    # --- Apply ------------------------------------------------------------
    n_updated = 0
    for tid, gid in tid_to_group.items():
        t = tracklets.get(tid)
        if t is None or t.team != UNKNOWN:
            continue
        if getattr(t, 'team_zoom_locked', False):
            continue
        if gid in gid_to_team:
            t.team = gid_to_team[gid]
            n_updated += 1

    return n_updated


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — GOALKEEPER CONSOLIDATION
# ══════════════════════════════════════════════════════════════════════════════

def consolidate_goalkeepers(
    tracklets: dict,
    fps: float,
    spatial_threshold: float = _GK_SPATIAL_THRESHOLD,
    merge_sim: float          = _GK_MERGE_SIM,
) -> Tuple[Dict[int, int], List[FrozenSet[int]]]:
    """
    Cluster all goalkeeper-role tracklets into at most 2 identity groups
    (one per goal) using:
      1. Pitch-x spatial side  (primary anchor)
      2. Embedding cosine similarity (secondary link)
      3. Team label (propagate from cluster if available)

    Returns
    -------
    gk_cluster_map : {track_id: cluster_id}
        cluster_id = 0 (left/negative goal), 1 (right/positive goal), -1 (uncertain)
    forced_merge_sets : List[FrozenSet[int]]
        Each frozenset is a group of track_ids that should be merged in the
        graph-matching union-find before scoring begins.
    """
    gk_tids = [tid for tid, t in tracklets.items() if t.is_goalkeeper]
    if not gk_tids:
        return {}, []

    # Task E: apply the hard GK position gate before any clustering.
    # A tracklet is GK-eligible only if abs(pitch_x) >= GK_DEEP_X_M for
    # >= GK_DEEP_FRACTION of its dets with valid pitch coordinates.
    # Task 1: also apply the saturation gate (GK_SAT_GATE_ENABLED / GK_SAT_MIN).
    # Ineligible tracklets are demoted to player before cluster assignment.
    try:
        from pipeline_core import CFG as _CFG_E
        _deep_x_m         = getattr(_CFG_E, 'GK_DEEP_X_M', 40.0)
        _deep_frac        = getattr(_CFG_E, 'GK_DEEP_FRACTION', 0.60)
        _sat_gate_enabled = getattr(_CFG_E, 'GK_SAT_GATE_ENABLED', True)
        _gk_sat_min       = getattr(_CFG_E, 'GK_SAT_MIN', 4.8)
        _gk_min_persist   = getattr(_CFG_E, 'GK_MIN_PERSISTENCE_FRAMES', 90)
        _gk_band_x_m      = getattr(_CFG_E, 'GK_GK_BAND_X_M', 34.0)
        _gk_torso_max_corr = getattr(_CFG_E, 'GK_TORSO_GK_MAX_OUTFIELD_CORR', 0.60)
    except ImportError:
        _CFG_E            = None   # Change 5 reads GK_CLS_NAME_* via getattr(_CFG_E, ...)
        _deep_x_m         = 40.0
        _deep_frac        = 0.60
        _sat_gate_enabled = True
        _gk_sat_min       = 4.8
        _gk_min_persist   = 90
        _gk_band_x_m      = 34.0
        _gk_torso_max_corr = 0.60

    # Build per-team OUTFIELD torso prototypes (L1-norm centroid of
    # torso_color_hist over non-GK, known-team tracklets), used to confirm a
    # roaming-keeper band candidate by torso-colour distinctness.
    _outfield_torso_acc: Dict[str, List[np.ndarray]] = defaultdict(list)
    for _t in tracklets.values():
        _th = getattr(_t, 'torso_color_hist', None)
        if (_th is not None and len(_th) >= 32
                and _t.team in (TEAM_A, TEAM_B)
                and not getattr(_t, 'is_goalkeeper', False)):
            _outfield_torso_acc[_t.team].append(np.asarray(_th, dtype=np.float32))
    _outfield_torso_protos: Dict[str, np.ndarray] = {}
    for _tm, _lst in _outfield_torso_acc.items():
        _c = np.mean(_lst, axis=0).astype(np.float32)
        _s = float(_c.sum())
        if _s > 1e-8:
            _outfield_torso_protos[_tm] = _c / _s

    def _torso_corr_to_outfield(hist) -> 'Optional[float]':
        """Max HISTCMP_CORREL of *hist* against any outfield team torso proto."""
        if hist is None or len(hist) < 32 or not _outfield_torso_protos:
            return None
        h = np.asarray(hist, dtype=np.float32)
        best = None
        for _proto in _outfield_torso_protos.values():
            try:
                c = float(cv2.compareHist(h, _proto.astype(np.float32),
                                          cv2.HISTCMP_CORREL))
            except Exception:
                continue
            best = c if best is None else max(best, c)
        return best

    def _mean_sat_bin_ic(hist) -> 'Optional[float]':
        """Mean sat bin index in [0,8) from a 32-element torso_color_hist.
        Layout: bins 0-23 hue, bins 24-31 saturation (8 bins over [0,256)).
        """
        if hist is None or len(hist) < 32:
            return None
        sat_bins = np.array(hist[24:32], dtype=np.float64)
        s = float(sat_bins.sum())
        if s < 1e-6:
            return None
        return float(np.dot(np.arange(8, dtype=np.float64), sat_bins) / s)

    def _abs_median_px(t) -> 'Optional[float]':
        return None if t.median_pitch_x is None else abs(t.median_pitch_x)

    def _is_band_keeper(t) -> bool:
        """True when the tracklet sits in the roaming-keeper band
        [GK_GK_BAND_X_M, GK_DEEP_X_M) AND its torso colour is GK-distinct
        (correlation to nearest outfield proto <= GK_TORSO_GK_MAX_OUTFIELD_CORR).
        Such a tracklet bypasses the deep + saturation gates."""
        apx = _abs_median_px(t)
        if apx is None or not (_gk_band_x_m <= apx < _deep_x_m):
            return False
        _corr = _torso_corr_to_outfield(getattr(t, 'torso_color_hist', None))
        if _corr is None:
            return False   # no torso evidence -> cannot confirm band keeper
        return _corr <= _gk_torso_max_corr

    def _is_deep_enough(t) -> bool:
        n_pitch, n_deep = 0, 0
        for d in t.dets:
            try:
                px = float(d.get('pitch_x') or '')
            except (TypeError, ValueError):
                continue
            n_pitch += 1
            if abs(px) >= _deep_x_m:
                n_deep += 1
        return n_pitch > 0 and (n_deep / n_pitch) >= _deep_frac

    def _passes_sat_gate(t) -> bool:
        """Return True when the saturation gate is disabled or passes."""
        if not _sat_gate_enabled:
            return True
        _th = getattr(t, 'torso_color_hist', None)
        _sv = _mean_sat_bin_ic(_th)
        if _sv is None:
            return True   # no histogram yet -- gate skipped
        return _sv >= _gk_sat_min

    def _has_enough_persistence(t) -> bool:
        if t.start_frame is None or t.end_frame is None:
            return False
        return (t.end_frame - t.start_frame + 1) >= _gk_min_persist

    n_e_demoted = 0
    n_band_kept = 0
    n_cls_kept  = 0
    eligible_gk_tids: List[int] = []
    for tid in gk_tids:
        t = tracklets[tid]

        # ── Change 5: cls_name authoritative escape ───────────────────────
        _cls_enabled  = getattr(_CFG_E, 'GK_CLS_NAME_ENABLED', True)
        _cls_min_cnt  = getattr(_CFG_E, 'GK_CLS_NAME_MIN_COUNT', 5)
        _cls_min_frac = getattr(_CFG_E, 'GK_CLS_NAME_MIN_FRACTION', 0.20)
        _gk_cls_count = sum(
            1 for d in t.dets
            if (d.get('cls_name') or '').lower().strip() == 'goalkeeper'
        )
        _gk_cls_frac = _gk_cls_count / max(len(t.dets), 1)
        _cls_confirmed_here = (
            _cls_enabled
            and _gk_cls_count >= _cls_min_cnt
            and _gk_cls_frac >= _cls_min_frac
        )
        if _cls_confirmed_here:
            # Bypass deep/sat/band gates entirely for cls-confirmed tracklets.
            # They must still pass the team-assignment and side-lock logic below.
            n_cls_kept += 1
            eligible_gk_tids.append(tid)
            # Ensure the tracklet is already flagged (Change 3 sets this upstream,
            # but guard here in case the conditioner runs on a cold-start path).
            t.is_goalkeeper = True
            t.role          = 'goalkeeper'
            continue   # skip to next tracklet; do not apply deep/sat/band gates

        reason = None
        # Roaming-keeper band escape: a torso-GK-distinct tracklet at |px| 34-40
        # bypasses the deep + saturation gates (still must be persistent).
        _band = _is_band_keeper(t)
        if _band and _has_enough_persistence(t):
            eligible_gk_tids.append(tid)
            n_band_kept += 1
            continue
        if not _band and not _is_deep_enough(t):
            reason = f"abs(pitch_x) < {_deep_x_m:.1f}m"
        elif not _band and not _passes_sat_gate(t):
            _sv = _mean_sat_bin_ic(getattr(t, 'torso_color_hist', None))
            reason = f"sat_bin={_sv:.2f} < {_gk_sat_min}"
        elif not _has_enough_persistence(t):
            reason = f"persistence < {_gk_min_persist}f"
        if reason:
            tracklets[tid].is_goalkeeper = False
            if tracklets[tid].role == 'goalkeeper':
                tracklets[tid].role = 'player'
            n_e_demoted += 1
        else:
            eligible_gk_tids.append(tid)
    if n_e_demoted:
        print(f"[conditioner]   GK eligibility gate: demoted {n_e_demoted} tracklets "
              f"(deep+sat gate)")
    if n_band_kept:
        print(f"[conditioner]   GK band+torso escape: kept {n_band_kept} roaming-keeper "
              f"tracklets (|px| {_gk_band_x_m:.0f}-{_deep_x_m:.0f}m, torso GK-distinct)")
    print(f"[conditioner]   GK cls_name confirmed: kept {n_cls_kept} tracklets")
    n_eligible = len(eligible_gk_tids)
    print(f"[gk] eligible={n_eligible} (deep+sat gate) after conditioner step 6")
    gk_tids = eligible_gk_tids
    if not gk_tids:
        return {}, []

    left_tids:      List[int] = []   # pitch_x < -spatial_threshold
    right_tids:     List[int] = []   # pitch_x >  spatial_threshold
    uncertain_tids: List[int] = []

    for tid in gk_tids:
        px = tracklets[tid].median_pitch_x
        if px is not None:
            if px < -spatial_threshold:
                left_tids.append(tid)
            elif px > spatial_threshold:
                right_tids.append(tid)
            else:
                uncertain_tids.append(tid)
        else:
            uncertain_tids.append(tid)

    def _cluster_centroid(tids: List[int]) -> Optional[np.ndarray]:
        feats = [tracklets[t].mean_feat for t in tids
                 if tracklets[t].mean_feat is not None]
        if not feats:
            return None
        c = np.mean(feats, axis=0)
        n = np.linalg.norm(c)
        return c / n if n > 1e-6 else c

    def _propagate_team(tids: List[int]) -> None:
        """Push majority team into unknown-team members of a cluster."""
        known = [tracklets[t].team for t in tids if tracklets[t].team != UNKNOWN]
        if not known:
            return
        majority = Counter(known).most_common(1)[0][0]
        for tid in tids:
            if tracklets[tid].team == UNKNOWN:
                tracklets[tid].team = majority

    def _assign_uncertain(
        uncertain: List[int],
        left_c: Optional[np.ndarray],
        right_c: Optional[np.ndarray],
    ) -> Dict[int, int]:
        """Assign uncertain GKs to left/right by embedding proximity."""
        assigned: Dict[int, int] = {}
        for tid in uncertain:
            t = tracklets[tid]
            if t.mean_feat is None:
                assigned[tid] = -1
                continue
            f = t.mean_feat / (np.linalg.norm(t.mean_feat) + 1e-8)
            sl = float(left_c  @ f) if left_c  is not None else -2.0
            sr = float(right_c @ f) if right_c is not None else -2.0
            if sl > sr and sl > merge_sim:
                assigned[tid] = 0
            elif sr > merge_sim:
                assigned[tid] = 1
            else:
                assigned[tid] = -1
        return assigned

    # Within each spatial cluster, further check embedding coherence.
    # If a tracklet in the left cluster is more similar to the right
    # centroid, it might be a false GK classification — move it to uncertain.
    def _purity_filter(
        tids: List[int],
        own_cluster_id: int,
        other_centroid: Optional[np.ndarray],
    ) -> Tuple[List[int], List[int]]:
        """Split tracklets into (kept, moved_to_uncertain)."""
        if not tids or other_centroid is None:
            return tids, []
        own_centroid = _cluster_centroid(tids)
        if own_centroid is None:
            return tids, []
        kept, moved = [], []
        for tid in tids:
            t = tracklets[tid]
            if t.mean_feat is None:
                kept.append(tid)
                continue
            f  = t.mean_feat / (np.linalg.norm(t.mean_feat) + 1e-8)
            so = float(own_centroid @ f)
            sr = float(other_centroid @ f)
            if sr > so + 0.15:          # clearly belongs to other side
                moved.append(tid)
            else:
                kept.append(tid)
        return kept, moved

    # --- Build centroids before purity check --------------------------------
    left_c  = _cluster_centroid(left_tids)
    right_c = _cluster_centroid(right_tids)

    left_tids,  extra_l = _purity_filter(left_tids,  0, right_c)
    right_tids, extra_r = _purity_filter(right_tids, 1, left_c)
    uncertain_tids.extend(extra_l)
    uncertain_tids.extend(extra_r)

    # Recompute centroids after purity filter
    left_c  = _cluster_centroid(left_tids)
    right_c = _cluster_centroid(right_tids)

    # Assign uncertain
    uncertain_assignments = _assign_uncertain(uncertain_tids, left_c, right_c)
    for tid, cid in uncertain_assignments.items():
        if cid == 0:
            left_tids.append(tid)
        elif cid == 1:
            right_tids.append(tid)

    # Propagate team labels inside each cluster (pitch_team vote first, then majority)
    def _propagate_team_gk(tids: List[int]) -> None:
        for tid in tids:
            t = tracklets[tid]
            if t.team != UNKNOWN:
                continue
            det_tm = _team_vote_from_dets(t)
            if det_tm in (TEAM_A, TEAM_B):
                t.team = det_tm

    _propagate_team_gk(left_tids)
    _propagate_team_gk(right_tids)
    _propagate_team(left_tids)
    _propagate_team(right_tids)

    # ── Task C: determine remaining UNKNOWN GK team from side (pitch_x sign) ──
    # Use outfield tracklet pitch_x distribution to infer which team defends
    # which goal, then assign left/right GK teams accordingly.
    _outfield_side = {TEAM_A: {'left': 0, 'right': 0}, TEAM_B: {'left': 0, 'right': 0}}
    for _t in tracklets.values():
        if _t.team in (TEAM_A, TEAM_B) and not _t.is_goalkeeper and _t.median_pitch_x is not None:
            _s = 'left' if _t.median_pitch_x < 0 else 'right'
            _outfield_side[_t.team][_s] += 1
    _left_team = TEAM_A
    _right_team = TEAM_B
    if _outfield_side[TEAM_A]['left'] + _outfield_side[TEAM_B]['left'] > 0:
        if _outfield_side[TEAM_B]['left'] > _outfield_side[TEAM_A]['left']:
            _left_team = TEAM_B
            _right_team = TEAM_A
    for _tid in left_tids:
        if tracklets[_tid].team == UNKNOWN:
            tracklets[_tid].team = _left_team
    for _tid in right_tids:
        if tracklets[_tid].team == UNKNOWN:
            tracklets[_tid].team = _right_team

    # Build cluster map
    gk_cluster_map: Dict[int, int] = {}
    for tid in left_tids:
        gk_cluster_map[tid] = 0
    for tid in right_tids:
        gk_cluster_map[tid] = 1
    for tid in uncertain_tids:
        if tid not in gk_cluster_map:
            gk_cluster_map[tid] = uncertain_assignments.get(tid, -1)

    # ── Task C: read GK torso-merge threshold from CFG ───────────────────
    _gk_torso_merge_min = getattr(_CFG_E, 'GK_TORSO_MERGE_MIN_CORR', 0.70)

    # Build forced-merge sets (non-overlapping tracklets within same cluster)
    def _build_forced_merges(tids: List[int]) -> List[FrozenSet[int]]:
        """
        Within a GK cluster, group tracklets that are temporally non-overlapping
        and mutually compatible by torso colour or cls_name vote.
        Each group becomes a forced merge instruction.
        ── Task C: uses torso colour correlation + cls_name (not embedding).
        """
        if len(tids) <= 1:
            return [frozenset(tids)] if tids else []

        # Sort by start frame
        sorted_t = sorted(tids, key=lambda t: tracklets[t].start_frame or 0)

        # Union-find over temporally compatible, similar pairs
        parent = {t: t for t in sorted_t}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(len(sorted_t)):
            for j in range(i + 1, len(sorted_t)):
                ta = tracklets[sorted_t[i]]
                tb = tracklets[sorted_t[j]]
                # Temporal non-overlap check
                if (ta.start_frame is not None and ta.end_frame is not None and
                        tb.start_frame is not None and tb.end_frame is not None):
                    overlap = min(ta.end_frame, tb.end_frame) - max(ta.start_frame, tb.start_frame)
                    if overlap > 5:          # allow small overlap (detector jitter)
                        continue
                # ── Task C: torso colour correlation (primary signal) ──
                _can_merge = False
                _th_a = getattr(ta, 'torso_color_hist', None)
                _th_b = getattr(tb, 'torso_color_hist', None)
                if _th_a is not None and _th_b is not None:
                    try:
                        _corr = float(cv2.compareHist(
                            np.asarray(_th_a, dtype=np.float32),
                            np.asarray(_th_b, dtype=np.float32),
                            cv2.HISTCMP_CORREL))
                        if _corr >= _gk_torso_merge_min:
                            _can_merge = True
                    except Exception:
                        pass
                # ── cls_name vote (secondary signal) ──────────────────
                if not _can_merge:
                    _cls_a = sum(1 for d in ta.dets
                                 if (d.get('cls_name') or '').lower().strip() == 'goalkeeper')
                    _cls_b = sum(1 for d in tb.dets
                                 if (d.get('cls_name') or '').lower().strip() == 'goalkeeper')
                    _cls_frac_a = _cls_a / max(len(ta.dets), 1)
                    _cls_frac_b = _cls_b / max(len(tb.dets), 1)
                    _cls_min_frac = getattr(_CFG_E, 'GK_CLS_NAME_MIN_FRACTION', 0.20)
                    if _cls_frac_a >= _cls_min_frac and _cls_frac_b >= _cls_min_frac:
                        _can_merge = True
                if _can_merge:
                    union(sorted_t[i], sorted_t[j])

        groups: Dict[int, List[int]] = defaultdict(list)
        for tid in sorted_t:
            groups[find(tid)].append(tid)

        return [frozenset(g) for g in groups.values() if len(g) >= 1]

    forced_merges: List[FrozenSet[int]] = []
    for cluster_tids in (left_tids, right_tids):
        forced_merges.extend(_build_forced_merges(cluster_tids))

    return gk_cluster_map, forced_merges


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 6 — REFEREE STABILISATION
# ══════════════════════════════════════════════════════════════════════════════

def stabilize_referees(
    tracklets: dict,
    max_real_referees: int = _MAX_REAL_REFEREES,
    min_ref_duration: int  = _MIN_REF_DURATION,
) -> int:
    """
    Prune spurious referee-role tracklets.

    Strategy:
      • Keep at most `max_real_referees` referee tracklets, chosen by
        duration (longest first).
      • Any referee tracklet shorter than `min_ref_duration` frames is
        unconditionally reclassified as player regardless of rank.

    Reclassified tracklets:
      • role      → 'player'
      • is_goalkeeper → False
      • team      → UNKNOWN  (if it was REFEREE, reset to avoid contamination)

    Returns number of reclassified tracklets.
    """
    ref_tids = [
        (tid, t) for tid, t in tracklets.items()
        if t.role == "referee"
    ]
    if not ref_tids:
        return 0

    # Sort by duration descending
    ref_tids.sort(
        key=lambda x: (
            (x[1].end_frame or 0) - (x[1].start_frame or 0)
        ),
        reverse=True,
    )

    n_reclassified = 0
    for rank, (tid, t) in enumerate(ref_tids):
        dur = (t.end_frame or 0) - (t.start_frame or 0)
        if rank >= max_real_referees or dur < min_ref_duration:
            t.role         = "player"
            t.is_goalkeeper = False
            if t.team == REFEREE:
                t.team = UNKNOWN
            n_reclassified += 1

    return n_reclassified


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 7 — SEMANTIC HARD CONSTRAINTS
# ══════════════════════════════════════════════════════════════════════════════

def build_semantic_constraints(
    tracklets: dict,
    gk_cluster_map: Dict[int, int],
    cross_team_min_dets: int = _CROSS_TEAM_MIN_DETS,
    max_per_tracklet: int = 20,
    constraint_emb_threshold: float = 0.45,
) -> Set[Tuple[int, int]]:
    """Generate forbidden merge pairs — SPARSE version (v12.1 fix).

    Replaces the old O(N²) enumeration with a similarity-gated approach:
    only enforce constraints on the top-K most similar pairs per node.
    This prevents the 85K+ constraint explosion while still blocking the
    most dangerous merges.

    Strategy
    --------
    1. Pre-classify tracklets into role/team buckets.
    2. For each tracklet, scan temporal neighbours, compute embedding sim.
    3. Only emit a constraint if the pair's embedding sim is above the
       gate threshold AND the pair is semantically incompatible.
    4. Cap constraints per tracklet at max_per_tracklet.

    This reduces constraints from ~85K → typically <5K.
    """
    constraints: Set[Tuple[int, int]] = set()
    tids = sorted(tracklets.keys())
    tlist = sorted(tracklets.values(), key=lambda t: t.start_frame or 0)
    idx_of = {t.track_id: i for i, t in enumerate(tlist)}

    # Pre-compute role/team sets
    ref_tids    = {t for t in tids if tracklets[t].role == "referee"}
    team_a_tids = {t for t in tids
                   if tracklets[t].team == TEAM_A
                   and len(tracklets[t].dets) >= cross_team_min_dets}
    team_b_tids = {t for t in tids
                   if tracklets[t].team == TEAM_B
                   and len(tracklets[t].dets) >= cross_team_min_dets}
    gk_tids     = {tid for tid, t in tracklets.items() if t.is_goalkeeper}

    # ── Read zone-purity thresholds from CFG (with safe defaults) ────────
    try:
        from pipeline_core import CFG as _CFG_ic
    except ImportError:
        _CFG_ic = None
    _zone_purity_enabled = getattr(_CFG_ic, 'GK_ZONE_PURITY_ENABLED',  True)
    # ── FIX TASK 2: same-team outfield zone-purity pairs → SOFT penalty only
    _zone_purity_soft    = getattr(_CFG_ic, 'ENABLE_ZONE_PURITY_SOFT', True)
    # ── Task A: role-purity merge exclusion — block GK-role + outfield-role pairs
    _gk_role_purity      = getattr(_CFG_ic, 'ENABLE_GK_ROLE_PURITY_EXCLUSION', True)
    _gk_deep_x_m         = getattr(_CFG_ic, 'GK_DEEP_X_M',             40.0)
    _zone_mid_x_m        = getattr(_CFG_ic, 'GK_ZONE_PURITY_MID_X_M',  25.0)
    # Zone-purity "deep" anchor: lowered to the roaming-keeper band floor (34 m)
    # so a sweeper-keeper at |px| 34-40 is also protected from merging with
    # midfielders.  Falls back to GK_DEEP_X_M when the flag is absent.
    _zone_deep_x_m       = getattr(_CFG_ic, 'GK_ZONE_PURITY_DEEP_X_M', _gk_deep_x_m)

    # ── Sparse scan: each tracklet checks temporal neighbours ─────────────
    per_tid_count: Dict[int, int] = defaultdict(int)
    n_zone_purity = 0       # counter for Rule 5 candidate pairs
    n_zone_purity_hard = 0  # counter for hard constraints added
    n_zone_purity_soft = 0  # counter for same-team outfield pairs (softened)
    n_gk_role_purity = 0    # counter for Rule 6 GK-role × outfield-role exclusions

    for j, tB in enumerate(tlist):
        tid_b = tB.track_id
        if tB.mean_feat is None:
            continue
        fb = tB.mean_feat / (np.linalg.norm(tB.mean_feat) + 1e-8)

        # Collect candidate pairs with emb sim > threshold
        candidates: List[Tuple[int, float]] = []
        for i in range(j - 1, max(j - 400, -1), -1):
            tA = tlist[i]
            tid_a = tA.track_id
            if tA.mean_feat is None:
                continue
            if tA.end_frame is not None and tB.start_frame is not None:
                if tB.start_frame - tA.end_frame > 2700:
                    break       # too far apart to matter
            fa  = tA.mean_feat / (np.linalg.norm(tA.mean_feat) + 1e-8)
            sim = float(fa @ fb)
            if sim >= constraint_emb_threshold:
                candidates.append((tid_a, sim))

        # Sort by similarity descending, apply rules only to top-K
        candidates.sort(key=lambda x: -x[1])
        n_added = 0
        for tid_a, _ in candidates:
            if n_added >= max_per_tracklet:
                break

            # ── Rule 1: cross-role (referee × non-ref) ──────────────────
            is_ref_a = tid_a in ref_tids
            is_ref_b = tid_b in ref_tids
            if is_ref_a != is_ref_b:
                constraints.add((min(tid_a, tid_b), max(tid_a, tid_b)))
                n_added += 1; per_tid_count[tid_a] += 1; per_tid_count[tid_b] += 1
                continue

            # ── Rule 2: cross-team (skip GK candidates — team label unreliable) ──
            is_a_a = tid_a in team_a_tids
            is_a_b = tid_b in team_a_tids
            is_b_a = tid_a in team_b_tids
            is_b_b = tid_b in team_b_tids
            if (is_a_a and is_b_b) or (is_b_a and is_a_b):
                # ── v12.2: GK leniency — skip cross-team constraint for GK candidates
                #    MOT trackers often mislabel GK team due to different jersey colour.
                gk_conf_a = getattr(tracklets[tid_a], 'gk_confidence', 0)
                gk_conf_b = getattr(tracklets[tid_b], 'gk_confidence', 0)
                if gk_conf_a >= 0.40 or gk_conf_b >= 0.40:
                    pass  # allow cross-team merge for GK candidates
                else:
                    constraints.add((min(tid_a, tid_b), max(tid_a, tid_b)))
                    n_added += 1; per_tid_count[tid_a] += 1; per_tid_count[tid_b] += 1
                    continue

            # ── Rule 3: GK isolation ─────────────────────────────────────
            gk_a = tid_a in gk_tids
            gk_b = tid_b in gk_tids
            if gk_a and not gk_b:
                gk_team = tracklets[tid_a].team
                opp_candidates = (team_a_tids if gk_team == TEAM_B else
                                  team_b_tids if gk_team == TEAM_A else set())
                if tid_b in opp_candidates:
                    constraints.add((min(tid_a, tid_b), max(tid_a, tid_b)))
                    n_added += 1; per_tid_count[tid_a] += 1; per_tid_count[tid_b] += 1
                    continue
            elif gk_b and not gk_a:
                gk_team = tracklets[tid_b].team
                opp_candidates = (team_a_tids if gk_team == TEAM_B else
                                  team_b_tids if gk_team == TEAM_A else set())
                if tid_a in opp_candidates:
                    constraints.add((min(tid_a, tid_b), max(tid_a, tid_b)))
                    n_added += 1; per_tid_count[tid_a] += 1; per_tid_count[tid_b] += 1
                    continue

            # ── Rule 4: GK different-goal → blocked ──────────────────────
            if gk_a and gk_b:
                ca = gk_cluster_map.get(tid_a, -1)
                cb = gk_cluster_map.get(tid_b, -1)
                if ca >= 0 and cb >= 0 and ca != cb:
                    constraints.add((min(tid_a, tid_b), max(tid_a, tid_b)))
                    n_added += 1; per_tid_count[tid_a] += 1; per_tid_count[tid_b] += 1
                    continue

            # ── Rule 5: deep<->midfield spatial purity (keeper-pollution guard)
            # A tracklet deep in a goal zone (|px| >= GK_ZONE_PURITY_DEEP_X_M, 34 m)
            # must not be merged with a tracklet clearly in midfield
            # (|px| <= GK_ZONE_PURITY_MID_X_M, 25 m).  The 25-34 m band is
            # intentionally unconstrained so drifting defenders remain mergeable.
            # Both median_pitch_x values must be non-None to fire.
            # ── FIX TASK 2: same-team outfield-vs-outfield pairs get a SOFT penalty
            #    (skip hard constraint), cross-team and GK-vs-outfield stay HARD.
            if _zone_purity_enabled and n_added < max_per_tracklet:
                pxa = getattr(tracklets[tid_a], 'median_pitch_x', None)
                pxb = getattr(tracklets[tid_b], 'median_pitch_x', None)
                if pxa is not None and pxb is not None:
                    a_deep = abs(pxa) >= _zone_deep_x_m
                    b_deep = abs(pxb) >= _zone_deep_x_m
                    a_mid  = abs(pxa) <= _zone_mid_x_m
                    b_mid  = abs(pxb) <= _zone_mid_x_m
                    if (a_deep and b_mid) or (a_mid and b_deep):
                        # Check if both are outfield (not GK) AND same team → SOFT only
                        _tA = tracklets[tid_a]
                        _tB = tracklets[tid_b]
                        _same_team_outfield = (
                            _zone_purity_soft
                            and not _tA.is_goalkeeper and not _tB.is_goalkeeper
                            and _tA.team not in (UNKNOWN, REFEREE)
                            and _tB.team not in (UNKNOWN, REFEREE)
                            and _tA.team == _tB.team
                        )
                        if not _same_team_outfield:
                            constraints.add((min(tid_a, tid_b), max(tid_a, tid_b)))
                            n_added += 1; per_tid_count[tid_a] += 1; per_tid_count[tid_b] += 1
                            n_zone_purity_hard += 1
                        else:
                            n_zone_purity_soft += 1
                        n_zone_purity += 1
                        continue

            # ── Rule 6: GK-role × outfield-role purity ─────────────────────
            # No reid may contain both a goalkeeper-role and an outfield-role
            # tracklet.  This blocks everything Rule 3 (GK isolation) misses:
            # same-team GK+outfield pairs, and pairs where the GK flag is set
            # but the team is unknown.
            if _gk_role_purity and n_added < max_per_tracklet:
                _rA = tracklets[tid_a].role
                _rB = tracklets[tid_b].role
                if (_rA == 'goalkeeper' and _rB != 'goalkeeper') or (_rB == 'goalkeeper' and _rA != 'goalkeeper'):
                    constraints.add((min(tid_a, tid_b), max(tid_a, tid_b)))
                    n_added += 1; per_tid_count[tid_a] += 1; per_tid_count[tid_b] += 1
                    n_gk_role_purity += 1
                    continue

    # ── Constraint density debug ──────────────────────────────────────────
    print(f"[conditioner]   zone-purity (deep<->mid): {n_zone_purity_hard} hard + "
          f"{n_zone_purity_soft} softened (same-team outfield) = "
          f"{n_zone_purity} candidate pairs")
    if n_gk_role_purity:
        print(f"[conditioner]   GK-role×outfield-role exclusions: {n_gk_role_purity}")
    if per_tid_count:
        densities = list(per_tid_count.values())
        print(f"[conditioner] constraint density per node: "
              f"min={min(densities)} max={max(densities)} "
              f"mean={np.mean(densities):.1f} median={np.median(densities):.0f}")
    return constraints


# ══════════════════════════════════════════════════════════════════════════════
#  DEBUG LOGGING
# ══════════════════════════════════════════════════════════════════════════════

def _write_conditioner_log(
    tracklets: dict,
    tid_to_group: Dict[int, int],
    gk_cluster_map: Dict[int, int],
    constraints: Set[Tuple[int, int]],
    forced_merges: List[FrozenSet[int]],
    debug_dir: Path,
    inferred_teams: Dict[int, Tuple[str, float]],
    step_summary: Optional[dict] = None,
) -> None:
    debug_dir = Path(debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)

    if step_summary:
        import json
        (debug_dir / "conditioner_step_summary.json").write_text(
            json.dumps(step_summary, indent=2), encoding="utf-8")

    # conditioner_team_updates.csv
    rows = []
    for tid, t in sorted(tracklets.items()):
        inf = inferred_teams.get(tid)
        rows.append({
            "track_id":      tid,
            "final_team":    t.team,
            "final_role":    t.role,
            "is_gk":         int(t.is_goalkeeper),
            "group_id":      tid_to_group.get(tid, -1),
            "gk_cluster":    gk_cluster_map.get(tid, -1),
            "inferred_team": inf[0] if inf else "",
            "infer_conf":    f"{inf[1]:.3f}" if inf else "",
            "n_dets":        len(t.dets),
        })

    out_path = debug_dir / "conditioner_team_updates.csv"
    if rows:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # conditioner_forced_merges.csv
    fm_path = debug_dir / "conditioner_forced_merges.csv"
    with open(fm_path, "w", newline="", encoding="utf-8") as f:
        f.write("merge_group_id,track_ids\n")
        for i, fset in enumerate(forced_merges):
            f.write(f"{i},{';'.join(str(t) for t in sorted(fset))}\n")

    print(f"[conditioner] debug logs → {debug_dir}/conditioner_*.csv")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_identity_conditioner(
    tracklets: dict,
    fps: float,
    jersey_hists: Optional[Dict[int, np.ndarray]] = None,
    debug_dir: Optional[Path] = None,
    proto_min_dets:       int   = _PROTO_MIN_DETS,
    infer_min_margin:     float = _INFER_MIN_MARGIN,
    jersey_infer_weight:  float = _JERSEY_INFER_WEIGHT,
    prelim_sim_thresh:    float = _PRELIM_SIM_THRESH,
    prelim_max_gap:       int   = _PRELIM_MAX_GAP,
    propagation_conf:     float = _PROPAGATION_CONF,
    propagation_min_votes:int   = _PROPAGATION_MIN_VOTES,
    gk_spatial_threshold: float = _GK_SPATIAL_THRESHOLD,
    gk_merge_sim:         float = _GK_MERGE_SIM,
    max_real_referees:    int   = _MAX_REAL_REFEREES,
    min_ref_duration:     int   = _MIN_REF_DURATION,
    second_pass:          bool  = _SECOND_PASS,
    constraint_max_per_tracklet: int = 20,
    constraint_emb_threshold: float = 0.45,
) -> Tuple[dict, Set[Tuple[int, int]], List[FrozenSet[int]]]:

    t_start = time.time()
    print("[conditioner] ── Identity Graph Conditioning ──────────────────")

    step_summary: dict = {"steps": []}

    def _step(name: str, metrics: dict):
        step_summary["steps"].append({"step": name, **metrics})

    n_total          = len(tracklets)
    n_unknown_before = sum(1 for t in tracklets.values() if t.team == UNKNOWN)
    print(f"[conditioner] {n_total} tracklets | "
          f"{n_unknown_before} unknown-team ({n_unknown_before/max(n_total,1)*100:.1f}%)")

    # ── STEP 1: team appearance prototypes ───────────────────────────────
    print("[conditioner] step 1 — building team appearance prototypes ...")
    prototypes = build_team_prototypes(
        tracklets, jersey_hists=jersey_hists, min_dets=proto_min_dets,
        jersey_weight=jersey_infer_weight,
    )
    emb_teams   = list(prototypes["emb"].keys())
    jrs_teams   = list(prototypes["jersey"].keys())
    torso_teams = list(prototypes.get("torso", {}).keys())
    print(f"[conditioner]   emb prototypes : {emb_teams}")
    if jrs_teams:
        print(f"[conditioner]   jersey prototypes: {jrs_teams}")
    # Task 4: log torso-colour prototype coverage.
    n_with_torso = sum(1 for t in tracklets.values()
                       if getattr(t, 'torso_color_hist', None) is not None)
    print(f"[conditioner]   torso_color_hist coverage: "
          f"{n_with_torso}/{n_total} ({n_with_torso/max(n_total,1)*100:.1f}%)")
    if torso_teams:
        print(f"[conditioner]   torso prototypes (outfield only): {torso_teams}")
    _step("1_prototypes", {"emb_teams": emb_teams, "jersey_teams": jrs_teams,
                            "torso_teams": torso_teams,
                            "torso_hist_coverage": n_with_torso})

    # ── STEP 2: infer unknown teams ───────────────────────────────────────
    inferred_teams: Dict[int, Tuple[str, float]] = {}
    if len(prototypes["emb"]) >= 2:
        print("[conditioner] step 2 — inferring unknown team labels ...")
        inferred_teams = infer_unknown_teams(
            tracklets, prototypes,
            jersey_hists=jersey_hists,
            min_margin=infer_min_margin,
            jersey_weight=jersey_infer_weight,
        )
        print(f"[conditioner]   inferred: {len(inferred_teams)} / "
              f"{n_unknown_before} unknown tracklets")
    else:
        print("[conditioner] step 2 — skipped (< 2 team prototypes available)")
    _step("2_infer_unknown", {"n_inferred": len(inferred_teams),
                               "n_unknown_before": n_unknown_before})

    # ── STEP 3: preliminary grouping ─────────────────────────────────────
    print("[conditioner] step 3 — preliminary grouping for propagation ...")
    tid_to_group = build_preliminary_groups(
        tracklets, fps,
        high_sim_thresh=prelim_sim_thresh,
        max_gap_frames=prelim_max_gap,
    )
    n_prelim_groups = len(set(tid_to_group.values()))
    print(f"[conditioner]   {n_prelim_groups} preliminary groups "
          f"(avg size {n_total / max(n_prelim_groups, 1):.1f} tracklets)")
    _step("3_prelim_groups", {"n_groups": n_prelim_groups,
                               "avg_size": round(n_total / max(n_prelim_groups, 1), 2)})

    # ── STEP 4a: group-level label propagation (first pass) ───────────────
    print("[conditioner] step 4a — first propagation pass ...")
    n_prop1 = propagate_group_labels(
        tracklets, tid_to_group, inferred_teams,
        propagation_conf=propagation_conf,
        min_votes=propagation_min_votes,
    )
    print(f"[conditioner]   updated {n_prop1} tracklets")
    _step("4a_propagation_pass1", {"n_updated": n_prop1})

    # ── STEP 4b: optional second pass ─────────────────────────────────────
    if second_pass and len(prototypes["emb"]) >= 2:
        print("[conditioner] step 4b — rebuilding prototypes for second pass ...")
        proto2 = build_team_prototypes(
            tracklets, jersey_hists=jersey_hists, min_dets=proto_min_dets,
            jersey_weight=jersey_infer_weight,
        )
        inferred2 = infer_unknown_teams(
            tracklets, proto2,
            jersey_hists=jersey_hists,
            min_margin=infer_min_margin,
            jersey_weight=jersey_infer_weight,
        )
        for tid, val in inferred2.items():
            if tid not in inferred_teams:
                inferred_teams[tid] = val
        n_prop2 = propagate_group_labels(
            tracklets, tid_to_group, inferred2,
            propagation_conf=propagation_conf,
            min_votes=propagation_min_votes,
        )
        print(f"[conditioner]   second pass updated {n_prop2} additional tracklets")
        # Rebuild prototypes one more time now that propagation is richer,
        # so force-assign in step 8 uses the best possible prototypes.
        prototypes = build_team_prototypes(
            tracklets, jersey_hists=jersey_hists, min_dets=proto_min_dets,
            jersey_weight=jersey_infer_weight,
        )
    else:
        n_prop2 = 0
    _step("4b_second_pass", {"enabled": second_pass, "n_prop2": n_prop2})

    # ── STEP 5: referee stabilisation ────────────────────────────────────
    print("[conditioner] step 5 — stabilising referee identities ...")
    n_ref_reclassified = stabilize_referees(
        tracklets,
        max_real_referees=max_real_referees,
        min_ref_duration=min_ref_duration,
    )
    print(f"[conditioner]   reclassified {n_ref_reclassified} spurious referee tracklets")
    _step("5_referee_stabilize", {"n_reclassified": n_ref_reclassified})

    # ── STEP 6: goalkeeper consolidation ─────────────────────────────────
    print("[conditioner] step 6 — consolidating goalkeeper identities ...")
    gk_cluster_map, forced_merges = consolidate_goalkeepers(
        tracklets, fps,
        spatial_threshold=gk_spatial_threshold,
        merge_sim=gk_merge_sim,
    )
    n_left  = sum(1 for v in gk_cluster_map.values() if v == 0)
    n_right = sum(1 for v in gk_cluster_map.values() if v == 1)
    n_unc   = sum(1 for v in gk_cluster_map.values() if v == -1)
    print(f"[conditioner]   GK clusters: left={n_left}, right={n_right}, uncertain={n_unc}")
    print(f"[conditioner]   forced merge sets: {len(forced_merges)}")
    fm_sizes = [len(s) for s in forced_merges]
    _step("6_gk_consolidation", {
        "gk_left": n_left, "gk_right": n_right, "gk_uncertain": n_unc,
        "n_forced_merge_sets": len(forced_merges),
        "forced_set_sizes": fm_sizes,
        "max_forced_set_size": max(fm_sizes) if fm_sizes else 0,
    })

    # ── STEP 7: semantic hard constraints (sparse, similarity-gated) ──────
    print("[conditioner] step 7 — building sparse semantic constraints ...")
    extra_constraints = build_semantic_constraints(
        tracklets, gk_cluster_map,
        cross_team_min_dets=_CROSS_TEAM_MIN_DETS,
        max_per_tracklet=constraint_max_per_tracklet,
        constraint_emb_threshold=constraint_emb_threshold,
    )
    print(f"[conditioner]   {len(extra_constraints)} constraint pairs generated")
    _step("7_semantic_constraints", {"n_constraints": len(extra_constraints)})

    # ── STEP 8: force-assign every remaining UNKNOWN ──────────────────────
    # At this point we know all five jersey types (referee, GK-left, GK-right,
    # team_a outfield, team_b outfield).  No detection should leave as UNKNOWN.
    print("[conditioner] step 8 — force-assigning remaining unknowns ...")
    n_forced = force_assign_remaining_unknowns(
        tracklets, gk_cluster_map, prototypes,
        jersey_hists=jersey_hists,
        jersey_infer_weight=jersey_infer_weight,
    )
    print(f"[conditioner]   force-assigned {n_forced} tracklets")

    # Rebuild constraints now that teams have changed — cross-team pairs
    # from newly-assigned tracklets must also be forbidden.
    if n_forced > 0:
        print("[conditioner]   rebuilding constraints after force-assign ...")
        extra_constraints = build_semantic_constraints(
            tracklets, gk_cluster_map,
            cross_team_min_dets=_CROSS_TEAM_MIN_DETS,
            max_per_tracklet=constraint_max_per_tracklet,
            constraint_emb_threshold=constraint_emb_threshold,
        )
        print(f"[conditioner]   {len(extra_constraints)} constraint pairs (final)")
    _step("8_force_assign_unknowns", {"n_force_assigned": n_forced,
                                       "n_constraints_final": len(extra_constraints)})

    # ── SUMMARY ───────────────────────────────────────────────────────────
    n_unknown_after = sum(1 for t in tracklets.values() if t.team == UNKNOWN)
    n_a   = sum(1 for t in tracklets.values() if t.team == TEAM_A)
    n_b   = sum(1 for t in tracklets.values() if t.team == TEAM_B)
    n_r   = sum(1 for t in tracklets.values() if t.team == REFEREE)
    n_gk  = sum(1 for t in tracklets.values() if t.is_goalkeeper)
    n_ref_role = sum(1 for t in tracklets.values() if t.role == "referee")

    pct_resolved = (n_unknown_before - n_unknown_after) / max(n_unknown_before, 1) * 100
    print(f"[conditioner] ── Summary ──────────────────────────────────────")
    print(f"[conditioner]   unknown reduced: {n_unknown_before} → {n_unknown_after} "
          f"({pct_resolved:.1f}% resolved)")
    if n_unknown_after > 0:
        print(f"[conditioner]   WARNING: {n_unknown_after} tracklets still UNKNOWN "
              f"(no prototype available — check detection quality)")
    print(f"[conditioner]   team_a={n_a}  team_b={n_b}  referee-team={n_r}  "
          f"unknown={n_unknown_after}")
    print(f"[conditioner]   role:  goalkeeper={n_gk}  referee={n_ref_role}  "
          f"player={n_total - n_gk - n_ref_role}")
    print(f"[conditioner]   extra constraints={len(extra_constraints)}  "
          f"forced_merges={len(forced_merges)}")
    print(f"[conditioner]   runtime: {time.time() - t_start:.1f}s")
    print(f"[conditioner] ────────────────────────────────────────────────")

    step_summary["final"] = {
        "unknown_before": n_unknown_before,
        "unknown_after": n_unknown_after,
        "team_a": n_a, "team_b": n_b, "referee_team": n_r,
        "goalkeepers": n_gk, "extra_constraints": len(extra_constraints),
        "forced_merges": len(forced_merges),
        "runtime_s": round(time.time() - t_start, 1),
    }

    # ── DEBUG LOGS ─────────────────────────────────────────────────────────
    if debug_dir:
        _write_conditioner_log(
            tracklets, tid_to_group, gk_cluster_map,
            extra_constraints, forced_merges,
            Path(debug_dir), inferred_teams,
            step_summary=step_summary,
        )

    return tracklets, extra_constraints, forced_merges
