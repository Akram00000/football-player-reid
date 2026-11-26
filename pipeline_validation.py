"""
pipeline_validation.py
======================
Post-matching validation and role recalibration:
  - validate_and_fix_reid  (graph surgery)
  - _validate_destructive  (fallback)
  - check_timeline_conflicts
  - check_team_overcrowding
  - recalibrate_roles

File tag: [pipeline_validation.py]
"""

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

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


def _write_csv(path, rows):
    from pipeline_export_utils import write_csv
    return write_csv(path, rows)

def _team_from_pitch_team_label(raw):
    from pipeline_tracklet import _team_from_pitch_team_label as _tf
    return _tf(raw)

def _dominant_team_fraction(t):
    from pipeline_tracklet import _pitch_team_vote_counts
    from pipeline_score_utils import dominant_team_fraction as _dtf
    votes = _pitch_team_vote_counts(t)
    return _dtf(votes, noise_floor=_CFG.TEAM_VOTE_NOISE_FLOOR)


# ══════════════════════════════════════════════════════════════════════════════
#  VALIDATE + FIX REID (graph surgery)
# ══════════════════════════════════════════════════════════════════════════════

def validate_and_fix_reid(
    tid_to_reid, by_frame, start_frame, end_frame,
    merge_edges=None,
    tracklets=None,
    debug=None,
):
    """Local conflict resolution via graph surgery (v12.2 + FIX 4 + FIX-1).
    [pipeline_validation.py]
    """
    from collections import defaultdict
    import numpy as np

    import pipeline_validation as _pv
    _CFG     = _pv._CFG
    _UNKNOWN = _pv._UNKNOWN
    _REFEREE = _pv._REFEREE

    if not _CFG.LOCAL_CONFLICT_RESOLUTION_ENABLED:
        return _pv._validate_destructive(
            tid_to_reid, by_frame, start_frame, end_frame, debug)

    print("[validate] local conflict resolution (graph surgery) ...")

    # ── Pass 1: collect per-frame conflicts ───────────────────────────────────
    frame_conflicts: dict = defaultdict(list)
    for fi, dets in by_frame.items():
        if fi < start_frame or fi > end_frame:
            continue
        seen: dict = {}
        for d in dets:
            tid = d['track_id']
            rid = tid_to_reid.get(tid, tid)
            if rid in seen:
                frame_conflicts[fi].append((tid, rid))
            else:
                seen[rid] = tid

    if not frame_conflicts:
        print("[validate] no conflicts detected")
        return tid_to_reid

    # FIX-1a: groups maps reid_id → List[int track_ids]
    groups: dict = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        groups[rid].append(tid)

    reid_edges: dict = defaultdict(list)
    if merge_edges:
        for (ta, tb), edge_data in merge_edges.items():
            rid = tid_to_reid.get(ta)
            if rid is not None and rid == tid_to_reid.get(tb):
                reid_edges[rid].append((ta, tb, edge_data))

    # FIX-1a: deduplicate — keep widest span per (tid, rid) pair
    best_conflict: dict = {}          # (tid, rid) → (first_f, last_f, n_frames)
    for fi, conflict_pairs in sorted(frame_conflicts.items()):
        for tid, rid in conflict_pairs:
            key = (tid, rid)
            if key not in best_conflict:
                best_conflict[key] = (fi, fi, 1)
            else:
                ff, lf, nf = best_conflict[key]
                best_conflict[key] = (min(ff, fi), max(lf, fi), nf + 1)

    unique_conflicts: dict = {tid: (rid, ff, lf, nf)
                               for (tid, rid), (ff, lf, nf) in best_conflict.items()}

    surgery_log: list = []
    next_id = max(tid_to_reid.values(), default=0) + 10_000
    collisions_fixed    = 0
    n_edges_removed     = 0
    identities_preserved = 0
    n_surgery_skipped   = 0

    # FIX-1c: cap evictions per reid so a noisy identity doesn't get
    # fragmented into many singletons
    reid_eviction_count: dict = defaultdict(int)

    for tid, (rid, first_frame, last_frame, n_conflict_frames) in unique_conflicts.items():
        tids_in_group = groups.get(rid, [tid])

        if len(tids_in_group) <= 1:
            tid_to_reid[tid] = next_id
            next_id += 1
            collisions_fixed += 1
            groups[rid] = [t for t in tids_in_group if t != tid]
            if debug:
                debug.log_collision(first_frame, rid, tid, tid, tid_to_reid[tid])
            continue

        edges = reid_edges.get(rid, [])
        if not edges:
            tid_to_reid[tid] = next_id
            next_id += 1
            collisions_fixed += 1
            groups[rid] = [t for t in tids_in_group if t != tid]
            if debug:
                debug.log_collision(first_frame, rid, tid, tid, tid_to_reid[tid])
            continue

        def _removal_priority(e_ta, e_tb, e_data):
            merge_risk = e_data.get('merge_risk', 0.5)
            qa = getattr(tracklets.get(e_ta), 'quality_score', 0.5) if tracklets else 0.5
            qb = getattr(tracklets.get(e_tb), 'quality_score', 0.5) if tracklets else 0.5
            return merge_risk * (1.0 - 0.5 * (qa + qb))

        edges_with_priority = [(e, _removal_priority(e[0], e[1], e[2])) for e in edges]
        edges_with_priority.sort(key=lambda x: -x[1])
        sorted_edges = [e for e, _ in edges_with_priority]
        max_removals = min(_CFG.LOCAL_CONFLICT_MAX_SPLITS, len(sorted_edges) // 3 + 1)
        weak_edges   = [e for e in sorted_edges
                        if e[2].get('merge_conf', 0.5) < _CFG.MERGE_HIGH_CONFIDENCE_MIN]
        removed_edges: list = []
        removed_set: set   = set()
        for ta, tb, edata in weak_edges[:max_removals]:
            if edata.get('merge_conf', 0.5) < _CFG.LOCAL_CONFLICT_EDGE_MIN_SCORE:
                removed_edges.append((ta, tb, edata))
                removed_set.add((min(ta, tb), max(ta, tb)))

        if not removed_edges:
            conflict_other = None
            for other_tid in tids_in_group:
                if other_tid == tid:
                    continue
                ot = tracklets.get(other_tid) if tracklets else None
                ct = tracklets.get(tid)       if tracklets else None
                if ot is not None and ct is not None:
                    if (ot.start_frame is not None and ct.start_frame is not None
                            and ot.end_frame is not None and ct.end_frame is not None):
                        if ct.start_frame <= ot.end_frame and ot.start_frame <= ct.end_frame:
                            conflict_other = other_tid
                            break

            if conflict_other is not None:
                ct = tracklets.get(tid)            if tracklets else None
                ot = tracklets.get(conflict_other) if tracklets else None
                q_tid   = getattr(ct, 'quality_score', 0.5) if ct else 0.5
                q_other = getattr(ot, 'quality_score', 0.5) if ot else 0.5
                conflict_span = last_frame - first_frame

                # FIX-1b: tighten the occlusion-skip criterion.
                # Only skip surgery when:
                #   - Both tracklets are HIGH quality (> 0.80), OR
                #   - The overlap is longer than the original threshold AND
                #     both exceed the original quality floor.
                # This converts several of the 12 "skipping surgery" cases
                # into real evictions.
                HIGH_QUALITY = 0.80
                both_high = (q_tid > HIGH_QUALITY and q_other > HIGH_QUALITY)
                classic_skip = (
                    conflict_span > _CFG.LOCAL_CONFLICT_OCCLUSION_MIN_SPAN
                    and q_tid   > _CFG.LOCAL_CONFLICT_OCCLUSION_MIN_QUALITY
                    and q_other > _CFG.LOCAL_CONFLICT_OCCLUSION_MIN_QUALITY
                )
                # Tighter effective span: 60 frames unless both are high quality
                effective_span_thresh = (
                    _CFG.LOCAL_CONFLICT_OCCLUSION_MIN_SPAN
                    if both_high
                    else max(60, _CFG.LOCAL_CONFLICT_OCCLUSION_MIN_SPAN // 2)
                )
                should_skip = (
                    conflict_span > effective_span_thresh
                    and q_tid   > _CFG.LOCAL_CONFLICT_OCCLUSION_MIN_QUALITY
                    and q_other > _CFG.LOCAL_CONFLICT_OCCLUSION_MIN_QUALITY
                )

                if should_skip:
                    n_surgery_skipped += 1
                    print(f"[validate] skipping surgery for likely occlusion: "
                          f"reid={rid}, conflict span={conflict_span}f, "
                          f"q_a={q_tid:.3f}, q_b={q_other:.3f}")
                    surgery_log.append({
                        'reid_id': rid, 'action': 'skipped_occlusion',
                        'conflict_span': conflict_span,
                        'q_a': round(q_tid, 3), 'q_b': round(q_other, 3),
                    })
                    continue

                evict_tid = tid if q_tid < q_other else conflict_other
                evict_trk = tracklets.get(evict_tid) if tracklets else None
                has_real_conflict = False
                if evict_trk and evict_trk.start_frame is not None:
                    for other_member in tids_in_group:
                        if other_member == evict_tid:
                            continue
                        om = tracklets.get(other_member) if tracklets else None
                        if om is None or om.start_frame is None:
                            continue
                        if (evict_trk.start_frame <= om.end_frame
                                and om.start_frame <= evict_trk.end_frame):
                            has_real_conflict = True
                            break
                if not has_real_conflict:
                    identities_preserved += 1
                    continue

                # FIX-1c: cap evictions per reid
                if reid_eviction_count[rid] >= _CFG.LOCAL_CONFLICT_MAX_SPLITS:
                    identities_preserved += 1
                    surgery_log.append({
                        'reid_id': rid, 'action': 'skipped_eviction_cap',
                        'evict_tid': evict_tid,
                        'conflict_span': f"{first_frame}–{last_frame}",
                    })
                    continue

                tid_to_reid[evict_tid] = next_id
                next_id += 1
                collisions_fixed += 1
                reid_eviction_count[rid] += 1
                groups[rid] = [t for t in groups.get(rid, []) if t != evict_tid]
                surgery_log.append({
                    'reid_id':         rid,
                    'action':          'forced_split_temporal_conflict',
                    'evicted_tid':     evict_tid,
                    'evicted_quality': round(min(q_tid, q_other), 3),
                    'preserved_tid':   conflict_other if q_tid < q_other else tid,
                    'n_edges':         len(edges),
                    'conflict_span':   f"{first_frame}–{last_frame}",
                    'n_conflict_frames': n_conflict_frames,
                })
                if debug:
                    debug.log_collision(
                        first_frame, rid,
                        conflict_other if q_tid < q_other else tid,
                        evict_tid, tid_to_reid[evict_tid])
                print(f"[fix] forced split tid={evict_tid} "
                      f"(quality={min(q_tid, q_other):.3f}) "
                      f"from reid={rid} — conflict span {first_frame}–{last_frame} "
                      f"({n_conflict_frames} frames)")
            else:
                identities_preserved += 1
                surgery_log.append({
                    'reid_id':            rid,
                    'action':             'keep_all_high_conf',
                    'removed_edges':      0,
                    'preserved_edges':    len(edges),
                    'resulting_components': 1,
                    'tids':               str(tid),
                })
            continue

        # Graph surgery path: remove weak edges, reconnect components
        remaining = [e for e in edges
                     if (min(e[0], e[1]), max(e[0], e[1])) not in removed_set]
        all_tids = list(set(tids_in_group))
        tid_idx  = {t: i for i, t in enumerate(all_tids)}
        parent2  = list(range(len(all_tids)))

        def find2(x):
            while parent2[x] != x:
                parent2[x], x = parent2[parent2[x]], parent2[parent2[x]]
            return x

        def union2(x, y):
            rx, ry = find2(x), find2(y)
            if rx != ry:
                parent2[ry] = rx
                return True
            return False

        for ta, tb, _ in remaining:
            if ta in tid_idx and tb in tid_idx:
                union2(tid_idx[ta], tid_idx[tb])

        comp_map: dict = {}
        for t in all_tids:
            root = find2(tid_idx[t])
            if root not in comp_map:
                comp_map[root] = next_id
                next_id += 1
            tid_to_reid[t] = comp_map[root]

        n_components = len(comp_map)
        collisions_fixed  += 1
        n_edges_removed   += len(removed_edges)
        if n_components == 1:
            identities_preserved += 1
        surgery_log.append({
            'reid_id':             rid,
            'action':              'graph_surgery',
            'removed_edges':       len(removed_edges),
            'preserved_edges':     len(remaining),
            'resulting_components': n_components,
            'removed_pairs':       ';'.join(f"{a}-{b}" for a, b, _ in removed_edges),
        })

    print(f"[fix] surgery complete: {len(unique_conflicts)} unique conflicts resolved "
          f"({n_edges_removed} edges removed, "
          f"{identities_preserved} identities preserved intact)")

    if debug:
        debug.summary['n_collisions_fixed']          = collisions_fixed
        debug.summary['n_edges_removed_in_surgery']  = n_edges_removed
        debug.summary['n_identities_preserved']      = identities_preserved
        debug.summary['n_surgery_skipped']           = n_surgery_skipped
        if surgery_log:
            _pv._write_csv(
                debug.debug_dir / 'validation_surgery.csv', surgery_log)
            print(f"[debug] validation_surgery.csv ({len(surgery_log)} surgeries)")

    return tid_to_reid


def _validate_destructive(tid_to_reid, by_frame, start_frame, end_frame, debug=None):
    """Original destructive validate (fallback).
    [pipeline_validation.py]
    """
    count: dict = defaultdict(int)
    for fi, dets in by_frame.items():
        if fi < start_frame or fi > end_frame:
            continue
        for d in dets:
            rid = tid_to_reid.get(d['track_id'])
            if rid is not None:
                count[(rid, d['track_id'])] += 1

    collisions = 0; next_id = max(tid_to_reid.values(), default=0) + 1
    for fi, dets in by_frame.items():
        if fi < start_frame or fi > end_frame:
            continue
        seen: dict = {}
        for d in dets:
            tid = d['track_id']; rid = tid_to_reid.get(tid, tid)
            if rid in seen:
                existing = seen[rid]
                if count.get((rid, tid), 0) >= count.get((rid, existing), 0):
                    tid_to_reid[existing] = next_id
                    if debug:
                        debug.log_collision(fi, rid, tid, existing, next_id)
                    seen[rid] = tid; seen[next_id] = existing
                else:
                    tid_to_reid[tid] = next_id
                    if debug:
                        debug.log_collision(fi, rid, existing, tid, next_id)
                    seen[next_id] = tid
                next_id += 1; collisions += 1
            else:
                seen[rid] = tid
    msg = f"[validate] fixed {collisions} collisions" if collisions else "[validate] no collisions"
    print(msg)
    return tid_to_reid


# ══════════════════════════════════════════════════════════════════════════════
#  TIMELINE / OVERCROWDING CHECKS
# ══════════════════════════════════════════════════════════════════════════════

def check_timeline_conflicts(tracklets, tid_to_reid, debug=None) -> int:
    """[pipeline_validation.py]"""
    groups: dict = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        if tid in tracklets:
            groups[rid].append(tracklets[tid])
    n = 0
    for rid, tlist in groups.items():
        ivs = sorted([(t.start_frame, t.end_frame, t.track_id) for t in tlist
                      if t.start_frame is not None and t.end_frame is not None])
        for i in range(len(ivs)):
            for j in range(i+1, len(ivs)):
                s1, e1, t1 = ivs[i]; s2, e2, t2 = ivs[j]
                if s2 <= e1:
                    n += 1
                    if debug:
                        debug.log_timeline_conflict(rid, t1, t2, e1-s2+1)
    print(f"[timeline] {n} temporal conflict(s)")
    return n


def check_team_overcrowding(tracklets, tid_to_reid, by_frame,
                              start_frame, end_frame, fps, debug=None) -> int:
    """[pipeline_validation.py]"""
    W = _CFG.OVERCROWD_WINDOW_FRAMES; n_oc = 0
    frame_list = sorted(fi for fi in by_frame if start_frame <= fi <= end_frame)
    for idx in range(0, len(frame_list), W):
        window = frame_list[idx:idx+W]
        if not window:
            continue
        seen_a: Set[int] = set(); seen_b: Set[int] = set(); seen_r: Set[int] = set()
        for fi in window:
            for d in by_frame.get(fi, []):
                tid = d['track_id']; rid = tid_to_reid.get(tid, tid)
                t   = tracklets.get(tid)
                team = t.team if t else _UNKNOWN
                if team == _TEAM_A:    seen_a.add(rid)
                elif team == _TEAM_B:  seen_b.add(rid)
                elif team == _REFEREE: seen_r.add(rid)
        if debug:
            debug.log_team_balance(window[0], len(seen_a), len(seen_b), len(seen_r))
        if len(seen_a) > _CFG.MAX_PLAYERS_PER_TEAM or len(seen_b) > _CFG.MAX_PLAYERS_PER_TEAM:
            n_oc += 1
    print(f"[overcrowd] {n_oc} windows with >11 players/team")
    if debug:
        debug.summary['n_overcrowded_windows'] = n_oc
    return n_oc


# ══════════════════════════════════════════════════════════════════════════════
#  ROLE RE-CALIBRATION
# ══════════════════════════════════════════════════════════════════════════════

def recalibrate_roles(
    tracklets: dict,
    tid_to_reid: dict,
    fps: float,
    debug=None,
    jersey_hists: Optional[dict] = None,
    jersey_prototypes: Optional[dict] = None,
) -> tuple:
    """Post-clustering role reassignment (v12.1-fix-r2).

    CHANGE 2: added *jersey_hists* and *jersey_prototypes* parameters
    (both default None → old call sites keep working bit-for-bit).
    When both are supplied (post-conditioner call from player_reid_pipeline),
    compute_gk_confidence receives the color signal for GK candidate scoring.
    [pipeline_validation.py]
    """
    if not _CFG.ROLE_RECALIBRATE_ENABLED:
        return 0, 0, {}, {}

    print("[recalibrate] ── Role Re-Calibration (v12.1-fix-r2) ──────────────")

    groups: dict = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        if tid in tracklets:
            groups[rid].append(tracklets[tid])

    # Step 0: Referee clusters
    n_ref_promoted = 0
    referee_rids: Set[int] = set()
    for rid, tlist in groups.items():
        all_dets = [d for t in tlist for d in t.dets]
        n_all    = max(len(all_dets), 1)
        n_ref_pitch = sum(
            1 for d in all_dets
            if _team_from_pitch_team_label(d.get('pitch_team') or '') == _REFEREE
        )
        if n_ref_pitch / n_all >= 0.40:
            referee_rids.add(rid)
            for t in tlist:
                if t.role != 'referee':
                    t.role = 'referee'; t.team = _REFEREE
                    t.is_goalkeeper = False; t.gk_confidence = 0.0
                    n_ref_promoted += 1

    print(f"[recalibrate]   Referee clusters : {len(referee_rids)} "
          f"({n_ref_promoted} tracklets promoted/confirmed)")

    # Step 1: Per-cluster stats
    cluster_stats: dict = {}
    for rid, tlist in groups.items():
        if rid in referee_rids:
            continue
        pxs    = [t.median_pitch_x for t in tlist if t.median_pitch_x is not None]
        pys    = [t.median_pitch_y for t in tlist if t.median_pitch_y is not None]
        frames = ([t.start_frame for t in tlist if t.start_frame is not None]
                  + [t.end_frame for t in tlist if t.end_frame is not None])
        teams  = [t.team for t in tlist if t.team not in (_UNKNOWN, _REFEREE)]
        dur    = (max(frames) - min(frames)) if len(frames) >= 2 else 0
        n_deep    = sum(1 for px in pxs if abs(px) >= _CFG.GK_RECALIB_SPATIAL_THRESHOLD_M)
        deep_frac = n_deep / max(len(pxs), 1) if pxs else 0.0
        y_var     = float(np.var(pys)) if len(pys) >= 3 else 1e9
        median_px = float(np.median(pxs)) if pxs else None
        cluster_stats[rid] = {
            'n_tracklets':   len(tlist),
            'n_deep_pitch':  n_deep,
            'deep_frac':     deep_frac,
            'y_variance':    y_var,
            'span_frames':   dur,
            'median_px':     median_px,
            'median_py':     float(np.median(pys)) if pys else None,
            'dominant_team': Counter(teams).most_common(1)[0][0] if teams else _UNKNOWN,
        }

    # Step 2: GK candidate scoring
    team_gk_count: Dict[str, int] = defaultdict(int)
    n_gk_assigned = 0
    gk_confidences: Dict[int, float] = {}
    gk_color_scores: Dict[int, float] = {}   # CHANGE 2: track per-cluster color contribution
    gk_candidates  = []

    # Task 1: helper to compute mean sat bin index from torso_color_hist.
    # Layout: bins 0-23 = hue (24 bins over [0,180)), bins 24-31 = sat (8 bins
    # over [0,256)).  Mean sat bin index = weighted mean of bin indices 0-7.
    # Range [0, 8); outfield ~1.7-4.5, GK ~5.4-6.2.  Gate at GK_SAT_MIN=4.8.
    def _mean_sat_bin(hist: 'Optional[np.ndarray]') -> 'Optional[float]':
        if hist is None or len(hist) < 32:
            return None
        sat_bins = hist[24:32].astype(np.float64)
        s = float(sat_bins.sum())
        if s < 1e-6:
            return None
        return float(np.dot(np.arange(8, dtype=np.float64), sat_bins) / s)

    _sat_gate_enabled = getattr(_CFG, 'GK_SAT_GATE_ENABLED', True)
    _gk_sat_min       = getattr(_CFG, 'GK_SAT_MIN', 4.8)

    # ── Roaming-keeper band+torso escape hatch ────────────────────────────────
    # A sweeper-keeper can sit at |median_px| in [GK_GK_BAND_X_M, GK_DEEP_X_M)
    # (e.g. 34-40 m) with only MODERATE torso saturation, so the saturation gate
    # and the >=42 m goal-zone gate both miss him.  His torso HUE/COLOR is still
    # distinct from both outfield kits.  When a band cluster's representative
    # torso histogram correlates <= GK_TORSO_GK_MAX_OUTFIELD_CORR with the nearest
    # OUTFIELD team torso prototype, we treat it as GK-distinct, bypass the
    # saturation gate, and allow it into the candidate pool.  Outfielders who roam
    # to 35-39 m score HIGH outfield correlation and are NOT promoted.
    _gk_band_x_m       = getattr(_CFG, 'GK_GK_BAND_X_M', 34.0)
    _gk_deep_x_m       = getattr(_CFG, 'GK_DEEP_X_M', 40.0)
    _gk_torso_max_corr = getattr(_CFG, 'GK_TORSO_GK_MAX_OUTFIELD_CORR', 0.60)

    # Build per-team OUTFIELD torso prototypes (L1-norm centroid of torso_color_hist
    # over non-GK, known-team tracklets).  Keepers are excluded so their kit colour
    # does not contaminate the outfield reference.
    _outfield_torso_acc: Dict[str, list] = defaultdict(list)
    for _t in tracklets.values():
        _th = getattr(_t, 'torso_color_hist', None)
        if (_th is not None and len(_th) >= 32
                and _t.team in (_TEAM_A, _TEAM_B)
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
        try:
            import cv2 as _cv2
        except Exception:
            return None
        h = np.asarray(hist, dtype=np.float32)
        best = None
        for _proto in _outfield_torso_protos.values():
            try:
                c = float(_cv2.compareHist(h, _proto.astype(np.float32),
                                           _cv2.HISTCMP_CORREL))
            except Exception:
                continue
            best = c if best is None else max(best, c)
        return best

    def _is_torso_gk_distinct(rid_: int) -> 'Tuple[bool, Optional[float]]':
        """True when the cluster's representative torso hist is GK-distinct
        (max correlation to any outfield proto <= GK_TORSO_GK_MAX_OUTFIELD_CORR).
        Returns (is_distinct, corr_value)."""
        for _t in groups.get(rid_, []):
            _corr = _torso_corr_to_outfield(getattr(_t, 'torso_color_hist', None))
            if _corr is not None:
                return (_corr <= _gk_torso_max_corr, _corr)
        return (False, None)   # no torso evidence -> cannot confirm band keeper

    for rid, stats in cluster_stats.items():
        team = stats['dominant_team']
        if team not in (_TEAM_A, _TEAM_B):
            continue
        if stats['n_tracklets'] < 2:
            continue

        # ── Change 4a: per-cluster cls_name goalkeeper fraction ───────────────
        cls_enabled  = getattr(_CFG, 'GK_CLS_NAME_ENABLED', True)
        cls_min_cnt  = getattr(_CFG, 'GK_CLS_NAME_MIN_COUNT', 5)
        cls_min_frac = getattr(_CFG, 'GK_CLS_NAME_MIN_FRACTION', 0.20)

        cluster_tids_all = [tid for tid, r in tid_to_reid.items()
                            if r == rid and tid in tracklets]
        _cls_gk_count = sum(
            1 for tid in cluster_tids_all
            for d in tracklets[tid].dets
            if (d.get('cls_name') or '').lower().strip() == 'goalkeeper'
        )
        _cls_total = sum(len(tracklets[tid].dets) for tid in cluster_tids_all)
        _cls_frac  = _cls_gk_count / max(_cls_total, 1)

        _cls_confirmed = (cls_enabled
                          and _cls_gk_count >= cls_min_cnt
                          and _cls_frac >= cls_min_frac)

        # Roaming-keeper band path: |median_px| in [band, deep) AND torso GK-distinct.
        _median_px_g = stats.get('median_px')
        _abs_px_g    = abs(_median_px_g) if _median_px_g is not None else 0.0
        _band_distinct, _band_corr = (
            _is_torso_gk_distinct(rid)
            if (_median_px_g is not None
                and _gk_band_x_m <= _abs_px_g < _gk_deep_x_m)
            else (False, None))
        _band_path = _band_distinct

        # ── Change 4b: cls-confirmed GK bypasses deep/sat/band gates ─────────
        if _cls_confirmed:
            # Override gk_score to at least the admission threshold.
            gk_score = max(
                gk_score if 'gk_score' in dir() else 0.0,
                float(getattr(_CFG, 'GK_MULTI_CONFIDENCE_THRESHOLD', 0.50))
            )
            in_goal_zone = True   # cls evidence replaces spatial gate
            median_px = cluster_stats.get(rid, {}).get('median_px')
            gk_candidates.append((gk_score, rid, team))
            print(f"[gk] eligible={rid} (cls_name gate) "
                  f"frac={_cls_frac:.2f} n={_cls_gk_count} "
                  f"px={median_px if median_px is not None else 'N/A'} "
                  f"team={team}")
            # Skip the rest of the heuristic scoring for this cluster.
            gk_confidences[rid]  = gk_score
            gk_color_scores[rid] = 0.0
            continue

        # Task 1: saturation hard gate -- applied before scoring.
        # Bypassed entirely for a confirmed roaming-keeper band candidate, whose
        # torso COLOUR (not saturation) is the discriminator.
        if _sat_gate_enabled and not _band_path:
            _sat_val = None
            for _t in groups[rid]:
                _sv = _mean_sat_bin(getattr(_t, 'torso_color_hist', None))
                if _sv is not None:
                    _sat_val = _sv
                    break
            if _sat_val is not None and _sat_val < _gk_sat_min:
                # Histogram present but below threshold -- outfield player, reject.
                gk_confidences[rid] = 0.0
                gk_color_scores[rid] = 0.0
                continue   # fails saturation gate -- cannot be GK
            if _sat_val is None:
                # No member tracklet has a torso_color_hist (or sat sum ~0).
                # Allow the cluster through ONLY if it is both deeply positioned
                # AND persistent enough to be a genuine GK -- this prevents a
                # histogram-less outfielder from becoming the sole keeper.
                _deep_frac_val   = stats.get('deep_frac', 0.0)
                _span_val        = stats.get('span_frames', 0)
                _min_persistence = getattr(_CFG, 'GK_MIN_PERSISTENCE_FRAMES', 150)
                _none_ok = (
                    _deep_frac_val >= 0.80
                    and _span_val  >= _min_persistence
                )
                if not _none_ok:
                    gk_confidences[rid] = 0.0
                    gk_color_scores[rid] = 0.0
                    continue   # no histogram and not strongly deep+persistent

        deep_score = stats['deep_frac']
        var_score  = max(0.0, 1.0 - stats['y_variance'] /
                         max(_CFG.GK_MAX_LATERAL_VARIANCE_M ** 2, 1.0))
        pers_score = min(1.0, stats['span_frames'] /
                         max(_CFG.GK_MIN_PERSISTENCE_FRAMES, 1))

        # CHANGE 2: per-tracklet color-dissimilarity contribution.
        # Call compute_gk_confidence for each tracklet in this cluster so
        # that the color signal (jersey_hists + jersey_prototypes) is factored
        # in.  We take the mean gk_confidence across the cluster's tracklets
        # as the cluster-level GK score, then blend with the existing
        # spatial/variance/persistence stats.  When jersey_hists is None
        # (no conditioner run, or resume path), _gk_color_dissimilarity_score
        # returns 0.0 and all weights collapse back to the pre-CHANGE-2
        # values via the Config scaling -- behaviour is identical to before.
        from pipeline_tracklet import compute_gk_confidence as _cgk, _gk_color_dissimilarity_score as _gcds
        cluster_tids = [t for t in groups[rid]]
        mean_color_score = 0.0
        if cluster_tids and jersey_hists is not None:
            per_tracklet_confs = [
                _cgk(t, jersey_hists=jersey_hists,
                     jersey_prototypes=jersey_prototypes)
                for t in cluster_tids
            ]
            # Also compute raw color_score separately for the debug CSV
            color_scores_per_t = [
                _gcds(t.track_id, jersey_hists, jersey_prototypes,
                      _CFG.GK_COLOR_DISSIMILARITY_THRESHOLD)
                for t in cluster_tids
            ]
            mean_color_score = float(np.mean(color_scores_per_t))
            tracklet_mean_conf = float(np.mean(per_tracklet_confs))
            # Blend cluster-level spatial stats (0.85) + per-tracklet conf (0.15)
            # The per-tracklet conf already contains the color signal.
            gk_score = (0.85 * (0.45 * deep_score + 0.20 * var_score
                                + 0.20 * pers_score + 0.15 * 0.5)
                        + 0.15 * tracklet_mean_conf)
        else:
            gk_score = (0.45 * deep_score + 0.20 * var_score
                        + 0.20 * pers_score + 0.15 * 0.5)

        # Roaming-keeper band path: deep_frac is computed at the 42 m goal-zone
        # threshold, so a keeper whose median sits at 34-40 m scores low on the
        # position term even though torso colour confirms the GK.  Floor the score
        # at the admission threshold so a torso-confirmed band keeper is not
        # filtered out by the spatial-only score.  Genuine deep keepers (>=42 m)
        # still score higher and win the per-team cap competition.
        if _band_path:
            gk_score = max(gk_score, float(_CFG.GK_MULTI_CONFIDENCE_THRESHOLD))

        gk_confidences[rid] = gk_score
        gk_color_scores[rid] = mean_color_score   # 0.0 when no jersey data
        median_px    = stats.get('median_px')
        # A confirmed roaming-keeper band candidate satisfies the goal-zone
        # requirement via its torso colour evidence rather than the >=42 m gate.
        in_goal_zone = (median_px is not None
                        and abs(median_px) >= _CFG.GK_RECALIB_SPATIAL_THRESHOLD_M
                        ) or _band_path
        if gk_score >= _CFG.GK_MULTI_CONFIDENCE_THRESHOLD and in_goal_zone:
            gk_candidates.append((gk_score, rid, team))
            if _band_path:
                print(f"[gk] eligible={rid} (band+torso gate) "
                      f"score={gk_score:.3f} px={median_px:.1f} team={team} "
                      f"corr={_band_corr:.3f}")
            else:
                print(f"[gk] eligible={rid} (deep+sat gate) "
                      f"score={gk_score:.3f} px={median_px:.1f} team={team}")

    # ── Change 4d: GK identity consolidation ─────────────────────────────────
    # Group GK-eligible reids by goal SIDE (sign of median_px).
    # Within each side, elect the canonical reid (highest persistence).
    # MERGE every other same-side GK reid into the canonical one by remapping
    # tid_to_reid[tid] = canonical_rid for all member tids.
    # ── FIX (Task B): no GK demotion to outfield ──
    # Overlapping surplus same-side GKs are merged into the canonical one
    # (safe because there is only one GK per team on the pitch — overlapping
    # same-side GK tracklets are double-detections or the same player).
    # Cross-team same-side GKs are kept separate (rare, e.g. set pieces).
    # Post-merge invariant: MAX_GK_PER_TEAM = 1 keeper identity per team.

    _max_gk = getattr(_CFG, 'MAX_GK_PER_TEAM', 1)

    def _gk_tiebreak_score(rid_: int) -> float:
        """persistence (frames) * normalised mean sat bin -> higher is better."""
        _stats  = cluster_stats.get(rid_, {})
        _span   = float(_stats.get('span_frames', 0))
        _sat_v  = None
        for _tt in groups.get(rid_, []):
            _sv = _mean_sat_bin(getattr(_tt, 'torso_color_hist', None))
            if _sv is not None:
                _sat_v = _sv
                break
        _sat_n = (_sat_v / 8.0) if _sat_v is not None else 0.5
        return _span * _sat_n

    # Determine whether each candidate is cls-confirmed
    def _is_cls_confirmed(rid_: int) -> bool:
        cls_enabled_  = getattr(_CFG, 'GK_CLS_NAME_ENABLED', True)
        cls_min_cnt_  = getattr(_CFG, 'GK_CLS_NAME_MIN_COUNT', 5)
        cls_min_frac_ = getattr(_CFG, 'GK_CLS_NAME_MIN_FRACTION', 0.20)
        if not cls_enabled_:
            return False
        tids_ = [tid for tid, r in tid_to_reid.items()
                 if r == rid_ and tid in tracklets]
        cnt_ = sum(1 for tid in tids_
                   for d in tracklets[tid].dets
                   if (d.get('cls_name') or '').lower().strip() == 'goalkeeper')
        tot_ = sum(len(tracklets[tid].dets) for tid in tids_)
        return cnt_ >= cls_min_cnt_ and (cnt_ / max(tot_, 1)) >= cls_min_frac_

    # Group by side: negative px = left goal, positive px = right goal
    side_cands: Dict[str, List] = defaultdict(list)   # 'left' | 'right' -> [(score, rid, team)]
    for gk_score, rid, team in gk_candidates:
        mpx = cluster_stats.get(rid, {}).get('median_px')
        if mpx is None:
            side = 'left'   # fallback; will be resolved by team lock later
        else:
            side = 'left' if mpx < 0 else 'right'
        side_cands[side].append((gk_score, rid, team))

    assigned_gk_rids: Set[int] = set()
    gk_candidates_filtered = []

    for side, clist in side_cands.items():
        # Sort by tiebreak score descending; canonical = first
        clist_sorted = sorted(clist, key=lambda x: _gk_tiebreak_score(x[1]), reverse=True)

        # Elect canonical (up to _max_gk per side, which is 1)
        canonical_score, canonical_rid, canonical_team = clist_sorted[0]
        gk_candidates_filtered.append((canonical_score, canonical_rid, canonical_team))
        assigned_gk_rids.add(canonical_rid)

        # Merge all other same-side GK reids into the canonical one
        for _, other_rid, other_team in clist_sorted[1:]:
            # ── FIX (Task B): overlapping same-side GKs are always merged
            # (same player), never demoted to outfield.  Cross-team same-side
            # GKs are kept separate (two different keepers, e.g. during set
            # pieces).
            if other_team not in (None, _UNKNOWN, _REFEREE) and other_team != canonical_team:
                print(f"[gk] keep-separate rid={other_rid} (opposite team on "
                      f"same side={side}, cannot merge)")
                gk_candidates_filtered.append((gk_score, other_rid, other_team))
                assigned_gk_rids.add(other_rid)
                continue

            # Merge: remap other_rid -> canonical_rid
            canonical_tids = [tid for tid, r in tid_to_reid.items()
                              if r == canonical_rid and tid in tracklets]
            other_tids     = [tid for tid, r in tid_to_reid.items()
                              if r == other_rid and tid in tracklets]
            for tid in other_tids:
                tid_to_reid[tid] = canonical_rid
            print(f"[gk] merge rid={other_rid} -> rid={canonical_rid} "
                  f"(side={side})")
            # Update groups so downstream sees the merged cluster
            if canonical_rid in groups and other_rid in groups:
                groups[canonical_rid] = groups[canonical_rid] + groups[other_rid]
                groups.pop(other_rid, None)

    # Replace gk_candidates with the filtered+merged list for downstream use
    gk_candidates = gk_candidates_filtered

    n_gk_assigned = len(assigned_gk_rids)
    for team_ in (_TEAM_A, _TEAM_B):
        team_gk_count[team_] = sum(
            1 for _, rid_, team__ in gk_candidates_filtered if team__ == team_
        )

    for rid in assigned_gk_rids:
        for t in groups[rid]:
            t.role = 'goalkeeper'; t.is_goalkeeper = True

    n_demoted = 0
    for tid, t in tracklets.items():
        rid = tid_to_reid.get(tid)
        if t.is_goalkeeper and rid not in assigned_gk_rids:
            t.is_goalkeeper = False
            if t.role == 'goalkeeper':
                t.role = 'player'
            n_demoted += 1

    # Task 3: lock each GK cluster's team to its defensive side.
    # Runs here (Stage 7, recalibrate_roles), BEFORE Stage 9 squad assignment.
    # A team that attacks right defends the negative-x (left) half.
    # Auto-detect team_attacks_right from outfield cluster median_pitch_x when
    # CFG.TEAM_A_ATTACKS_RIGHT is None.
    if getattr(_CFG, 'GK_SIDE_TEAM_LOCK_ENABLED', True):
        tar = getattr(_CFG, 'TEAM_A_ATTACKS_RIGHT', None)
        if tar is None:
            # ── Change 4c: derive team_attacks_right from cls-confirmed GK sides
            # The team whose GK sits at negative median_px defends the left goal
            # (attacks right).  This is stable across runs; the outfield-median
            # method flips near zero and is kept only as a last-resort fallback.
            _gk_side_info = {}   # team -> median_px of their cls-confirmed GK
            for _r in assigned_gk_rids:
                _st  = cluster_stats.get(_r, {})
                _mpx = _st.get('median_px')
                _tm  = _st.get('dominant_team')
                if _mpx is not None and _tm in (_TEAM_A, _TEAM_B):
                    _gk_side_info[_tm] = _mpx

            if _TEAM_A in _gk_side_info:
                tar = _gk_side_info[_TEAM_A] < 0.0
                print(f"[gk] team_attacks_right from GK side: "
                      f"team_a GK px={_gk_side_info[_TEAM_A]:.1f} -> "
                      f"team_a_attacks_right={tar}")
            elif _TEAM_B in _gk_side_info:
                # Infer from team_b's GK position
                tar = _gk_side_info[_TEAM_B] > 0.0
                print(f"[gk] team_attacks_right from GK side (team_b): "
                      f"team_b GK px={_gk_side_info[_TEAM_B]:.1f} -> "
                      f"team_a_attacks_right={tar}")
            else:
                # Last-resort fallback: outfield median (original logic)
                _a_pxs = [cluster_stats[r]['median_px']
                          for r in cluster_stats
                          if (cluster_stats[r]['dominant_team'] == _TEAM_A
                              and r not in assigned_gk_rids
                              and cluster_stats[r]['median_px'] is not None)]
                if _a_pxs:
                    tar = float(np.median(_a_pxs)) < 0.0
                    print(f"[gk] team_attacks_right auto-detected (outfield fallback): "
                          f"team_a_median_px={np.median(_a_pxs):.1f} -> "
                          f"team_a_attacks_right={tar}")
                else:
                    tar = True   # hard default

        left_team  = _TEAM_A if tar else _TEAM_B
        right_team = _TEAM_B if tar else _TEAM_A

        for rid in assigned_gk_rids:
            stats = cluster_stats.get(rid, {})
            mpx   = stats.get('median_px')
            if mpx is None:
                continue
            locked_team = left_team if mpx < 0 else right_team
            member_tids = [tid for tid, r in tid_to_reid.items()
                           if r == rid and tid in tracklets]
            for tid in member_tids:
                t = tracklets[tid]
                t.team          = locked_team
                t.role          = 'goalkeeper'
                t.is_goalkeeper = True
                try:
                    t.frozen_team = locked_team
                    t.frozen_role = 'goalkeeper'
                except AttributeError:
                    pass
            print(f"[gk] team={locked_team} side-locked "
                  f"rid={rid} px={mpx:.1f} "
                  f"({len(member_tids)} tracklets)")

    print(f"[recalibrate] GK assigned : {n_gk_assigned} (cap={_max_gk}/team)")
    print(f"[recalibrate]   GK demoted  : {n_demoted} tracklets")

    role_entropies: Dict[int, float] = {}
    for rid, tlist in groups.items():
        roles = [t.role for t in tlist]
        rc    = Counter(roles)
        total = sum(rc.values())
        ent   = (-sum((c / total) * math.log2(c / total) for c in rc.values())
                 if total > 1 else 0.0)
        role_entropies[rid] = ent

    if debug:
        rows = []
        for rid, conf in sorted(gk_confidences.items(), key=lambda x: -x[1]):
            stats = cluster_stats.get(rid, {})
            mpx   = stats.get('median_px')
            rows.append({
                'reid_id':        rid,
                'gk_confidence':  round(conf, 4),
                'color_score':    round(gk_color_scores.get(rid, 0.0), 4),  # CHANGE 2
                'assigned_gk':    int(rid in assigned_gk_rids),
                'in_goal_zone':   int(mpx is not None
                                      and abs(mpx) >= _CFG.GK_RECALIB_SPATIAL_THRESHOLD_M),
                'n_tracklets':    stats.get('n_tracklets', 0),
                'deep_frac':      round(stats.get('deep_frac', 0), 3),
                'y_variance':     round(stats.get('y_variance', 2), 2),
                'span_frames':    stats.get('span_frames', 0),
                'dominant_team':  stats.get('dominant_team', ''),
                'median_pitch_x': round(mpx, 2) if mpx is not None else '',
            })
        _write_csv(debug.debug_dir / 'gk_confidence.csv', rows)
        print(f"[recalibrate]   gk_confidence.csv ({len(rows)} clusters)")
        ent_rows = [{'reid_id': rid, 'role_entropy': round(e, 4)}
                    for rid, e in role_entropies.items()]
        ent_rows.sort(key=lambda r: -r['role_entropy'])
        _write_csv(debug.debug_dir / 'role_entropy.csv', ent_rows)
        print(f"[recalibrate]   role_entropy.csv ({len(ent_rows)} clusters)")

    return n_gk_assigned, n_demoted, gk_confidences, role_entropies
