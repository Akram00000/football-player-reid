"""
pipeline_export_utils.py — Output serialization and export routines
===================================================================

Writes pipeline results to disk in various formats (CSV, JSONL, JSON).
All functions accept data as arguments and have no side effects on
pipeline state.

Exports
-------
- ``write_csv``              — generic CSV writer (pure utility)
- ``export_jsonl``           — per-frame re-id JSONL
- ``export_shared_reid_groups`` — multi-tracklet re-id group CSV
- ``export_body_part_samples``  — per-body-part debug crop images
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
#  Low-level CSV helper
# ══════════════════════════════════════════════════════════════════════════════

def write_csv(path: Path, rows: list):
    """Write a list of homogeneous dicts to a CSV file.

    If ``rows`` is empty, writes an empty file.  The header is taken from
    the keys of the first row.  Values containing commas, double-quotes, or
    newlines are quoted.
    """
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    header = list(rows[0].keys())

    def _csv_val(v):
        s = str(v)
        if ',' in s or '"' in s or '\n' in s:
            s = '"' + s.replace('"', '""') + '"'
        return s

    with open(path, 'w', encoding='utf-8') as f:
        f.write(','.join(header) + '\n')
        for row in rows:
            f.write(','.join(_csv_val(row.get(k, '')) for k in header) + '\n')


# ══════════════════════════════════════════════════════════════════════════════
#  JSONL export
# ══════════════════════════════════════════════════════════════════════════════

def export_jsonl(
    by_frame: dict,
    tid_to_reid: dict,
    tracklets: dict,
    out_path,
    start_frame: int,
    end_frame: int,
    unknown_label: str = 'unknown',
    smoothed_labels: Optional[dict] = None,
    assignments: Optional[dict] = None,
):
    """Write one JSONL line per detection with re-id and assignment metadata.

    Parameters
    ----------
    by_frame : dict
        frame_index → list of detection dicts.
    tid_to_reid : dict
        track_id → reid_id mapping.
    tracklets : dict
        track_id → Tracklet mapping.
    out_path : str or Path
        Output file path.
    start_frame, end_frame : int
        Frame range to export.
    unknown_label : str
        Label used for unknown teams.
    smoothed_labels : dict, optional
        (frame, track_id) → (reid_id, team) from temporal smoothing.
    assignments : dict, optional
        reid_id → assignment info dict.
    """
    with open(out_path, 'w', encoding='utf-8') as f:
        for fi in range(start_frame, end_frame + 1):
            for d in by_frame.get(fi, []):
                d_out = dict(d)
                tid = d['track_id']
                if smoothed_labels:
                    sm = smoothed_labels.get((fi, tid))
                    d_out['reid_id'] = sm[0] if sm else tid_to_reid.get(tid, tid)
                    d_out['team'] = sm[1] if sm else unknown_label
                else:
                    d_out['reid_id'] = tid_to_reid.get(tid, tid)
                rid = d_out['reid_id']
                t = tracklets.get(tid)
                if t:
                    d_out.setdefault('team', t.team)
                    d_out['role'] = t.role
                if assignments and rid in assignments:
                    a = assignments[rid]
                    d_out.update({
                        'player_name': a['name'],
                        'player_jersey': a.get('jersey'),
                        'player_position': a.get('position'),
                        'assign_conf': a.get('confidence'),
                        'assign_justification': a.get('justification', ''),
                    })
                f.write(json.dumps(d_out) + '\n')
    print(f"[export] JSONL → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  Shared re-id groups CSV
# ══════════════════════════════════════════════════════════════════════════════

def export_shared_reid_groups(
    tracklets: dict,
    tid_to_reid: dict,
    out_path,
    fps: float,
    pitch_zone_fn: Optional[Callable] = None,
    assignments: Optional[dict] = None,
):
    """Write one CSV row per (reid_id, track_id) pair for reid_ids that
    contain >= 2 tracklets (genuinely re-linked fragments).

    Parameters
    ----------
    tracklets : dict
        track_id → Tracklet.
    tid_to_reid : dict
        track_id → reid_id.
    out_path : str or Path
        Output CSV path.
    fps : float
        Frames per second (for duration calculation).
    pitch_zone_fn : callable, optional
        Function with signature ``(pitch_x, pitch_y, cx, cy) -> str``.
        If None, ``'unknown'`` is used.
    assignments : dict, optional
        reid_id → assignment info dict.
    """
    groups: dict = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        if tid in tracklets:
            groups[rid].append(tracklets[tid])

    rows = []
    for rid, tlist in sorted(groups.items()):
        if len(tlist) < 2:
            continue
        asgn = (assignments or {}).get(rid, {})
        for t in sorted(tlist, key=lambda x: x.start_frame or 0):
            dur_f = ((t.end_frame - t.start_frame + 1)
                     if t.start_frame is not None and t.end_frame is not None
                     else 0)
            zone = 'unknown'
            if pitch_zone_fn is not None:
                zone = pitch_zone_fn(t.median_pitch_x, t.median_pitch_y,
                                     t.median_cx, t.median_cy)
            rows.append({
                'reid_id':            rid,
                'n_members':          len(tlist),
                'track_id':           t.track_id,
                'start_frame':        t.start_frame,
                'end_frame':          t.end_frame,
                'dur_frames':         dur_f,
                'dur_sec':            round(dur_f / max(fps, 1.0), 2),
                'team':               t.team,
                'role':               t.role,
                'is_gk':              int(t.is_goalkeeper),
                'gk_conf':            round(t.gk_confidence, 4),
                'median_pitch_x':     round(t.median_pitch_x, 2) if t.median_pitch_x is not None else '',
                'median_pitch_y':     round(t.median_pitch_y, 2) if t.median_pitch_y is not None else '',
                'pitch_zone':         zone,
                'n_dets':             len(t.dets),
                'intra_split_reason': t.intra_split_reason,
                'zoom_events':        t.n_zoom_events,
                'assigned_name':      asgn.get('name', ''),
                'assigned_jersey':    asgn.get('jersey', ''),
                'assigned_position':  asgn.get('position', ''),
                'assign_conf':        asgn.get('confidence', ''),
            })

    write_csv(Path(out_path), rows)
    n_groups = len({r['reid_id'] for r in rows})
    print(f"[export] shared_reid_groups.csv → {out_path}  "
          f"({n_groups} groups, {len(rows)} rows)")


# ══════════════════════════════════════════════════════════════════════════════
#  Reid timeline report  (Workstream D)
# ══════════════════════════════════════════════════════════════════════════════

def export_reid_timeline_report(
    tracklets: dict,
    tid_to_reid: dict,
    by_frame: dict,
    start_frame: int,
    end_frame: int,
    fps: float,
    out_path,
    window_frames: int = 300,
    merge_edge_map: Optional[dict] = None,
    longgap_pairs: Optional[list] = None,
    assignments: Optional[dict] = None,
    pitch_zone_fn: Optional[Callable] = None,
):
    """Write reid_timeline_report.csv — one row per (reid_id, time_window).

    Columns
    -------
    reid_id, window_start_frame, window_end_frame,
    active_tracklet_ids,         — comma-separated tids with dets in this window
    team, role, is_goalkeeper,   — as of this window (majority vote)
    median_pitch_x, median_pitch_y, pitch_zone,
    merge_event,                 — description if a merge involving this reid
                                   occurred at or near this window
    team_assignment_reason,      — brief string from tracklet vote data
    squad_assignment             — player name + confidence if assigned

    Notes
    -----
    - The report is built post-hoc from in-memory structures; it runs AFTER
      squad assignment so squad_assignment is always populated.
    - merge_edge_map covers graph_matching merges; longgap_pairs covers longgap.
    - Window size defaults to OVERCROWD_WINDOW_FRAMES (300) which is the same
      granularity used for overcrowding checks.
    [pipeline_export_utils.py]
    """
    import math as _math

    # Build reid → list of tracklets
    reid_to_tracklets: Dict[int, list] = defaultdict(list)
    for tid, rid in tid_to_reid.items():
        if tid in tracklets:
            reid_to_tracklets[rid].append(tracklets[tid])

    # Build tracklet → tid set for merges
    # merge_edge_map: (tid_a, tid_b) → {merge_conf, emb_sim, gap_frames, ...}
    # longgap_pairs: list of {rid_keep, rid_drop, gap_frames, emb_sim, zone_sim, team_match}
    tid_to_rid = dict(tid_to_reid)

    def _merge_events_for_rid(rid: int, w_start: int, w_end: int) -> str:
        """Collect merge events touching this reid_id in/near this window."""
        events = []
        if merge_edge_map:
            for (ta, tb), info in merge_edge_map.items():
                ra = tid_to_rid.get(ta); rb = tid_to_rid.get(tb)
                if rid not in (ra, rb):
                    continue
                gap = info.get('gap_frames', 0)
                # The merge occurred at gap between ta.end and tb.start — proxy
                ta_t = tracklets.get(ta); tb_t = tracklets.get(tb)
                merge_frame = None
                if ta_t and tb_t and ta_t.end_frame and tb_t.start_frame:
                    merge_frame = (ta_t.end_frame + tb_t.start_frame) // 2
                if merge_frame is None or (w_start <= merge_frame <= w_end):
                    events.append(
                        f"graph_matching: tids=({ta},{tb}) "
                        f"emb_sim={info.get('emb_sim',0):.3f} "
                        f"mc={info.get('merge_conf',0):.3f} "
                        f"risk={info.get('merge_risk',0):.3f}({info.get('risk_reason','')})")
        if longgap_pairs:
            for lp in longgap_pairs:
                rk = lp.get('rid_keep'); rd = lp.get('rid_drop')
                if rid not in (rk, rd):
                    continue
                events.append(
                    f"longgap: rid_keep={rk} rid_drop={rd} "
                    f"gap={lp.get('gap_frames',0)}f "
                    f"emb_sim={lp.get('emb_sim',0):.3f} "
                    f"zone_sim={lp.get('zone_sim',0):.3f} "
                    f"team_match={lp.get('team_match',0):.2f}")
        return ' | '.join(events)

    def _team_assignment_reason(tlist: list) -> str:
        """Brief human-readable reason for the team assignment."""
        reasons = []
        for t in tlist:
            from pipeline_tracklet import _pitch_team_vote_counts as _ptvc
            votes = _ptvc(t)
            total = sum(votes.values())
            if total:
                dom = max(votes, key=votes.get)
                reasons.append(f"pitch_team_vote: {votes.get(dom, 0)}/{total}({dom})")
            if getattr(t, 'team_zoom_locked', False):
                reasons.append(f"zoom_handoff_locked(tid={t.track_id})")
        return '; '.join(dict.fromkeys(reasons))  # dedup preserving order

    rows = []
    all_frames = sorted(fi for fi in by_frame if start_frame <= fi <= end_frame)
    if not all_frames:
        write_csv(Path(out_path), [])
        print(f"[export] reid_timeline_report: no frames in range → empty")
        return

    for w_start_idx in range(0, len(all_frames), window_frames):
        window = all_frames[w_start_idx:w_start_idx + window_frames]
        if not window:
            continue
        w_s, w_e = window[0], window[-1]

        # Which rids have detections in this window?
        rid_in_window: Dict[int, list] = defaultdict(list)  # rid → list of tids seen
        pitch_xs: Dict[int, list] = defaultdict(list)
        pitch_ys: Dict[int, list] = defaultdict(list)
        teams_w:  Dict[int, list] = defaultdict(list)
        roles_w:  Dict[int, list] = defaultdict(list)
        is_gk_w:  Dict[int, list] = defaultdict(list)

        for fi in window:
            for d in by_frame.get(fi, []):
                tid = d['track_id']
                rid = tid_to_rid.get(tid, tid)
                rid_in_window[rid].append(tid)
                t = tracklets.get(tid)
                if t:
                    teams_w[rid].append(t.team)
                    roles_w[rid].append(t.role)
                    is_gk_w[rid].append(int(t.is_goalkeeper))
                px = d.get('pitch_x')
                py = d.get('pitch_y')
                try:
                    if px is not None: pitch_xs[rid].append(float(px))
                    if py is not None: pitch_ys[rid].append(float(py))
                except (TypeError, ValueError):
                    pass

        for rid, tids_seen in rid_in_window.items():
            unique_tids = list(dict.fromkeys(tids_seen))  # ordered unique
            tlist_w = [tracklets[tid] for tid in unique_tids if tid in tracklets]

            # Majority-vote team/role/is_gk
            team_w  = Counter(teams_w[rid]).most_common(1)[0][0] if teams_w[rid] else 'unknown'
            role_w  = Counter(roles_w[rid]).most_common(1)[0][0] if roles_w[rid] else 'player'
            is_gk_w_val = int(round(sum(is_gk_w[rid]) / max(len(is_gk_w[rid]), 1)))

            mpx = round(float(np.median(pitch_xs[rid])), 2) if pitch_xs[rid] else ''
            mpy = round(float(np.median(pitch_ys[rid])), 2) if pitch_ys[rid] else ''
            zone = ''
            if pitch_zone_fn and mpx != '' and mpy != '':
                zone = pitch_zone_fn(mpx, mpy)

            merge_ev = _merge_events_for_rid(rid, w_s, w_e)
            team_rsn = _team_assignment_reason(tlist_w)

            asgn_str = ''
            if assignments and rid in assignments:
                a = assignments[rid]
                if a.get('confidence', 'unassigned') != 'unassigned':
                    asgn_str = (f"{a.get('name','')} #{a.get('jersey','')} "
                                f"pos={a.get('position','')} "
                                f"conf={a.get('confidence','')}")

            rows.append({
                'reid_id':               rid,
                'window_start_frame':    w_s,
                'window_end_frame':      w_e,
                'active_tracklet_ids':   ','.join(str(t) for t in unique_tids),
                'team':                  team_w,
                'role':                  role_w,
                'is_goalkeeper':         is_gk_w_val,
                'median_pitch_x':        mpx,
                'median_pitch_y':        mpy,
                'pitch_zone':            zone,
                'merge_event':           merge_ev,
                'team_assignment_reason': team_rsn,
                'squad_assignment':      asgn_str.strip(),
            })

    rows.sort(key=lambda r: (r['reid_id'], r['window_start_frame']))
    write_csv(Path(out_path), rows)
    print(f"[export] reid_timeline_report.csv → {out_path} "
          f"({len(set(r['reid_id'] for r in rows))} reid_ids, {len(rows)} rows)")


def _imwrite(path: Path, img: np.ndarray) -> bool:
    """cv2.imwrite wrapper that converts Path to a forward-slash string.

    cv2.imwrite uses a C library that can silently fail on Windows when
    the path contains backslashes (even though Python's Path uses them as
    the native separator on Windows).  Converting to a forward-slash string
    avoids this.

    Returns True if the write succeeded, False otherwise.
    """
    path_str = str(path).replace('\\', '/')
    ok = cv2.imwrite(path_str, img)
    if not ok:
        print(f"[warn] cv2.imwrite FAILED: {path_str}")
    return ok


def export_body_part_samples(
    cap: cv2.VideoCapture,
    by_frame: dict,
    tracklets: dict,
    tid_to_reid: dict,
    debug_dir: Path,
    body_part_zones: dict,
    body_feat_dim: int,
    extract_body_part_crops_fn: Callable,
    max_pairs: int = 6,
    sample_size: int = 128,
):
    """Export per-body-part crops with matched vs non-matched examples.

    For each reid group that contains >=2 tracklets, picks the two largest
    crops and saves per-zone images:
      - <rid>_<tid>_<zone>_raw.jpg     — unmasked zone crop
      - <rid>_<tid>_<zone>_compare.jpg — raw | grey-sep | masked side-by-side

    Also writes body_feat_metrics.csv with columns including:
      raw_pixel_count, masked_pixel_count, pct_masked
    so you can see numerically how much of each zone the mask removes.

    Session 2 (Fix A): also writes empirical HSV stats split by what the
    current grass mask classifies as grass vs foreground, computed on the
    RAW crop using the same _GRASS_HSV_LO/_GRASS_HSV_HI range as
    _apply_foreground_mask:
      grass_mean_h/s/v, grass_std_h/s/v   — stats over masked-out pixels
      fg_mean_h/s/v, fg_std_h/s/v         — stats over kept pixels
    Use these to check whether grass and foreground (incl. skin) hue/sat
    distributions overlap in this video's actual colour space.

    Parameters
    ----------
    cap : cv2.VideoCapture
        OpenCV video capture (must be open).
    by_frame : dict
        frame_index → list of detection dicts.
    tracklets : dict
        track_id → Tracklet.
    tid_to_reid : dict
        track_id → reid_id.
    debug_dir : Path
        Output root directory.
    body_part_zones : dict
        Zone name → (top_frac, bottom_frac) mapping (e.g. ``ZONES``).
    body_feat_dim : int
        Total body-feature vector length (e.g. ``BODY_FEAT_DIM``).
    extract_body_part_crops_fn : callable
        Function that takes a BGR crop and returns ``{zone: crop_array}``.
    max_pairs : int
        Maximum number of matched pair montages to export.
    sample_size : int
        Output crop size in pixels (square, 0 = no resize).
    """
    if cap is None or not cap.isOpened():
        print("[debug] body_part_samples skipped (video not available)")
        return

    parts = list(body_part_zones.keys())
    if not parts:
        print("[debug] body_part_samples skipped (no body parts)")
        return

    part_dim = body_feat_dim // max(len(parts), 1)
    out_root = Path(debug_dir) / "body_part_samples"
    out_root.mkdir(parents=True, exist_ok=True)

    # ── Collect tracklets that have body features ─────────────────────────────
    def _area(d: dict) -> int:
        return max(0, int(d['x2']) - int(d['x1'])) * max(0, int(d['y2']) - int(d['y1']))

    infos: Dict[int, dict] = {}
    for tid, t in tracklets.items():
        if t.mean_body_feat is None or not t.dets:
            continue
        det = max(t.dets, key=_area)
        if det.get('frame') is None:
            continue
        infos[tid] = {
            'tid': tid,
            'rid': tid_to_reid.get(tid, -1),
            'team': t.team,
            'role': t.role,
            'det': det,
            'tracklet': t,
        }

    if not infos:
        print("[debug] body_part_samples skipped (no body features)")
        return

    # ── Build reid → [tid] groups ─────────────────────────────────────────────
    groups: Dict[int, List[int]] = defaultdict(list)
    for tid, info in infos.items():
        groups[info['rid']].append(tid)

    # ── Frame cache so we only read each frame once ───────────────────────────
    frame_cache: Dict[int, np.ndarray] = {}

    def _get_frame(frame_idx: int) -> Optional[np.ndarray]:
        if frame_idx in frame_cache:
            return frame_cache[frame_idx]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ret, frm = cap.read()
        if not ret:
            return None
        frame_cache[frame_idx] = frm
        return frm

    # ── Crop extractor: returns (unmasked, masked) or (None, None) ────────────
    def _crop_part(tid: int, part: str):
        info = infos.get(tid)
        if info is None:
            return None, None
        det = info['det']
        frm = _get_frame(int(det['frame']))
        if frm is None:
            return None, None
        x1, y1 = int(det['x1']), int(det['y1'])
        x2, y2 = int(det['x2']), int(det['y2'])
        fh, fw = frm.shape[:2]
        x1 = max(0, min(fw - 1, x1)); x2 = max(1, min(fw, x2))
        y1 = max(0, min(fh - 1, y1)); y2 = max(1, min(fh, y2))
        if x2 <= x1 or y2 <= y1:
            return None, None
        crop = frm[y1:y2, x1:x2]
        parts_crop = extract_body_part_crops_fn(crop)
        part_img = parts_crop.get(part)
        if part_img is None or part_img.size == 0:
            return None, None

        # Masked version: mirror exactly what extract_body_part_features does.
        # For border_cc/grabcut: compute a full-crop foreground mask then apply
        # it to the zone crop (same path as scoring). For hsv/none: fall back
        # to _apply_foreground_mask so the per-zone torso override still fires.
        try:
            from body_part_features import (
                BODY_MASK_METHOD,
                _apply_foreground_mask,
                _GRASS_HSV_LO, _GRASS_HSV_HI,
                _MASK_CENTER_FRAC,
            )
            from body_part_mask import compute_foreground_mask, apply_mask
            if BODY_MASK_METHOD in ('border_cc', 'grabcut'):
                # crop is the full player bbox crop; part_img is the zone slice.
                # Re-compute the full-crop mask then apply it to the zone crop.
                keep_mask, mask_ok = compute_foreground_mask(
                    crop, BODY_MASK_METHOD, _GRASS_HSV_LO, _GRASS_HSV_HI,
                    center_frac=_MASK_CENTER_FRAC)
                if mask_ok:
                    # Slice the full-crop mask to the same zone rows as part_img.
                    h_crop = crop.shape[0]
                    from body_part_features import ZONES
                    f1, f2 = ZONES.get(part, (0.0, 1.0))
                    y1_z = int(h_crop * f1)
                    y2_z = int(h_crop * f2)
                    if part == 'arms':
                        # arms zone concatenates left+right strips; mask shape
                        # may not align - fall through to apply_mask on part_img
                        masked = apply_mask(part_img, keep_mask[y1_z:y2_z, :part_img.shape[1]])
                    else:
                        zone_mask = keep_mask[y1_z:y2_z, :]
                        masked = apply_mask(part_img, zone_mask)
                else:
                    masked = part_img.copy()
            else:
                masked = _apply_foreground_mask(part_img, zone=part)
        except Exception:
            masked = part_img.copy()

        if sample_size > 0:
            part_img = cv2.resize(part_img, (sample_size, sample_size))
            masked   = cv2.resize(masked,   (sample_size, sample_size))
        return part_img, masked

    # ── Select representative pairs and export ────────────────────────────────
    matched_rids = sorted(
        [rid for rid, tids in groups.items() if len(tids) >= 2],
        key=lambda r: -len(groups[r]))

    metrics_rows: List[dict] = []
    n_images_written = 0

    pairs_done = 0
    for rid in matched_rids:
        if pairs_done >= max_pairs:
            break
        tids = groups[rid]

        def _best_area(t):
            det = infos[t]['det']
            return ((det.get('x2', 0) - det.get('x1', 0)) *
                    (det.get('y2', 0) - det.get('y1', 0)))

        tid_a, tid_b = sorted(tids, key=_best_area, reverse=True)[:2]

        for part in parts:
            img_a, msk_a = _crop_part(tid_a, part)
            img_b, msk_b = _crop_part(tid_b, part)

            for img, msk, tid, info in (
                (img_a, msk_a, tid_a, infos[tid_a]),
                (img_b, msk_b, tid_b, infos[tid_b]),
            ):
                if img is None:
                    continue

                # ── Raw crop ─────────────────────────────────────────────────
                fname_raw = f"reid{rid}_tid{tid}_{part}_raw.jpg"
                if _imwrite(out_root / fname_raw, img):
                    n_images_written += 1

                # ── Side-by-side compare: raw | grey separator | masked ───────
                msk_display = msk if msk is not None else np.zeros_like(img)
                sep = np.full((img.shape[0], 4, 3), 180, dtype=np.uint8)
                compare = np.hstack([img, sep, msk_display])
                fname_cmp = f"reid{rid}_tid{tid}_{part}_compare.jpg"
                if _imwrite(out_root / fname_cmp, compare):
                    n_images_written += 1

                # ── Pixel-count masking diagnostics ───────────────────────────
                try:
                    raw_gray = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                                if img.ndim == 3 else img)
                    msk_gray = (cv2.cvtColor(msk_display, cv2.COLOR_BGR2GRAY)
                                if msk_display.ndim == 3 else msk_display)
                    raw_px   = int(cv2.countNonZero(raw_gray))
                    msk_px   = int(cv2.countNonZero(msk_gray))
                    pct_masked = round(1.0 - msk_px / max(raw_px, 1), 4)
                except Exception:
                    raw_px = msk_px = 0
                    pct_masked = 0.0

                # ── Empirical HSV stats: grass-classified vs foreground ────────
                # Session 2 (Fix A): split the RAW crop's pixels into "grass"
                # (what the current mask removes) and "foreground" (what it
                # keeps), using the SAME grass HSV range as
                # _apply_foreground_mask, and report H/S/V mean+std for each
                # group. This gives empirical evidence of whether skin tones
                # (visually known to be incorrectly removed) overlap the
                # grass hue/sat range — i.e. whether grass_mean_h/s and
                # fg_mean_h/s land close together, which would indicate the
                # threshold boundary needs to move.
                grass_mean_h = grass_mean_s = grass_mean_v = ''
                grass_std_h = grass_std_s = grass_std_v = ''
                fg_mean_h = fg_mean_s = fg_mean_v = ''
                fg_std_h = fg_std_s = fg_std_v = ''
                try:
                    from body_part_features import (
                        _GRASS_HSV_LO, _GRASS_HSV_HI,
                        _GRASS_HSV_LO_TORSO, _GRASS_HSV_HI_TORSO,
                    )
                    grass_lo, grass_hi = (
                        (_GRASS_HSV_LO_TORSO, _GRASS_HSV_HI_TORSO)
                        if part == 'torso' else (_GRASS_HSV_LO, _GRASS_HSV_HI)
                    )
                    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                    grass_mask = cv2.inRange(hsv_img, grass_lo, grass_hi)
                    fg_mask = cv2.bitwise_not(grass_mask)

                    h_ch = hsv_img[:, :, 0]
                    s_ch = hsv_img[:, :, 1]
                    v_ch = hsv_img[:, :, 2]

                    grass_bool = grass_mask.astype(bool)
                    fg_bool = fg_mask.astype(bool)

                    if grass_bool.any():
                        grass_mean_h = round(float(h_ch[grass_bool].mean()), 2)
                        grass_mean_s = round(float(s_ch[grass_bool].mean()), 2)
                        grass_mean_v = round(float(v_ch[grass_bool].mean()), 2)
                        grass_std_h  = round(float(h_ch[grass_bool].std()), 2)
                        grass_std_s  = round(float(s_ch[grass_bool].std()), 2)
                        grass_std_v  = round(float(v_ch[grass_bool].std()), 2)

                    if fg_bool.any():
                        fg_mean_h = round(float(h_ch[fg_bool].mean()), 2)
                        fg_mean_s = round(float(s_ch[fg_bool].mean()), 2)
                        fg_mean_v = round(float(v_ch[fg_bool].mean()), 2)
                        fg_std_h  = round(float(h_ch[fg_bool].std()), 2)
                        fg_std_s  = round(float(s_ch[fg_bool].std()), 2)
                        fg_std_v  = round(float(v_ch[fg_bool].std()), 2)
                except Exception:
                    pass

                # ── Per-zone feature metrics ──────────────────────────────────
                t_obj    = info['tracklet']
                part_idx = parts.index(part)
                part_feat = (
                    t_obj.mean_body_feat[part_idx * part_dim:(part_idx + 1) * part_dim]
                    if t_obj.mean_body_feat is not None
                    else np.zeros(part_dim))
                feat_norm   = float(np.linalg.norm(part_feat))
                feat_var    = float(np.var(part_feat))
                bfeat_valid = feat_norm > 1e-6 and feat_var > 0.001

                metrics_rows.append({
                    'reid_id':                 rid,
                    'tid':                     tid,
                    'zone':                    part,
                    'frame':                   info['det'].get('frame', ''),
                    'team':                    info['team'],
                    'role':                    info['role'],
                    'body_feat_mean_variance': round(
                        getattr(t_obj, 'body_feat_mean_variance', 0.0), 4),
                    'feat_norm':               round(feat_norm, 6),
                    'feat_var':                round(feat_var, 6),
                    'bfeat_valid':             int(bfeat_valid),
                    'raw_pixel_count':         raw_px,
                    'masked_pixel_count':      msk_px,
                    'pct_masked':              pct_masked,
                    'grass_mean_h':            grass_mean_h,
                    'grass_mean_s':            grass_mean_s,
                    'grass_mean_v':            grass_mean_v,
                    'grass_std_h':             grass_std_h,
                    'grass_std_s':             grass_std_s,
                    'grass_std_v':             grass_std_v,
                    'fg_mean_h':               fg_mean_h,
                    'fg_mean_s':               fg_mean_s,
                    'fg_mean_v':               fg_mean_v,
                    'fg_std_h':                fg_std_h,
                    'fg_std_s':                fg_std_s,
                    'fg_std_v':                fg_std_v,
                    'compare_file':            fname_cmp,
                    'crop_file':               fname_raw,
                })
        pairs_done += 1

    # ── Write metrics CSV ─────────────────────────────────────────────────────
    metrics_path = out_root / 'body_feat_metrics.csv'
    write_csv(metrics_path, metrics_rows)

    if n_images_written > 0 or metrics_rows:
        print(f"[debug] body_part_samples: wrote {n_images_written} images "
              f"+ metrics CSV ({len(metrics_rows)} rows) → {out_root}/")
    else:
        print("[debug] body_part_samples: SKIPPED (no tracklets had extractable crops)")
