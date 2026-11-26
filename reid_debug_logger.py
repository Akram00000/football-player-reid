"""
DebugLogger — structured debug and diagnostic output for the re-ID pipeline.
Extracted from player_reid_pipeline.py for modularity.
"""

from __future__ import annotations

import atexit
import json
import math
import time
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


class DebugLogger:
    def __init__(self, debug_dir: Path, fps: float):
        self.debug_dir = Path(debug_dir)
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._open = {}

        def _fh(name, header):
            path = self.debug_dir / name
            fh   = open(path, 'w', encoding='utf-8')
            fh.write(header + '\n')
            self._open[name] = fh
            return fh

        self._merge_fh = _fh('merge_log.csv',
            'tid_a,tid_b,team_a,team_b,gap_frames,gap_sec,emb_sim,bank_sim,'
            'mean_sim,body_sim,team_score,pos_score,dim_score,'
            'weighted_score,merge_confidence,merge_risk,risk_reason,decision,justification')

        self._stage_fh = _fh('pipeline_stages.csv',
            'stage,timestamp_s,n_tracklets,n_reid_ids,n_eligible,'
            'n_merged_pairs,n_collisions,n_timeline_conflicts,n_overcrowded,'
            'notes')

        self._gallery_fh = _fh('gallery_coverage.csv',
            'track_id,n_dets,bank_size,body_bank_size,has_mean_feat,'
            'has_body_feat,body_feat_valid_ratio,team,role,is_gk,zoom_fragment,zoom_locked')

        self._forced_audit_fh = _fh('forced_merge_audit.csv',
            'merge_group_id,n_tracklets,max_pair_overlap_frames,'
            'total_span_frames,n_temporal_violations,worst_tid_a,worst_tid_b,'
            'track_ids')

        self._graph_comp_fh = _fh('graph_match_components.csv',
            'reid_id,n_tracklets,earliest,latest,span_frames,'
            'max_internal_overlap_frames,n_overlap_pairs,members')

        self._agglom_fh = _fh('agglomerative_log.csv',
            'pass_num,reid_a,reid_b,sim,gap_frames,merged,relaxed_overlap')

        self._reject_fh = _fh('pair_score_rejects.csv',
            'tid_a,tid_b,reject_reason,gap_frames,emb_sim,body_sim,'
            'implied_speed_m_s,team_score,pos_score,weighted_score,'
            'team_a,team_b,role_a,role_b')

        self._match_cand_fh = _fh('match_candidates.csv',
            'target_tid,best_tid_a,rank,weighted_score,emb_sim,body_sim,'
            'team_score,pos_score,dim_score,gap_frames,reject_reason,merged')

        self._zoom_handoff_fh = _fh('zoom_team_handoff.csv',
            'pred_tid,new_tid,phase,gap_frames,cosine_sim,old_team,new_team')

        self._team_fh = _fh('team_log.csv',
            'track_id,team,role,n_dets,is_goalkeeper,median_cx,median_cy,'
            'median_pitch_x,median_pitch_y,pitch_zone')

        self._drift_fh = _fh('intra_drift.csv',
            'track_id,min_consec_sim,mean_consec_sim,n_bank_frames,'
            'drift_alarm,split_performed,split_reason,zoom_detected')

        self._timeline_fh = _fh('timeline_conflicts.csv',
            'reid_id,tid_a,tid_b,overlap_frames,overlap_sec')

        self._collision_fh = _fh('validation_collisions.csv',
            'frame,reid_id,kept_tid,reassigned_tid,new_reid')

        self._rerank_fh = _fh('rerank_bonuses.csv',
            'reid_a,reid_b,base_sim,bonus,final_sim,merged')

        self._absorb_fh = _fh('short_absorb_log.csv',
            'short_tid,target_tid,short_frames,sim,old_reid,new_reid')

        self._assignment_fh = _fh('player_assignments.csv',
            'reid_id,name,jersey,position,team,team_name,confidence,'
            'n_tracklets,pitch_zone,median_pitch_x,frame_range,justification')

        self._balance_fh = _fh('team_balance_per_frame.csv',
            'window_start_frame,window_sec,n_team_a,n_team_b,n_referee,overcrowded_team')

        self.summary: dict = {
            'n_raw_tracklets': 0, 'n_short_skipped': 0, 'n_eligible': 0,
            'n_merged_pairs': 0, 'n_collisions_fixed': 0, 'n_reid_ids': 0,
            'n_team_a': 0, 'n_team_b': 0, 'n_referee': 0, 'n_goalkeeper': 0,
            'n_intra_splits': 0, 'n_zoom_events_detected': 0,
            'n_zoom_splits_avoided': 0, 'n_timeline_conflicts': 0,
            'n_short_absorbed': 0, 'n_smooth_changes': 0,
            'n_rerank_bonuses': 0, 'n_overcrowded_windows': 0,
            'n_players_assigned': 0, 'pitch_shift_x': 0.0, 'pitch_shift_y': 0.0,
            'gk_exclusion_skips': 0,
            'gk_overcrowd_blocks': 0,
            # conditioner counters
            'conditioner_enabled': False,
            'conditioner_extra_constraints': 0,
            'conditioner_forced_merges': 0,
        }
        self._stage_t0 = time.time()
        atexit.register(self._close_all)
        print(f"[debug] logging to {self.debug_dir}/")
        # Deferred import to avoid circular dependency
        import player_reid_pipeline as _pipeline
        self._pipeline = _pipeline

    def log_stage(self, stage: str, notes: str = ''):
        """Snapshot counters after each major pipeline stage."""
        s = self.summary
        elapsed = time.time() - self._stage_t0
        self._stage_fh.write(
            f"{stage},{elapsed:.1f},{s.get('n_raw_tracklets',0)},"
            f"{s.get('n_reid_ids',0)},{s.get('n_eligible',0)},"
            f"{s.get('n_merged_pairs',0)},{s.get('n_collisions_fixed',0)},"
            f"{s.get('n_timeline_conflicts',0)},"
            f"{s.get('n_overcrowded_windows',0)},"
            f"{notes.replace(',', ';')}\n")
        self._stage_fh.flush()
        print(f"[debug] stage={stage}  reid_ids={s.get('n_reid_ids','?')}  "
              f"tracklets={s.get('n_raw_tracklets','?')}  ({notes})")

    def log_gallery_coverage(self, tracklets: dict):
        for tid, t in sorted(tracklets.items()):
            bfv_ratio = getattr(t, 'body_feat_valid_ratio', 0.0)
            self._gallery_fh.write(
                f"{tid},{len(t.dets)},{len(t.feat_bank)},{len(t.body_feat_bank)},"
                f"{int(t.mean_feat is not None)},{int(t.mean_body_feat is not None)},"
                f"{bfv_ratio:.4f},"
                f"{t.team},{t.role},{int(t.is_goalkeeper)},"
                f"{int(self._pipeline._is_zoom_fragment(t))},{int(t.team_zoom_locked)}\n")

    def log_merge(self, tA, tB, emb_sim, team_score, pos_score, dim_score,
                  weighted, decision, justification='',
                  details: Optional[dict] = None):
        gap_f = (tB.start_frame - tA.end_frame
                 if tA.end_frame is not None and tB.start_frame is not None else -1)
        gap_s = gap_f / max(self.fps, 1.0)
        d = details or {}
        body_s = d.get('body_sim')
        body_str = f"{body_s:.4f}" if body_s is not None else ''
        mconf = d.get('merge_confidence', '')
        mrisk = d.get('merge_risk', '')
        rreason = (d.get('risk_reason', '') or '').replace(',', ';')
        self._merge_fh.write(
            f"{tA.track_id},{tB.track_id},{tA.team},{tB.team},"
            f"{gap_f},{gap_s:.2f},"
            f"{emb_sim:.4f},{d.get('bank_sim', emb_sim):.4f},"
            f"{d.get('mean_sim', emb_sim):.4f},{body_str},"
            f"{team_score:.4f},{pos_score:.4f},{dim_score:.4f},"
            f"{weighted:.4f},{mconf},{mrisk},{rreason},{decision},{justification}\n")
        if decision == 'merged':
            self.summary['n_merged_pairs'] += 1

    def log_zoom_handoff(self, pred_tid, new_tid, gap, sim, old_team, new_team,
                         phase: str = 'enter_zoom'):
        self._zoom_handoff_fh.write(
            f"{pred_tid},{new_tid},{phase},{gap},{sim:.4f},{old_team},{new_team}\n")

    def log_match_candidates(self, tB, ranked_candidates, merged: bool):
        """Log top merge candidates for one target tracklet (why Re-ID did/didn't link)."""
        for rank, (tA, emb, ts, ps, ds, ws, det) in enumerate(ranked_candidates[:5], 1):
            gap_f = (tB.start_frame - tA.end_frame
                     if tA.end_frame is not None and tB.start_frame is not None else -1)
            d = det or {}
            body_s = d.get('body_sim')
            body_str = f"{body_s:.4f}" if body_s is not None else ''
            reason = d.get('reject_reason', '')
            self._match_cand_fh.write(
                f"{tB.track_id},{tA.track_id},{rank},{ws:.4f},"
                f"{emb:.4f},{body_str},{ts:.4f},{ps:.4f},{ds:.4f},"
                f"{gap_f},{reason},{int(merged and rank == 1)}\n")

    def log_pair_reject(self, tA, tB, reason: str, details: Optional[dict] = None,
                        weighted: float = -1.0, team_score: float = 0.0,
                        pos_score: float = 0.0):
        d = details or {}
        gap_f = (tB.start_frame - tA.end_frame
                 if tA.end_frame is not None and tB.start_frame is not None else -1)
        body_s = d.get('body_sim')
        body_str = f"{body_s:.4f}" if body_s is not None else ''
        speed_str = d.get('implied_speed_m_s', '')
        self._reject_fh.write(
            f"{tA.track_id},{tB.track_id},{reason},{gap_f},"
            f"{d.get('emb_sim', 0):.4f},{body_str},{speed_str},"
            f"{team_score:.4f},{pos_score:.4f},{weighted:.4f},"
            f"{tA.team},{tB.team},{tA.role},{tB.role}\n")

    def audit_forced_merges(self, tracklets: dict, forced_merges: List[frozenset]):
        for gid, fset in enumerate(forced_merges):
            tids = sorted(fset)
            max_ov = 0
            n_viol = 0
            worst = ('', '')
            for i in range(len(tids)):
                for j in range(i + 1, len(tids)):
                    ta = tracklets.get(tids[i])
                    tb = tracklets.get(tids[j])
                    if not ta or not tb:
                        continue
                    if None in (ta.start_frame, ta.end_frame, tb.start_frame, tb.end_frame):
                        continue
                    ov = min(ta.end_frame, tb.end_frame) - max(ta.start_frame, tb.start_frame)
                    max_ov = max(max_ov, ov)
                    if ov > 5:
                        n_viol += 1
                        worst = (tids[i], tids[j])
            frames = []
            for tid in tids:
                t = tracklets.get(tid)
                if t and t.start_frame is not None and t.end_frame is not None:
                    frames += [t.start_frame, t.end_frame]
            span = (max(frames) - min(frames)) if frames else 0
            self._forced_audit_fh.write(
                f"{gid},{len(tids)},{max_ov},{span},{n_viol},"
                f"{worst[0]},{worst[1]},{';'.join(str(t) for t in tids)}\n")

    def write_graph_components(self, tracklets: dict, tid_to_reid: dict):
        groups: dict = defaultdict(list)
        for tid, rid in tid_to_reid.items():
            if tid in tracklets:
                groups[rid].append(tracklets[tid])
        for rid, tlist in sorted(groups.items()):
            ivs = sorted([(t.start_frame, t.end_frame, t.track_id) for t in tlist
                          if t.start_frame is not None and t.end_frame is not None])
            max_ov = 0
            n_pairs = 0
            for i in range(len(ivs)):
                for j in range(i + 1, len(ivs)):
                    s1, e1, _ = ivs[i]
                    s2, e2, _ = ivs[j]
                    ov = min(e1, e2) - max(s1, s2)
                    if ov > 0:
                        n_pairs += 1
                        max_ov = max(max_ov, ov)
            frames = [f for s, e, _ in ivs for f in (s, e)]
            self._graph_comp_fh.write(
                f"{rid},{len(tlist)},"
                f"{min(frames) if frames else ''},{max(frames) if frames else ''},"
                f"{(max(frames)-min(frames)) if frames else 0},"
                f"{max_ov},{n_pairs},"
                f"{';'.join(str(t.track_id) for t in sorted(tlist, key=lambda t: t.start_frame or 0))}\n")

    def log_agglomerative(self, pass_num: int, rid_a: int, rid_b: int,
                          sim: float, gap_frames: int, merged: bool,
                          relaxed_overlap: bool = False):
        self._agglom_fh.write(
            f"{pass_num},{rid_a},{rid_b},{sim:.4f},{gap_frames},{int(merged)},{int(relaxed_overlap)}\n")

    def write_identity_audit(self, tracklets: dict, tid_to_reid: dict):
        path = self.debug_dir / 'identity_audit.csv'
        groups: dict = defaultdict(list)
        for tid, rid in tid_to_reid.items():
            if tid in tracklets:
                groups[rid].append(tracklets[tid])
        rows = []
        for rid, tlist in sorted(groups.items()):
            ivs = sorted([(t.start_frame, t.end_frame, t.track_id) for t in tlist
                          if t.start_frame is not None and t.end_frame is not None])
            max_ov = 0
            for i in range(len(ivs)):
                for j in range(i + 1, len(ivs)):
                    s1, e1, _ = ivs[i]
                    s2, e2, _ = ivs[j]
                    max_ov = max(max_ov, min(e1, e2) - max(s1, s2))
            teams = Counter(t.team for t in tlist)
            roles = Counter(t.role for t in tlist)
            n_body = sum(1 for t in tlist if t.mean_body_feat is not None)
            rows.append({
                'reid_id': rid,
                'n_tracklets': len(tlist),
                'max_overlap_frames': max_ov,
                'has_timeline_conflict': int(max_ov > 0),
                'dominant_team': teams.most_common(1)[0][0],
                'team_purity': round(teams.most_common(1)[0][1] / len(tlist), 3),
                'dominant_role': roles.most_common(1)[0][0],
                'n_with_body_feat': n_body,
                'body_feat_coverage': round(n_body / max(len(tlist), 1), 3),
            })
        self._pipeline._write_csv(path, rows)
        n_conf = sum(r['has_timeline_conflict'] for r in rows)
        print(f"[debug] identity_audit.csv ({len(rows)} groups, {n_conf} with overlaps)")

    def log_team(self, t):
        zone = self._pipeline._pitch_zone(t.median_pitch_x, t.median_pitch_y, t.median_cx, t.median_cy)
        self._team_fh.write(
            f"{t.track_id},{t.team},{t.role},{len(t.dets)},"
            f"{int(t.is_goalkeeper)},"
            f"{t.median_cx:.4f},{t.median_cy:.4f},"
            f"{t.median_pitch_x},{t.median_pitch_y},{zone}\n")

    def log_assignment(self, rid: int, tlist: list, info: dict):
        pxs = [t.median_pitch_x for t in tlist if t.median_pitch_x is not None]
        px_med = f"{float(np.median(pxs)):.2f}" if pxs else ''
        frames = ([t.start_frame for t in tlist if t.start_frame is not None]
                  + [t.end_frame   for t in tlist if t.end_frame   is not None])
        fr = f"{min(frames)}-{max(frames)}" if frames else ''
        zone_votes = [self._pipeline._pitch_zone(t.median_pitch_x, t.median_pitch_y,
                                  t.median_cx, t.median_cy) for t in tlist]
        zone = Counter(zone_votes).most_common(1)[0][0] if zone_votes else ''
        jst  = info.get('justification', '').replace(',', ';')
        self._assignment_fh.write(
            f"{rid},{info['name']},{info.get('jersey','')},{info.get('position','')},"
            f"{info['team']},{info.get('team_name','')},"
            f"{info['confidence']},{info.get('n_tracklets','')},"
            f"{zone},{px_med},{fr},{jst}\n")
        if info['confidence'] != 'unassigned':
            self.summary['n_players_assigned'] += 1

    def log_squad_assignment_debug(
            self,
            rid: int,
            tlist: list,
            info: dict,
            squad_name: str,
            top_scores: Optional[list] = None,
            formation_source: str = '',
        ):
        """Rich diagnostic logging per ReID group showing the temporal-prior
        assignment rationale, including top-K alternative squad players,
        their scores, and why the winner was chosen.

        Parameters
        ----------
        top_scores : list of (player_name, position, jersey, score) tuples,
                     ordered best-first (first is the winner).
        formation_source : e.g. 'temporal_prior', 'gk_special', 'referee'.
        """
        pxs = [t.median_pitch_x for t in tlist if t.median_pitch_x is not None]
        px_med = f"{float(np.median(pxs)):.2f}" if pxs else ''
        frames = ([t.start_frame for t in tlist if t.start_frame is not None]
                  + [t.end_frame   for t in tlist if t.end_frame   is not None])
        fr = f"{min(frames)}-{max(frames)}" if frames else ''
        zone_votes = [self._pipeline._pitch_zone(
            t.median_pitch_x, t.median_pitch_y,
            t.median_cx, t.median_cy) for t in tlist]
        zone = Counter(zone_votes).most_common(1)[0][0] if zone_votes else ''
        n_trk = info.get('n_tracklets', 0)

        # Build the top-scores detail string
        alt_detail = ''
        if top_scores:
            parts = []
            for nm, pos, js, sc in top_scores:
                parts.append(f"#{js} {nm}({pos},{sc:.3f})")
            alt_detail = ' | '.join(parts)

        path = self.debug_dir / 'squad_assignment_debug.csv'
        header = ('reid_id,assigned_name,assigned_jersey,assigned_position,'
                  'team,confidence,zone,median_pitch_x,frame_range,'
                  'n_tracklets,formation_source,alt_scores')
        # Write header on first call
        if not getattr(self, '_squad_debug_header_written', False):
            path.write_text(header + '\n', encoding='utf-8')
            self._squad_debug_header_written = True

        jst = info.get('justification', '').replace(',', ';')
        with open(path, 'a', encoding='utf-8') as f:
            f.write(
                f"{rid},{info['name']},{info.get('jersey','')},{info.get('position','')},"
                f"{info['team']},{info['confidence']},{zone},{px_med},{fr},"
                f"{n_trk},{formation_source},\"{alt_detail}\"\n")
        print(f"[squad-debug] reid={rid} → {info['name']} (#{info.get('jersey','?')})  "
              f"src={formation_source}  score={info.get('score_winner','?')}  "
              f"top={len(top_scores) if top_scores else 0} alts")

    def log_collision(self, frame, reid_id, kept, reassigned, new_id):
        self.summary['n_collisions_fixed'] += 1
        self._collision_fh.write(f"{frame},{reid_id},{kept},{reassigned},{new_id}\n")

    def log_intra_drift(self, track_id, min_sim, mean_sim, n_bank,
                        alarm, split_performed, split_reason, zoom_detected=False):
        self._drift_fh.write(
            f"{track_id},{min_sim:.4f},{mean_sim:.4f},"
            f"{n_bank},{int(alarm)},{int(split_performed)},{split_reason},{int(zoom_detected)}\n")
        if split_performed:
            self.summary['n_intra_splits'] += 1

    def log_timeline_conflict(self, reid_id, tid_a, tid_b, overlap_frames):
        self._timeline_fh.write(
            f"{reid_id},{tid_a},{tid_b},{overlap_frames},"
            f"{overlap_frames/max(self.fps,1):.2f}\n")
        self.summary['n_timeline_conflicts'] += 1

    def log_rerank_bonus(self, rid_a, rid_b, base_sim, bonus, final_sim, merged):
        self._rerank_fh.write(
            f"{rid_a},{rid_b},{base_sim:.4f},{bonus:.4f},{final_sim:.4f},{int(merged)}\n")
        self.summary['n_rerank_bonuses'] += 1

    def log_short_absorb(self, short_tid, target_tid, short_frames, sim, old_reid, new_reid):
        self._absorb_fh.write(
            f"{short_tid},{target_tid},{short_frames},{sim:.4f},{old_reid},{new_reid}\n")
        self.summary['n_short_absorbed'] += 1

    def log_team_balance(self, window_start: int, n_a: int, n_b: int, n_r: int):
        overcrowded = ''
        if n_a > self._pipeline.CFG.MAX_PLAYERS_PER_TEAM:
            overcrowded = 'team_a'; self.summary['n_overcrowded_windows'] += 1
        elif n_b > self._pipeline.CFG.MAX_PLAYERS_PER_TEAM:
            overcrowded = 'team_b'; self.summary['n_overcrowded_windows'] += 1
        self._balance_fh.write(
            f"{window_start},{window_start/max(self.fps,1):.1f},"
            f"{n_a},{n_b},{n_r},{overcrowded}\n")

    def write_tracklet_summary(self, tracklets, tid_to_reid):
        rows = []
        for tid, t in tracklets.items():
            dur  = ((t.end_frame - t.start_frame + 1)
                    if t.start_frame is not None and t.end_frame is not None else 0)
            zone = self._pipeline._pitch_zone(t.median_pitch_x, t.median_pitch_y, t.median_cx, t.median_cy)
            rows.append({
                'track_id':           tid,
                'start':              t.start_frame,
                'end':                t.end_frame,
                'dur_frames':         dur,
                'dur_sec':            round(dur / max(self.fps, 1), 2),
                'n_dets':             len(t.dets),
                'bank_size':          len(t.feat_bank),
                'team':               t.team,
                'role':               t.role,
                'intra_min_sim':      round(t.intra_min_sim, 4),
                'intra_split_reason': t.intra_split_reason,
                'n_zoom_events':      t.n_zoom_events,
                'reid_id':            tid_to_reid.get(tid, -1),
                'norm_cx':            round(t.median_cx, 4),
                'norm_cy':            round(t.median_cy, 4),
                'pitch_x':            round(t.median_pitch_x, 2) if t.median_pitch_x is not None else '',
                'pitch_y':            round(t.median_pitch_y, 2) if t.median_pitch_y is not None else '',
                'pitch_zone':         zone,
                'median_h':           round(t.median_bbox_h, 4),
                'is_goalkeeper':      int(t.is_goalkeeper),
                'jersey_number_likelihood': round(getattr(t, 'jersey_number_likelihood', 0.0), 4),
            })
        rows.sort(key=lambda r: r['start'] or 0)
        self._pipeline._write_csv(self.debug_dir / 'tracklet_summary.csv', rows)
        print(f"[debug] tracklet_summary.csv ({len(rows)} rows)")

    def write_reid_groups(self, tracklets, tid_to_reid):
        groups: dict = defaultdict(list)
        for tid, rid in tid_to_reid.items():
            if tid in tracklets:
                groups[rid].append(tracklets[tid])
        rows = []
        for rid, tlist in sorted(groups.items()):
            frames = ([t.start_frame for t in tlist if t.start_frame is not None]
                      + [t.end_frame for t in tlist if t.end_frame is not None])
            pxs = [t.median_pitch_x for t in tlist if t.median_pitch_x is not None]
            pys = [t.median_pitch_y for t in tlist if t.median_pitch_y is not None]
            med_cx = float(np.median([t.median_cx for t in tlist]))
            med_cy = float(np.median([t.median_cy for t in tlist]))
            med_px = float(np.median(pxs)) if pxs else None
            med_py = float(np.median(pys)) if pys else None
            zone   = self._pipeline._pitch_zone(med_px, med_py, med_cx, med_cy)
            team   = Counter(t.team for t in tlist).most_common(1)[0][0]
            role   = Counter(t.role for t in tlist).most_common(1)[0][0]
            rows.append({
                'reid_id':        rid,
                'n_trk':          len(tlist),
                'members':        ';'.join(str(t.track_id)
                                  for t in sorted(tlist, key=lambda t: t.start_frame or 0)),
                'team':           team,
                'role':           role,
                'earliest':       min(frames) if frames else '',
                'latest':         max(frames) if frames else '',
                'span_frames':    (max(frames) - min(frames) if len(frames) >= 2 else 0),
                'median_pitch_x': round(med_px, 2) if med_px is not None else '',
                'median_pitch_y': round(med_py, 2) if med_py is not None else '',
                'pitch_zone':     zone,
                'is_goalkeeper':  int(role == 'goalkeeper'),
            })
        rows.sort(key=lambda r: r['n_trk'], reverse=True)
        self._pipeline._write_csv(self.debug_dir / 'reid_groups.csv', rows)
        print(f"[debug] reid_groups.csv ({len(rows)} groups)")

    def write_tracklet_identity_profiles(self, tracklets, tid_to_reid):
        """Per-MOT-tracklet snapshot of everything the pipeline learned."""
        rows = []
        for tid, t in sorted(tracklets.items()):
            dur = ((t.end_frame - t.start_frame + 1)
                   if t.start_frame is not None and t.end_frame is not None else 0)
            pt_votes = self._pipeline._pitch_team_vote_counts(t)
            det_team = self._pipeline._team_vote_from_dets(t)
            zone = self._pipeline._pitch_zone(t.median_pitch_x, t.median_pitch_y,
                               t.median_cx, t.median_cy)
            bank_mean = bank_min = ''
            if len(t.feat_bank) >= 2:
                sims = [self._pipeline._cosine_np(t.feat_bank[i], t.feat_bank[i + 1])
                        for i in range(len(t.feat_bank) - 1)]
                bank_mean = round(float(np.mean(sims)), 4)
                bank_min = round(float(np.min(sims)), 4)
            rows.append({
                'track_id': tid,
                'reid_id': tid_to_reid.get(tid, -1),
                'start': t.start_frame,
                'end': t.end_frame,
                'dur_frames': dur,
                'n_dets': len(t.dets),
                'feat_bank_size': len(t.feat_bank),
                'body_bank_size': len(t.body_feat_bank),
                'has_mean_feat': int(t.mean_feat is not None),
                'has_body_feat': int(t.mean_body_feat is not None),
                'intra_min_sim': round(t.intra_min_sim, 4),
                'bank_consec_mean_sim': bank_mean,
                'bank_consec_min_sim': bank_min,
                'team': t.team,
                'det_team_vote': det_team or '',
                'pitch_team_votes': json.dumps(pt_votes) if pt_votes else '',
                'team_zoom_locked': int(t.team_zoom_locked),
                'role': t.role,
                'is_goalkeeper': int(t.is_goalkeeper),
                'gk_confidence': round(t.gk_confidence, 4),
                'zoom_fragment': int(self._pipeline._is_zoom_fragment(t)),
                'median_bbox_h': round(t.median_bbox_h, 4),
                'median_bbox_w': round(t.median_bbox_w, 4),
                'median_aspect': round(t.median_aspect, 3),
                'median_cx': round(t.median_cx, 4),
                'median_cy': round(t.median_cy, 4),
                'median_pitch_x': round(t.median_pitch_x, 2) if t.median_pitch_x is not None else '',
                'median_pitch_y': round(t.median_pitch_y, 2) if t.median_pitch_y is not None else '',
                'pitch_zone': zone,
                'intra_split_reason': t.intra_split_reason,
                'n_zoom_events': t.n_zoom_events,
                'parent_tid': t.parent_tid or '',
            })
        self._pipeline._write_csv(self.debug_dir / 'tracklet_identity_profile.csv', rows)
        print(f"[debug] tracklet_identity_profile.csv ({len(rows)} rows)")

    def write_reid_identity_profiles(self, tracklets, tid_to_reid):
        """Per final reid_id — aggregated learned identity."""
        groups: dict = defaultdict(list)
        for tid, rid in tid_to_reid.items():
            if tid in tracklets:
                groups[rid].append(tracklets[tid])
        rows = []
        for rid, tlist in sorted(groups.items()):
            teams = Counter(t.team for t in tlist)
            roles = Counter(t.role for t in tlist)
            pxs = [t.median_pitch_x for t in tlist if t.median_pitch_x is not None]
            pys = [t.median_pitch_y for t in tlist if t.median_pitch_y is not None]
            med_cx = float(np.median([t.median_cx for t in tlist]))
            med_cy = float(np.median([t.median_cy for t in tlist]))
            med_px = float(np.median(pxs)) if pxs else None
            med_py = float(np.median(pys)) if pys else None
            zone = self._pipeline._pitch_zone(med_px, med_py, med_cx, med_cy)
            frames = ([t.start_frame for t in tlist if t.start_frame is not None]
                      + [t.end_frame for t in tlist if t.end_frame is not None])
            n_zoom = sum(1 for t in tlist if self._pipeline._is_zoom_fragment(t))
            n_locked = sum(1 for t in tlist if t.team_zoom_locked)
            n_body = sum(1 for t in tlist if t.mean_body_feat is not None)
            # Mean embedding similarity across member tracklets
            feats = [t.mean_feat for t in tlist if t.mean_feat is not None]
            cross_sim = ''
            if len(feats) >= 2:
                sims = []
                for i in range(len(feats)):
                    for j in range(i + 1, len(feats)):
                        sims.append(self._pipeline._cosine_np(feats[i], feats[j]))
                cross_sim = round(float(np.mean(sims)), 4)
            rows.append({
                'reid_id': rid,
                'n_tracklets': len(tlist),
                'members': ';'.join(str(t.track_id)
                          for t in sorted(tlist, key=lambda t: t.start_frame or 0)),
                'frame_span': f"{min(frames)}-{max(frames)}" if frames else '',
                'dominant_team': teams.most_common(1)[0][0],
                'team_purity': round(teams.most_common(1)[0][1] / len(tlist), 3),
                'team_vote_breakdown': json.dumps(dict(teams)),
                'dominant_role': roles.most_common(1)[0][0],
                'n_zoom_fragments': n_zoom,
                'n_team_zoom_locked': n_locked,
                'body_feat_coverage': round(n_body / max(len(tlist), 1), 3),
                'mean_cross_tracklet_emb_sim': cross_sim,
                'median_pitch_x': round(med_px, 2) if med_px is not None else '',
                'median_pitch_y': round(med_py, 2) if med_py is not None else '',
                'pitch_zone': zone,
            })
        rows.sort(key=lambda r: r['n_tracklets'], reverse=True)
        self._pipeline._write_csv(self.debug_dir / 'reid_identity_profile.csv', rows)
        print(f"[debug] reid_identity_profile.csv ({len(rows)} groups)")

    @staticmethod
    def _exclusion_reason(pair, sources: Optional[dict] = None) -> str:
        """Return the specific exclusion source for a pair, or empty string if not found."""
        if not sources:
            return ''
        if pair in sources.get('temporal', set()):
            return 'temporal_overlap'
        if pair in sources.get('conditioner', set()):
            return 'conditioner_constraint'
        if pair in sources.get('iou', set()):
            return 'iou_cooccurrence'
        if pair in sources.get('merged', set()):
            return 'exclusion_set'  # fallback for any merged-only pair
        return ''

    def _build_miss_link_rows(self, tracklets, tid_to_reid, exclusions, fps,
                              max_gap: int = 600, min_emb: float = 0.55,
                              temporal_overlap_set: Optional[Set[Tuple[int,int]]] = None,
                              cluster_confidence_map: Optional[dict] = None,
                              exclusion_sources: Optional[dict] = None):
        """Build miss-link row dicts (shared by CSV export and agglom gap report)."""
        eligible = [t for t in tracklets.values()
                    if t.mean_feat is not None and len(t.dets) >= self._pipeline.CFG.MIN_TRACKLET_FRAMES]
        tlist = sorted(eligible, key=lambda t: t.start_frame or 0)
        rows = []
        for j in range(1, len(tlist)):
            tB = tlist[j]
            if tB.start_frame is None:
                continue
            rid_b = tid_to_reid.get(tB.track_id, -1)
            for i in range(j - 1, max(j - self._pipeline.CFG.GTA_BLOCK_SIZE, -1), -1):
                tA = tlist[i]
                if tA.end_frame is None:
                    continue
                gap = tB.start_frame - tA.end_frame
                if gap < 0 or gap > max_gap:
                    break
                rid_a = tid_to_reid.get(tA.track_id, -1)
                if rid_a == rid_b:
                    continue
                emb, ts, ps, ds, ws, det = self._pipeline.pair_score(
                    tA, tB, fps, return_details=True)
                if emb < min_emb and ws < self._pipeline.CFG.MERGE_THRESHOLD * 0.75:
                    continue
                pair = (min(tA.track_id, tB.track_id), max(tA.track_id, tB.track_id))
                excluded = pair in exclusions
                px_drift = ''
                if (tA.median_pitch_x is not None and tB.median_pitch_x is not None
                        and tA.median_pitch_y is not None and tB.median_pitch_y is not None):
                    px_drift = round(math.hypot(
                        tB.median_pitch_x - tA.median_pitch_x,
                        tB.median_pitch_y - tA.median_pitch_y), 2)
                d = det or {}
                miss_reason = d.get('reject_reason', '')

                # ── Fix 1 (v12.3): Source-aware exclusion reason ────────
                if excluded and not miss_reason:
                    miss_reason = self._exclusion_reason(pair, exclusion_sources)

                # ── Fix 6: Check cluster confidence freeze mechanism ──────
                # Check confidence BEFORE exclusion — a pair can be both frozen AND
                # excluded; prefer the more informative reason.
                if cluster_confidence_map is not None:
                    conf_a = cluster_confidence_map.get(tA.track_id, 1.0)
                    conf_b = cluster_confidence_map.get(tB.track_id, 1.0)
                    min_conf = min(conf_a, conf_b)
                    if min_conf < self._pipeline.CFG.CLUSTER_CONF_FREEZE_THRESHOLD:
                        miss_reason = 'frozen_cluster'
                    elif min_conf < self._pipeline.CFG.CLUSTER_CONF_STRICT_THRESHOLD:
                        miss_reason = 'low_conf_cluster'
                rows.append({
                    'tid_a': tA.track_id,
                    'tid_b': tB.track_id,
                    'reid_a': rid_a,
                    'reid_b': rid_b,
                    'gap_frames': gap,
                    'gap_sec': round(gap / max(fps, 1.0), 2),
                    'emb_sim': round(emb, 4),
                    'mean_sim': round(d.get('mean_sim', 0), 4),
                    'bank_sim': round(d.get('bank_sim', 0), 4),
                    'body_sim': round(d['body_sim'], 4) if d.get('body_sim') is not None else '',
                    'team_score': round(ts, 4),
                    'pos_score': round(ps, 4),
                    'dim_score': round(ds, 4),
                    'weighted_score': round(ws, 4) if ws > -1e8 else '',
                    'would_merge': int(ws >= self._pipeline.CFG.MERGE_THRESHOLD and not excluded),
                    'reject_reason': miss_reason,
                    'cooccurrence_excluded': int(excluded),
                    'team_a': tA.team,
                    'team_b': tB.team,
                    'role_a': tA.role,
                    'role_b': tB.role,
                    'zoom_a': int(self._pipeline._is_zoom_fragment(tA)),
                    'zoom_b': int(self._pipeline._is_zoom_fragment(tB)),
                    'locked_a': int(tA.team_zoom_locked),
                    'locked_b': int(tB.team_zoom_locked),
                    'pitch_xy_drift_m': px_drift,
                    'frame_a_end': tA.end_frame,
                    'frame_b_start': tB.start_frame,
                })
        rows.sort(key=lambda r: (-(r['emb_sim'] or 0), r['gap_frames']))
        return rows

    def build_miss_link_rows(self, tracklets, tid_to_reid, exclusions, fps,
                             max_gap: int = 600, min_emb: float = 0.55,
                             temporal_overlap_set: Optional[Set[Tuple[int,int]]] = None,
                             cluster_confidence_map: Optional[dict] = None,
                             exclusion_sources: Optional[dict] = None):
        """Compute and cache miss-link rows for downstream diagnostics."""
        self._miss_link_rows = self._build_miss_link_rows(
            tracklets, tid_to_reid, exclusions, fps,
            max_gap=max_gap, min_emb=min_emb,
            temporal_overlap_set=temporal_overlap_set,
            cluster_confidence_map=cluster_confidence_map,
            exclusion_sources=exclusion_sources)

    def write_agglom_gap_report(self, tid_to_reid, tracklets, fps):
        """Quantify would_merge miss-links blocked by the agglom threshold gap."""
        rows = getattr(self, '_miss_link_rows', None)
        if not rows:
            return
        still_split = []
        for r in rows:
            if r.get('would_merge') != 1:
                continue
            ta, tb = r['tid_a'], r['tid_b']
            if tid_to_reid.get(ta, -1) != tid_to_reid.get(tb, -2):
                still_split.append(r)

        groups: dict = defaultdict(list)
        for tid, rid in tid_to_reid.items():
            t = tracklets.get(tid)
            if t is not None:
                groups[rid].append(t)

        gdata = {}
        for rid, tlist in groups.items():
            intervals = []
            frames = []
            pxs = []
            pys = []
            feats = []
            for t in tlist:
                if t.start_frame is not None and t.end_frame is not None:
                    intervals.append((t.start_frame, t.end_frame))
                    frames.extend([t.start_frame, t.end_frame])
                if t.median_pitch_x is not None and t.median_pitch_y is not None:
                    pxs.append(t.median_pitch_x)
                    pys.append(t.median_pitch_y)
                if t.mean_feat is not None:
                    feats.append(t.mean_feat)
            if feats:
                centroid = np.mean(feats, axis=0)
                norm = np.linalg.norm(centroid)
                centroid = centroid / norm if norm > 1e-8 else centroid
            else:
                centroid = None
            gdata[rid] = {
                'intervals': intervals,
                'start': min(frames) if frames else 0,
                'end': max(frames) if frames else 0,
                'median_pitch_x': float(np.median(pxs)) if pxs else None,
                'median_pitch_y': float(np.median(pys)) if pys else None,
                'centroid': centroid,
            }

        lo, hi = self._pipeline.CFG.MERGE_THRESHOLD, self._pipeline.CFG.AGGLOM_THRESHOLD
        below = sum(1 for r in still_split if lo <= (r.get('emb_sim') or 0) < hi)
        above_rows = [r for r in still_split if (r.get('emb_sim') or 0) >= hi]

        reason_counts = Counter({
            'temporal_overlap': 0,
            'position_veto': 0,
            'below_centroid': 0,
            'unknown': 0,
        })
        for r in above_rows:
            ta, tb = r['tid_a'], r['tid_b']
            ra, rb = tid_to_reid.get(ta), tid_to_reid.get(tb)
            ga, gb = gdata.get(ra), gdata.get(rb)
            tA, tB = tracklets.get(ta), tracklets.get(tb)

            if ga and gb and self._pipeline._groups_overlap(ga, gb):
                reason_counts['temporal_overlap'] += 1
                continue

            pos_veto = False
            if ga and gb and ga.get('median_pitch_x') is not None and gb.get('median_pitch_x') is not None:
                pos_veto = not self._pipeline._group_position_ok(ga, gb, fps)
            elif tA and tB and tA.median_pitch_x is not None and tB.median_pitch_x is not None:
                dist = ((tA.median_pitch_x - tB.median_pitch_x) ** 2 +
                        (tA.median_pitch_y - tB.median_pitch_y) ** 2) ** 0.5
                pos_veto = dist > self._pipeline.CFG.POSITION_MAX_DRIFT_CAP_M

            if pos_veto:
                reason_counts['position_veto'] += 1
                continue

            if ga and gb and ga.get('centroid') is not None and gb.get('centroid') is not None:
                centroid_sim = float(np.dot(ga['centroid'], gb['centroid']))
                if centroid_sim < self._pipeline.CFG.AGGLOM_THRESHOLD:
                    reason_counts['below_centroid'] += 1
                    continue

            reason_counts['unknown'] += 1

        print(f"[fix] agglom gap (emb_sim < {hi:.2f}): {below} pairs — "
              "below agglom threshold, expected")
        print(f"[fix] agglom gap (emb_sim >= {hi:.2f}): {len(above_rows)} pairs "
              "broken down by block reason:")
        print(f"[fix]   temporal_overlap : {reason_counts['temporal_overlap']:2d}  "
              "(correct — real same-frame collision)")
        print(f"[fix]   position_veto    : {reason_counts['position_veto']:2d}  "
              "(correct — pitch drift too large)")
        print(f"[fix]   below_centroid   : {reason_counts['below_centroid']:2d}  "
              "(investigate if > 0)")
        print(f"[fix]   unknown          : {reason_counts['unknown']:2d}  "
              "(investigate if > 0)")

    def write_reid_miss_links(self, tracklets, tid_to_reid, exclusions, fps,
                              max_gap: int = 600, min_emb: float = 0.55,
                              temporal_overlap_set: Optional[Set[Tuple[int,int]]] = None,
                              cluster_confidence_map: Optional[dict] = None,
                              exclusion_sources: Optional[dict] = None):
        """
        High-similarity temporal neighbours assigned different reid_ids —
        explains why the same player was not recognised across fragments.
        """
        rows = self._build_miss_link_rows(
            tracklets, tid_to_reid, exclusions, fps,
            max_gap=max_gap, min_emb=min_emb,
            temporal_overlap_set=temporal_overlap_set,
            cluster_confidence_map=cluster_confidence_map,
            exclusion_sources=exclusion_sources)
        self._pipeline._write_csv(self.debug_dir / 'reid_miss_links.csv', rows)
        n_would = sum(1 for r in rows if r['would_merge'])
        print(f"[debug] reid_miss_links.csv ({len(rows)} pairs, "
              f"{n_would} would_merge but split)")
        would_merge_rows = [r for r in rows if r.get('would_merge') == 1]
        reason_counts = Counter(r.get('reject_reason', 'unknown') for r in would_merge_rows)
        print(f"[fix] miss-links would_merge=1 breakdown ({len(would_merge_rows)} pairs):")
        for reason, count in reason_counts.most_common():
            print(f"[fix]   {reason}: {count}")

    def write_problem_summary(self, tracklets, tid_to_reid, tc_count):
        s = self.summary
        lines = [
            "=" * 70,
            "  PIPELINE PROBLEM SUMMARY  (v12.1-fix)",
            "=" * 70, "",
            f"[0] PITCH coord shift: x={-s['pitch_shift_x']:.1f}m, y={-s['pitch_shift_y']:.1f}m",
            "",
            f"[1] IDENTITY CONDITIONER: {'enabled' if s['conditioner_enabled'] else 'disabled'}",
            f"    extra constraints added : {s['conditioner_extra_constraints']}",
            f"    forced GK merge sets    : {s['conditioner_forced_merges']}",
            "",
            f"[2] TEMPORAL CONFLICTS: {tc_count}",
            "",
            f"[N] JERSEY NUMBER HINTS: {s.get('n_jersey_number_hints', 0)} tracklets with likelihood > 0.35",
            "",
            f"[3] ZOOM EVENTS: {s['n_zoom_events_detected']} distinct, "
            f"{s['n_zoom_splits_avoided']} false splits avoided",
            "",
            f"[4] SHORT TRACKLET ABSORPTION: {s['n_short_absorbed']} absorbed",
            "",
            f"[5] OVERCROWDING: {s['n_overcrowded_windows']} windows >11 players/team",
            "",
            f"[6] PLAYER ASSIGNMENT: {s['n_players_assigned']} assigned  "
            f"(see player_assignments.csv for justifications)",
            "",
            "[7] DEBUG ARTIFACTS (new in v12.1 debug pass):",
            "    pipeline_stages.csv      — counters after each stage",
            "    gallery_coverage.csv   — per-tracklet embedding/body coverage",
            "    merge_log.csv              — pairwise merge decisions + body_sim",
            "    match_candidates.csv       — top-5 candidates per tracklet in graph match",
            "    pair_score_rejects.csv     — hard rejects (cross_team, position_veto, …)",
            "    reid_miss_links.csv        — high-sim pairs split into different reid_ids",
            "    tracklet_identity_profile.csv — per-tracklet learned features/team/position",
            "    reid_identity_profile.csv  — per-reid aggregated identity",
            "    zoom_team_handoff.csv      — enter/exit zoom team inheritance",
            "    forced_merge_audit.csv     — temporal overlap inside GK forced sets",
            "    graph_match_components.csv — overlap within each reid after match",
            "    agglomerative_log.csv      — post-match group merges",
            "    identity_audit.csv         — final overlap + body-feat coverage per reid",
            "    conditioner_step_summary.json — per-step conditioner metrics",
            "",
            "  Role / team source: cls_name and pitch_team fields in JSONL",
            "=" * 70,
        ]
        (self.debug_dir / 'problem_summary.txt').write_text('\n'.join(lines), encoding='utf-8')
        for line in lines:
            print(line)

    def write_pipeline_summary(self, extra=None):
        if extra:
            self.summary.update(extra)
        (self.debug_dir / 'pipeline_summary.json').write_text(
            json.dumps(self.summary, indent=2), encoding='utf-8')

    # ── v12.2: Reliability scoring exports ────────────────────────────────

    def write_tracklet_quality(self, tracklets: dict):
        """Export per-tracklet quality scores."""
        rows = []
        for tid, t in sorted(tracklets.items()):
            dur = ((t.end_frame or 0) - (t.start_frame or 0) + 1)
            is_zoom = self._pipeline._is_zoom_fragment(t)
            rows.append({
                'track_id': tid,
                'quality_score': round(t.quality_score, 4),
                'zoom_uncertainty': round(t.zoom_uncertainty, 4),
                'edge_ratio': round(t.edge_ratio, 4),
                'occlusion_ratio': round(t.occlusion_ratio, 4),
                'is_zoom_fragment': int(is_zoom),
                'n_dets': len(t.dets),
                'dur_frames': dur,
                'team': t.team,
                'role': t.role,
                'is_gk': int(t.is_goalkeeper),
            })
        self._pipeline._write_csv(self.debug_dir / 'tracklet_quality.csv', rows)
        print(f"[debug] tracklet_quality.csv ({len(rows)} rows)")

    def write_cluster_confidence(self, cluster_conf: list, tlist: list):
        """Export per-cluster (per-root) confidence after graph matching."""
        rows = []
        seen_roots = set()
        for i, t in enumerate(tlist):
            # find root through parent traversal (simplified — use cluster index)
            root_idx = i  # we write per-tracklet with its root's confidence
            ci = cluster_conf[i]
            rows.append({
                'track_id': t.track_id,
                'cluster_confidence': round(ci, 4),
                'confidence_tier': ('high' if ci >= self._pipeline.CFG.MERGE_HIGH_CONFIDENCE_MIN
                                    else 'medium' if ci >= self._pipeline.CFG.MERGE_MEDIUM_CONFIDENCE_MIN
                                    else 'low'),
                'is_frozen': int(ci < self._pipeline.CFG.CLUSTER_CONF_FREEZE_THRESHOLD),
            })
        self._pipeline._write_csv(self.debug_dir / 'cluster_confidence.csv', rows)
        print(f"[debug] cluster_confidence.csv ({len(rows)} tracklets)")

    def write_merge_risk_audit(self, merge_edge_map: dict):
        """Export merge risk audit for all merged pairs."""
        rows = []
        for (ta, tb), edata in sorted(merge_edge_map.items()):
            rows.append({
                'tid_a': ta,
                'tid_b': tb,
                'merge_confidence': round(edata.get('merge_conf', 0), 4),
                'merge_risk': round(edata.get('merge_risk', 0), 4),
                'risk_reason': edata.get('risk_reason', ''),
                'weighted_score': round(edata.get('weighted', 0), 4),
                'emb_sim': round(edata.get('emb_sim', 0), 4),
                'gap_frames': edata.get('gap_frames', 0),
                'confidence_tier': (
                    'high' if edata.get('merge_conf', 0) >= self._pipeline.CFG.MERGE_HIGH_CONFIDENCE_MIN
                    else 'medium' if edata.get('merge_conf', 0) >= self._pipeline.CFG.MERGE_MEDIUM_CONFIDENCE_MIN
                    else 'low'
                ),
            })
        self._pipeline._write_csv(self.debug_dir / 'merge_risk_audit.csv', rows)
        print(f"[debug] merge_risk_audit.csv ({len(rows)} merges)")

    def write_temporal_overlap_exclusions_csv(
            self,
            temporal_overlap_pairs: List[Tuple[int, int, int, int, float, int, int, int, int, str, str, float]],
        ):
            """Write temporally-overlapping pairs to CSV for diagnosis.

            Each entry: (tid_a, tid_b, overlap_frames, shorter_dur_frames,
                          overlap_frac, start_a, end_a, start_b, end_b,
                          team_a, team_b, emb_sim)
            """
            rows = []
            for (tid_a, tid_b, overlap_frames, shorter_dur, overlap_frac,
                 s_a, e_a, s_b, e_b, team_a, team_b, emb_sim) in temporal_overlap_pairs:
                # ── Fix 2: would_merge — same team + emb_sim >= threshold
                same_team = (team_a not in (self._pipeline.UNKNOWN, self._pipeline.REFEREE)
                             and team_a == team_b)
                would_merge = 1 if (emb_sim is not None
                                    and emb_sim >= self._pipeline.CFG.MERGE_THRESHOLD
                                    and same_team) else 0
                # ── Fix 2: conflict_type bucket
                if overlap_frames <= 5:
                    conflict_type = "boundary_bleed"
                elif overlap_frames <= 30:
                    conflict_type = "short_overlap"
                else:
                    conflict_type = "long_overlap"
                rows.append({
                    'tid_a': tid_a,
                    'tid_b': tid_b,
                    'overlap_frames': overlap_frames,
                    'shorter_dur_frames': shorter_dur,
                    'overlap_frac': round(overlap_frac, 4),
                    'start_a': s_a,
                    'end_a': e_a,
                    'start_b': s_b,
                    'end_b': e_b,
                    'team_a': team_a,
                    'team_b': team_b,
                    'emb_sim': round(emb_sim, 4) if emb_sim is not None else '',
                    'would_merge': would_merge,
                    'conflict_type': conflict_type,
                })
            self._pipeline._write_csv(self.debug_dir / 'temporal_overlap_exclusions.csv', rows)
            print(f"[debug] temporal_overlap_exclusions.csv ({len(rows)} rows)")
            # ── Fix 2: histogram summary
            if rows:
                overlap_vals = [r['overlap_frames'] for r in rows]
                buckets = [(1, 5), (6, 15), (16, 30), (31, 60), (61, 999)]
                print("[fix] temporal overlap exclusion histogram:")
                for lo, hi in buckets:
                    n = sum(1 for v in overlap_vals if lo <= v <= hi)
                    print(f"[fix]   {lo:>3}–{hi:<3} frames: {n} pairs")
                high_sim = [r for r in rows
                            if r['emb_sim'] != ''
                            and float(r['emb_sim']) >= 0.65]
                print(f"[fix]   {len(high_sim)} pairs have emb_sim >= 0.65 "
                      f"(potential missed links)")
                would_count = sum(1 for r in rows if r['would_merge'])
                print(f"[fix]   {would_count} pairs have would_merge=1 "
                      f"(same team + emb_sim >= {self._pipeline.CFG.MERGE_THRESHOLD})")

    def write_identity_stability(self, tracklets: dict, tid_to_reid: dict):
        """Export per-reid identity stability metrics."""
        groups: dict = defaultdict(list)
        for tid, rid in tid_to_reid.items():
            if tid in tracklets:
                groups[rid].append(tracklets[tid])

        rows = []
        for rid, tlist in sorted(groups.items()):
            qualities = [getattr(t, 'quality_score', 0.5) for t in tlist]
            zoom_unc  = [getattr(t, 'zoom_uncertainty', 0.0) for t in tlist]
            mean_q = float(np.mean(qualities)) if qualities else 0.5
            max_zu = float(max(zoom_unc)) if zoom_unc else 0.0
            n_zoom = sum(1 for t in tlist if self._pipeline._is_zoom_fragment(t))

            teams = Counter(t.team for t in tlist)
            roles = Counter(t.role for t in tlist)
            rows.append({
                'reid_id': rid,
                'n_tracklets': len(tlist),
                'mean_quality': round(mean_q, 4),
                'min_quality': round(min(qualities), 4) if qualities else 0,
                'max_zoom_uncertainty': round(max_zu, 4),
                'n_zoom_fragments': n_zoom,
                'dominant_team': teams.most_common(1)[0][0],
                'team_purity': round(teams.most_common(1)[0][1] / len(tlist), 3),
                'dominant_role': roles.most_common(1)[0][0],
            })
        self._pipeline._write_csv(self.debug_dir / 'identity_stability.csv', rows)
        print(f"[debug] identity_stability.csv ({len(rows)} identities)")

    def write_detailed_tracklet_log(
            self,
            tracklets: dict,
            tid_to_reid: dict,
            assignments: Optional[dict],
        ):
            """
            One JSONL row per (reid_id, contiguous detection interval).

            'Contiguous' = gap between consecutive frames of the same reid_id
            is <= 5 frames. Larger gaps produce a new row (player left view and
            re-appeared).

            Fields: reid_id, track_ids, interval_start, interval_end,
            interval_dur_frames, n_dets, team, role, is_gk, gk_conf,
            median_pitch_x, median_pitch_y, pitch_zone, median_speed_kmh,
            assigned_player_name, assigned_player_jersey, assigned_position,
            assign_conf, assign_justification
            """
            GAP_THRESHOLD = 5

            # Collect (frame, tid) per reid_id across all tracklets
            reid_frames: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
            for tid, t in tracklets.items():
                rid = tid_to_reid.get(tid, tid)
                for d in t.dets:
                    fi = d.get('frame')
                    if fi is not None:
                        reid_frames[rid].append((fi, tid))

            out_path = self.debug_dir / 'detailed_tracklet_debug.jsonl'
            with open(out_path, 'w', encoding='utf-8') as f:
                for rid in sorted(reid_frames):
                    sorted_pairs = sorted(reid_frames[rid])   # (frame, tid)

                    # Split into contiguous intervals
                    intervals: List[List[Tuple[int, int]]] = []
                    cur: List[Tuple[int, int]] = [sorted_pairs[0]]
                    for prev, nxt in zip(sorted_pairs, sorted_pairs[1:]):
                        if nxt[0] - prev[0] <= GAP_THRESHOLD:
                            cur.append(nxt)
                        else:
                            intervals.append(cur)
                            cur = [nxt]
                    intervals.append(cur)

                    asgn = (assignments or {}).get(rid, {})

                    for interval in intervals:
                        frames_in = [p[0] for p in interval]
                        tids_in   = list({p[1] for p in interval})
                        i_start   = min(frames_in)
                        i_end     = max(frames_in)

                        # Gather detections for this interval
                        dets_in: List[Tuple['Tracklet', dict]] = []
                        for tid in tids_in:
                            t = tracklets.get(tid)
                            if t is None:
                                continue
                            for d in t.dets:
                                fi = d.get('frame')
                                if fi is not None and i_start <= fi <= i_end:
                                    dets_in.append((t, d))

                        if not dets_in:
                            continue

                        speeds = [d.get('speed_kmh', 0) for _, d in dets_in
                                if d.get('speed_kmh') is not None]
                        pxs    = [self._pipeline._normalize_pitch_x(d.get('pitch_x')) for _, d in dets_in]
                        pxs    = [v for v in pxs if v is not None]
                        pys    = [self._pipeline._pf(d.get('pitch_y')) for _, d in dets_in]
                        pys    = [v for v in pys if v is not None]
                        med_px = float(np.median(pxs)) if pxs else None
                        med_py = float(np.median(pys)) if pys else None

                        rep_trk = dets_in[0][0]
                        zone    = self._pipeline._pitch_zone(med_px, med_py,
                                            rep_trk.median_cx, rep_trk.median_cy)

                        row = {
                            'reid_id':                rid,
                            'track_ids':              sorted(tids_in),
                            'interval_start':         i_start,
                            'interval_end':           i_end,
                            'interval_dur_frames':    i_end - i_start + 1,
                            'n_dets':                 len(dets_in),
                            'team':                   rep_trk.team,
                            'role':                   rep_trk.role,
                            'is_gk':                  bool(rep_trk.is_goalkeeper),
                            'gk_conf':                round(rep_trk.gk_confidence, 4),
                            'median_pitch_x':         round(med_px, 2) if med_px is not None else None,
                            'median_pitch_y':         round(med_py, 2) if med_py is not None else None,
                            'pitch_zone':             zone,
                            'median_speed_kmh':       round(float(np.median(speeds)), 2) if speeds else 0,
                            'assigned_player_name':   asgn.get('name'),
                            'assigned_player_jersey': asgn.get('jersey'),
                            'assigned_position':      asgn.get('position'),
                            'assign_conf':            asgn.get('confidence'),
                            'assign_justification':   asgn.get('justification', ''),
                        }
                        f.write(json.dumps(row) + '\n')

            print(f"[debug] detailed_tracklet_debug.jsonl created (interval-grouped)")

    def _close_all(self):
        for fh in self._open.values():
            try: fh.flush(); fh.close()
            except Exception: pass

    def close(self):
        self._close_all()
