"""
SquadRegistry — assign squad players to reid groups.
Extracted from player_reid_pipeline.py for modularity.
"""

from __future__ import annotations

from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple

import numpy as np

from reid_squad_data import POSITION_ZONES


def _normalise_score_map(score_map: dict) -> dict:
    """Normalise each reid group's score vector so max = 1.0.
    Preserves relative ranking; prevents min_score gate from rejecting
    valid assignments in crowded-position squads.
    [reid_squad_registry.py — FIX-5]
    """
    for rid, scores in score_map.items():
        if not scores:
            continue
        max_sc = max(scores.values())
        if max_sc > 1e-6:
            for pi in scores:
                scores[pi] /= max_sc
    return score_map


class SquadRegistry:
    def __init__(self, team_a_squad, team_b_squad,
                 team_a_name='JS Kabylie', team_b_name='Olympique Akbou'):
        self.team_a_name      = team_a_name
        self.team_b_name      = team_b_name
        self.team_a_by_jersey = {p["jersey"]: p for p in team_a_squad if p["jersey"]}
        self.team_b_by_jersey = {p["jersey"]: p for p in team_b_squad if p["jersey"]}
        self.team_a_squad     = team_a_squad
        self.team_b_squad     = team_b_squad
        print(f"[squad] {team_a_name}: {len(team_a_squad)} players")
        print(f"[squad] {team_b_name}: {len(team_b_squad)} players")
        # Deferred import to avoid circular dependency
        import player_reid_pipeline as _pipeline
        self._pipeline = _pipeline

    # ── Spatial position priors (relative coords: team attacks +x) ─────────
    # Each squad position maps to a Gaussian prior: centre (m) and std (m).
    # These are SOFT — the data can override them for position-switching players.
    POSITION_PRIORS = {
        'GK':  {'cx': -48.0, 'sx': 6.0,  'cy': 0.0,  'sy': 14.0},
        'LB':  {'cx': -30.0, 'sx': 14.0, 'cy': -22.0, 'sy': 10.0},
        'CB':  {'cx': -33.0, 'sx': 12.0, 'cy': 0.0,  'sy': 14.0},
        'RB':  {'cx': -30.0, 'sx': 14.0, 'cy': 22.0,  'sy': 10.0},
        'DM':  {'cx': -8.0,  'sx': 18.0, 'cy': 0.0,  'sy': 16.0},
        'CM':  {'cx': 2.0,   'sx': 20.0, 'cy': 0.0,  'sy': 16.0},
        'AM':  {'cx': 14.0,  'sx': 20.0, 'cy': 0.0,  'sy': 16.0},
        'LW':  {'cx': 28.0,  'sx': 16.0, 'cy': -20.0, 'sy': 12.0},
        'ST':  {'cx': 36.0,  'sx': 16.0, 'cy': 0.0,  'sy': 14.0},
        'RW':  {'cx': 28.0,  'sx': 16.0, 'cy': 20.0,  'sy': 12.0},
        'Unknown': {'cx': 0.0, 'sx': 35.0, 'cy': 0.0, 'sy': 25.0},
    }
    TEMPORAL_SCORE_SIGMA_M = 16.0  # spatial bandwidth for per-frame scoring
    EM_REFINE_PASSES = 2           # update priors and reassign

    def _to_rel(self, pitch_x, pitch_y, attacks_right: bool):
        """Convert absolute pitch coords to relative coords (team attacks +x)."""
        if attacks_right:
            return pitch_x, pitch_y
        else:
            return -pitch_x, -pitch_y

    def _rel_to_abs(self, rel_x, rel_y, attacks_right: bool):
        """Convert relative coords back to absolute pitch coords."""
        if attacks_right:
            return rel_x, rel_y
        else:
            return -rel_x, -rel_y

    def _group_appearance(self, tlist):
        """Iteration 5: mean (L2-normalised) embedding and mean torso-colour
        histogram for a reid group. Returns (emb|None, color|None).
        [reid_squad_registry.py]
        """
        embs = [t.mean_feat for t in tlist
                if getattr(t, 'mean_feat', None) is not None]
        cols = [t.torso_color_hist for t in tlist
                if getattr(t, 'torso_color_hist', None) is not None]
        emb = None
        if embs:
            emb = np.mean(np.stack(embs), axis=0)
            n = np.linalg.norm(emb)
            if n > 1e-8:
                emb = emb / n
        col = None
        if cols:
            col = np.mean(np.stack(cols), axis=0).astype('float32')
        return emb, col

    def _blend_appearance_scores(self, team_rids, groups, squad, rid_assign, score_map):
        """Iteration 5 Task B: fold embedding + torso-colour similarity into the
        position-only score_map. Player prototypes are built from the current
        (position-derived) assignment, so appearance separates same-position
        team-mates the spatial prior cannot. [reid_squad_registry.py]
        """
        try:
            import cv2
        except Exception:
            cv2 = None
        CFG = self._pipeline.CFG
        w_pos = getattr(CFG, 'SQUAD_W_POSITION', 0.40)
        w_emb = getattr(CFG, 'SQUAD_W_EMBEDDING', 0.40)
        w_col = getattr(CFG, 'SQUAD_W_COLOR', 0.20)
        g_emb, g_col = {}, {}
        for rid in team_rids:
            e, c = self._group_appearance(groups.get(rid, []))
            g_emb[rid] = e
            g_col[rid] = c
        p_embs, p_cols = defaultdict(list), defaultdict(list)
        for rid, pi in rid_assign.items():
            if g_emb.get(rid) is not None:
                p_embs[pi].append(g_emb[rid])
            if g_col.get(rid) is not None:
                p_cols[pi].append(g_col[rid])
        proto_emb, proto_col = {}, {}
        for pi, lst in p_embs.items():
            v = np.mean(np.stack(lst), axis=0)
            n = np.linalg.norm(v)
            proto_emb[pi] = v / n if n > 1e-8 else v
        for pi, lst in p_cols.items():
            proto_col[pi] = np.mean(np.stack(lst), axis=0).astype('float32')
        for rid in team_rids:
            sc = score_map.get(rid, {})
            ge, gc = g_emb.get(rid), g_col.get(rid)
            for pi in list(sc.keys()):
                terms = [(w_pos, sc[pi])]
                if ge is not None and pi in proto_emb:
                    cos = float(np.dot(ge, proto_emb[pi]))
                    emb01 = max(0.0, min(1.0, (cos + 1.0) / 2.0))
                    terms.append((w_emb, emb01))
                if cv2 is not None and gc is not None and pi in proto_col:
                    cs = float(cv2.compareHist(gc, proto_col[pi], cv2.HISTCMP_CORREL))
                    terms.append((w_col, max(0.0, min(1.0, cs))))
                wsum = sum(w for w, _ in terms)
                if wsum > 1e-8:
                    sc[pi] = sum(w * v for w, v in terms) / wsum

    def assign_players(self, tracklets: dict, tid_to_reid: dict, debug=None) -> dict:
        """v13 — Temporal belief-state squad assignment with position priors.

        Every ReID group is matched to a real squad player using per-frame
        spatial observations.  Position priors are SOFT guidance — a defender
        who spends the match up front will be matched to a forward.
        """
        print("[squad] assigning players to reid groups (temporal-prior) …")
        groups: dict = defaultdict(list)
        for tid, rid in tid_to_reid.items():
            if tid in tracklets:
                groups[rid].append(tracklets[tid])

        # ── Determine team attacking direction from GK positions ────────────
        gk_side_votes: dict = defaultdict(list)
        for _rid, tlist in groups.items():
            for t in tlist:
                if (t.is_goalkeeper
                        and t.team in (self._pipeline.TEAM_A, self._pipeline.TEAM_B)
                        and t.median_pitch_x is not None):
                    gk_side_votes[t.team].append(
                        'left' if t.median_pitch_x < 0 else 'right')

        team_attacks_right = {
            self._pipeline.TEAM_A: True,
            self._pipeline.TEAM_B: False,
        }
        for tm in (self._pipeline.TEAM_A, self._pipeline.TEAM_B):
            if gk_side_votes[tm]:
                side = Counter(gk_side_votes[tm]).most_common(1)[0][0]
                team_attacks_right[tm] = (side == 'left')

        if (not gk_side_votes[self._pipeline.TEAM_A]
                and gk_side_votes[self._pipeline.TEAM_B]):
            team_attacks_right[self._pipeline.TEAM_A] = (
                not team_attacks_right[self._pipeline.TEAM_B])
        elif (not gk_side_votes[self._pipeline.TEAM_B]
              and gk_side_votes[self._pipeline.TEAM_A]):
            team_attacks_right[self._pipeline.TEAM_B] = (
                not team_attacks_right[self._pipeline.TEAM_A])

        # ── Pre-compute group metadata + per-frame observations ─────────────
        group_meta: dict = {}
        group_obs_list: Dict[int, List[Tuple[float, float, float]]] = {}

        for rid, tlist in groups.items():
            team_counter = Counter(t.team for t in tlist)
            team = team_counter.most_common(1)[0][0]
            if team == self._pipeline.UNKNOWN:
                for ct in (self._pipeline.TEAM_A, self._pipeline.TEAM_B):
                    if team_counter[ct] >= max(2, len(tlist) // 4):
                        team = ct; break
            is_gk = any(t.is_goalkeeper for t in tlist)

            obs = []
            pxs = []
            for t in tlist:
                if (t.median_pitch_x is not None
                        and t.median_pitch_y is not None
                        and t.start_frame is not None):
                    mid_f = (t.start_frame + (t.end_frame or t.start_frame)) // 2
                    obs.append((float(mid_f), t.median_pitch_x, t.median_pitch_y))
                    pxs.append(t.median_pitch_x)
            obs.sort()
            group_obs_list[rid] = obs

            frames_all = (
                [t.start_frame for t in tlist if t.start_frame is not None]
                + [t.end_frame for t in tlist if t.end_frame is not None])

            zone_votes = []
            for t in tlist:
                z = self._pipeline._pitch_zone(
                    t.median_pitch_x, t.median_pitch_y, t.median_cx, t.median_cy)
                if '_' in z:
                    v_zone, h_zone = z.split('_', 1)
                else:
                    v_zone, h_zone = z, 'center'
                defends_right = not team_attacks_right.get(team, True)
                if defends_right:
                    v_zone = ('off' if v_zone == 'top' else
                              'def' if v_zone == 'bottom' else v_zone)
                    h_zone = ('right' if h_zone == 'left' else
                              'left' if h_zone == 'right' else h_zone)
                else:
                    v_zone = ('def' if v_zone == 'top' else
                              'off' if v_zone == 'bottom' else v_zone)
                zone_votes.append(f"{v_zone}_{h_zone}")

            group_meta[rid] = {
                'team': team,
                'is_gk': is_gk,
                'n_tracklets': len(tlist),
                'pitch_zone': (Counter(zone_votes).most_common(1)[0][0]
                               if zone_votes else 'mid_center'),
                'median_px': float(np.median(pxs)) if pxs else None,
                'median_py': float(np.median(
                    [t.median_pitch_y for t in tlist
                     if t.median_pitch_y is not None])) if any(
                    t.median_pitch_y is not None for t in tlist) else None,
                'frame_range': (f"{min(frames_all)}-{max(frames_all)}"
                                if frames_all else ''),
                'px_summary': f"{float(np.median(pxs)):.2f}m" if pxs else "N/A",
            }

            # Iteration 6: GK team follows defensive SIDE, not jersey colour.
            # The GK kit matches neither outfield prototype, so per-tracklet
            # colour votes are noise and flip across camera cuts. Anchor the
            # keeper to whichever goal it occupies (persistent within segment).
            if (getattr(self._pipeline.CFG, 'GK_SLOT_ENFORCED', False)
                    and is_gk and group_meta[rid]['median_px'] is not None):
                _left_team = (self._pipeline.TEAM_A
                              if team_attacks_right.get(self._pipeline.TEAM_A, True)
                              else self._pipeline.TEAM_B)
                _right_team = (self._pipeline.TEAM_B
                               if _left_team == self._pipeline.TEAM_A
                               else self._pipeline.TEAM_A)
                group_meta[rid]['team'] = (
                    _left_team if group_meta[rid]['median_px'] < 0 else _right_team)

        # ── Per-team constraint-graph global assignment ─────────────────────
        assignments: dict = {}
        assigned_rids: Set[int] = set()


        for team in (self._pipeline.TEAM_A, self._pipeline.TEAM_B):
            squad = (self.team_a_squad if team == self._pipeline.TEAM_A
                     else self.team_b_squad)
            team_name = (self.team_a_name if team == self._pipeline.TEAM_A
                         else self.team_b_name)
            attacks_right = team_attacks_right.get(team, True)

            team_rids = sorted(
                [rid for rid, m in group_meta.items() if m['team'] == team],
                key=lambda r: group_meta[r]['n_tracklets'],
                reverse=True)
            if not team_rids:
                continue

            gk_rids  = [r for r in team_rids if group_meta[r]['is_gk']]
            out_rids = [r for r in team_rids if not group_meta[r]['is_gk']]
            print(f"[squad] team={team}  outfield={len(out_rids)}  gk={len(gk_rids)}  "
                  f"attacks_right={attacks_right}")

            # ── Score each ReID group against each squad player ──────────────
            score_map: Dict[int, Dict[int, float]] = {}

            for rid in team_rids:
                obs = group_obs_list.get(rid, [])
                score_map[rid] = {}
                if not obs:
                    continue
                rel_obs = [(f, *self._to_rel(px, py, attacks_right))
                           for f, px, py in obs]

                for pi, p in enumerate(squad):
                    if p.get('jersey') is None:
                        continue
                    prior = self.POSITION_PRIORS.get(
                        p.get('position', 'Unknown'),
                        self.POSITION_PRIORS['Unknown'])
                    pcx, psx = prior['cx'], prior['sx']
                    pcy, psy = prior['cy'], prior['sy']

                    scores = []
                    for _f, rx, ry in rel_obs:
                        zx = ((rx - pcx) / psx) ** 2
                        zy = ((ry - pcy) / psy) ** 2
                        scores.append(float(np.exp(-0.5 * (zx + zy))))
                    score_map[rid][pi] = float(np.mean(scores)) if scores else 0.0

                    # ── Task B: GK RIDs must never be assigned to outfield slots ──
                    if (group_meta[rid]['is_gk']
                            and p.get('position', '') != 'GK'
                            and getattr(self._pipeline.CFG, 'GK_SLOT_ENFORCED', False)):
                        score_map[rid][pi] = 0.0

                # ── Fix 5C: Jersey number hint bonus ─────────────────────
                # Retrieve jersey_number_likelihood for this reid group
                rids_members = groups.get(rid, [])
                max_jnl = max(
                    (getattr(t, 'jersey_number_likelihood', 0.0) for t in rids_members),
                    default=0.0)
                min_jnl_thresh = getattr(self._pipeline.CFG, 'SQUAD_JERSEY_NUMBER_MIN_LIKELIHOOD', 0.35)
                bonus = getattr(self._pipeline.CFG, 'SQUAD_JERSEY_NUMBER_BONUS', 0.08)
                if max_jnl > min_jnl_thresh and bonus > 0:
                    for pi in score_map.get(rid, {}):
                        score_map[rid][pi] += bonus

            # ── FIX-5: Normalise per-group score vectors so max=1.0 ──────────
            # Prevents valid assignments from being rejected when both teams
            # have many players with similar positions (crowded score space).
            score_map = _normalise_score_map(score_map)

            # ── EM Refinement: blend empirical centres with priors ───────────
            rid_assign: Dict[int, int] = {}
            # Bootstrap: greedy many-to-one (no player caps yet)
            flat: List[Tuple[float, int, int]] = []
            for rid in team_rids:
                for pi, sc in score_map.get(rid, {}).items():
                    if sc > 0.01:
                        flat.append((sc, rid, pi))
            flat.sort(key=lambda x: -x[0])
            for _sc, rid, pi in flat:
                if rid in rid_assign:
                    continue
                rid_assign[rid] = pi

            for _refine_pass in range(self.EM_REFINE_PASSES):
                player_obs: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
                for rid, pi in rid_assign.items():
                    obs = group_obs_list.get(rid, [])
                    for _f, px, py in obs:
                        rx, ry = self._to_rel(px, py, attacks_right)
                        player_obs[pi].append((rx, ry))
                if not player_obs:
                    break

                changed = False
                for rid in team_rids:
                    obs = group_obs_list.get(rid, [])
                    if not obs:
                        continue
                    rel_obs = [(f, *self._to_rel(px, py, attacks_right))
                               for f, px, py in obs]
                    for pi, p in enumerate(squad):
                        if p.get('jersey') is None:
                            continue
                        prior = self.POSITION_PRIORS.get(
                            p.get('position', 'Unknown'),
                            self.POSITION_PRIORS['Unknown'])
                        pcx, pcy = prior['cx'], prior['cy']
                        emp = player_obs.get(pi)
                        if emp and len(emp) >= 2:
                            ecx = float(np.mean([e[0] for e in emp]))
                            ecy = float(np.mean([e[1] for e in emp]))
                            blend_cx = 0.70 * ecx + 0.30 * pcx
                            blend_cy = 0.70 * ecy + 0.30 * pcy
                        else:
                            blend_cx, blend_cy = pcx, pcy
                        psx, psy = prior['sx'], prior['sy']
                        scores = []
                        for _f, rx, ry in rel_obs:
                            zx = ((rx - blend_cx) / psx) ** 2
                            zy = ((ry - blend_cy) / psy) ** 2
                            scores.append(float(np.exp(-0.5 * (zx + zy))))
                        new_sc = float(np.mean(scores)) if scores else 0.0
                        old_sc = score_map[rid].get(pi, 0.0)
                        if abs(new_sc - old_sc) > 0.001:
                            changed = True
                        score_map[rid][pi] = new_sc
                if not changed:
                    break

                flat2 = []
                for rid in team_rids:
                    for pi, sc in score_map.get(rid, {}).items():
                        if sc > 0.01:
                            flat2.append((sc, rid, pi))
                flat2.sort(key=lambda x: -x[0])
                new_assign: Dict[int, int] = {}
                for _sc, rid, pi in flat2:
                    if rid in new_assign:
                        continue
                    new_assign[rid] = pi
                rid_assign = new_assign

            # ── Iteration 5 Task B: fold appearance (emb + torso colour) into scores ──
            if getattr(self._pipeline.CFG, 'SQUAD_APPEARANCE_COST', False):
                self._blend_appearance_scores(
                    team_rids, groups, squad, rid_assign, score_map)
                score_map = _normalise_score_map(score_map)

            # ── Step 1: Build temporal conflict graph ────────────────────────
            # Conflict iff any pair of individual tracklet intervals between
            # two reid groups overlap by more than the tolerance (small overlaps
            # from tracker jitter are allowed).
            overlap_tolerance = getattr(
                self._pipeline.CFG, 'TEMPORAL_OVERLAP_MAX_FRAMES_GRAPH', 3)
            rid_intervals: Dict[int, list] = {}
            for rid in team_rids:
                tl = groups.get(rid, [])
                ivs = []
                for t in tl:
                    if t.start_frame is not None and t.end_frame is not None:
                        fs = int(t.start_frame)
                        fe = int(t.end_frame)
                        if fe >= fs:
                            ivs.append((fs, fe))
                if ivs:
                    rid_intervals[rid] = sorted(ivs)

            conflict_set: Set[frozenset] = set()
            rid_list = list(rid_intervals.keys())
            for i in range(len(rid_list)):
                for j in range(i + 1, len(rid_list)):
                    a, b = rid_list[i], rid_list[j]
                    ivs_a = rid_intervals[a]
                    ivs_b = rid_intervals[b]
                    for s1, e1 in ivs_a:
                        for s2, e2 in ivs_b:
                            overlap = min(e1, e2) - max(s1, s2)
                            if overlap > overlap_tolerance:
                                conflict_set.add(frozenset([a, b]))
                                break
                        if frozenset([a, b]) in conflict_set:
                            break
            print(f"[squad] team={team}: {len(conflict_set)} temporal conflict pairs "
                  f"(from {len(rid_intervals)} groups with intervals, "
                  f"tolerance={overlap_tolerance}f)")

            # ── Step 2: Build compatibility clusters ─────────────────────────
            try:
                import networkx as nx
                G = nx.Graph()
                G.add_nodes_from(team_rids)
                for i in range(len(rid_list)):
                    for j in range(i + 1, len(rid_list)):
                        a, b = rid_list[i], rid_list[j]
                        if frozenset([a, b]) in conflict_set:
                            continue
                        sc_a = score_map.get(a, {})
                        sc_b = score_map.get(b, {})
                        if not sc_a or not sc_b:
                            continue
                        top_a = max(sc_a, key=sc_a.get) if sc_a else None
                        top_b = max(sc_b, key=sc_b.get) if sc_b else None
                        shared_top = (top_a == top_b and top_a is not None)
                        common = set(sc_a) & set(sc_b)
                        cos_sim = 0.0
                        if common:
                            va = np.array([sc_a.get(p, 0.0) for p in common])
                            vb = np.array([sc_b.get(p, 0.0) for p in common])
                            norm = (np.linalg.norm(va) * np.linalg.norm(vb))
                            cos_sim = float(np.dot(va, vb) / norm) if norm > 1e-8 else 0.0
                        if shared_top or cos_sim >= 0.40:
                            G.add_edge(a, b, weight=cos_sim)
                clusters = list(nx.connected_components(G))
                print(f"[squad] team={team}: {len(clusters)} compatibility clusters "
                      f"for {len(squad)} players")
            except ImportError:
                clusters = []
                print(f"[squad] team={team}: networkx unavailable, skipping clusters")

            # ── Step 3: Global ILP / constraint-aware greedy assignment ──────
            player_indices = [i for i, p in enumerate(squad)
                              if p.get('jersey') is not None]
            rid_assign = {}
            solver_used = 'none'

            try:
                import pulp
                prob = pulp.LpProblem("player_assignment", pulp.LpMaximize)
                x = {}
                for rid in team_rids:
                    x[rid] = {}
                    for pi in player_indices:
                        sc = score_map.get(rid, {}).get(pi, 0.0)
                        x[rid][pi] = pulp.LpVariable(
                            f"x_{rid}_{pi}", cat='Binary')

                prob += pulp.lpSum(
                    score_map.get(rid, {}).get(pi, 0.0) * x[rid][pi]
                    for rid in team_rids
                    for pi in player_indices)

                # Constraint 1: each reid assigned to exactly one player
                for rid in team_rids:
                    prob += pulp.lpSum(x[rid][pi] for pi in player_indices) == 1

                # Constraint 2: conflicting groups cannot share player
                for pair in conflict_set:
                    pl = list(pair)
                    if len(pl) != 2:
                        continue
                    a, b = pl
                    if a not in team_rids or b not in team_rids:
                        continue
                    for pi in player_indices:
                        prob += x[a][pi] + x[b][pi] <= 1

                # Constraint 3: soft cap per player
                MAX_FRAGS = max(6, len(team_rids) // len(player_indices) + 3)
                for pi in player_indices:
                    prob += pulp.lpSum(x[rid][pi] for rid in team_rids) <= MAX_FRAGS


                prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=30))
                status = pulp.LpStatus[prob.status]
                if status in ('Optimal', 'Feasible'):
                    rid_assign = {}
                    for rid in team_rids:
                        for pi in player_indices:
                            val = pulp.value(x[rid][pi])
                            if val is not None and val > 0.5:
                                rid_assign[rid] = pi
                                break
                    solver_used = f'ilp_{status.lower()}'
            except (ImportError, Exception) as e:
                print(f"[squad] ILP unavailable/error ({e}), using greedy solver")

            # ── Fall through to constraint-aware greedy if ILP failed ───────
            if solver_used == 'none':
                solver_used = 'greedy'
                player_asgn: Dict[int, List[int]] = defaultdict(list)
                flat_g = []
                for rid in team_rids:
                    for pi, sc in score_map.get(rid, {}).items():
                        if sc > 0.01:
                            flat_g.append((sc, rid, pi))
                flat_g.sort(key=lambda x: -x[0])
                for sc, rid, pi in flat_g:
                    if rid in rid_assign:
                        continue
                    conflict_free = True
                    for existing_rid in player_asgn.get(pi, []):
                        if frozenset([rid, existing_rid]) in conflict_set:
                            conflict_free = False
                            break
                    if conflict_free:
                        rid_assign[rid] = pi
                        player_asgn[pi].append(rid)

            print(f"[squad] team={team}: solver={solver_used} → "
                  f"{len(rid_assign)} groups assigned")

            # ── Verify: no temporal conflicts in solution ───────────────────
            for pair in conflict_set:
                pl = list(pair)
                if len(pl) == 2:
                    a, b = pl
                    if (a in rid_assign and b in rid_assign
                            and rid_assign[a] == rid_assign[b]):
                        print(f"[squad-WARN] conflict violation: "
                              f"reid={a} and reid={b} both assigned to "
                              f"player={rid_assign[a]} but overlap!")

            # ── Step 4: Propagate to unassigned rids ────────────────────────
            player_assigned_rids: Dict[int, List[int]] = defaultdict(list)
            for rid, pi in rid_assign.items():
                player_assigned_rids[pi].append(rid)

            remaining = [r for r in team_rids if r not in rid_assign]
            propagated: Dict[int, Tuple[int, float]] = {}
            for rid in remaining:
                best_pi, best_sc = None, -1.0
                for pi in player_indices:
                    sc = score_map.get(rid, {}).get(pi, 0.0)
                    if sc <= 0.01:
                        continue
                    conflict_free = all(
                        frozenset([rid, e]) not in conflict_set
                        for e in player_assigned_rids.get(pi, []))
                    if conflict_free and sc > best_sc:
                        best_pi, best_sc = pi, sc
                if best_pi is not None:
                    propagated[rid] = (best_pi, best_sc)
                    player_assigned_rids[best_pi].append(rid)

            print(f"[squad] team={team}: {len(propagated)} propagated assignments")

            # ── Player coverage diagnostic ───────────────────────────────────
            all_assigned = set(rid_assign.values()) | {pi for pi, _ in propagated.values()}
            unmatched_pl = [squad[pi]['name'] for pi in player_indices
                            if pi not in all_assigned]
            print(f"\n[squad-solution] Player coverage (team={team}):")
            for pi in player_indices:
                p = squad[pi]
                my_rids = [r for r, pi2 in rid_assign.items() if pi2 == pi]
                prop_rids = [r for r, (pi2, _) in propagated.items() if pi2 == pi]
                total = len(my_rids) + len(prop_rids)
                scores = [score_map[r].get(pi, 0) for r in my_rids + prop_rids]
                mean_sc = float(np.mean(scores)) if scores else 0.0
                # FIX-4: flag players where ALL groups have very low score
                all_low = bool(scores) and all(s < 0.25 for s in scores)
                if pi not in all_assigned:
                    tag = "**"
                elif all_low:
                    tag = "??"  # unconfirmed — all scores very low
                else:
                    tag = "  "
                unconf = " [unconfirmed]" if all_low and pi in all_assigned else ""
                print(f"  {tag} #{p['jersey']:>2} {p['name']:<25} "
                      f"prim={len(my_rids):>2}  prop={len(prop_rids):>2}  "
                      f"tot={total:>2}  mean_sc={mean_sc:.3f}{unconf}")
            if unmatched_pl:
                print(f"[squad-warn] {len(unmatched_pl)} players with ZERO assignments: "
                      f"{', '.join(unmatched_pl)}")
            else:
                print(f"[squad-ok] all {len(player_indices)} outfield players "
                      f"have >=1 reid group assigned")
            print(f"[squad-solution] ----\n")

            # ── Final: build assignment dicts ────────────────────────────────
            top_k = {}
            for rid in team_rids:
                ranked = sorted(score_map.get(rid, {}).items(),
                                key=lambda x: -x[1])[:5]
                top_k[rid] = [
                    (squad[pi]['name'],
                     squad[pi].get('position', '?'),
                     squad[pi].get('jersey', '?'),
                     round(float(sc), 4))
                    for pi, sc in ranked
                ]

            # Primary solver assignments
            for rid, pi in rid_assign.items():
                p = squad[pi]
                meta = group_meta.get(rid, {})
                zone = meta.get('pitch_zone', 'mid_center')
                n_trk = meta.get('n_tracklets', 0)
                sc = score_map[rid].get(pi, 0.0)
                tops = top_k.get(rid, [])
                gap = tops[0][3] - tops[1][3] if len(tops) >= 2 else (tops[0][3] if tops else 0.0)

                # ── Fix 3b: Minimum score gate ────────────────────────────
                min_score = getattr(self._pipeline.CFG, 'MIN_ASSIGNMENT_SCORE', 0.18)
                # Iteration 5 Task D: on-pitch reids must take a slot (no Unknown inside touchline)
                _meta_py = group_meta.get(rid, {}).get('median_py')
                _onpitch = (_meta_py is not None and abs(_meta_py) <=
                            getattr(self._pipeline.CFG, 'TOUCHLINE_HALF_WIDTH', 34.0))
                _force_cov = getattr(self._pipeline.CFG, 'FORCE_ONPITCH_COVERAGE', False)
                if sc < min_score and not (_force_cov and _onpitch):
                    # ── FIX-4: try jersey-number tiebreak before giving up ──
                    rids_members = groups.get(rid, [])
                    jnl_by_jersey: dict = {}
                    for t in rids_members:
                        jn = getattr(t, 'jersey_number_hint', None)
                        jnl = getattr(t, 'jersey_number_likelihood', 0.0)
                        if jn is not None and jnl > getattr(
                                self._pipeline.CFG,
                                'SQUAD_JERSEY_NUMBER_MIN_LIKELIHOOD', 0.35):
                            jnl_by_jersey[int(jn)] = max(
                                jnl_by_jersey.get(int(jn), 0.0), jnl)
                    if jnl_by_jersey:
                        best_jn = max(jnl_by_jersey, key=jnl_by_jersey.get)
                        jersey_match = next(
                            (i for i, pl in enumerate(squad)
                             if pl.get('jersey') == best_jn), None)
                        if jersey_match is not None and jersey_match != pi:
                            jn_sc = score_map[rid].get(jersey_match, 0.0)
                            if jn_sc >= min_score * 0.70:
                                pi, p, sc = jersey_match, squad[jersey_match], jn_sc
                    # Re-check gate with potentially updated pi/sc
                    if sc < min_score:
                        # ── Fix E: Soft assignment tier ── accept if no competing
                        #    assignment within 0.05 gap (captures unambiguous low-score)
                        soft_score = 0.15
                        if sc >= soft_score:
                            gap_to_2nd = tops[0][3] - tops[1][3] if len(tops) >= 2 else sc
                            if gap_to_2nd >= 0.05:
                                conf = 'LOW'
                                src = solver_used
                                justification = (
                                    f"{src}; soft_accept(sc={sc:.3f},"
                                    f"gap={gap_to_2nd:.3f},min={min_score})")
                                assigned_rids.add(rid)
                                assignments[rid] = {
                                    'name':          p['name'],
                                    'jersey':        p['jersey'],
                                    'position':      p['position'],
                                    'team':          team,
                                    'team_name':     (team_name if team in (
                                        self._pipeline.TEAM_A, self._pipeline.TEAM_B) else 'Referee'),
                                    'confidence':    conf,
                                    'n_tracklets':   n_trk,
                                    'score_winner':  round(sc, 4),
                                    'justification': justification,
                                }
                                if debug:
                                    debug.log_assignment(rid, groups.get(rid, []), assignments[rid])
                                continue
                        conf = 'unassigned'
                        justification = f"below_min_score(sc={sc:.3f}<{min_score})"
                        assigned_rids.add(rid)
                        assignments[rid] = {
                            'name':          p['name'],
                            'jersey':        p['jersey'],
                            'position':      'Unknown',
                            'team':          team,
                            'team_name':     (team_name if team in (
                                self._pipeline.TEAM_A, self._pipeline.TEAM_B) else 'Referee'),
                            'confidence':    'unassigned',
                            'n_tracklets':   n_trk,
                            'score_winner':  round(sc, 4),
                            'justification': justification,
                        }
                        if debug:
                            debug.log_assignment(rid, groups.get(rid, []), assignments[rid])
                        continue

                # ── FIX-4: near-tie jersey-number tiebreaker ─────────────────
                if gap < 0.05:
                    rids_members = groups.get(rid, [])
                    jnl_by_jersey: dict = {}
                    for t in rids_members:
                        jn  = getattr(t, 'jersey_number_hint', None)
                        jnl = getattr(t, 'jersey_number_likelihood', 0.0)
                        if jn is not None and jnl > getattr(
                                self._pipeline.CFG,
                                'SQUAD_JERSEY_NUMBER_MIN_LIKELIHOOD', 0.35):
                            jnl_by_jersey[int(jn)] = max(
                                jnl_by_jersey.get(int(jn), 0.0), jnl)
                    if jnl_by_jersey:
                        best_jn = max(jnl_by_jersey, key=jnl_by_jersey.get)
                        jersey_match = next(
                            (i for i, pl in enumerate(squad)
                             if pl.get('jersey') == best_jn), None)
                        if jersey_match is not None and jersey_match != pi:
                            jn_sc = score_map[rid].get(jersey_match, 0.0)
                            if abs(jn_sc - sc) <= 0.10:
                                pi, p, sc = jersey_match, squad[jersey_match], jn_sc
                                tops = top_k.get(rid, [])
                                gap = tops[0][3] - tops[1][3] if len(tops) >= 2 else (
                                    tops[0][3] if tops else 0.0)

                conf_label = 'HIGH' if gap >= 0.15 else 'MED' if gap >= 0.05 else 'LOW'
                conf = ('em_high' if sc >= 0.70 and gap >= 0.15 else
                        'em_medium' if sc >= 0.40 else 'em_weak')
                src = solver_used

                justification = f"{src}; zone={zone}; px={meta.get('px_summary','N/A')}; tracks={n_trk}; score={sc:.3f}; gap={gap:.3f}"
                assigned_rids.add(rid)
                assignments[rid] = {
                    'name':          p['name'],
                    'jersey':        p['jersey'],
                    'position':      p['position'],
                    'team':          team,
                    'team_name':     (team_name if team in (
                        self._pipeline.TEAM_A, self._pipeline.TEAM_B) else 'Referee'),
                    'confidence':    conf,
                    'n_tracklets':   n_trk,
                    'score_winner':  round(sc, 4),
                    'justification': justification,
                }
                if debug:
                    debug.log_assignment(rid, groups.get(rid, []), assignments[rid])
                    print(f"[squad-debug] reid={rid} → {p['name']} (#{p['jersey']})  "
                          f"src={src}  score={sc:.4f}  gap_to_2nd={gap:.4f}  "
                          f"conf={conf_label}  top=5 alts")
                    debug.log_squad_assignment_debug(
                        rid, groups.get(rid, []), assignments[rid],
                        squad_name=team_name,
                        top_scores=tops,
                        formation_source=src)

            # Propagated assignments
            for rid, (pi, sc) in propagated.items():
                p = squad[pi]
                meta = group_meta.get(rid, {})
                zone = meta.get('pitch_zone', 'mid_center')
                n_trk = meta.get('n_tracklets', 0)
                tops = top_k.get(rid, [])
                gap = tops[0][3] - tops[1][3] if len(tops) >= 2 else (tops[0][3] if tops else 0.0)

                justification = f"propagated; zone={zone}; px={meta.get('px_summary','N/A')}; tracks={n_trk}; score={sc:.3f}"
                assigned_rids.add(rid)
                assignments[rid] = {
                    'name':          p['name'],
                    'jersey':        p['jersey'],
                    'position':      p['position'],
                    'team':          team,
                    'team_name':     (team_name if team in (
                        self._pipeline.TEAM_A, self._pipeline.TEAM_B) else 'Referee'),
                    'confidence':    'propagated',
                    'n_tracklets':   n_trk,
                    'score_winner':  round(sc, 4),
                    'justification': justification,
                }
                if debug:
                    debug.log_assignment(rid, groups.get(rid, []), assignments[rid])
                    if tops:
                        debug.log_squad_assignment_debug(
                            rid, groups.get(rid, []), assignments[rid],
                            squad_name=team_name,
                            top_scores=tops,
                            formation_source='propagated')

        # ── Unassigned entries ──────────────────────────────────────────────
        for rid, tlist in groups.items():
            if rid in assigned_rids:
                continue
            meta = group_meta.get(rid, {})
            team = meta.get('team', self._pipeline.UNKNOWN)
            is_gk = meta.get('is_gk', False)
            assignments[rid] = {
                'name':          f"Unknown #{rid}",
                'jersey':        None,
                'position':      'GK' if is_gk else 'Unknown',
                'team':          team,
                'team_name':     (self.team_a_name if team == self._pipeline.TEAM_A else
                                  self.team_b_name if team == self._pipeline.TEAM_B else 'Referee'),
                'confidence':    'unassigned',
                'n_tracklets':   len(tlist),
                'justification': (
                    f"No match found; pitch_zone={meta.get('pitch_zone','?')}; "
                    f"median_pitch_x={meta.get('px_summary','N/A')}; "
                    f"is_gk={is_gk}; team={team}"
                ),
            }
            if debug:
                debug.log_assignment(rid, tlist, assignments[rid])

        n_assigned = sum(1 for v in assignments.values() if v['confidence'] != 'unassigned')
        print(f"[squad] assigned {n_assigned}/{len(assignments)} reid groups")
        return assignments
