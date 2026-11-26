"""Provisional micro-tracklet bridge for the original ReID pipeline.

Disabled by default.  Micro-tracklets are short raw tracking fragments that may
attach to an existing stable ReID but never create a new permanent identity.
"""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from pipeline_matching import pair_score
from pipeline_tracklet import Tracklet, compute_tracklet_spatial, finalise_tracklet_role


STATES = {
    "PROVISIONAL_UNRESOLVED",
    "PROVISIONAL_LINKED",
    "PROVISIONAL_AMBIGUOUS",
    "PROVISIONAL_NOISE",
    "PROVISIONAL_DUPLICATE",
    "PROVISIONAL_MIXED",
}


@dataclass
class ProvisionalMicroTracklet:
    provisional_id: str
    raw_track_id: int
    start_frame: int
    end_frame: int
    detections: list
    valid_detection_frames: list
    confidence: dict
    role_distribution: dict
    finalized_provisional_role: str
    team_distribution: dict
    pitch_team_distribution: dict
    crop_quality_metadata: dict
    bfap_bank_size: int = 0
    feature_reliability: float = 0.0
    predecessor_candidates: list = field(default_factory=list)
    successor_candidates: list = field(default_factory=list)
    cannot_links: list = field(default_factory=list)
    overlap_conflicts: list = field(default_factory=list)
    state: str = "PROVISIONAL_UNRESOLVED"
    assigned_stable_identity: str = ""
    assignment_confidence: float = 0.0
    assignment_reason: str = ""


def _write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def _role_counts(dets):
    return Counter((d.get("cls_name") or "player").lower().strip() for d in dets)


def _pitch_team_counts(dets):
    return Counter(str(d.get("pitch_team") or "").lower().strip() for d in dets)


def _conf_stats(dets):
    vals = []
    for d in dets:
        for key in ("conf", "confidence", "score"):
            if key in d:
                try:
                    vals.append(float(d[key]))
                except Exception:
                    pass
                break
    return {
        "mean": float(np.mean(vals)) if vals else 0.0,
        "min": float(np.min(vals)) if vals else 0.0,
        "max": float(np.max(vals)) if vals else 0.0,
    }


def _valid_bbox(d):
    try:
        return float(d["x2"]) > float(d["x1"]) and float(d["y2"]) > float(d["y1"])
    except Exception:
        return False


def _bbox_h(d):
    try:
        return float(d["y2"]) - float(d["y1"])
    except Exception:
        return 0.0


def _is_extrapolated(d):
    return d.get("is_extrapolated") in (True, 1, "1", "true", "True")


def _team_label(t):
    team = getattr(t, "team", "")
    return team or "unknown"


def _compatible_roles(a, b, purity_a=1.0, purity_b=1.0):
    if not a or not b:
        return True
    if a == b:
        return True
    return min(purity_a, purity_b) < 0.6


def _hard_overlap(a_start, a_end, b_start, b_end):
    return max(a_start, b_start) <= min(a_end, b_end)


def _to_tracklet(micro, frame_w, frame_h):
    t = Tracklet(micro.raw_track_id)
    t.dets = list(micro.detections)
    t.start_frame = micro.start_frame
    t.end_frame = micro.end_frame
    compute_tracklet_spatial(t, frame_w, frame_h)
    finalise_tracklet_role(t)
    return t


def _select_crops(cap, micro, max_crops, min_conf, min_crop_h):
    candidates = []
    for d in micro.detections:
        if _is_extrapolated(d) or not _valid_bbox(d):
            continue
        conf = 1.0
        for key in ("conf", "confidence", "score"):
            if key in d:
                try:
                    conf = float(d[key])
                except Exception:
                    conf = 0.0
                break
        if conf < min_conf or _bbox_h(d) < min_crop_h:
            continue
        candidates.append((int(d["frame"]), conf, _bbox_h(d), d))
    candidates.sort(key=lambda x: (-x[1] * x[2], x[0]))
    selected = candidates[:max_crops]
    crops, manifest = [], []
    for frame, conf, h, d in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        if not ok:
            manifest.append({"raw_track_id": micro.raw_track_id, "frame": frame, "accepted": "no", "reason": "frame_unreadable"})
            continue
        ih, iw = img.shape[:2]
        x1 = max(0, int(float(d["x1"])))
        y1 = max(0, int(float(d["y1"])))
        x2 = min(iw, int(float(d["x2"])))
        y2 = min(ih, int(float(d["y2"])))
        if x2 <= x1 or y2 <= y1:
            manifest.append({"raw_track_id": micro.raw_track_id, "frame": frame, "accepted": "no", "reason": "invalid_crop"})
            continue
        crops.append(img[y1:y2, x1:x2])
        manifest.append({"raw_track_id": micro.raw_track_id, "frame": frame, "accepted": "yes", "reason": "", "crop_w": x2 - x1, "crop_h": y2 - y1, "confidence": conf})
    return crops, manifest


def build_microtracklets_from_by_frame(
    by_frame,
    normal_tracklets,
    min_frames=1,
    max_frames=9,
    min_role_purity=0.8,
    min_detection_confidence=0.25,
    min_crop_height=32,
):
    groups = defaultdict(list)
    for frame, dets in by_frame.items():
        for d in dets:
            tid = int(d.get("track_id"))
            groups[tid].append(d)
    micros = []
    catalog = []
    for tid, dets in sorted(groups.items()):
        existing = normal_tracklets.get(tid) if normal_tracklets else None
        if existing is not None and len(getattr(existing, "dets", []) or []) > max_frames:
            continue
        dets = sorted(dets, key=lambda d: int(d.get("frame", 0)))
        n = len(dets)
        if n < min_frames or n > max_frames:
            continue
        roles = _role_counts(dets)
        role, votes = roles.most_common(1)[0] if roles else ("player", 0)
        purity = votes / max(n, 1)
        conf = _conf_stats(dets)
        valid = [d for d in dets if _valid_bbox(d)]
        crop_ok = [d for d in valid if _bbox_h(d) >= min_crop_height and not _is_extrapolated(d)]
        if purity < min_role_purity:
            state = "PROVISIONAL_MIXED"
            cls = "role_unstable"
        elif not valid:
            state = "PROVISIONAL_NOISE"
            cls = "invalid_bbox"
        elif conf["max"] < min_detection_confidence:
            state = "PROVISIONAL_NOISE"
            cls = "low_quality_microtracklet"
        elif not crop_ok:
            state = "PROVISIONAL_NOISE"
            cls = "low_quality_microtracklet"
        else:
            state = "PROVISIONAL_UNRESOLVED"
            cls = "usable_microtracklet"
        micro = ProvisionalMicroTracklet(
            provisional_id=f"P{tid}",
            raw_track_id=tid,
            start_frame=int(dets[0]["frame"]),
            end_frame=int(dets[-1]["frame"]),
            detections=dets,
            valid_detection_frames=[int(d["frame"]) for d in valid],
            confidence=conf,
            role_distribution=dict(roles),
            finalized_provisional_role=role,
            team_distribution={},
            pitch_team_distribution=dict(_pitch_team_counts(dets)),
            crop_quality_metadata={"valid_bbox_count": len(valid), "valid_bfap_crop_count": len(crop_ok), "classification": cls},
            state=state,
        )
        micros.append(micro)
        catalog.append({
            "raw_track_id": tid,
            "start_frame": micro.start_frame,
            "end_frame": micro.end_frame,
            "frame_count": n,
            "real_detection_count": sum(1 for d in dets if not _is_extrapolated(d)),
            "extrapolated_count": sum(1 for d in dets if _is_extrapolated(d)),
            "valid_bbox_count": len(valid),
            "confidence_mean": conf["mean"],
            "confidence_min": conf["min"],
            "confidence_max": conf["max"],
            "cls_name_counts": json.dumps(dict(roles)),
            "pitch_team_counts": json.dumps(dict(_pitch_team_counts(dets))),
            "role_purity": purity,
            "valid_bfap_crops": len(crop_ok),
            "classification": cls,
            "state": state,
        })
    return micros, catalog


def extract_micro_features(cap, micros, embedder, max_crops, min_conf, min_crop_h):
    logs, failures, crop_manifest = [], [], []
    for micro in micros:
        if micro.state != "PROVISIONAL_UNRESOLVED":
            continue
        crops, manifest = _select_crops(cap, micro, max_crops, min_conf, min_crop_h)
        crop_manifest.extend(manifest)
        if not crops:
            failures.append({"raw_track_id": micro.raw_track_id, "reason": "no_valid_crops"})
            micro.state = "PROVISIONAL_NOISE"
            continue
        feats = embedder(crops)
        bank = [np.asarray(f, dtype=np.float32) for f in feats]
        micro.bfap_bank_size = len(bank)
        micro.feature_reliability = min(1.0, len(bank) / max(1, max_crops))
        micro._feature_bank = bank
        logs.append({"raw_track_id": micro.raw_track_id, "bfap_bank_size": len(bank), "feature_reliability": micro.feature_reliability})
    return logs, failures, crop_manifest


def _bank_sim(bank_a, bank_b):
    if not bank_a or not bank_b:
        return None
    vals = []
    for a in bank_a:
        an = np.linalg.norm(a)
        if an == 0:
            continue
        for b in bank_b:
            bn = np.linalg.norm(b)
            if bn == 0:
                continue
            vals.append(float(np.dot(a, b) / (an * bn)))
    return max(vals) if vals else None


def resolve_microtracklets(
    micros,
    tracklets,
    tid_to_reid,
    cap,
    embedder,
    fps,
    debug_dir,
    max_gap_frames=90,
    min_conf=0.25,
    min_crop_h=32,
    max_crops=6,
    min_bfap_reliability=0.15,
    min_assignment_margin=0.08,
    max_candidates_per_micro=30,
):
    debug_dir = Path(debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    feature_logs, feature_failures, crop_manifest = extract_micro_features(cap, micros, embedder, max_crops, min_conf, min_crop_h)
    candidate_rows, decision_rows, unresolved_rows, noise_rows = [], [], [], []
    for micro in micros:
        if micro.state != "PROVISIONAL_UNRESOLVED":
            noise_rows.append({"raw_track_id": micro.raw_track_id, "state": micro.state, "reason": micro.crop_quality_metadata.get("classification")})
            continue
        mt = _to_tracklet(micro, frame_w, frame_h)
        bank = getattr(micro, "_feature_bank", [])
        mt.feat_bank = bank
        mt.feat_bank_frames = [int(d["frame"]) for d in micro.detections[:len(bank)]]
        if bank:
            mt.mean_feat = np.mean(bank, axis=0)
        if not bank or micro.feature_reliability < min_bfap_reliability:
            micro.state = "PROVISIONAL_UNRESOLVED"
            unresolved_rows.append({"raw_track_id": micro.raw_track_id, "reason": "missing_or_low_reliability_features"})
            continue
        prelim = []
        for tid, stable in tracklets.items():
            if tid not in tid_to_reid:
                continue
            if not getattr(stable, "feat_bank", None):
                continue
            if _hard_overlap(micro.start_frame, micro.end_frame, stable.start_frame, stable.end_frame):
                continue
            if stable.end_frame < micro.start_frame:
                direction = "predecessor"
                gap = micro.start_frame - stable.end_frame
                score_args = (stable, mt)
            elif stable.start_frame > micro.end_frame:
                direction = "successor"
                gap = stable.start_frame - micro.end_frame
                score_args = (mt, stable)
            else:
                continue
            if gap < 0 or gap > max_gap_frames:
                continue
            role_ok = _compatible_roles(mt.role, stable.role)
            if not role_ok:
                continue
            prelim.append((gap, tid, stable, direction, score_args))
        prelim.sort(key=lambda item: (item[0], item[1]))
        candidates = []
        for gap, tid, stable, direction, score_args in prelim[:max_candidates_per_micro]:
            role_ok = True
            try:
                emb, ts, ps, ds, ws, details = pair_score(score_args[0], score_args[1], fps, return_details=True)
            except Exception as exc:
                ws = -999.0
                details = {"reject_reason": f"pair_score_error:{exc}"}
            sim = _bank_sim(bank, getattr(stable, "feat_bank", []))
            row = {
                "provisional_id": micro.provisional_id,
                "raw_track_id": micro.raw_track_id,
                "stable_track_id": tid,
                "stable_reid": tid_to_reid.get(tid),
                "direction": direction,
                "time_gap": gap,
                "role_score": 1.0 if role_ok else 0.0,
                "team_score": 1.0 if _team_label(mt) == _team_label(stable) else 0.5,
                "raw_bfap_similarity": sim if sim is not None else "",
                "calibrated_bfap_similarity": sim if sim is not None else "",
                "bank_similarity": sim if sim is not None else "",
                "motion_score": "",
                "physical_feasibility": "yes",
                "pitch_displacement": "",
                "crop_reliability": micro.feature_reliability,
                "identity_memory_quality": len(getattr(stable, "feat_bank", [])),
                "hard_constraints": "pass",
                "total_score": ws,
                "threshold": 0.48,
                "rejection_reason": details.get("reject_reason", ""),
            }
            candidates.append(row)
        candidates.sort(key=lambda r: float(r["total_score"]), reverse=True)
        for idx, row in enumerate(candidates, 1):
            row["candidate_rank"] = idx
            candidate_rows.append(row)
        if not candidates:
            micro.state = "PROVISIONAL_UNRESOLVED"
            unresolved_rows.append({"raw_track_id": micro.raw_track_id, "reason": "no_candidates"})
            continue
        best = candidates[0]
        second = candidates[1] if len(candidates) > 1 else None
        margin = float(best["total_score"]) - (float(second["total_score"]) if second else -1.0)
        if float(best["total_score"]) >= 0.48 and margin >= min_assignment_margin and not best["rejection_reason"]:
            micro.state = "PROVISIONAL_LINKED"
            micro.assigned_stable_identity = str(best["stable_reid"])
            micro.assignment_confidence = float(best["total_score"])
            micro.assignment_reason = "one_sided_high_confidence_attachment"
            tracklets[micro.raw_track_id] = mt
            tid_to_reid[micro.raw_track_id] = best["stable_reid"]
            decision = "linked"
        else:
            micro.state = "PROVISIONAL_AMBIGUOUS" if margin < min_assignment_margin else "PROVISIONAL_UNRESOLVED"
            unresolved_rows.append({"raw_track_id": micro.raw_track_id, "reason": "score_or_margin_insufficient", "best_score": best["total_score"], "margin": margin})
            decision = "unresolved"
        decision_rows.append({
            "provisional_id": micro.provisional_id,
            "raw_track_id": micro.raw_track_id,
            "selected_stable_identity": micro.assigned_stable_identity,
            "decision": decision,
            "state": micro.state,
            "confidence": micro.assignment_confidence,
            "reason": micro.assignment_reason,
            "best_score": best["total_score"],
            "margin": margin,
        })
    _write_csv(debug_dir / "microtracklet_candidate_scores.csv", candidate_rows, [
        "provisional_id", "raw_track_id", "stable_track_id", "stable_reid", "direction", "time_gap",
        "role_score", "team_score", "raw_bfap_similarity", "calibrated_bfap_similarity", "bank_similarity",
        "motion_score", "physical_feasibility", "pitch_displacement", "crop_reliability", "identity_memory_quality",
        "hard_constraints", "total_score", "threshold", "candidate_rank", "rejection_reason"
    ])
    _write_csv(debug_dir / "microtracklet_bridge_decisions.csv", decision_rows, [
        "provisional_id", "raw_track_id", "selected_stable_identity", "decision", "state", "confidence", "reason", "best_score", "margin"
    ])
    _write_csv(debug_dir / "microtracklet_unresolved.csv", unresolved_rows, ["raw_track_id", "reason", "best_score", "margin"])
    _write_csv(debug_dir / "microtracklet_noise.csv", noise_rows, ["raw_track_id", "state", "reason"])
    _write_csv(debug_dir / "microtracklet_feature_log.csv", feature_logs, ["raw_track_id", "bfap_bank_size", "feature_reliability"])
    _write_csv(debug_dir / "microtracklet_feature_failures.csv", feature_failures, ["raw_track_id", "reason"])
    _write_csv(debug_dir / "microtracklet_crop_manifest.csv", crop_manifest, ["raw_track_id", "frame", "accepted", "reason", "crop_w", "crop_h", "confidence"])
    with (debug_dir / "microtracklet_decisions.jsonl").open("w", encoding="utf-8") as f:
        for m in micros:
            f.write(json.dumps({k: v for k, v in m.__dict__.items() if k != "detections" and not k.startswith("_")}, default=str) + "\n")
    summary = {
        "total_provisional": len(micros),
        "linked": sum(1 for m in micros if m.state == "PROVISIONAL_LINKED"),
        "ambiguous": sum(1 for m in micros if m.state == "PROVISIONAL_AMBIGUOUS"),
        "unresolved": sum(1 for m in micros if m.state == "PROVISIONAL_UNRESOLVED"),
        "noise": sum(1 for m in micros if m.state in {"PROVISIONAL_NOISE", "PROVISIONAL_DUPLICATE", "PROVISIONAL_MIXED"}),
        "feature_success": len(feature_logs),
        "feature_failures": len(feature_failures),
    }
    (debug_dir / "microtracklet_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return tid_to_reid, summary, candidate_rows, decision_rows
