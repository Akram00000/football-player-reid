"""
Checkpoint — save/load pipeline stage state.
Extracted from player_reid_pipeline.py for modularity.
"""

import json
import pickle
from pathlib import Path


class Checkpoint:
    STAGE_GALLERY     = 'gallery'
    STAGE_CONDITIONED = 'conditioned'
    STAGE_REID        = 'reid'
    STAGE_AGGLOM      = 'agglom'

    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir   = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._stage_f      = self.ckpt_dir / 'stage.txt'
        self._seg_f        = self.ckpt_dir / 'segment.json'
        self._gallery_f    = self.ckpt_dir / 'gallery.pkl'
        self._conditioned_f= self.ckpt_dir / 'conditioned.pkl'
        self._reid_f       = self.ckpt_dir / 'tid_to_reid.json'
        self._reid_data_f  = self.ckpt_dir / 'reid_extra_data.pkl'  # Fix 7: extra merge audit data
        self._agglom_f     = self.ckpt_dir / 'tid_to_reid_agglom.json'

    def save_meta(self, start_frame, end_frame, fps):
        self._seg_f.write_text(json.dumps(
            {'start_frame': start_frame, 'end_frame': end_frame, 'fps': fps}, indent=2),
            encoding='utf-8')

    def check_segment_match(self, start_frame, end_frame):
        if not self._seg_f.exists():
            return False
        seg = json.loads(self._seg_f.read_text(encoding='utf-8'))
        return seg.get('start_frame') == start_frame and seg.get('end_frame') == end_frame

    def save_gallery(self, tracklets):
        with open(self._gallery_f, 'wb') as f:
            pickle.dump(tracklets, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._set_stage(self.STAGE_GALLERY)
        print(f"[ckpt] gallery saved ({self._gallery_f.stat().st_size/1e6:.1f} MB)")

    def load_gallery(self):
        with open(self._gallery_f, 'rb') as f:
            t = pickle.load(f)
        print(f"[ckpt] gallery loaded ({len(t)} tracklets)")
        return t

    def save_conditioned(self, tracklets, extra_constraints, forced_merges):
        payload = {
            'tracklets':         tracklets,
            'extra_constraints': extra_constraints,
            'forced_merges':     forced_merges,
        }
        with open(self._conditioned_f, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._set_stage(self.STAGE_CONDITIONED)
        print(f"[ckpt] conditioned state saved "
              f"({self._conditioned_f.stat().st_size/1e6:.1f} MB)")

    def load_conditioned(self):
        with open(self._conditioned_f, 'rb') as f:
            p = pickle.load(f)
        tracklets         = p['tracklets']
        extra_constraints = p['extra_constraints']
        forced_merges     = p['forced_merges']
        print(f"[ckpt] conditioned state loaded ({len(tracklets)} tracklets, "
              f"{len(extra_constraints)} extra constraints, "
              f"{len(forced_merges)} forced merges)")
        return tracklets, extra_constraints, forced_merges

    def save_reid(self, tid_to_reid, merge_edges=None,
                  cluster_conf_map=None, temporal_overlap_set=None):
        """Save reid state plus optional merge audit data (Fix 7)."""
        self._reid_f.write_text(
            json.dumps({str(k): v for k, v in tid_to_reid.items()}), encoding='utf-8')
        # Save merge audit data separately (pickle for non-json-serializable objects)
        extra = {
            'merge_edges': merge_edges,
            'cluster_conf_map': cluster_conf_map,
            'temporal_overlap_set': temporal_overlap_set,
        }
        with open(self._reid_data_f, 'wb') as f:
            pickle.dump(extra, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._set_stage(self.STAGE_REID)

    def load_reid(self):
        """Return (tid_to_reid, merge_edges, cluster_conf_map, temporal_overlap_set).

        Falls back to (tid_to_reid, {}, None, None) for backward compatibility
        with checkpoints saved before Fix 7.
        """
        tid_to_reid = {int(k): v for k, v in
                       json.loads(self._reid_f.read_text(encoding='utf-8')).items()}
        merge_edges = {}
        cluster_conf_map = None
        temporal_overlap_set = None
        if self._reid_data_f.exists():
            try:
                with open(self._reid_data_f, 'rb') as f:
                    extra = pickle.load(f)
                merge_edges = extra.get('merge_edges', {})
                cluster_conf_map = extra.get('cluster_conf_map', None)
                temporal_overlap_set = extra.get('temporal_overlap_set', None)
            except Exception:
                pass  # backward compat — ignore corrupt extra data
        return tid_to_reid, merge_edges, cluster_conf_map, temporal_overlap_set

    def save_agglom(self, tid_to_reid):
        self._agglom_f.write_text(
            json.dumps({str(k): v for k, v in tid_to_reid.items()}), encoding='utf-8')
        self._set_stage(self.STAGE_AGGLOM)

    def load_agglom(self):
        return {int(k): v for k, v in
                json.loads(self._agglom_f.read_text(encoding='utf-8')).items()}

    def get_stage(self):
        return self._stage_f.read_text(encoding='utf-8').strip() if self._stage_f.exists() else None

    def has_gallery(self):
        return self._gallery_f.exists() and self.get_stage() in (
            self.STAGE_GALLERY, self.STAGE_CONDITIONED,
            self.STAGE_REID, self.STAGE_AGGLOM)

    def has_conditioned(self):
        return self._conditioned_f.exists() and self.get_stage() in (
            self.STAGE_CONDITIONED, self.STAGE_REID, self.STAGE_AGGLOM)

    def has_reid(self):
        return self._reid_f.exists() and self.get_stage() in (
            self.STAGE_REID, self.STAGE_AGGLOM)

    def has_agglom(self):
        return self._agglom_f.exists() and self.get_stage() == self.STAGE_AGGLOM

    def _set_stage(self, stage):
        self._stage_f.write_text(stage, encoding='utf-8')
