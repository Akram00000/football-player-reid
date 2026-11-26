"""
pipeline_gallery.py
===================
Embedder classes (OSNet, DINOv2, Histogram, BFAP), gallery extraction,
camera-motion probe, pitch coordinate detection & injection,
and pitch-zone helper.

File tag: [pipeline_gallery.py]
"""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# ── injected at startup ───────────────────────────────────────────────────────
_CFG             = None
_TORCHREID_AVAIL = False
_DINO_AVAIL      = False
_PITCH_HALF_L    = 52.5
_PITCH_HALF_W    = 34.0
_COORD_DETECT_N  = 20_000


def _init_globals(cfg, torchreid_available, dino_available, half_l, half_w, coord_n):
    global _CFG, _TORCHREID_AVAIL, _DINO_AVAIL, _PITCH_HALF_L, _PITCH_HALF_W, _COORD_DETECT_N
    _CFG             = cfg
    _TORCHREID_AVAIL = torchreid_available
    _DINO_AVAIL      = dino_available
    _PITCH_HALF_L    = half_l
    _PITCH_HALF_W    = half_w
    _COORD_DETECT_N  = coord_n


# ══════════════════════════════════════════════════════════════════════════════
#  PITCH COORD HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _pf(val) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def detect_pitch_coord_system(jsonl_path: str) -> Tuple[float, float]:
    """Scan JSONL for median pitch_x to decide coordinate shift.
    [pipeline_gallery.py]
    """
    xs, ys = [], []
    try:
        with open(jsonl_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                px = _pf(d.get('pitch_x'))
                py = _pf(d.get('pitch_y'))
                if px is not None:
                    xs.append(px)
                if py is not None:
                    ys.append(py)
                if len(xs) >= _COORD_DETECT_N:
                    break
    except Exception as exc:
        print(f"[coord-detect] WARNING scanning {jsonl_path}: {exc}")

    if not xs:
        print("[coord-detect] no pitch_x values found — assuming centred coords")
        return 0.0, 0.0

    med_x = float(np.median(xs))
    med_y = float(np.median(ys)) if ys else 0.0

    shift_x = _PITCH_HALF_L if med_x > 10.0 else 0.0
    shift_y = _PITCH_HALF_W if med_y > 5.0  else 0.0

    if shift_x:
        print(f"[coord-detect] median pitch_x={med_x:.2f} → uncentred → shift_x=-{shift_x:.1f}")
    if shift_y:
        print(f"[coord-detect] median pitch_y={med_y:.2f} → uncentred → shift_y=-{shift_y:.1f}")
    if not shift_x and not shift_y:
        print(f"[coord-detect] median pitch_x={med_x:.2f} → already centred")
    return shift_x, shift_y


def inject_pitch_coords(by_frame: dict, shift_x: float, shift_y: float) -> int:
    """Apply coordinate shift to every detection in-place.
    [pipeline_gallery.py]
    """
    n = 0
    for dets in by_frame.values():
        for d in dets:
            for key, sh in (('pitch_x', shift_x), ('pitch_y', shift_y)):
                raw = _pf(d.get(key))
                if raw is not None and sh != 0.0:
                    d[key] = raw - sh
            d.setdefault('pitch_x', None)
            d.setdefault('pitch_y', None)
            if d.get('pitch_x') is not None:
                n += 1
    return n


def _pitch_zone(pitch_x: Optional[float], pitch_y: Optional[float],
                cx: Optional[float] = None, cy: Optional[float] = None) -> str:
    """Map pitch position to zone string.
    [pipeline_gallery.py]
    """
    from pipeline_tracklet import _normalize_pitch_x, _clamp_pitch_y
    if _CFG.USE_PITCH and pitch_x is not None and pitch_y is not None:
        px = _normalize_pitch_x(pitch_x)
        py = _clamp_pitch_y(pitch_y)
        v_zone = ('top'    if px <= -_CFG.GK_PITCH_X_THRESHOLD else
                  'bottom' if px >=  _CFG.GK_PITCH_X_THRESHOLD else 'mid')
        h_zone = ('left'   if py < -_PITCH_HALF_W / 3.0 else
                  'right'  if py >  _PITCH_HALF_W / 3.0 else 'center')
        return f"{v_zone}_{h_zone}"
    if cx is None or cy is None:
        return 'mid_center'
    h_zone = 'left' if cx < 0.33 else ('right' if cx > 0.67 else 'center')
    v_zone = 'top'  if cy < 0.33 else ('bottom' if cy > 0.67 else 'mid')
    return f"{v_zone}_{h_zone}"


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD DETECTIONS
# ══════════════════════════════════════════════════════════════════════════════

def load_detections(jsonl_path: str) -> dict:
    """Load JSONL detections indexed by frame number.
    [pipeline_gallery.py]
    """
    from pipeline_tracklet import _role_from_det
    by_frame: dict = defaultdict(list)
    with open(jsonl_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            d.setdefault('cx', (d['x1'] + d['x2']) / 2.0)
            d.setdefault('cy', (d['y1'] + d['y2']) / 2.0)
            d['frame'] = int(d['frame'])
            by_frame[d['frame']].append(d)
    total = sum(len(v) for v in by_frame.values())
    print(f"[load] {total:,} detections across {len(by_frame):,} frames")
    role_counts: Counter = Counter()
    for dets in by_frame.values():
        for d in dets:
            role_counts[_role_from_det(d)] += 1
    print(f"[load] role distribution from cls_name: {dict(role_counts)}")
    return dict(by_frame)


# ══════════════════════════════════════════════════════════════════════════════
#  CAMERA MOTION PROBE
# ══════════════════════════════════════════════════════════════════════════════

def probe_camera_motion(cap: cv2.VideoCapture, n_frames: int = 500) -> float:
    """Estimate mean optical-flow magnitude over the first n_frames.
    [pipeline_gallery.py]
    """
    print(f"[probe] analysing {n_frames} frames for camera motion ...")
    pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
    ret, prev = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        return 0.0
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=10)
    if pts is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        return 0.0
    lk = dict(winSize=(15, 15), maxLevel=3,
               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    mags = []
    for _ in range(min(n_frames - 1, 499)):
        ret, frame = cap.read()
        if not ret or pts is None or len(pts) == 0:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, **lk)
        gp, gn = pts[st.ravel() == 1], nxt[st.ravel() == 1]
        if len(gp) > 0:
            mags.append(np.linalg.norm(gn - gp, axis=2).mean())
        prev_gray = gray
        pts = gn.reshape(-1, 1, 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    mean_flow = float(np.mean(mags)) if mags else 0.0
    print(f"[probe] mean optical-flow = {mean_flow:.2f} px/frame")
    return mean_flow


# ══════════════════════════════════════════════════════════════════════════════
#  EMBEDDERS
# ══════════════════════════════════════════════════════════════════════════════

class OSNetEmbedder:
    """[pipeline_gallery.py]"""
    def __init__(self):
        import torch, torchreid
        from torchreid.utils import FeatureExtractor
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"[embedder] OSNet-{_CFG.OSNET_MODEL}  device={device}")
        self.extractor = FeatureExtractor(
            model_name=_CFG.OSNET_MODEL, model_path=_CFG.OSNET_WEIGHTS, device=device)
        self.dim = 512

    def __call__(self, crops: list) -> np.ndarray:
        if not crops:
            return np.empty((0, self.dim), dtype=np.float32)
        import cv2 as _cv2
        resized = [_cv2.resize(c, (_CFG.CROP_W, _CFG.CROP_H)) for c in crops]
        out = []
        for s in range(0, len(resized), _CFG.EMBEDDER_BATCH_SIZE):
            feats = self.extractor(resized[s:s + _CFG.EMBEDDER_BATCH_SIZE])
            out.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)


class DINOv2Embedder:
    """[pipeline_gallery.py]"""
    def __init__(self):
        import torch
        from transformers import AutoProcessor, AutoModel
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"[embedder] DINOv2 ViT-S/14  device={self.device}")
        self.processor = AutoProcessor.from_pretrained('facebook/dinov2-small', use_fast=True)
        self.model = AutoModel.from_pretrained('facebook/dinov2-small').to(self.device)
        self.model.eval()
        self.dim = 384

    def __call__(self, crops: list) -> np.ndarray:
        import torch, cv2 as _cv2
        if not crops:
            return np.empty((0, self.dim), dtype=np.float32)
        out = []
        for s in range(0, len(crops), _CFG.EMBEDDER_BATCH_SIZE):
            batch = crops[s:s + _CFG.EMBEDDER_BATCH_SIZE]
            rgb = [_cv2.cvtColor(_cv2.resize(c, (224, 224)), _cv2.COLOR_BGR2RGB) for c in batch]
            inputs = self.processor(images=rgb, return_tensors='pt').to(self.device)
            with torch.no_grad():
                feats = self.model(**inputs).last_hidden_state[:, 0]
            out.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)


class HistogramEmbedder:
    """[pipeline_gallery.py]"""
    def __init__(self):
        print("[embedder] HSV histogram (fallback)")
        self.dim = 48 * 3

    def __call__(self, crops: list) -> np.ndarray:
        if not crops:
            return np.empty((0, self.dim), dtype=np.float32)
        out = []
        for crop in crops:
            hsv = cv2.cvtColor(cv2.resize(crop, (64, 128)), cv2.COLOR_BGR2HSV)
            h = cv2.calcHist([hsv], [0], None, [48], [0, 180]).ravel()
            s = cv2.calcHist([hsv], [1], None, [48], [0, 256]).ravel()
            v = cv2.calcHist([hsv], [2], None, [48], [0, 256]).ravel()
            feat = np.concatenate([h, s, v]).astype(np.float32)
            out.append(feat / (np.linalg.norm(feat) + 1e-6))
        return np.stack(out)


# ══════════════════════════════════════════════════════════════════════════════
#  BFAP EMBEDDER  (Body-Feature Appearance+Pose, trained soccer ReID model)
# ══════════════════════════════════════════════════════════════════════════════

# ── Shared architecture (must match bfap_soccer_reid.ipynb exactly) ──────────

def _make_bfap_config_cls():
    """Return a Config dataclass mirroring the notebook defaults.
    [pipeline_gallery.py]
    """
    from dataclasses import dataclass

    @dataclass
    class _BFAPConfig:
        embed_dim: int = 512
        conv4_1_stride: int = 1
        use_pose: bool = True
        backbone: str = "resnet50"
        pose_num_keypoints: int = 17
        pose_min_confidence: float = 0.2
        pose_min_valid_kp_frac: float = 0.5
        pose_angle_triplets: tuple = (
            (5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16),
            (7, 5, 11), (8, 6, 12), (5, 11, 13), (6, 12, 14),
        )
        pose_distance_pairs: tuple = (
            (5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (7, 9),
            (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
            (5, 12), (6, 11),
        )
        pose_norm_joints_primary: tuple = (5, 11, 6, 12)
        pose_norm_joints_fallback: tuple = (5, 6)
        img_height: int = 256
        img_width: int = 128
        pad_to_aspect: bool = False
        upscale_interpolation: str = "cubic"
        imagenet_mean: tuple = (0.485, 0.456, 0.406)
        imagenet_std: tuple = (0.229, 0.224, 0.225)

    return _BFAPConfig


def _build_bfap_model(ckpt_path: str, device):
    """Load the BFAP model from a checkpoint; returns (model, cfg).
    Architecture is identical to test_reid_on_video.py / bfap_soccer_reid.ipynb.
    [pipeline_gallery.py]
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    BFAPConfig = _make_bfap_config_cls()

    # ── GlobalBranch ─────────────────────────────────────────────────────────
    class _GlobalBranch(nn.Module):
        def __init__(self, embed_dim=512, conv4_1_stride=1, pretrained=False):
            super().__init__()
            weights = (torchvision.models.ResNet50_Weights.IMAGENET1K_V2
                       if pretrained else None)
            resnet = torchvision.models.resnet50(weights=weights)
            block0 = resnet.layer4[0]
            if conv4_1_stride != 2:
                block0.conv2.stride = (conv4_1_stride, conv4_1_stride)
                if block0.downsample is not None:
                    block0.downsample[0].stride = (conv4_1_stride, conv4_1_stride)
            self.backbone = nn.Sequential(
                resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
                resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
            )
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.fc  = nn.Linear(2048, embed_dim)
            self.bn  = nn.BatchNorm1d(embed_dim)

        def forward(self, x):
            feat   = self.backbone(x)
            pooled = self.gap(feat).flatten(1)
            return self.bn(self.fc(pooled))

    # ── PoseFeature ──────────────────────────────────────────────────────────
    class _PoseFeature(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg      = cfg
            self.n_angles = len(cfg.pose_angle_triplets)
            self.n_dists  = len(cfg.pose_distance_pairs)
            self.out_dim  = self.n_angles + self.n_dists

        def forward(self, keypoints, pose_valid):
            B      = keypoints.shape[0]
            device = keypoints.device
            xy     = keypoints[:, :, :2]
            conf   = keypoints[:, :, 2]
            kp_ok  = conf > self.cfg.pose_min_confidence
            f_p    = torch.zeros(B, self.out_dim, device=device,
                                 dtype=keypoints.dtype)
            for i, (a, b, c) in enumerate(self.cfg.pose_angle_triplets):
                v1  = xy[:, a] - xy[:, b]
                v2  = xy[:, c] - xy[:, b]
                cos = F.cosine_similarity(v1, v2, dim=-1, eps=1e-6).clamp(-1.0, 1.0)
                ang = torch.acos(cos)
                ok  = kp_ok[:, a] & kp_ok[:, b] & kp_ok[:, c]
                f_p[:, i] = torch.where(ok, ang, torch.zeros_like(ang))
            ls, lh, rs, rh = self.cfg.pose_norm_joints_primary
            torso_l  = (xy[:, ls] - xy[:, lh]).norm(dim=-1)
            torso_r  = (xy[:, rs] - xy[:, rh]).norm(dim=-1)
            torso_ok = (kp_ok[:, ls] & kp_ok[:, lh]
                        & kp_ok[:, rs] & kp_ok[:, rh])
            fb_a, fb_b  = self.cfg.pose_norm_joints_fallback
            shoulder_w  = (xy[:, fb_a] - xy[:, fb_b]).norm(dim=-1)
            shoulder_ok = kp_ok[:, fb_a] & kp_ok[:, fb_b]
            scale    = torch.where(torso_ok, (torso_l + torso_r) / 2.0, shoulder_w)
            scale_ok = torso_ok | shoulder_ok
            scale    = torch.where(
                scale_ok & (scale > 1e-3), scale, torch.ones_like(scale))
            for i, (a, b) in enumerate(self.cfg.pose_distance_pairs):
                dist = (xy[:, a] - xy[:, b]).norm(dim=-1)
                nd   = dist / scale
                ok   = kp_ok[:, a] & kp_ok[:, b] & scale_ok
                f_p[:, self.n_angles + i] = torch.where(
                    ok, nd, torch.zeros_like(nd))
            valid_frac = kp_ok.float().mean(dim=1)
            sample_ok  = pose_valid & (valid_frac >= self.cfg.pose_min_valid_kp_frac)
            return f_p * sample_ok.unsqueeze(1).to(f_p.dtype)

    # ── BFAPModel ────────────────────────────────────────────────────────────
    class _BFAPModel(nn.Module):
        def __init__(self, cfg, num_classes):
            super().__init__()
            self.cfg        = cfg
            self.use_pose   = cfg.use_pose
            self.global_branch = _GlobalBranch(
                cfg.embed_dim, cfg.conv4_1_stride, pretrained=False)
            if self.use_pose:
                self.pose_feature = _PoseFeature(cfg)
                cat_dim = cfg.embed_dim + self.pose_feature.out_dim
            else:
                self.pose_feature = None
                cat_dim = cfg.embed_dim
            self.fc_pose    = nn.Linear(cat_dim, cfg.embed_dim)
            self.bn_pose    = nn.BatchNorm1d(cfg.embed_dim)
            self.classifier = nn.Linear(cfg.embed_dim, num_classes, bias=False)

        def forward(self, images, keypoints=None, pose_valid=None,
                    return_embedding=False):
            f_g = self.global_branch(images)
            if self.use_pose:
                f_p   = self.pose_feature(keypoints, pose_valid)
                f_cat = torch.cat([f_g, f_p], dim=1)
            else:
                f_cat = f_g
            f_pose = self.bn_pose(self.fc_pose(f_cat))
            if return_embedding:
                return f_pose
            return self.classifier(f_pose), f_pose

    # ── Load checkpoint ──────────────────────────────────────────────────────
    ckpt = torch.load(ckpt_path, map_location="cpu")
    saved_cfg = ckpt.get("config", {})
    cfg = BFAPConfig()
    for k, v in saved_cfg.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    num_classes = ckpt["num_classes"]
    model = _BFAPModel(cfg, num_classes)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    real_missing = [m for m in missing if not m.startswith("classifier")]
    if real_missing or unexpected:
        print(f"[bfap] state_dict mismatch  "
              f"missing={real_missing}  unexpected={unexpected}")
    model.eval().to(device)
    epoch = ckpt.get('epoch', '?')
    print(f"[bfap] loaded {ckpt_path}  "
          f"use_pose={cfg.use_pose}  num_classes={num_classes}  epoch={epoch}")
    return model, cfg


class _MoveNetPoseEstimator:
    """MoveNet Thunder wrapper — runs crops in parallel via ThreadPoolExecutor on CPU

    Since the TF-Hub signature requires a fixed batch size of 1 (shape [1, 256, 256, 3]),
    we run each crop in a separate signature call. By running these calls in a
    ThreadPoolExecutor, TensorFlow runs them concurrently across CPU cores since it
    releases the GIL during execution.
    [pipeline_gallery.py]
    """
    def __init__(self):
        import tensorflow as tf
        import tensorflow_hub as hub
        self._tf      = tf
        # Load model and extract the default signature
        model = hub.load("https://tfhub.dev/google/movenet/singlepose/thunder/4")
        self._sig     = model.signatures["serving_default"]
        self._size    = 256
        gpus = tf.config.list_physical_devices('GPU')
        self._device = '/GPU:0' if gpus else '/CPU:0'
        print(f"[bfap-pose] MoveNet signature loaded. device={self._device}  "
              f"(TF GPUs detected: {len(gpus)})")

    def get_keypoints_batch(self, images_rgb: list) -> list:
        """Run all crops in parallel using concurrent ThreadPoolExecutor signature calls.

        Parameters
        ----------
        images_rgb : list of H×W×3 uint8 ndarray (BGR already converted to RGB)

        Returns
        -------
        list of (17, 3) float32 ndarray  [x_px, y_px, score]
        """
        tf = self._tf
        S  = self._size

        def _run_single(img):
            # Preprocess: resize_with_pad → cast int32
            img_tensor = tf.cast(
                tf.image.resize_with_pad(
                    tf.expand_dims(tf.constant(img, dtype=tf.uint8), 0), S, S),
                dtype=tf.int32)

            with tf.device(self._device):
                kp = self._sig(img_tensor)["output_0"].numpy()[0, 0]  # (17, 3)

            h, w = img.shape[:2]
            arr  = np.zeros((17, 3), np.float32)
            arr[:, 0] = kp[:, 1] * w          # x
            arr[:, 1] = kp[:, 0] * h          # y
            arr[:, 2] = kp[:, 2]              # score
            return arr

        import concurrent.futures
        import os
        max_workers = min(16, (os.cpu_count() or 4))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_run_single, images_rgb))
        return results


class BFAPEmbedder:
    """Soccer-specific ReID embedder using the trained BFAP ResNet-50 model.

    Produces L2-normalised 512-d embeddings identical to those used during
    training, so cosine similarity is a fair distance metric.  When a pose
    estimator is available all crops in a batch are run through MoveNet in
    a *single* GPU-batched TF call, then passed to the BFAP model in one
    GPU-batched PyTorch call — no per-crop round-trips.

    [pipeline_gallery.py]
    """

    def __init__(self, ckpt_path: str, pose_mode: str = 'none'):
        import torch as _torch
        self.device = _torch.device(
            'cuda' if _torch.cuda.is_available() else 'cpu')
        self.model, self.cfg = _build_bfap_model(ckpt_path, self.device)
        self.dim = self.cfg.embed_dim  # 512

        # Half-precision for ~2× throughput on CUDA if amp is available
        self._use_amp = (self.device.type == 'cuda')

        # ── Pose estimator ───────────────────────────────────────────────────
        self.pose_est = None
        if self.cfg.use_pose and pose_mode != 'none':
            try:
                self.pose_est = _MoveNetPoseEstimator()
                print("[bfap] MoveNet Thunder pose estimator loaded (batched GPU)")
            except Exception as exc:
                print(f"[bfap] MoveNet unavailable ({type(exc).__name__}); "
                      "using appearance-only (pose_valid=False)")

    def _preprocess_batch(self, crops_bgr: list) -> 'torch.Tensor':
        """Convert a list of BGR crops to a float32 GPU tensor [N,3,H,W]."""
        import torch as _torch
        cfg   = self.cfg
        H, W  = cfg.img_height, cfg.img_width
        interp = (cv2.INTER_CUBIC if cfg.upscale_interpolation == 'cubic'
                  else cv2.INTER_LINEAR)
        mean  = np.array(cfg.imagenet_mean, np.float32)
        std   = np.array(cfg.imagenet_std,  np.float32)
        arrs  = []
        for c in crops_bgr:
            rgb = cv2.cvtColor(cv2.resize(c, (W, H), interpolation=interp),
                               cv2.COLOR_BGR2RGB)
            f   = (rgb.astype(np.float32) / 255.0 - mean) / std
            arrs.append(f.transpose(2, 0, 1))           # (3,H,W)
        # Stack into (N,3,H,W) as a contiguous array before moving to GPU
        arr_stack = np.ascontiguousarray(np.stack(arrs))
        t = _torch.from_numpy(arr_stack)
        return t.to(self.device, non_blocking=True)

    def __call__(self, crops: list) -> np.ndarray:
        import torch as _torch
        import torch.nn.functional as F

        if not crops:
            return np.empty((0, self.dim), dtype=np.float32)

        bs   = (_CFG.EMBEDDER_BATCH_SIZE if _CFG is not None else 32)
        embs = []

        with _torch.no_grad():
            for s in range(0, len(crops), bs):
                chunk = crops[s : s + bs]

                # 1) Preprocess entire chunk → GPU tensor in one shot
                imgs = self._preprocess_batch(chunk)    # [B,3,H,W] on GPU

                if self.cfg.use_pose:
                    # 2a) Convert crops to RGB for MoveNet (CPU; cheap)
                    rgbs = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in chunk]

                    if self.pose_est is not None:
                        # 2b) ONE batched TF/GPU call for all crops
                        try:
                            kp_list  = self.pose_est.get_keypoints_batch(rgbs)
                            valid_list = [True] * len(chunk)
                        except Exception as exc:
                            print(f"[bfap-pose] batch pose failed ({exc}); "
                                  "zeroing keypoints for this batch")
                            kp_list    = [
                                np.zeros((self.cfg.pose_num_keypoints, 3),
                                         np.float32)
                                for _ in chunk
                            ]
                            valid_list = [False] * len(chunk)
                    else:
                        kp_list    = [
                            np.zeros((self.cfg.pose_num_keypoints, 3),
                                     np.float32)
                            for _ in chunk
                        ]
                        valid_list = [False] * len(chunk)

                    kps   = _torch.from_numpy(
                        np.ascontiguousarray(np.stack(kp_list))
                    ).to(self.device, non_blocking=True)
                    valid = _torch.tensor(
                        valid_list, dtype=_torch.bool, device=self.device)

                    # 3) One BFAP GPU forward pass for the whole chunk
                    if self._use_amp:
                        with _torch.amp.autocast('cuda'):
                            e = self.model(imgs, keypoints=kps,
                                           pose_valid=valid,
                                           return_embedding=True)
                    else:
                        e = self.model(imgs, keypoints=kps,
                                       pose_valid=valid, return_embedding=True)
                else:
                    if self._use_amp:
                        with _torch.amp.autocast('cuda'):
                            e = self.model(imgs, return_embedding=True)
                    else:
                        e = self.model(imgs, return_embedding=True)

                embs.append(
                    F.normalize(e, p=2, dim=1).cpu().numpy().astype(np.float32))

        return np.concatenate(embs, axis=0)


def build_embedder(mode: str):
    """[pipeline_gallery.py]"""
    if mode == 'bfap':
        ckpt = getattr(_CFG, 'BFAP_CHECKPOINT', None)
        if ckpt is None:
            print("[warn] BFAP mode requested but CFG.BFAP_CHECKPOINT is not set; "
                  "falling back to osnet")
        else:
            pose_mode = getattr(_CFG, 'BFAP_POSE', 'none')
            return BFAPEmbedder(ckpt, pose_mode=pose_mode)
        mode = 'osnet'
    if mode == 'dino':
        if _DINO_AVAIL:
            return DINOv2Embedder()
        print("[warn] DINOv2 not available — trying OSNet")
        mode = 'osnet'
    if mode == 'osnet':
        if _TORCHREID_AVAIL:
            return OSNetEmbedder()
        print("[warn] torchreid not available — using histogram")
    return HistogramEmbedder()


# ══════════════════════════════════════════════════════════════════════════════
#  GALLERY EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_gallery(cap, by_frame, embedder, start_frame, end_frame, debug=None) -> dict:
    """Build tracklet gallery from video frames and detections.
    [pipeline_gallery.py]
    """
    from pipeline_tracklet import (
        Tracklet, compute_tracklet_spatial, finalise_tracklet_role
    )
    from body_part_features import (
        extract_body_part_features, attempt_jersey_number_hint,
        BODY_FEAT_DIM, masked_torso_descriptor,
        BODY_MASK_METHOD, _GRASS_HSV_LO, _GRASS_HSV_HI, _MASK_CENTER_FRAC,
        MASK_MIN_FG_RATIO, MASK_MAX_FG_RATIO,
    )
    from body_part_mask import compute_foreground_mask
    from body_part_guards import is_composite_crop

    tracklets: dict = {}
    det_count: dict = defaultdict(int)
    torso_sample_count: dict = defaultdict(int)  # tid -> samples taken so far

    total    = end_frame - start_frame
    t_start  = time.time()
    last_log = time.time()

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 1920
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    crop_buffer = []
    # Virtual tracking of body features count and torso sample count to decide want_torso
    virtual_body_feat_total_count = defaultdict(int)
    virtual_torso_sample_count = defaultdict(int)

    def _flush_crop_buffer():
        nonlocal crop_buffer
        if not crop_buffer:
            return

        # 1) Run embedder on all buffered crops at once (internally sub-batched by EMBEDDER_BATCH_SIZE)
        all_crops = [item['crop'] for item in crop_buffer]
        feats = embedder(all_crops)

        # 2) Parallelize CPU calculations (GrabCut, HSV histograms, and templates)
        def _cpu_worker(item):
            crop = item['crop']
            want_torso = item['want_torso']
            bbox_h = crop.shape[0]

            shared_mask = None
            if (BODY_MASK_METHOD not in ('none', 'hsv')
                    and bbox_h >= _CFG.MIN_BODY_FEAT_HEIGHT):
                try:
                    _km, _ok = compute_foreground_mask(
                        crop, BODY_MASK_METHOD,
                        _GRASS_HSV_LO, _GRASS_HSV_HI,
                        center_frac=_MASK_CENTER_FRAC,
                        min_fg_ratio=MASK_MIN_FG_RATIO,
                        max_fg_ratio=MASK_MAX_FG_RATIO)
                    if _ok:
                        shared_mask = _km
                except Exception:
                    pass

            if bbox_h < _CFG.MIN_BODY_FEAT_HEIGHT:
                bfeat = np.zeros(BODY_FEAT_DIM, dtype=np.float32)
                bfeat_valid = False
                mean_var = 0.0
                zone_valid = {}
            else:
                zone_valid = {}
                bfeat, bfeat_valid, mean_var = extract_body_part_features(
                    crop, zone_validity=zone_valid,
                    precomputed_mask=shared_mask)

            jersey_score = attempt_jersey_number_hint(crop)

            torso_desc = None
            if want_torso:
                torso_desc = masked_torso_descriptor(
                    crop, precomputed_mask=shared_mask)

            return {
                'shared_mask': shared_mask,
                'bfeat': bfeat,
                'bfeat_valid': bfeat_valid,
                'mean_var': mean_var,
                'zone_valid': zone_valid,
                'jersey_score': jersey_score,
                'torso_desc': torso_desc
            }

        import concurrent.futures
        import os
        max_workers = min(16, (os.cpu_count() or 4))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            cpu_results = list(executor.map(_cpu_worker, crop_buffer))

        # 3) Sequentially apply the computed embeddings and features to tracklets
        for item, feat, res in zip(crop_buffer, feats, cpu_results):
            d = item['d']
            fi = item['fi']
            tid = d['track_id']
            t = tracklets[tid]

            # Embeddings
            t.mean_feat = (feat.copy() if t.mean_feat is None
                           else (1 - _CFG.EMA_ALPHA) * t.mean_feat + _CFG.EMA_ALPHA * feat)
            if len(t.feat_bank) < _CFG.GALLERY_MAXSIZE:
                t.feat_bank.append(feat)
                t.feat_bank_frames.append(fi)
            elif fi % _CFG.GALLERY_BANK_STRIDE == 0:
                keep = _CFG.GALLERY_MAXSIZE // 4
                slot = keep + (fi % (_CFG.GALLERY_MAXSIZE - 2 * keep))
                t.feat_bank[slot] = feat
                t.feat_bank_frames[slot] = fi

            # Body features counts
            bfeat_valid = res['bfeat_valid']
            bfeat = res['bfeat']
            mean_var = res['mean_var']
            zone_valid = res['zone_valid']
            jersey_score = res['jersey_score']
            torso_desc = res['torso_desc']

            t.body_feat_total_count += 1
            if bfeat_valid:
                t.body_feat_valid_count += 1

            for zone_name, z_valid in zone_valid.items():
                t.body_zone_valid_counts.setdefault(zone_name, 0)
                if z_valid:
                    t.body_zone_valid_counts[zone_name] += 1

            if t.mean_body_feat is None:
                t.mean_body_feat = bfeat.copy()
            else:
                t.mean_body_feat = ((1 - _CFG.BODY_FEAT_EMA_ALPHA) * t.mean_body_feat
                                    + _CFG.BODY_FEAT_EMA_ALPHA * bfeat)

            if t.body_feat_mean_variance == 0.0:
                t.body_feat_mean_variance = mean_var
            else:
                t.body_feat_mean_variance = ((1 - _CFG.BODY_FEAT_EMA_ALPHA)
                                              * t.body_feat_mean_variance
                                              + _CFG.BODY_FEAT_EMA_ALPHA * mean_var)

            if t.jersey_number_likelihood == 0.0:
                t.jersey_number_likelihood = jersey_score
            else:
                t.jersey_number_likelihood = (0.85 * t.jersey_number_likelihood
                                              + 0.15 * jersey_score)

            # Torso descriptor
            if torso_desc is not None and torso_desc.sum() > 1e-6:
                if t.torso_color_hist is None:
                    t.torso_color_hist = torso_desc.copy()
                else:
                    alpha = _CFG.BODY_FEAT_EMA_ALPHA
                    t.torso_color_hist = ((1 - alpha) * t.torso_color_hist
                                          + alpha * torso_desc)
                    norm = t.torso_color_hist.sum()
                    if norm > 1e-6:
                        t.torso_color_hist /= norm
                torso_sample_count[tid] += 1

            if len(t.body_feat_bank) < _CFG.BODY_FEAT_BANK_MAXSIZE:
                t.body_feat_bank.append(bfeat)
            elif fi % _CFG.GALLERY_BANK_STRIDE == 0:
                keep = _CFG.BODY_FEAT_BANK_MAXSIZE // 4
                slot = keep + (fi % (_CFG.BODY_FEAT_BANK_MAXSIZE - 2 * keep))
                t.body_feat_bank[slot] = bfeat

        # Clear buffer
        crop_buffer = []

    for fi in range(start_frame, end_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        if time.time() - last_log > 5:
            pct = (fi - start_frame) / max(total, 1) * 100
            eta = ((time.time()-t_start)/max(fi-start_frame, 1)) * (total-(fi-start_frame))
            print(f"  [gallery] frame {fi} ({pct:.1f}%)  ETA {eta:.0f}s")
            last_log = time.time()

        dets = by_frame.get(fi, [])
        if not dets:
            continue

        if frame_w == 1 or frame_h == 1:
            frame_w, frame_h = frame.shape[1], frame.shape[0]
        h_f, w_f = frame.shape[:2]

        for d in dets:
            tid  = d['track_id']
            cnt  = det_count[tid]
            want = cnt < _CFG.MIN_STRIDE1_FRAMES or fi % _CFG.GALLERY_FRAME_STRIDE == 0
            x1   = max(0, int(d['x1'])); y1 = max(0, int(d['y1']))
            x2   = min(w_f, int(d['x2'])); y2 = min(h_f, int(d['y2']))

            if tid not in tracklets:
                tracklets[tid] = Tracklet(tid)
            t = tracklets[tid]
            t.dets.append(d)
            t.start_frame = fi if t.start_frame is None else min(t.start_frame, fi)
            t.end_frame   = fi if t.end_frame   is None else max(t.end_frame, fi)
            det_count[tid] += 1

            if x2 - x1 < _CFG.MIN_CROP_SIDE or y2 - y1 < _CFG.MIN_CROP_SIDE:
                continue
            crop = frame[y1:y2, x1:x2]
            if want:
                if getattr(_CFG, 'EMBED_CROP_QUALITY_GATE', False) and is_composite_crop(crop):
                    continue          # don't feed two-player crops to OSNet

                # Check torso requirements using virtual counts
                if tid not in virtual_body_feat_total_count:
                    virtual_body_feat_total_count[tid] = t.body_feat_total_count
                    virtual_torso_sample_count[tid] = torso_sample_count[tid]

                v_body_cnt = virtual_body_feat_total_count[tid]
                v_torso_cnt = virtual_torso_sample_count[tid]

                _torso_stride = getattr(_CFG, 'TORSO_COLOR_STRIDE', 4)
                _torso_max    = getattr(_CFG, 'TORSO_COLOR_MAX_SAMPLES', 30)

                want_torso = (
                    v_torso_cnt < _torso_max
                    and (v_torso_cnt == 0
                         or v_body_cnt % _torso_stride == 0)
                )

                virtual_body_feat_total_count[tid] += 1
                if want_torso:
                    virtual_torso_sample_count[tid] += 1

                crop_buffer.append({
                    'crop': crop,
                    'd': d,
                    'fi': fi,
                    'want_torso': want_torso
                })

        if len(crop_buffer) >= 1024:
            _flush_crop_buffer()

    # Flush remaining crops
    _flush_crop_buffer()

    for t in tracklets.values():
        if t.body_feat_total_count > 0:
            t.body_feat_valid_ratio = t.body_feat_valid_count / t.body_feat_total_count
        compute_tracklet_spatial(t, frame_w, frame_h)
        finalise_tracklet_role(t)
        # CHANGE 2: jersey_hists and jersey_prototypes not passed here — this
        # is the pre-conditioner gallery pass; role is refined later in
        # recalibrate_roles once the conditioner has built both structures.

    n_gk  = sum(1 for t in tracklets.values() if t.is_goalkeeper)
    n_ref = sum(1 for t in tracklets.values() if t.role == 'referee')
    n_torso_hist = sum(1 for t in tracklets.values() if t.torso_color_hist is not None)
    pct_torso = 100.0 * n_torso_hist / max(len(tracklets), 1)
        # Change 6: report raw cls_name distribution so goalkeeper detections are visible
    from collections import Counter as _Counter
    _cls_dist = _Counter(
        (d.get('cls_name') or 'player').lower().strip()
        for t in tracklets.values()
        for d in t.dets
    )
    _cls_gk_dets = _cls_dist.get('goalkeeper', 0)
    print(f"[load] cls_name distribution: {dict(_cls_dist)}")
    print(f"[gallery] built {len(tracklets)} tracklets  "
          f"(GK={n_gk}, referee={n_ref}, cls_gk_dets={_cls_gk_dets})  "
          f"in {time.time()-t_start:.1f}s")
    print(f"[gallery] torso_color_hist coverage: {n_torso_hist}/{len(tracklets)} "
          f"({pct_torso:.1f}%)")

    if debug:
        debug.summary.update({
            'n_team_a':     sum(1 for t in tracklets.values() if t.team == 'team_a'),
            'n_team_b':     sum(1 for t in tracklets.values() if t.team == 'team_b'),
            'n_referee':    n_ref,
            'n_goalkeeper': n_gk,
        })
        for t in tracklets.values():
            debug.log_team(t)

    return tracklets
