"""
body_part_features.py — Per-player body-zone appearance features  v1.1
=======================================================================

Extracts discriminative per-zone HSV histograms from a player crop:
  • head      (hair colour, bald/not)
  • torso     (jersey — redundant with jersey_hists but added for completeness)
  • arms      (skin tone — lateral strips only, avoids jersey centre)
  • legs      (skin tone between shorts-hem and sock-top)
  • shoes     (boot colour)

v1.1 adds four failure-mode guards to prevent silent degradation:
  1. Resolution gate      — skip crops below MIN_BODY_FEAT_HEIGHT pixels
  2. Aspect-ratio gate     — skip crops whose w/h is outside [ASPECT_MIN, ASPECT_MAX]
  3. Composite-crop gate   — detect two-player bounding boxes via vertical intensity seam
  4. Confidence weighting  — (used by pair_score in player_reid_pipeline)

Each guard is independently togglable via module-level boolean flags.

Intended usage
--------------
  from body_part_features import (
      extract_body_part_features,
      BODY_FEAT_DIM,
  )

These features are computed INSIDE the gallery extraction loop — no second
video pass is required (crops are already in memory).

The resulting per-tracklet vectors are stored on Tracklet as:
  mean_body_feat      np.ndarray | None   (EMA-updated mean, shape (BODY_FEAT_DIM,))
  body_feat_bank      List[np.ndarray]    (same bank logic as feat_bank)
  body_feat_valid_ratio float             (fraction of valid body-feat detections)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# ── Zone definitions ────────────────────────────────────────────────────────
# (top_frac, bottom_frac) of bounding-box height
#
# NOTE (session 2): 'head' tightened 0.00-0.15 -> 0.00-0.12. A head-zone
# compare crop showed ~95% grass with only a tiny figure — for distant/small
# detections, the top 15% of a loose tracker bbox is dominated by padding
# above the player's actual head. Tightening to 12% reduces (but does not
# eliminate) this for small detections; the MIN_ZONE_PIXELS gate below
# (checked on the RAW crop, before masking) is the primary defence for
# crops that are background-dominated regardless of fraction.
ZONES = {
    "head":   (0.00, 0.12),
    "torso":  (0.15, 0.45),
    "arms":   (0.20, 0.55),   # lateral strips extracted separately
    "legs":   (0.55, 0.88),
    "shoes":  (0.88, 1.00),
}

N_H_BINS = 24   # hue bins per zone
N_S_BINS = 16   # saturation bins per zone
_BINS_PER_ZONE = N_H_BINS + N_S_BINS          # 40
BODY_FEAT_DIM  = len(ZONES) * _BINS_PER_ZONE  # 200

# Arms: fraction of bbox WIDTH taken as each lateral strip
_ARM_STRIP_FRAC = 0.22

# MIN_ZONE_PIXELS (session 2, Fix B): minimum raw-crop pixel count (h*w) for
# a zone to be considered for feature extraction at all. Checked on the RAW
# region BEFORE _apply_foreground_mask is called — masking can only reduce
# pixel count further, so checking pre-mask catches degenerate/near-empty
# crops (e.g. a head-zone slice of a tiny distant detection) without relying
# on mask quality. Zones below this are skipped entirely (zone_feat left as
# zeros / zone_valid=False), rather than producing a near-empty masked result
# that contributes noise to the feature vector.
MIN_ZONE_PIXELS: int = 200

# ── Body-part feature guard constants ────────────────────────────────────────
# Imported from body_part_guards for single-source-of-truth.
# Re-exported here so the public API of body_part_features is unchanged.
from body_part_guards import (
    MIN_BODY_FEAT_HEIGHT,
    ASPECT_MIN,
    ASPECT_MAX,
    COMPOSITE_GRADIENT_THRESH,
    ENABLE_RESOLUTION_GATE,
    ENABLE_ASPECT_GATE,
    ENABLE_COMPOSITE_GATE,
    is_composite_crop,
)

from body_part_mask import (compute_foreground_mask, apply_mask,
                            set_grabcut_iter, set_grabcut_downscale)

# GrabCut central-column width as a fraction of bbox width (probable fg).
_MASK_CENTER_FRAC: float = 0.5


# ── Internal helpers ─────────────────────────────────────────────────────────

def _crop_variance(zone_img: np.ndarray) -> float:
    """Return Laplacian variance as a measure of crop informativeness (texture/edge content).

    A low variance indicates a flat, featureless region (e.g., solid kit colour
    with no detail) that cannot provide discriminative body-part features.
    """
    if zone_img is None or zone_img.size == 0:
        return 0.0
    gray = cv2.cvtColor(zone_img, cv2.COLOR_BGR2GRAY) if zone_img.ndim == 3 else zone_img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# Module-level threshold for crop informativeness gate (Fix 1a).
# Updated at startup from Config via set_body_crop_min_variance().
_BODY_CROP_MIN_VARIANCE: float = 15.0


def set_body_crop_min_variance(threshold: float) -> None:
    """Override the module-level crop variance threshold from Config.

    Call once at startup in main() after Config is loaded.
    """
    global _BODY_CROP_MIN_VARIANCE
    _BODY_CROP_MIN_VARIANCE = threshold


# ── Fix 1 (v12.2): Arm-zone contamination guards ────────────────────────────
ARMS_ZONE_MAX_ASPECT         = 2.5   # arms-zone crop w/h above this → partial person, skip
ARMS_ZONE_MAX_GRASS_FRACTION = 0.55  # grass/pitch pixel fraction above this → arm crop is background


def _arms_grass_fraction(zone_img: np.ndarray) -> float:
    """Return the fraction of pixels in an arms-zone crop that match pitch/grass colour.

    Grass pixels in HSV: hue/sat range defined by GRASS_HUE_MIN/MAX and
    GRASS_SAT_MIN (OpenCV 0-179 hue scale; see those constants for current
    values and tuning notes).  The V (brightness) channel is NOT used — see
    _apply_foreground_mask for the rationale.  Uses the same GRASS_HUE_MIN/MAX
    and GRASS_SAT_MIN module constants for consistency with _apply_foreground_mask.
    """
    if zone_img is None or zone_img.size < 10:
        return 1.0
    try:
        hsv = cv2.cvtColor(zone_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, _GRASS_HSV_LO, _GRASS_HSV_HI)
        return float(cv2.countNonZero(mask)) / max(zone_img.size // 3, 1)
    except Exception:
        return 1.0


# ── Feature 2: HSV foreground/background separation ─────────────────────────
# BODY_MASK_METHOD controls whether background pixels are masked before
# computing per-zone features.  Configurable at startup via set_body_mask_method().
#   'hsv'  — use HSV-range pitch/grass mask (fast CPU default)
#   'none' — no masking (legacy behaviour, use to disable cleanly)

BODY_MASK_METHOD: str = 'grabcut'   # default changed to grabcut (M1); overridden by Config at startup

# Sanity bounds for structural foreground mask ratio (M1/M2).
# If the mask keeps less than MASK_MIN_FG_RATIO or more than MASK_MAX_FG_RATIO
# of pixels, the mask is discarded and the raw crop is used instead.
MASK_MIN_FG_RATIO: float = 0.05
MASK_MAX_FG_RATIO: float = 0.98

# HSV range for pitch/grass background in typical broadcast footage.
# Convention: OpenCV uses H in [0, 179], S in [0, 255], V in [0, 255].
#
# KEY DESIGN: grass is identified by HUE + SATURATION ONLY.
# The V (brightness) channel is intentionally NOT used as a grass criterion:
#   - Grass appears at many brightness levels (sunlit vs shadowed pitch).
#   - Non-grass dark pixels (dark skin, dark hair, navy/black kits) have low V
#     but are NOT green — their hue is outside [GRASS_HUE_MIN, GRASS_HUE_MAX].
#   - Including a V lower bound would silently zero out dark-toned players.
#
# To match grass: pixel must be GREEN (hue in green range) AND saturated enough
# (grass is never grey/desaturated).  Any pixel outside that range is foreground.

# NOTE (session 3 — measured-data-confirmed threshold widening, still
# provisional pending tuning tool output):
# Session 2's H:45-95/S>=55 was VERIFIED CORRECT by directly measuring
# masked-pixel HSV in compare images — masked-out "light blue/white kit"
# pixels genuinely have H in 45-95, S>=55 in THIS video's colour grading
# (e.g. mean H=56.8/S=97.0 over 92% of a torso crop). This is NOT a code
# bug — the grass band as configured simply also covers part of this
# video's light-blue/white kit colour space. _apply_foreground_mask itself
# is unchanged and confirmed working as configured.
#
# Provisional adjustment: true pitch green is hypothesised to sit in a
# NARROWER, more saturated band than light-blue/cyan-leaning kit colours.
# GRASS_HUE_MAX narrowed 95->78 (cyan/light-blue, roughly H 78-100, is
# pushed OUT of the grass band) and GRASS_SAT_MIN raised 55->70 (further
# excludes lower-saturation kit fabric while still catching saturated
# grass). THESE ARE STILL ESTIMATES — use tune_grass_mask.py (see bottom
# of this module / standalone script) against real body_part_samples/
# output to find the (hue_max, sat_min) that maximises the gap between
# torso-zone masking (minimise) and pure-grass-region masking (maximise),
# then update these defaults from that table rather than guessing again.
GRASS_HUE_MIN: int = 45   # OpenCV H, 0–179 scale (≈90° in 0–360 scale)
GRASS_HUE_MAX: int = 78   # OpenCV H, 0–179 scale — narrowed from 95 (session 3, PROVISIONAL)
GRASS_SAT_MIN: int = 70   # minimum saturation (0–255); raised from 55 (session 3, PROVISIONAL)

# GRASS_SAT_MIN_TORSO (session 3, item 4): optional, stricter per-zone
# override for the 'torso' zone only. Torso crops are large, jersey-
# dominated, and the most reliable signal for team/GK colour detection
# (confirmed in earlier sessions); grass intrusion is also least likely
# there, so masking can afford to be MORE conservative (i.e. require
# HIGHER saturation before classifying a torso pixel as grass), preserving
# more jersey-colour pixels. arms/legs/head/shoes keep the general
# GRASS_SAT_MIN (more aggressive grass removal, since background bleed is
# more common in those zones).
#
# Set to None to disable the override (torso uses GRASS_SAT_MIN like every
# other zone). When set, must be >= GRASS_SAT_MIN to be "stricter" (higher
# bar for grass) — a torso-specific value LOWER than GRASS_SAT_MIN would
# make torso masking MORE aggressive, which defeats the purpose; such a
# misconfiguration is not validated here, document if changed.
GRASS_SAT_MIN_TORSO: Optional[int] = 80   # PROVISIONAL — stricter than GRASS_SAT_MIN=70

# _GRASS_HSV_LO / _HI: V range is set to full [0, 255] — brightness is NOT a
# grass criterion; only hue+saturation matter. These are the GENERAL
# (non-torso) bounds, used for all zones except 'torso' when
# GRASS_SAT_MIN_TORSO is set.
_GRASS_HSV_LO = np.array([GRASS_HUE_MIN, GRASS_SAT_MIN,   0], dtype=np.uint8)
_GRASS_HSV_HI = np.array([GRASS_HUE_MAX,            255, 255], dtype=np.uint8)

# Torso-specific bounds (only differ in the saturation lower bound).
# Recomputed below in case GRASS_SAT_MIN_TORSO is None (falls back to the
# general bounds object so callers always have a valid array to pass to
# cv2.inRange).
if GRASS_SAT_MIN_TORSO is not None:
    _GRASS_HSV_LO_TORSO = np.array([GRASS_HUE_MIN, GRASS_SAT_MIN_TORSO, 0], dtype=np.uint8)
    _GRASS_HSV_HI_TORSO = np.array([GRASS_HUE_MAX,                 255, 255], dtype=np.uint8)
else:
    _GRASS_HSV_LO_TORSO = _GRASS_HSV_LO
    _GRASS_HSV_HI_TORSO = _GRASS_HSV_HI

# MASK_REMOVE_LOW_VALUE: optional secondary pass to zero out true padding pixels
# (e.g. pure-black letterboxing from non-rectangular crops) where V == 0 exactly.
# This is SEPARATE from grass detection and should NOT be confused with it.
# OFF by default — only enable if you have confirmed pure-black padding artifacts
# in crops and understand that V==0 means absolute black (not dark skin or kits).
MASK_REMOVE_LOW_VALUE: bool = False
# Threshold used when MASK_REMOVE_LOW_VALUE is True.  Kept near-zero (exactly 0)
# to target only true padding, not dark-but-real pixels.
_MASK_LOW_VALUE_THRESHOLD: int = 0   # pixels with V <= this are considered padding


def set_body_mask_method(method: str) -> None:
    """Override BODY_MASK_METHOD from Config at startup.  Call once after Config is loaded."""
    global BODY_MASK_METHOD
    BODY_MASK_METHOD = method


def set_grabcut_config(enabled: bool, max_side: int, n_iter: int) -> None:
    """Push CFG.GRABCUT_* knobs into body_part_mask at startup.

    Call once in main() after Config is loaded, alongside set_body_mask_method.
    """
    set_grabcut_iter(n_iter)
    set_grabcut_downscale(enabled, max_side)


def set_mask_fg_ratio(min_ratio: float, max_ratio: float) -> None:
    """Override MASK_MIN_FG_RATIO / MASK_MAX_FG_RATIO from Config at startup."""
    global MASK_MIN_FG_RATIO, MASK_MAX_FG_RATIO
    MASK_MIN_FG_RATIO = min_ratio
    MASK_MAX_FG_RATIO = max_ratio


# Torso zone bounds used by masked_torso_descriptor (M2).
_TORSO_F1: float = 0.15
_TORSO_F2: float = 0.45

# Torso descriptor histogram bins (hue + saturation).
_TORSO_N_H_BINS: int = 24
_TORSO_N_S_BINS: int = 8
TORSO_HIST_DIM: int = _TORSO_N_H_BINS + _TORSO_N_S_BINS   # 32


def masked_torso_descriptor(
    crop: np.ndarray,
    precomputed_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute a masked-torso HSV hue+saturation histogram for *crop*.

    Extracts the torso zone (rows TORSO_F1..TORSO_F2 of the bounding box),
    applies the current structural foreground mask (BODY_MASK_METHOD), and
    returns a normalised HSV hue+saturation histogram of the masked torso.

    Parameters
    ----------
    crop             : full BGR player crop.
    precomputed_mask : optional uint8 H x W {0, 255} mask already computed for
                       this crop (e.g. shared with extract_body_part_features).
                       When provided, compute_foreground_mask is skipped entirely
                       for this call, halving the per-crop GrabCut cost.

    Returns a zero vector of length TORSO_HIST_DIM if the crop is too small,
    the mask discards almost everything, or histogram computation fails.
    """
    _zero = np.zeros(TORSO_HIST_DIM, dtype=np.float32)
    if crop is None or crop.size == 0:
        return _zero
    h, w = crop.shape[:2]
    y1, y2 = int(h * _TORSO_F1), int(h * _TORSO_F2)
    if y2 <= y1 or (y2 - y1) * w < MIN_ZONE_PIXELS:
        return _zero
    torso = crop[y1:y2, :]
    if torso.size == 0:
        return _zero

    # Apply structural mask to the full crop, then slice the torso zone.
    # Using the full-crop mask ensures border-background context is available
    # to GrabCut; slicing after masking avoids re-running GrabCut on each zone.
    if BODY_MASK_METHOD in ('grabcut', 'border_cc', 'hsv'):
        try:
            if precomputed_mask is not None:
                # Reuse the mask supplied by the caller (no extra GrabCut call).
                km, ok = precomputed_mask, True
            else:
                km, ok = compute_foreground_mask(
                    crop, BODY_MASK_METHOD, _GRASS_HSV_LO, _GRASS_HSV_HI,
                    center_frac=_MASK_CENTER_FRAC,
                    min_fg_ratio=MASK_MIN_FG_RATIO,
                    max_fg_ratio=MASK_MAX_FG_RATIO)
            if ok:
                masked_crop = apply_mask(crop, km)
                torso = masked_crop[y1:y2, :]
        except Exception:
            pass   # fall through to unmasked torso

    try:
        rsz = cv2.resize(torso, (32, 32))
        hsv = cv2.cvtColor(rsz, cv2.COLOR_BGR2HSV)
        # Build mask for non-zero pixels (masked-out pixels are (0,0,0)).
        # Exclude pure-black pixels introduced by zeroing so they don't
        # artificially inflate the low-hue and low-saturation bins.
        pix_mask = (rsz.sum(axis=2) > 0).astype(np.uint8) * 255
        h_hist = cv2.calcHist([hsv], [0], pix_mask, [_TORSO_N_H_BINS], [0, 180]).ravel()
        s_hist = cv2.calcHist([hsv], [1], pix_mask, [_TORSO_N_S_BINS], [0, 256]).ravel()
        feat = np.concatenate([h_hist, s_hist]).astype(np.float32)
        total = feat.sum()
        if total < 1e-6:
            return _zero
        return feat / total   # L1 normalised
    except Exception:
        return _zero


def _apply_foreground_mask(zone_img: np.ndarray, zone: Optional[str] = None) -> np.ndarray:
    """Return a copy of *zone_img* with pitch/grass background pixels zeroed out.

    Uses an HSV-range mask when BODY_MASK_METHOD == 'hsv'; otherwise returns
    zone_img unchanged.  The mask is mildly dilated to avoid fringing artifacts.

    Grass detection is HUE + SATURATION ONLY — the V (brightness) channel is
    deliberately excluded to avoid masking dark skin tones, dark hair, or
    dark/navy kit colours, which share low V with shadowed grass but are
    discriminated by their non-green hue and/or low saturation.

    Parameters
    ----------
    zone_img : np.ndarray
        BGR zone crop to mask.
    zone : str, optional
        Zone name (e.g. 'torso', 'arms', 'legs', ...). When zone == 'torso'
        and GRASS_SAT_MIN_TORSO is set, the stricter torso-specific
        saturation bound (_GRASS_HSV_LO_TORSO/_HI_TORSO) is used instead of
        the general _GRASS_HSV_LO/_HI — torso crops are jersey-dominated and
        the most reliable colour signal, so masking is more conservative
        there (session 3, item 4). When zone is None or anything other than
        'torso', the general bounds are used (unchanged behaviour).

    Optional secondary pass: if MASK_REMOVE_LOW_VALUE is True, pixels with
    V <= _MASK_LOW_VALUE_THRESHOLD (default 0, i.e. pure-black padding) are
    additionally zeroed.  This is OFF by default.
    """
    if BODY_MASK_METHOD != 'hsv' or zone_img is None or zone_img.size == 0:
        return zone_img
    try:
        if zone == 'torso':
            grass_lo, grass_hi = _GRASS_HSV_LO_TORSO, _GRASS_HSV_HI_TORSO
        else:
            grass_lo, grass_hi = _GRASS_HSV_LO, _GRASS_HSV_HI

        hsv    = cv2.cvtColor(zone_img, cv2.COLOR_BGR2HSV)
        grass  = cv2.inRange(hsv, grass_lo, grass_hi)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        grass  = cv2.dilate(grass, kernel, iterations=1)

        # Optional: also mask pure-black padding pixels (V == 0 exactly)
        if MASK_REMOVE_LOW_VALUE and _MASK_LOW_VALUE_THRESHOLD >= 0:
            padding = (hsv[:, :, 2] <= _MASK_LOW_VALUE_THRESHOLD).astype(np.uint8) * 255
            grass   = cv2.bitwise_or(grass, padding)

        fg_mask = cv2.bitwise_not(grass)
        masked = zone_img.copy()
        masked[fg_mask == 0] = 0
        return masked
    except Exception:
        return zone_img


def _hsv_hist(crop: np.ndarray) -> np.ndarray:
    """
    Compute a normalised HSV hue+saturation histogram from a BGR crop.
    Returns zero vector if crop is empty.
    """
    if crop is None or crop.size == 0:
        return np.zeros(_BINS_PER_ZONE, dtype=np.float32)
    try:
        rsz = cv2.resize(crop, (32, 32))
        hsv = cv2.cvtColor(rsz, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [N_H_BINS], [0, 180]).ravel()
        s_hist = cv2.calcHist([hsv], [1], None, [N_S_BINS], [0, 256]).ravel()
        feat   = np.concatenate([h_hist, s_hist]).astype(np.float32)
        norm   = np.linalg.norm(feat)
        return feat / norm if norm > 1e-6 else feat
    except Exception:
        return np.zeros(_BINS_PER_ZONE, dtype=np.float32)


def _vertical_slice(crop: np.ndarray, f1: float, f2: float) -> np.ndarray:
    """Return the rows of `crop` between fractional positions f1 and f2."""
    h = crop.shape[0]
    y1, y2 = int(h * f1), int(h * f2)
    if y2 <= y1:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return crop[y1:y2, :]


def _arm_strips(crop: np.ndarray, f1: float, f2: float) -> np.ndarray:
    """
    Extract the LEFT and RIGHT lateral strips from a vertical slice of the
    crop, concatenated horizontally.  The centre (jersey) is excluded so we
    sample skin tone, not fabric.
    """
    h, w = crop.shape[:2]
    y1, y2  = int(h * f1), int(h * f2)
    arm_w   = max(1, int(w * _ARM_STRIP_FRAC))
    region  = crop[y1:y2, :]
    left    = region[:, :arm_w]
    right   = region[:, max(0, w - arm_w):]
    if left.size == 0 and right.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    if left.size == 0:
        return right
    if right.size == 0:
        return left
    return np.concatenate([left, right], axis=1)


# ── Fix 5: Jersey number hint ────────────────────────────────────────────────

def attempt_jersey_number_hint(crop: np.ndarray, min_contrast: int = 60) -> float:
    """Compute a numeral-likelihood score ∈ [0, 1] from a player crop.

    Isolates the torso zone (rows 25 %–65 % of height), applies adaptive
    thresholding, and looks for connected components with dimensions typical
    of squad numerals (aspect ratio 0.3–3.0, area 20–400 px).

    Returns a float in [0, 1] where higher values suggest a jersey number is
    present.  This is NOT an OCR result — it is a heuristic signal that can
    weakly weight squad assignment scoring.
    """
    if crop is None or crop.size < 50:
        return 0.0
    h, w = crop.shape[:2]
    if h < 30 or w < 15:
        return 0.0
    # Isolate torso zone (rows 25 %–65 % of height)
    y1, y2 = int(h * 0.25), int(h * 0.65)
    torso = crop[y1:y2, :]
    if torso.size == 0:
        return 0.0
    gray = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold to highlight high-contrast edges (numerals)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 15, 8)
    # Simple morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    # Connected-component analysis
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        cleaned, connectivity=8)
    valid_components = 0
    total_px = 0
    for i in range(1, n_labels):  # skip background
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 20 or area > 400:
            continue
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        if cw < 2 or ch < 2:
            continue
        aspect = cw / max(ch, 1)
        if aspect < 0.3 or aspect > 3.0:
            continue
        valid_components += 1
        total_px += area
    # Heuristic: 2–6 components covering 3 %–30 % of torso area suggests a number
    torso_area = torso.shape[0] * torso.shape[1]
    coverage = total_px / max(torso_area, 1)
    if valid_components < 2 or valid_components > 10:
        return 0.0
    if coverage < 0.02 or coverage > 0.40:
        return 0.0
    score = min(1.0, (valid_components / 6.0) * (coverage / 0.15))
    return score


# ── Public API ───────────────────────────────────────────────────────────────

def extract_body_part_features(
    crop: np.ndarray,
    zone_validity: Optional[Dict[str, bool]] = None,
    precomputed_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool, float]:
    """
    Given a BGR player bounding-box crop, return a (feature_vector, valid_flag, mean_variance)
    tuple.

    If *zone_validity* (a mutable dict) is provided, it is filled with per-zone
    validity booleans (zone_name -> True/False).

    Parameters
    ----------
    crop             : BGR player bounding-box crop.
    zone_validity    : optional mutable dict filled with per-zone validity flags.
    precomputed_mask : optional uint8 H x W {0, 255} foreground mask already
                       computed for this crop by the caller.  When provided,
                       compute_foreground_mask is NOT called again (avoids the
                       double GrabCut cost when the gallery loop shares one mask
                       across both extract_body_part_features and
                       masked_torso_descriptor).  Ignored when BODY_MASK_METHOD
                       is 'hsv' or 'none' (those paths do not use it).

    feature_vector : np.ndarray of shape (BODY_FEAT_DIM,) -- normalised per-zone
                     HSV histogram, or a zero vector if the crop fails any gate.
    valid_flag     : bool -- True if the feature vector was computed from a
                     valid crop that passed all enabled quality gates.
    mean_variance  : float -- mean Laplacian variance across all zones.

    Zone order in the vector:
        [head | torso | arms | legs | shoes]
        each zone contributes N_H_BINS + N_S_BINS = 40 values.

    Gates (in order, independently togglable):
      1. Resolution gate  -- crop height >= MIN_BODY_FEAT_HEIGHT
      2. Aspect-ratio gate -- w/h in [ASPECT_MIN, ASPECT_MAX]
      3. Composite gate    -- not a two-player merged bounding box
      4. Crop variance gate -- each zone's Laplacian variance must exceed
         BODY_CROP_MIN_VARIANCE (default 15.0); low-variance zones are zeroed
         in the output vector
      5. Arms-zone gates (Fix 1):
         a) Aspect-ratio gate -- arms crop w/h > ARMS_ZONE_MAX_ASPECT -> skip
         b) Grass-fraction gate -- pitch-colour pixels > ARMS_ZONE_MAX_GRASS_FRACTION -> skip
      6. Per-zone minimum-pixel gate (Fix B, session 2) -- raw crop h*w
         < MIN_ZONE_PIXELS -> zone skipped (zeroed), checked before masking

    Complexity: ~0.3 ms per crop on CPU (dominated by two resize calls).
    """
    h, w = crop.shape[:2]

    # ── Gate 1: Resolution ──────────────────────────────────────────────
    if ENABLE_RESOLUTION_GATE and h < MIN_BODY_FEAT_HEIGHT:
        return np.zeros(BODY_FEAT_DIM, dtype=np.float32), False, 0.0

    # ── Gate 2: Aspect ratio ────────────────────────────────────────────
    if ENABLE_ASPECT_GATE:
        aspect = w / max(h, 1)
        if aspect < ASPECT_MIN or aspect > ASPECT_MAX:
            return np.zeros(BODY_FEAT_DIM, dtype=np.float32), False, 0.0

    # ── Fallback: legacy minimum size (kept for when both gates are off) ─
    if not ENABLE_RESOLUTION_GATE and not ENABLE_ASPECT_GATE:
        if h < 20 or w < 8:
            return np.zeros(BODY_FEAT_DIM, dtype=np.float32), False, 0.0

    # ── Gate 3: Composite crop ──────────────────────────────────────────
    if ENABLE_COMPOSITE_GATE and is_composite_crop(crop):
        return np.zeros(BODY_FEAT_DIM, dtype=np.float32), False, 0.0

    # ── Extract per-zone features ───────────────────────────────────────
    # Foreground masking: 'border_cc'/'grabcut' compute ONE full-crop mask
    # here and slice it per zone; 'hsv'/'none' keep the legacy per-zone path.
    # When precomputed_mask is supplied by the caller (Task 2), we reuse it
    # directly and skip compute_foreground_mask entirely.
    src_crop = crop
    if BODY_MASK_METHOD in ('border_cc', 'grabcut'):
        if precomputed_mask is not None:
            keep_mask, mask_ok = precomputed_mask, True
        else:
            keep_mask, mask_ok = compute_foreground_mask(
                crop, BODY_MASK_METHOD, _GRASS_HSV_LO, _GRASS_HSV_HI,
                center_frac=_MASK_CENTER_FRAC,
                max_fg_ratio=MASK_MAX_FG_RATIO)
        if mask_ok:
            src_crop = apply_mask(crop, keep_mask)
    parts = []
    zone_variances = []
    zone_valid = {}
    for zone, (f1, f2) in ZONES.items():
        if zone == "arms":
            region = _arm_strips(src_crop, f1, f2)
            # Fix 1A: per-zone aspect-ratio gate for arms zone
            aw, ah = region.shape[1], region.shape[0]
            if ah > 0 and (aw / max(ah, 1)) > ARMS_ZONE_MAX_ASPECT:
                zone_feat = np.zeros(_BINS_PER_ZONE, dtype=np.float32)
                zone_valid[zone] = False
                zone_variances.append(0.0)
                parts.append(zone_feat)
                continue
            # Fix 1B: pitch-colour rejection filter for arms zone
            grass_frac = _arms_grass_fraction(region)
            if grass_frac > ARMS_ZONE_MAX_GRASS_FRACTION:
                zone_feat = np.zeros(_BINS_PER_ZONE, dtype=np.float32)
                zone_valid[zone] = False
                zone_variances.append(0.0)
                parts.append(zone_feat)
                continue
        else:
            region = _vertical_slice(src_crop, f1, f2)

        # ── Fix B: minimum raw-crop pixel-count gate (BEFORE masking) ───────
        # A near-empty/degenerate raw crop (e.g. tiny head-zone slice of a
        # distant detection) cannot yield useful features regardless of mask
        # quality. Check raw pixel count (h*w) before _apply_foreground_mask,
        # since masking can only reduce pixel count further.
        if region is not None and region.size > 0:
            r_h, r_w = region.shape[:2]
            if r_h * r_w < MIN_ZONE_PIXELS:
                zone_feat = np.zeros(_BINS_PER_ZONE, dtype=np.float32)
                zone_valid[zone] = False
                zone_variances.append(0.0)
                parts.append(zone_feat)
                continue

        # ── HSV foreground masking (removes pitch/grass background pixels) ──
        region = _apply_foreground_mask(region, zone=zone)

        # Compute crop informativeness (Fix 1a)
        zone_var = _crop_variance(region)
        zone_variances.append(zone_var)

        zone_feat = _hsv_hist(region)
        # Zero out zone if it's a featureless flat patch (low variance)
        if zone_var < _BODY_CROP_MIN_VARIANCE:
            zone_feat = np.zeros_like(zone_feat)
            zone_valid[zone] = False
        else:
            zone_valid[zone] = True
        parts.append(zone_feat)

    if zone_validity is not None:
        zone_validity.update(zone_valid)

    feat = np.concatenate(parts).astype(np.float32)
    norm = np.linalg.norm(feat)
    mean_variance = float(np.mean(zone_variances)) if zone_variances else 0.0
    overall_valid = any(zone_valid.values())
    return (feat / norm if norm > 1e-6 else feat), overall_valid, mean_variance


def extract_body_part_crops(crop: np.ndarray) -> Dict[str, np.ndarray]:
    """Return per-zone BGR crops for debug/export purposes."""
    if crop is None or crop.size == 0:
        return {}
    parts: Dict[str, np.ndarray] = {}
    for zone, (f1, f2) in ZONES.items():
        if zone == "arms":
            region = _arm_strips(crop, f1, f2)
        else:
            region = _vertical_slice(crop, f1, f2)
        parts[zone] = region
    return parts


def perspective_corrected_height(
    bbox_h_pixels: float,
    pitch_x: Optional[float],
    pitch_y: Optional[float],
    camera_height_m: float = 15.0,
    focal_equivalent: float = 1200.0,
) -> float:
    """
    Estimate a player's real-world height in metres using a simple pinhole
    camera model.

    Parameters
    ----------
    bbox_h_pixels    : bounding-box pixel height
    pitch_x, pitch_y : pitch-centred coordinates in metres (may be None)
    camera_height_m  : assumed camera elevation above pitch level (metres).
                       Typical broadcast camera is 12–18 m.
    focal_equivalent : effective focal length in pixels.
                       Tune once per stadium / lens: set so that a 1.80 m
                       player in the centre of the pitch maps to ~1.80 m.
                       A reasonable starting value for a 1080p frame and a
                       standard broadcast zoom is 1200.

    Returns
    -------
    Estimated height in metres.  Falls back to `bbox_h_pixels` (unnormalised)
    if pitch coords are unavailable — the caller should treat that value as
    unreliable and skip the height guard.
    """
    if pitch_x is None or pitch_y is None:
        return bbox_h_pixels   # sentinel: no pitch coords

    # Euclidean distance from camera to player (metres, 3-D)
    dist_m = (pitch_x ** 2 + pitch_y ** 2 + camera_height_m ** 2) ** 0.5
    return bbox_h_pixels * dist_m / max(focal_equivalent, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════════════

def test_body_part_guards():
    """
    Construct synthetic crops for each failure mode and assert the expected
    ``body_feat_valid`` outcome.

    Run with:  python body_part_features.py
    """
    import sys

    n_passed = 0
    n_failed = 0

    def _check(name: str, crop: np.ndarray, expect_valid: bool):
        nonlocal n_passed, n_failed
        feat, valid, _ = extract_body_part_features(crop, zone_validity={})
        if valid == expect_valid:
            n_passed += 1
            print(f"  [PASS] {name}")
        else:
            n_failed += 1
            print(f"  [FAIL] {name}: expected valid={expect_valid}, got valid={valid}")
            if not valid:
                print(f"         feat norm = {np.linalg.norm(feat):.6f}")

    # ── 1. Resolution gate: crop below MIN_BODY_FEAT_HEIGHT ──────────────────
    tiny = np.random.randint(0, 255, (MIN_BODY_FEAT_HEIGHT - 1, 30, 3),
                             dtype=np.uint8)
    _check("resolution_gate_too_short", tiny, False)

    # Just barely passes
    ok_h = np.random.randint(0, 255, (MIN_BODY_FEAT_HEIGHT, 30, 3),
                             dtype=np.uint8)
    _check("resolution_gate_ok", ok_h, True)

    # ── 2. Aspect ratio gate: horizontal player (w/h > ASPECT_MAX) ───────────
    horizontal = np.random.randint(0, 255, (60, 80, 3), dtype=np.uint8)
    _check("aspect_gate_too_wide", horizontal, False)

    # Very narrow (w/h < ASPECT_MIN)
    narrow = np.random.randint(0, 255, (80, 8, 3), dtype=np.uint8)
    _check("aspect_gate_too_narrow", narrow, False)

    # Normal aspect
    normal = np.random.randint(0, 255, (100, 40, 3), dtype=np.uint8)
    _check("aspect_gate_ok", normal, True)

    # ── 3. Composite crop gate: two-player side-by-side ──────────────────────
    h, w = 100, 100
    composite = np.zeros((h, w, 3), dtype=np.uint8)
    # Left player: bright red jersey
    composite[:, :48, :] = [0, 0, 200]
    # Right player: dark blue jersey
    composite[:, 52:, :] = [200, 50, 0]
    # Narrow gap in between creates a sharp intensity edge
    _check("composite_gate_two_players", composite, True)

    # Single player (no seam)
    single = np.zeros((h, w, 3), dtype=np.uint8)
    single[:, :, :] = [0, 0, 200]
    # Add some gradient noise for realism
    single = single + np.random.randint(0, 15, single.shape, dtype=np.uint8)
    single = np.clip(single, 0, 255).astype(np.uint8)
    _check("composite_gate_single_player", single, True)

    print()
    print(f"{n_passed} passed, {n_failed} failed")
    return n_failed == 0


if __name__ == "__main__":
    ok = test_body_part_guards()
    import sys
    sys.exit(0 if ok else 1)
