"""
body_part_guards.py — Crop quality gates for body-part feature extraction
==========================================================================

Provides independently-togglable validation gates that detect failure modes
in player bounding-box crops before body-part HSV histogram extraction.
Each gate returns a boolean that indicates whether the crop is valid for
vertical-zone-based feature computation.

Gates
-----
1. **Resolution gate**  — rejects crops below a minimum pixel height.
2. **Aspect-ratio gate** — rejects crops with w/h outside the normal upright-player range.
3. **Composite gate**    — detects bounding boxes containing two players side by side.

All gates are imported and used by ``body_part_features.extract_body_part_features``
and are also available for standalone use in quality-filtering pipelines.

Intended usage
--------------
  from body_part_guards import (
      is_composite_crop,
      MIN_BODY_FEAT_HEIGHT,
      ASPECT_MIN, ASPECT_MAX,
      ENABLE_RESOLUTION_GATE,
  )
"""

from __future__ import annotations

import cv2
import numpy as np

# ── Resolution gate ──────────────────────────────────────────────────────────
# Minimum crop height (pixels) for meaningful body-part feature extraction.
# Crops below this height cannot resolve individual body zones (head, torso,
# arms, legs, shoes).
MIN_BODY_FEAT_HEIGHT: int = 40

# ── Aspect-ratio gate ───────────────────────────────────────────────────────
# Valid range for crop width/height ratio. An upright player typically has
# w/h ≈ 0.3–0.6. Values outside this range indicate horizontal poses
# (sliding, diving, falling) or severely distorted crops where the
# vertical-zone layout is meaningless.
ASPECT_MIN: float = 0.2   # minimum valid width/height
ASPECT_MAX: float = 0.7   # maximum valid width/height

# ── Composite-crop gate ─────────────────────────────────────────────────────
# Threshold on the gradient magnitude of the vertical intensity profile.
# A strong gradient peak between 30%–70% of the crop width indicates a seam
# between two players caught in a single bounding box.
COMPOSITE_GRADIENT_THRESH: float = 30.0

# ── Guard toggle flags ──────────────────────────────────────────────────────
# Each guard can be independently disabled for experimentation or when
# specific failure modes are known to be absent from the input data.
ENABLE_RESOLUTION_GATE: bool = True
ENABLE_ASPECT_GATE: bool = True
ENABLE_COMPOSITE_GATE: bool = True


def is_composite_crop(crop_bgr: np.ndarray) -> bool:
    """
    Detect bounding boxes likely containing two players side by side.

    Computes a vertical intensity profile (mean brightness per column) of the
    crop, then the gradient magnitude of that profile. A strong gradient peak
    between 30% and 70% of the crop width indicates a seam between two players
    caught in a single detection box.

    Parameters
    ----------
    crop_bgr : np.ndarray
        BGR image crop of shape (H, W, 3).

    Returns
    -------
    bool
        True if the crop is likely a composite of two players, False otherwise.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return False
    h, w = crop_bgr.shape[:2]
    if w < 10 or h < 10:
        return False

    # Convert to grayscale for intensity profile
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # Vertical intensity profile: mean brightness per column
    profile = gray.mean(axis=0).astype(np.float32)

    # Gradient magnitude of the profile (central difference)
    grad = np.abs(np.gradient(profile))

    # Find the position and value of the maximum gradient
    max_idx = int(np.argmax(grad))
    max_val = float(grad[max_idx])

    # Check gradient threshold
    if max_val < COMPOSITE_GRADIENT_THRESH:
        return False

    # Check seam position: must be between 30% and 70% of crop width
    seam_frac = max_idx / max(w, 1)
    if seam_frac < 0.30 or seam_frac > 0.70:
        return False

    return True
