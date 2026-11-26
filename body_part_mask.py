"""
body_part_mask.py — Foreground (player) mask methods for body-part features  v2.0
=================================================================================

Provides colour-agnostic structural figure-ground separation for player crops.
The primary method ('grabcut') runs two explicit stages on the full crop:

  Stage 1 (outer background removal): GrabCut with a spatial prior.
    - 2-px outer border ring    = GC_BGD  (sure background)
    - everything else           = GC_PR_BGD (probable background)
    - central vertical column   = GC_PR_FGD (probable foreground)
    - inner core of that column = GC_FGD  (sure foreground)
    GrabCut learns background/foreground colour models from these seeds.
    Because the border ring is seeded as background, the pitch colour is
    captured in the BG model regardless of whether it is green, cyan, or
    any other colour — making the method colour-agnostic.

  Stage 2 (interior pocket removal): On the Stage-1 foreground mask, find
    connected background-labelled regions that are enclosed by foreground
    (arm gaps, body holes).  Each such pocket is compared to the Stage-1
    background GMM mean and foreground GMM mean.  A pocket whose mean
    colour is closer to the foreground model is KEPT (e.g. dark jersey
    visible through an arm gap); a pocket closer to the background model is
    REMOVED.

  No grass-HSV cleanup is applied inside the GrabCut path.  The HSV bounds
  accepted as arguments are used ONLY by the legacy 'hsv' and 'border_cc'
  fallbacks.

Legacy methods ('border_cc', 'hsv', 'none') are preserved as explicit
fallbacks and retain their original behaviour exactly.

New Config knobs (consumed by callers, not set here):
    BODY_MASK_METHOD    = 'grabcut'   # primary method
    MASK_MIN_FG_RATIO   = 0.05        # sanity lower bound
    MASK_MAX_FG_RATIO   = 0.98        # sanity upper bound

Public API (unchanged):
    mask, ok = compute_foreground_mask(crop_bgr, method, grass_lo, grass_hi,
                                       center_frac=0.5,
                                       min_fg_ratio=0.05,
                                       max_fg_ratio=0.98)
    masked   = apply_mask(crop_bgr, mask)
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

# Crops smaller than this (in either dimension) are not worth segmenting;
# the caller falls back to the unmasked crop.
_MIN_SIDE_FOR_MASK: int = 12

# GrabCut iteration count per stage.  Overridden at startup from CFG via
# set_grabcut_iter(); default 2 is a good speed/quality trade-off for the
# small player crops we operate on (hard-coded 3 previously).
_GRABCUT_ITERS: int = 2

# Downscale-before-GrabCut settings (Task 3).
# When _GRABCUT_DOWNSCALE is True, a crop whose larger side exceeds
# _GRABCUT_MAX_SIDE is scaled down (INTER_AREA) before GrabCut, then the
# resulting mask is upsampled back to the original size (INTER_NEAREST).
# Overridden at startup via set_grabcut_downscale().
_GRABCUT_DOWNSCALE: bool = True
_GRABCUT_MAX_SIDE:  int  = 96

# Border ring thickness for GrabCut spatial prior (pixels).
_GC_BORDER_R: int = 2


def set_grabcut_iter(n: int) -> None:
    """Override GrabCut iteration count from CFG.GRABCUT_ITER at startup."""
    global _GRABCUT_ITERS
    _GRABCUT_ITERS = max(1, int(n))


def set_grabcut_downscale(enabled: bool, max_side: int) -> None:
    """Override downscale settings from CFG at startup."""
    global _GRABCUT_DOWNSCALE, _GRABCUT_MAX_SIDE
    _GRABCUT_DOWNSCALE = bool(enabled)
    _GRABCUT_MAX_SIDE  = max(16, int(max_side))


def _full_keep_mask(h: int, w: int) -> np.ndarray:
    """A 'keep everything' mask (used as the safe fallback)."""
    return np.full((h, w), 255, dtype=np.uint8)


# ── Legacy HSV helpers (used only by 'border_cc' and 'hsv') ──────────────────

def _grass_mask(crop_bgr: np.ndarray, grass_lo: np.ndarray,
                grass_hi: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of pitch-green pixels via HSV inRange."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, grass_lo, grass_hi)


def _border_connected_grass(grass: np.ndarray) -> np.ndarray:
    """Return the subset of *grass* pixels whose connected component touches
    the crop border.  Interior grass-coloured blobs are EXCLUDED.
    """
    h, w = grass.shape[:2]
    if cv2.countNonZero(grass) == 0:
        return np.zeros((h, w), dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grass_c = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, kernel, iterations=1)
    n_labels, labels = cv2.connectedComponents(grass_c, connectivity=8)
    if n_labels <= 1:
        return np.zeros((h, w), dtype=np.uint8)
    border_labels: set = set()
    border_labels.update(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[h - 1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, w - 1]).tolist())
    border_labels.discard(0)
    if not border_labels:
        return np.zeros((h, w), dtype=np.uint8)
    return (np.isin(labels, list(border_labels)).astype(np.uint8) * 255)


# ── Stage-1: GrabCut with spatial prior ──────────────────────────────────────

def _build_gc_init_mask(h: int, w: int, center_frac: float) -> np.ndarray:
    """Build the GrabCut initialisation mask from spatial prior only."""
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    # Central vertical column = probable foreground.
    cw = max(1, int(w * center_frac))
    x0 = (w - cw) // 2
    x1 = x0 + cw
    gc_mask[:, x0:x1] = cv2.GC_PR_FGD

    # Inner core (half column width, central 60% of height) = sure foreground.
    core_w = max(1, cw // 2)
    cx0 = (w - core_w) // 2
    cx1 = cx0 + core_w
    cy0 = int(h * 0.20)
    cy1 = int(h * 0.80)
    if cy1 > cy0:
        gc_mask[cy0:cy1, cx0:cx1] = cv2.GC_FGD

    # Outer border ring = sure background.
    r = _GC_BORDER_R if min(h, w) > 6 else 1
    gc_mask[:r, :]  = cv2.GC_BGD
    gc_mask[-r:, :] = cv2.GC_BGD
    gc_mask[:, :r]  = cv2.GC_BGD
    gc_mask[:, -r:] = cv2.GC_BGD
    return gc_mask


def _run_grabcut_stage1(
    crop_bgr: np.ndarray,
    center_frac: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Stage-1 GrabCut.

    Returns
    -------
    keep_mask  : uint8 H x W mask (255 = foreground after stage 1)
    bgd_model  : learned background GMM (1 x 65 float64)
    fgd_model  : learned foreground GMM (1 x 65 float64)
    """
    h, w = crop_bgr.shape[:2]
    gc_mask = _build_gc_init_mask(h, w, center_frac)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(crop_bgr, gc_mask, None, bgd_model, fgd_model,
                _GRABCUT_ITERS, cv2.GC_INIT_WITH_MASK)
    keep = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
        np.uint8(255), np.uint8(0),
    )
    return keep, bgd_model, fgd_model


# ── Stage-2: interior pocket classification ───────────────────────────────────

def _gmm_mean_bgr(model: np.ndarray) -> np.ndarray:
    """Extract the (approximate) dominant mean BGR colour from a GrabCut GMM.

    The GrabCut GMM is stored as 5 Gaussian components packed into a 1x65
    float64 array.  Each component occupies 13 values:
      [weight, mean_B, mean_G, mean_R, cov_00, cov_01, ..., cov_22, inv_det]
    We return the mean of the component with the highest weight.
    """
    m = model.ravel()
    if m.size < 65:
        return np.zeros(3, dtype=np.float64)
    best_w, best_mean = -1.0, np.zeros(3, dtype=np.float64)
    for k in range(5):
        base = k * 13
        w = float(m[base])
        if w > best_w:
            best_w = w
            best_mean = m[base + 1: base + 4].copy()   # B, G, R
    return best_mean


def _run_grabcut_stage2(
    crop_bgr: np.ndarray,
    keep_s1: np.ndarray,
    bgd_model: np.ndarray,
    fgd_model: np.ndarray,
) -> np.ndarray:
    """Stage-2: remove interior background pockets from Stage-1 foreground.

    An 'interior pocket' is a connected background region (keep_s1==0)
    that does NOT touch the crop border.  For each such pocket, compute its
    mean BGR and decide:
      - if it is closer (L2 in BGR) to the BG model mean -> remove (keep = 0)
      - if it is closer to the FG model mean              -> keep (set = 255)

    This handles gaps like the space between an outstretched arm and the
    body: if the background colour bleeds through, remove it; if a jersey
    colour or skin tone fills the gap, keep it.

    Returns a refined keep-mask (uint8 H x W, 255 = foreground).
    """
    keep = keep_s1.copy()
    bg_mask_inv = (keep == 0).astype(np.uint8) * 255   # 255 where background

    n_labels, labels = cv2.connectedComponents(bg_mask_inv, connectivity=8)
    if n_labels <= 1:
        return keep

    h, w = keep.shape[:2]
    bg_mean = _gmm_mean_bgr(bgd_model).astype(np.float32)
    fg_mean = _gmm_mean_bgr(fgd_model).astype(np.float32)
    crop_f  = crop_bgr.astype(np.float32)

    # Identify labels that touch the border.
    border_labels: set = set()
    border_labels.update(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[h - 1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, w - 1]).tolist())
    border_labels.discard(0)   # label-0 = foreground in this labelling

    for lbl in range(1, n_labels):
        if lbl in border_labels:
            # Border-connected background - leave as background.
            continue
        pocket = (labels == lbl)
        pocket_pixels = crop_f[pocket]   # (N, 3)
        if pocket_pixels.size == 0:
            continue
        mean_px = pocket_pixels.mean(axis=0)   # (3,) BGR
        d_bg = float(np.linalg.norm(mean_px - bg_mean))
        d_fg = float(np.linalg.norm(mean_px - fg_mean))
        if d_fg < d_bg:
            # Pocket colour is more like foreground — restore to FG.
            keep[pocket] = 255
        # else: leave as background (already 0).

    return keep


# ── Structural two-stage GrabCut (primary method) ─────────────────────────────

def _method_grabcut(
    crop_bgr: np.ndarray,
    center_frac: float,
) -> np.ndarray:
    """Two-stage colour-agnostic GrabCut mask.

    Stage 1: spatial-prior GrabCut; background model learned from border ring.
    Stage 2: interior pocket classification using Stage-1 GMM means.
    No grass-HSV cleanup is applied.

    When _GRABCUT_DOWNSCALE is True and the crop's larger side exceeds
    _GRABCUT_MAX_SIDE, the crop is resized down (INTER_AREA) before both
    stages, then the mask is upsampled back to the original size (INTER_NEAREST).
    The spatial prior adapts to the scaled size automatically via
    _build_gc_init_mask, so no extra handling is needed for center_frac.
    """
    orig_h, orig_w = crop_bgr.shape[:2]
    scale_needed = (_GRABCUT_DOWNSCALE
                    and max(orig_h, orig_w) > _GRABCUT_MAX_SIDE)

    if scale_needed:
        scale = _GRABCUT_MAX_SIDE / max(orig_h, orig_w)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        small = cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        small = crop_bgr

    keep_s1, bgd_model, fgd_model = _run_grabcut_stage1(small, center_frac)
    keep_s2 = _run_grabcut_stage2(small, keep_s1, bgd_model, fgd_model)

    if scale_needed:
        keep_s2 = cv2.resize(keep_s2, (orig_w, orig_h),
                             interpolation=cv2.INTER_NEAREST)
    return keep_s2


# ── Legacy methods (fallbacks only) ──────────────────────────────────────────

def _method_border_cc(crop_bgr: np.ndarray, grass_lo: np.ndarray,
                      grass_hi: np.ndarray) -> np.ndarray:
    """Keep mask = everything EXCEPT border-connected grass (HSV-based)."""
    grass = _grass_mask(crop_bgr, grass_lo, grass_hi)
    bg = _border_connected_grass(grass)
    return cv2.bitwise_not(bg)


def _method_hsv(crop_bgr: np.ndarray, grass_lo: np.ndarray,
                grass_hi: np.ndarray) -> np.ndarray:
    """Flat HSV grass removal on the whole crop (legacy behaviour)."""
    grass = _grass_mask(crop_bgr, grass_lo, grass_hi)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grass = cv2.dilate(grass, kernel, iterations=1)
    return cv2.bitwise_not(grass)


# ── Public API ────────────────────────────────────────────────────────────────

def compute_foreground_mask(
    crop_bgr: np.ndarray,
    method: str,
    grass_lo: np.ndarray,
    grass_hi: np.ndarray,
    center_frac: float = 0.5,
    min_fg_ratio: float = 0.05,
    max_fg_ratio: float = 0.98,
) -> Tuple[np.ndarray, bool]:
    """Compute a foreground keep-mask for *crop_bgr*.

    Parameters
    ----------
    crop_bgr      : BGR image array (H x W x 3 uint8).
    method        : 'grabcut' | 'border_cc' | 'hsv' | 'none'
    grass_lo/hi   : HSV bounds for pitch-green — used ONLY by 'hsv' and
                    'border_cc' fallbacks; ignored by 'grabcut'.
    center_frac   : fraction of crop width seeded as probable foreground
                    (GrabCut spatial prior, default 0.5).
    min_fg_ratio  : if kept FG fraction < this, return full-keep mask (ok=False).
    max_fg_ratio  : if kept FG fraction > this, return full-keep mask (ok=False).

    Returns
    -------
    (mask uint8 H x W {0, 255}, ok bool)
    When ok is False the mask is a full-keep mask and the caller should treat
    the crop as unmasked rather than feed a near-empty region to histograms.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8), False
    h, w = crop_bgr.shape[:2]
    if method == 'none':
        return _full_keep_mask(h, w), True
    if h < _MIN_SIDE_FOR_MASK or w < _MIN_SIDE_FOR_MASK:
        return _full_keep_mask(h, w), False

    try:
        if method == 'grabcut':
            keep = _method_grabcut(crop_bgr, center_frac)
        elif method == 'border_cc':
            keep = _method_border_cc(crop_bgr, grass_lo, grass_hi)
        elif method == 'hsv':
            keep = _method_hsv(crop_bgr, grass_lo, grass_hi)
        else:
            # Unknown method — safe fallback.
            return _full_keep_mask(h, w), True
    except Exception:
        return _full_keep_mask(h, w), False

    # Sanity ratio check: reject masks that are nearly empty or nearly full.
    fg_ratio = float(cv2.countNonZero(keep)) / float(max(h * w, 1))
    if fg_ratio < min_fg_ratio or fg_ratio > max_fg_ratio:
        return _full_keep_mask(h, w), False
    return keep, True


def apply_mask(crop_bgr: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    """Return a copy of *crop_bgr* with background (keep_mask==0) zeroed."""
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr
    if keep_mask is None or keep_mask.shape[:2] != crop_bgr.shape[:2]:
        return crop_bgr
    masked = crop_bgr.copy()
    masked[keep_mask == 0] = 0
    return masked


# ── self-test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Synthetic crop: green pitch border + distinct-coloured central jersey.
    # 'grabcut' MUST keep the jersey column even when it is green-band-ish,
    # because GrabCut learns background from the border, not from HSV.
    # 'hsv' should destroy the green-ish column (flat HSV mask).
    lo = np.array([45, 70, 0], dtype=np.uint8)
    hi = np.array([78, 255, 255], dtype=np.uint8)

    # Crop: green pitch everywhere, central column same hue (green-kit test).
    crop_green_kit = np.zeros((100, 60, 3), dtype=np.uint8)
    crop_green_kit[:, :, :] = (60, 140, 40)         # BGRish green pitch
    crop_green_kit[10:90, 20:40, :] = (50, 130, 35)  # green jersey in centre

    print("=== green-kit-on-green-pitch test ===")
    for m in ('none', 'hsv', 'border_cc', 'grabcut'):
        mask, ok = compute_foreground_mask(crop_green_kit, m, lo, hi)
        total_kept = float(cv2.countNonZero(mask)) / (100 * 60)
        col = mask[10:90, 20:40]
        col_kept = float(cv2.countNonZero(col)) / (col.shape[0] * col.shape[1])
        print(f"  {m:10s} ok={ok!s:5s} total_kept={total_kept:.2f} "
              f"jersey_col_kept={col_kept:.2f}")
    # grabcut should have jersey_col_kept > 0.5 even for green jersey.

    # Sanity: non-green crop (easy case).
    crop_blue = np.zeros((120, 50, 3), dtype=np.uint8)
    crop_blue[:, :, :] = (20, 180, 60)      # green pitch border
    crop_blue[15:105, 10:40, :] = (200, 60, 30)  # blue jersey (distinct)
    print("\n=== blue-jersey test ===")
    for m in ('grabcut', 'border_cc'):
        mask, ok = compute_foreground_mask(crop_blue, m, lo, hi)
        col = mask[15:105, 10:40]
        col_kept = float(cv2.countNonZero(col)) / max(col.size, 1)
        print(f"  {m:10s} ok={ok!s:5s} jersey_kept={col_kept:.2f}")

    print("\nself-test done")
