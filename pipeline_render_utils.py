"""
pipeline_render_utils.py — Video rendering helpers for the Re-ID pipeline
==========================================================================

Provides box-drawing, colour-selection, and label-formatting utilities
used by ``render_video()`` in ``player_reid_pipeline.py``.  These are
extracted to keep the render loop focused on per-frame iteration logic.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

# ── Team colour palette ─────────────────────────────────────────────────────
TEAM_COLORS: dict = {
    'team_a':   (0, 200, 0),    # green
    'team_b':   (0, 80, 220),   # blue
    'referee':  (0, 220, 220),  # yellow
    'unknown':  (160, 160, 160), # grey
}

# ── Role markers for label display ──────────────────────────────────────────
ROLE_MARKER: dict = {
    'goalkeeper': ' [GK]',
    'referee':    ' [REF]',
    'player':     '',
}

# ── Football position label toggle ───────────────────────────────────────────
# When True, a second line of text is drawn above the reid_id label showing
# the player's assigned football position abbreviation (e.g. 'CB', 'ST', 'GK').
# Source priority:
#   1. assignments[reid_id]['position'] if confidence != 'unassigned' and
#      position != 'Unknown' → use roster position (e.g. 'CB', 'LW')
#   2. role == 'goalkeeper' → 'GK'
#   3. role == 'referee'   → 'REF'
#   4. Otherwise           → nothing (second line omitted)
# Set to False to suppress the football-position display entirely.
# Overridden at startup by Config.RENDER_SHOW_POSITION via _boot_submodules().
RENDER_SHOW_POSITION: bool = True


def pick_color(reid_id: int, team: str = 'unknown') -> Tuple[int, int, int]:
    """Return a BGR colour for a bounding box, keyed by team and re-id.

    The colour is the team's base colour scaled by a factor derived from
    ``reid_id`` so that different identities within the same team are
    visually distinct.

    Parameters
    ----------
    reid_id : int
        Re-identification identity number.
    team : str
        Team label (one of ``'team_a'``, ``'team_b'``, ``'referee'``,
        ``'unknown'``).

    Returns
    -------
    tuple
        BGR colour (blue, green, red).
    """
    base = TEAM_COLORS.get(team, TEAM_COLORS['unknown'])
    scale = 0.75 + ((int(reid_id) * 37) % 51) / 100.0
    return tuple(int(max(0, min(255, c * scale))) for c in base)


def draw_box(
    frame: np.ndarray,
    det: dict,
    reid_id: int,
    box_thickness: int,
    font_scale: float,
    font_thickness: int,
    label_bg_alpha: float,
    team: str = 'unknown',
    role: str = 'player',
    assignment: Optional[dict] = None,
    football_position: Optional[str] = None,
):
    """Draw a labelled bounding box for a single detection on a video frame.

    Parameters
    ----------
    frame : np.ndarray
        BGR video frame (modified in place).
    det : dict
        Detection dict with ``'x1'``, ``'y1'``, ``'x2'``, ``'y2'`` keys.
    reid_id : int
        Re-identification identity number.
    box_thickness : int
        Thickness of the rectangle border in pixels.
    font_scale : float
        OpenCV font scale for the label text.
    font_thickness : int
        OpenCV font thickness for the label text.
    label_bg_alpha : float
        Alpha blend factor for the semi-transparent label background.
    team : str
        Team label (affects box colour).
    role : str
        Player role (affects label marker text).
    assignment : dict, optional
        Assignment info with ``'name'``, ``'jersey'``, ``'position'``,
        ``'confidence'`` keys.
    football_position : str, optional
        Pre-resolved football position abbreviation to display as a second
        label line (e.g. ``'CB'``, ``'ST'``, ``'GK'``).  When ``None`` no
        second line is drawn.  The caller is responsible for resolving this
        from the assignment dict or role fallback; this function just renders
        whatever string it receives.
    """
    x1, y1, x2, y2 = int(det['x1']), int(det['y1']), int(det['x2']), int(det['y2'])
    color = pick_color(reid_id, team)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)

    marker = ROLE_MARKER.get(role, '')

    if assignment and assignment.get('confidence', '') != 'unassigned':
        jersey = assignment.get('jersey', '')
        pname = assignment.get('name', '')
        pos = assignment.get('position', '')
        pname_short = pname[:10] if pname else ''
        if jersey and pname_short:
            label = f"#{reid_id} {pname_short}"
        elif pos and pos != 'Unknown':
            label = f"#{reid_id} {pos}"
        else:
            label = f"#{reid_id}"
        label += marker
    else:
        label = f"#{reid_id}{marker}"

    # ── Football position line (second line above the box) ───────────────────
    pos_label: Optional[str] = football_position if RENDER_SHOW_POSITION else None

    # ── Measure both lines to size the background rect ───────────────────────
    (tw, th), bl = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

    line_h = th + bl + 4   # height of one label line including baseline gap

    if pos_label is not None:
        (pw, ph), pbl = cv2.getTextSize(
            pos_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        total_label_w = max(tw, pw) + 6
        total_label_h = line_h + ph + pbl + 2   # two lines stacked
    else:
        total_label_w = tw + 6
        total_label_h = line_h

    lx1 = x1
    ly1 = max(0, y1 - total_label_h)

    overlay = frame.copy()
    cv2.rectangle(overlay, (lx1, ly1), (lx1 + total_label_w, y1), color, -1)
    cv2.addWeighted(overlay, label_bg_alpha, frame, 1 - label_bg_alpha, 0, frame)

    # Draw primary label (reid_id line) — positioned so baseline sits at y1 - bl
    cv2.putText(frame, label, (lx1 + 3, y1 - bl),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (255, 255, 255), font_thickness, cv2.LINE_AA)

    # Draw football-position line above the primary label
    if pos_label is not None:
        pos_y = y1 - bl - line_h + th   # baseline of second line, above first
        cv2.putText(frame, pos_label, (lx1 + 3, pos_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), font_thickness, cv2.LINE_AA)
