"""
pipeline_core.py — Central re-export hub for the re-ID pipeline.
All pipeline sub-modules import shared symbols from here to avoid circular
imports between the main orchestrator and the domain modules.

This file was part of the v12.2 refactoring that split the monolithic
player_reid_pipeline_old.py into focused modules.
"""

import sys as _sys

# ── Symbols sourced from pipeline_tracklet (no circular deps) ────────────────
from pipeline_tracklet import (
    Tracklet,
    _pf,
    _normalize_pitch_x,
    _clamp_pitch_y,
    _role_from_det,
    _team_from_pitch_team_label,
    _team_from_det,
    _is_zoom_fragment,
    _pitch_team_vote_counts,
)

# ── Symbols sourced from the main pipeline module ─────────────────────────────
# When player_reid_pipeline.py is run as __main__, importing it by name
# creates a second copy (a well-known Python gotcha).  We try __main__ first
# (the running instance with command-line overrides applied) and fall back
# to the named import for non-script usage (testing, tooling).

_main = _sys.modules.get('__main__')
if _main is not None and hasattr(_main, 'CFG'):
    _src = _main
else:
    import player_reid_pipeline as _src

CFG                    = _src.CFG
TEAM_A                 = _src.TEAM_A
TEAM_B                 = _src.TEAM_B
REFEREE                = _src.REFEREE
UNKNOWN                = _src.UNKNOWN
PITCH_HALF_LENGTH_M    = _src.PITCH_HALF_LENGTH_M
PITCH_HALF_WIDTH_M     = _src.PITCH_HALF_WIDTH_M
_pitch_zone            = _src._pitch_zone
_fmt                   = _src._fmt
