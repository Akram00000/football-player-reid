"""
Squad data — player rosters, pitch zone definitions.
Extracted from player_reid_pipeline.py for modularity.
"""

from typing import Dict, List


# Supply match-specific rosters with the CLI squad options.
JS_KABYLIE_SQUAD = []
OLYMPIQUE_AKBOU_SQUAD = []


POSITION_ZONES: Dict[str, List[str]] = {
    "GK":  ["def_center", "def_left", "def_right"],
    "CB":  ["def_center", "def_left", "def_right", "mid_center"],
    "RB":  ["def_right", "mid_right", "off_right", "def_center"],
    "LB":  ["def_left", "mid_left", "off_left", "def_center"],
    "DM":  ["mid_center", "def_center", "mid_left", "mid_right"],
    "CM":  ["mid_center", "off_center", "mid_left", "mid_right", "def_center"],
    "AM":  ["off_center", "mid_center", "off_left", "off_right"],
    "RW":  ["off_right", "mid_right", "off_center", "def_right"],
    "LW":  ["off_left", "mid_left", "off_center", "def_left"],
    "ST":  ["off_center", "off_left", "off_right", "mid_center"],
    "Unknown": [],
}
