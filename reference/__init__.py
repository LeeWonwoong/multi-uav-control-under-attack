"""기준궤적 모음 (NED).  make_trajectory(cfg_trajectory) 가 cfg['pattern'] 으로 궤적 클래스를 고른다."""
from .base import Trajectory, corner_table, _ramp_profile, _ramp_profile2
from .hover import Hover
from .circle import CircleHelix
from .orbit import Orbit
from .figure8 import Figure8
from .step import Step
from .waypoint import PolylinePath, Waypoint
from .lawnmower import Lawnmower
from .sweep import Sweep

PATTERNS = {"hover": Hover, "circle": CircleHelix, "helix": CircleHelix, "orbit": Orbit, "figure8": Figure8,
            "step": Step, "waypoint": Waypoint, "lawnmower": Lawnmower, "bous": Lawnmower,
            "sweep": Sweep}


def make_trajectory(cfg_traj: dict) -> Trajectory:
    pat = cfg_traj["pattern"]
    if pat not in PATTERNS:
        raise ValueError(f"unknown trajectory pattern {pat!r}; choose from {sorted(PATTERNS)}")
    key = {"helix": "circle", "bous": "lawnmower"}.get(pat, pat)
    return PATTERNS[pat](cfg_traj[key])


__all__ = ["Trajectory", "Hover", "CircleHelix", "Orbit", "Figure8", "Step", "Waypoint", "Lawnmower", "Sweep", "PolylinePath",
           "make_trajectory", "corner_table", "_ramp_profile", "_ramp_profile2", "PATTERNS"]
