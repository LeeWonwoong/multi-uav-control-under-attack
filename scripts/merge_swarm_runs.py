"""swarm 비행 한 번의 기체별 기록(Isaac 또는 실기)을 합치고 그림을 그린다.

    python3 scripts/merge_swarm_runs.py <uav1/ uav2/ ... 가 든 비행 폴더> --profile config/profiles/field_swarm3.yaml [--set ...]
    python3 scripts/merge_swarm_runs.py results/field/<flight> --profile config/profiles/field_swarm3.yaml --title "M1 ..."

실기에서는 Jetson 마다 자기 uav<n>/ 을 쓴다(swarm_main --out). 먼저 한 폴더로 모은다. 그 폴더에 multi.npz,
metrics.json, flight3d.png(scripts/plot_swarm_flight.py)를 쓴다. --set 에는 노드가 비행할 때 쓴 --set 을 그대로 준다
(attack.*, multi.attack_uavs, trajectory.*)."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flight")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    from common.params import load_profile
    from ros2_pegasus_isaac.swarm_core import merge_runs
    from plot_swarm_flight import load, plot
    cfg = load_profile(a.profile, a.set)
    n = len(cfg["multi"]["start_p"])
    dirs = [os.path.join(a.flight, f"uav{i + 1}") for i in range(n)]
    missing = [d for d in dirs if not os.path.isdir(d)]
    if missing:
        print(f"missing vehicle folders: {missing}", file=sys.stderr)
        return 2
    arr, met = merge_runs(dirs, cfg)
    np.savez_compressed(os.path.join(a.flight, "multi.npz"), **arr)
    json.dump(met, open(os.path.join(a.flight, "metrics.json"), "w"), indent=2, default=float)
    sm = plot(load(a.flight), os.path.join(a.flight, "flight3d.png"), a.title)
    print(f"{a.flight}: eps {sm['eps'] * 100:.1f} cm, picture flight3d.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
