#!/usr/bin/env python3
"""swarm 비행 한 번(multi.npz)을 MATLAB 논문 그림용으로 내보낸다 (scripts/matlab/fig_containment3d.m).

<run>/matlab_data.mat 에 쓰는 변수:
    t (n,)        임무 시각 [s]
    p (n,3,3)     기체 위치, NED [m]  (시각, 기체, 축)
    lead (n,3,3)  virtual leader 위치, NED [m]
    spot (n,3,3)  기체마다 자리 W L (containment 목표), NED [m]
    atk (n,3)     공격 켜짐 (기체마다)
    centre (1,3)  시작 때 leader 무게중심 (GO 의 hover 중심)
    W (3,3)       containment 가중치

    python3 scripts/field/export_matlab.py results/swarm_isaac/<run> --flight VC -r 3.5 -l 2 --sitl
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="multi.npz 가 든 폴더")
    ap.add_argument("--flight", required=True)
    ap.add_argument("--sitl", action="store_true")
    ap.add_argument("-pos", "--pos", "-c", "--ctrl", dest="ctrl", default=None)   # position 제어기
    ap.add_argument("-att", "--att", dest="att", default=None)                   # attitude 제어기
    ap.add_argument("-r", "--radius", type=float, default=None)
    ap.add_argument("-s", "--side", type=float, default=None)
    ap.add_argument("-l", "--laps", type=float, default=None)
    ap.add_argument("--out", default=None, help="기본 <run>/matlab_data.mat")
    ap.add_argument("--reference", action="store_true",
                    help="비행 기록 없이 계획 경로만 내보낸다 (기체가 정확히 자리 W L 에 있다고 둔다, 미리보기용)")
    a = ap.parse_args(argv)
    from scipy.io import savemat

    from common.params import load_profile
    from node_cmd import flight_sets, resolve
    from ros2_pegasus_isaac.swarm_core import SwarmBoard
    f = resolve(a.flight.upper(), a.ctrl, None, a.radius, a.side, a.laps)
    u = int(f["uavs"])
    prof = os.path.join(ROOT, "config", "profiles", f"sitl_swarm{u}_local45.yaml" if a.sitl else f"field_swarm{u}.yaml")
    W = np.asarray(SwarmBoard(load_profile(prof, flight_sets(f, a.sitl)), 0).cref.W, float)
    if a.reference:
        board = SwarmBoard(load_profile(prof, flight_sets(f, a.sitl)), 0)
        t = np.arange(0.0, board.duration, 0.02)
        lead = np.array([board.leaders(x)[0] for x in t])
        spot = np.einsum("ij,njk->nik", W, lead)
        z = {"t": t, "p": spot, "on": ((t > 10.0) & (t < 50.0))[:, None] * np.ones((1, u))}
        os.makedirs(a.run, exist_ok=True)
    else:
        z = np.load(os.path.join(a.run, "multi.npz"))
        lead = z["lead"]
        spot = np.einsum("ij,njk->nik", W, lead)
    out = a.out or os.path.join(a.run, "matlab_data.mat")
    savemat(out, {"t": z["t"], "p": z["p"], "lead": lead, "spot": spot, "atk": np.asarray(z["on"], float),
                  "centre": lead[0].mean(axis=0)[None, :], "W": W}, do_compression=True)
    print(f"[export_matlab] {out}: {len(z['t'])} samples, {u} vehicles, W rows {np.round(W, 3).tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
