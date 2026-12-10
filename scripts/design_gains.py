#!/usr/bin/env python3
"""오프라인 이득 설계(워크스테이션. controllers/design.py 안에서는 scipy 를 써도 된다).

    python3 scripts/design_gains.py --profile config/profiles/numpy_default.yaml [--pos-hz 50|100] [--kind lqr|lqi|hinf]
                                    [--att-kind lqr|lqi]

controllers/design.py 의 position_gains(cfg_position, dt, kind) 와 attitude_gains(cfg_attitude, veh, dt[, kind]) 를 부르고,
controllers/models.py 로 잔차와 폐루프 안정성을 확인한 뒤 npz + yaml 요약을 config/position.yaml /
config/attitude.yaml 의 gains_file 경로에 저장한다. '{hz}' 는 루프 주기(meta dt = 1/rate_hz)로 채우므로
50 Hz 와 100 Hz position 이득은 다른 파일이 된다.
설계 함수가 아직 구현되지 않았으면 traceback 없이 알리고 exit 4 로 끝낸다.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from common.params import load_profile, validate_rates, vehicle_params  # noqa: E402
from controllers import design  # noqa: E402
from controllers.models import gains_file, save_gains  # noqa: E402


def _stable(eig, discrete):
    eig = np.asarray(eig)
    return bool(np.all(np.abs(eig) < 1.0)) if discrete else bool(np.all(eig.real < 0.0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=os.path.join(ROOT, "config/profiles/numpy_default.yaml"))
    ap.add_argument("--pos-hz", type=int, choices=(50, 100))
    ap.add_argument("--kind", choices=("lqr", "lqi", "hinf"), default="lqr", help="position 설계 종류")
    ap.add_argument("--att-kind", choices=("lqr", "lqi"), default="lqr", help="attitude 설계 종류")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args(argv)
    sets = list(a.set) + ([f"position.rate_hz={a.pos_hz}"] if a.pos_hz else [])
    cfg = load_profile(a.profile, sets)
    r = validate_rates(cfg)
    veh = vehicle_params(cfg["vehicle"])
    print(f"[design_gains] position {r['pos_hz']} Hz (dt {r['dt_pos']}), attitude {r['att_hz']} Hz (dt {r['dt_att']})")
    sub_pos = cfg["position"][a.kind]
    qi = list(sub_pos.get("Qi_diag") or [])
    if sub_pos.get("integral") and not (len(qi) == 3 and min(qi) > 0):
        print(f"[design_gains] position.{a.kind}: integral needs Qi_diag = 3 values > 0, got {qi} (Qi = 0 leaves the "
              f"integrator out of the cost: the Riccati equation has no stabilizing solution)")
        return 2
    sub_att = cfg["attitude"][a.att_kind]
    qi = list(sub_att.get("Qi_diag") or [])
    if sub_att.get("integral") and not (len(qi) == 3 and min(qi) > 0):
        print(f"[design_gains] attitude.{a.att_kind}: integral needs Qi_diag = 3 values > 0, got {qi}")
        return 2

    def attitude_job():
        import inspect
        if "kind" in inspect.signature(design.attitude_gains).parameters:
            return design.attitude_gains(cfg["attitude"], veh, r["dt_att"], a.att_kind)
        if a.att_kind != "lqr":                       # kind 인자가 없는 시그니처도 받는다
            raise NotImplementedError("attitude_gains(cfg_attitude, veh, dt, kind) needs the kind parameter "
                                      "for --att-kind lqi")
        return design.attitude_gains(cfg["attitude"], veh, r["dt_att"])

    jobs = [("position", lambda: design.position_gains(cfg["position"], r["dt_pos"], a.kind),
             cfg["position"][a.kind]),
            ("attitude", attitude_job, sub_att)]
    status = 0
    for name, fn, sub in jobs:
        try:
            res = fn()
        except NotImplementedError as e:
            print(f"[design_gains] {name}: not implemented yet: {e}")
            status = status or 4                      # 앞에서 정한 3 (UNSTABLE) 은 유지한다
            continue
        meta = dict(res.get("meta", {}))
        meta.setdefault("dt", r["dt_pos"] if name == "position" else r["dt_att"])
        arrays = {k: v for k, v in res.items() if k != "meta"}
        want = a.kind if name == "position" else a.att_kind
        if want == "hinf" and "L" not in arrays:      # LQR 결과를 hinf 파일 이름으로 저장하지 않는다
            print(f"[design_gains] {name}: kind hinf but design.{name}_gains returned no L (its hinf branch is not "
                  f"implemented) - nothing saved")
            status = status or 4
            continue
        eig = arrays.get("eig_cl")
        if eig is not None:
            ok = _stable(eig, bool(sub.get("discrete", True)))
            print(f"[design_gains] {name}: closed loop {'stable' if ok else 'UNSTABLE'}")
            if not ok:
                status = 3
        path = gains_file(sub["gains_file"], meta["dt"])      # '{hz}' 로 주기마다 파일이 따로 생긴다(50 / 100 Hz 공존)
        save_gains(path, meta, **arrays)
        print(f"[design_gains] {name}: saved {path} (+ .yaml)")
    return status


if __name__ == "__main__":
    sys.exit(main())
