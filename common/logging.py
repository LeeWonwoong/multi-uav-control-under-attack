"""CSV 비행 기록. 구조는 docs/reference/singleUAV_offboard_adp.py 의 FlightLog 를 따르고 ADP 열은 뺐다
(열 설명은 docs/TOPICS.md §7).

attitude tick 마다 한 줄이다. position step 이 돈 tick 에서 `pos_step` = 1 (attitude 100 Hz 에서 position 50 Hz 면
두 줄에 한 번, 100 Hz 면 매 줄). 첫 줄은 run 메타데이터 (pos_hz, att_hz, profile, controller, wiring, ...) 를 담은
'#' 주석이다. numpy.genfromtxt(..., comments='#', names=True) 나 pandas.read_csv(path, comment='#') 로 읽는다.
"""
from __future__ import annotations

import math
import os

import numpy as np

# 참고 구현과 뜻이 같은 열은 이름을 그대로 둔다
LOG_COLUMNS = (
    "t,state,ctrl_mode,nav,armed,x,y,z,ref_x,ref_y,ref_z,err,vx,vy,vz,ref_vx,ref_vy,ref_vz,"
    "ax,ay,az,ufb_x,ufb_y,ufb_z,mode,thd1,thd2,thd3,th1,th2,th3,thr,ua1,ua2,ua3,tb1,tb2,tb3,"
    "eth1,eth2,eth3,tqon,tn1,tn2,tn3,atk_x,atk_y,atk_z,t_traj,tick_ms,"
    "n_pos,n_att,n_rate,age_pos,age_att,age_rate,ts_pos,ts_att,ts_rate,"
    "dthd1,dthd2,dthd3,ddthd1,ddthd2,ddthd3,uff1,uff2,uff3,"
    # 이 프로젝트에서 더한 열
    "tick,pos_step,acmd_x,acmd_y,acmd_z,abar_x,abar_y,abar_z,F,thdraw1,thdraw2,thdraw3,z1_1,z1_2,z1_3,"
    "frame,thr_n,um1,um2,um3,um4,f1,f2,f3,f4,sat_tau,sat_thr,sat_mot,acc_clip,tilt_clip,trip,"
    "atk_on,gt_x,gt_y,gt_z,"
    "dt_att,dt_pos_meas,"         # 잰 tick 주기 / 직전 position step 뒤 시간 (hold tick 은 nan)
    "t_wall_us,jumps,"            # 시작 뒤 node 벽시계 시간 (int us), 지금까지 이은 PX4 stamp 튐 수
    "vfb_x,vfb_y,vfb_z,"          # position.vel_blend 가 켜졌을 때 position loop 가 받은 속도
    "dhat1,dhat2,dhat3"           # attitude DOB 외란 추정값 [rad/s^2] (DOB 가 없으면 nan)
).split(",")
LOG_HEADER = ",".join(LOG_COLUMNS) + "\n"
STR_COLUMNS = {"state", "ctrl_mode", "frame", "trip"}


def put(d: dict, names, arr) -> None:
    """put(row, ('x','y','z'), p) 는 row['x']=p[0] ... 를 채운다."""
    for n, v in zip(names, np.asarray(arr, dtype=float).ravel()):
        d[n] = float(v)


def _fmt(v) -> str:
    if v is None:
        return "nan"
    if isinstance(v, str):
        return v.replace(",", ";")
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    f = float(v)
    if math.isnan(f):
        return "nan"
    return f"{f:.7g}"


class FlightLog:
    """CSV + _attack.csv (+ 선택 npz 요약). 줄 단위 버퍼라서 프로그램이 죽어도 쓴 줄은 남는다."""

    def __init__(self, path: str, meta: dict | None = None, keep_arrays: bool = False):
        self.path = str(path)
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        self.meta = dict(meta or {})
        self.f = open(self.path, "w", buffering=1, encoding="utf-8")
        self.f.write("# uav_lqr_hinf log: " + " ".join(f"{k}={v}" for k, v in self.meta.items()) + "\n")
        self.f.write(LOG_HEADER)
        self.fa = open(self.path.replace(".csv", "_attack.csv"), "w", buffering=1, encoding="utf-8")
        self.fa.write("t,ax,ay,az,on\n")
        self.keep = keep_arrays
        self.rows = [] if keep_arrays else None

    def row(self, d: dict) -> None:
        vals = [d.get(c) for c in LOG_COLUMNS]
        self.f.write(",".join(_fmt(v) for v in vals) + "\n")
        if self.keep:
            self.rows.append(vals)

    def comment(self, text: str) -> None:
        """줄 사이에 넣는 '# ...' 줄 (예: ALIGN 때 잰 sample rate). 읽는 쪽은 '#' 줄을 건너뛴다."""
        if self.f and not self.f.closed:
            self.f.write("# " + str(text).replace("\n", " ") + "\n")

    def attack_row(self, t: float, w, on) -> None:
        self.fa.write(f"{t:.4f},{_fmt(w[0])},{_fmt(w[1])},{_fmt(w[2])},{int(bool(on))}\n")

    def to_arrays(self) -> dict:
        if not self.rows:
            return {}
        out = {}
        for i, c in enumerate(LOG_COLUMNS):
            col = [r[i] for r in self.rows]
            if c in STR_COLUMNS:
                out[c] = np.array(["" if v is None else str(v) for v in col])
            else:
                out[c] = np.array([np.nan if v is None else float(v) for v in col], dtype=float)
        return out

    def close(self, npz_path: str | None = None, extra: dict | None = None) -> str | None:
        for f in (self.f, self.fa):
            if f and not f.closed:
                f.close()
        if self.keep and npz_path:
            arr = self.to_arrays()
            arr.update({f"meta_{k}": np.array(str(v)) for k, v in self.meta.items()})
            for k, v in (extra or {}).items():
                arr[k] = np.asarray(v)
            np.savez_compressed(npz_path, **arr)
            return npz_path
        return None


def read_log(path: str) -> dict:
    """FlightLog CSV 를 {열: np.ndarray} 로 읽는다 (문자열 열은 str 로 둔다)."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    cols = lines[0].strip().split(",")
    data = [ln.rstrip("\n").split(",") for ln in lines[1:] if ln.strip()]
    out = {}
    for i, c in enumerate(cols):
        vals = [r[i] if i < len(r) else "nan" for r in data]
        if c in STR_COLUMNS:
            out[c] = np.array(vals)
        else:
            out[c] = np.array([float(v) for v in vals], dtype=float)
    return out
