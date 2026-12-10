#!/usr/bin/env python3
"""처음부터 설정하는 기체용 baseline FC 파라미터 파일을 만든다.

    python3 scripts/field/make_fc_baseline.py        # 비행 로그와 PX4 v1.16.2 빌드가 있는 연구실 PC 에서만 돈다

출처: 세 실기 기체와 같은 Q250 frame / Pixhawk 6C / Jetson 배선을 쓰는 기존 연구 기체(SWORL)의 비행 로그
(f1_field.ulg, PX4 1.15). 로그는 읽기만 한다.
남기는 것: 이 저장소의 PX4 v1.16.2 빌드에 있고 v1.16.2 기본값과 다른 모든 파라미터.
빼는 것 (기체마다 다르거나 다른 곳에서 정한다): CAL_* (센서 보정), RCn_* (RC 보정), SENS_BOARD_*_OFF (level 보정),
EKF2_MAG_DECL (장소), 비행 카운터, RC_CHAN_CNT (수신기), MAV_SYS_ID / UXRCE_DDS_* / RC_MAP_* (config/fc_params.yaml),
SWORL 전용 파라미터.

출력: config/fc_baseline/sworl_q250_v6c.params (QGC 형식. QGC Parameters > Tools > Load from file, 또는
scripts/field/fc_params.py N --baseline --diff / --apply).
"""
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ULG = os.path.expanduser("~/projects/Issacsim-rhukf/px4_field/old/record/f1_field.ulg")
META = os.path.expanduser("~/PX4-v1162/build/px4_fmu-v6c_lqrfield/parameters.json")
OUT = os.path.join(ROOT, "config", "fc_baseline", "sworl_q250_v6c.params")
SKIP = re.compile(r"^(CAL_|RC\d+_|SENS_BOARD_[XYZ]_OFF$|EKF2_MAG_DECL$|MAV_SYS_ID$|UXRCE_DDS_|RC_MAP_|ATK_|"
                  r"COM_FLIGHT_UUID$|LND_FLIGHT_T_|RC_CHAN_CNT$|RC_RSSI_PWM_CHAN$)")   # 마지막 줄: 비행 카운터, 수신기


def main() -> int:
    from pyulog import ULog
    log = ULog(ULG, message_name_filter_list=[])
    meta = {}
    for g in json.load(open(META, encoding="utf-8"))["parameters"]:
        meta[g["name"]] = g
    rows, skipped, absent = [], 0, []
    for name, v in sorted(log.initial_parameters.items()):
        if SKIP.match(name):
            skipped += 1
            continue
        if name not in meta:
            absent.append(name)
            continue
        is_int = meta[name]["type"] == "Int32"
        default = meta[name].get("default", 0)
        if abs(float(v) - float(default)) < 1e-6:
            continue
        rows.append((name, int(v) if is_int else float(v), 6 if is_int else 9, default))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("# Onboard parameters for Vehicle 1\n#\n# Stack: PX4 Pro\n# Vehicle: Multi-Rotor\n#\n"
                "# Baseline for a field vehicle set up from scratch: the SWORL drone's parameters (f1_field.ulg, PX4 1.15)\n"
                "# that differ from the PX4 v1.16.2 defaults.  No calibrations, no MAV_SYS_ID / UXRCE_DDS_* / RC_MAP_*.\n"
                "# written by scripts/field/make_fc_baseline.py\n#\n"
                "# Vehicle-Id Component-Id Name Value Type\n")
        for name, v, typ, _ in rows:
            f.write(f"1\t1\t{name}\t{v}\t{typ}\n" if typ == 6 else f"1\t1\t{name}\t{v:.9g}\t{typ}\n")
    print(f"[make_fc_baseline] {OUT}: {len(rows)} parameters (skipped {skipped} per-vehicle, "
          f"{len(absent)} not in v1.16.2: {' '.join(absent[:12])}{' ...' if len(absent) > 12 else ''})")
    for name, v, typ, d in rows:
        print(f"  {name:20s} {v!s:>12}   (v1.16.2 default {d})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
