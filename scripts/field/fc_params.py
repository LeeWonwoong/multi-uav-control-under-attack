#!/usr/bin/env python3
"""기체 N 의 PX4 에 실기 파라미터를 USB (MAVLink)로 넣는다. QGroundControl 없이 쓴다.

    python3 scripts/field/fc_params.py N --port /dev/ttyACM0 --save before_N.params   # 모든 파라미터 백업
    python3 scripts/field/fc_params.py N --port /dev/ttyACM0 --diff                   # 읽기만: 바뀔 것을 보여 준다
    python3 scripts/field/fc_params.py N --port /dev/ttyACM0 --apply [--reboot]       # 넣고 다시 읽어 확인한다
    python3 scripts/field/fc_params.py N --qgc uav_N.params                           # QGC "Load from file" 용 파일
    python3 scripts/field/fc_params.py N --port /dev/ttyACM0 --baseline --diff        # 처음부터 설정하는 기체

--baseline: 같은 구성의 기존 Q250 기체(SWORL 실험 기체) 설정을 먼저 넣고 그 위에 아래 값을 덮는다
(config/fc_baseline/sworl_q250_v6c.params: airframe 4001, motor 출력 AUX 1-4 DShot, rotor 배치, battery, flight mode.
scripts/field/make_fc_baseline.py 가 만든다). 아직 설정이 없는 기체에만, 같은 구성으로 조립했음을 확인한 뒤에 쓴다.

값: config/fc_params.yaml (common + per_vehicle + RC map. --no-rc 면 RC_MAP_* 는 그대로 둔다). USB 는 FC 의 micro USB
(MAVLink)이고, Jetson 에서는 agent 가 쓰는 TELEM2 serial 과 별개인 /dev/ttyACM0 이다. 기체를 움직여야 하는 보정
(accelerometer, compass, RC stick, level)은 QGC 에서 한다.
"""
import argparse
import os
import sys
import time

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INT32, REAL32 = 6, 9                       # MAV_PARAM_TYPE


BASELINE = os.path.join(ROOT, "config", "fc_baseline", "sworl_q250_v6c.params")


def baseline() -> dict:
    """QGC 형식 baseline 파일에서 읽은 {name: (value, mav_type, src)}."""
    out = {}
    for ln in open(BASELINE, encoding="utf-8"):
        if not ln.strip() or ln.startswith("#"):
            continue
        _, _, name, v, typ = ln.split("\t")[:5]
        typ = int(typ)
        out[name] = (float(v) if typ == REAL32 else int(float(v)), typ, "SWORL baseline")
    return out


def targets(n: int, rc: bool = True, base: bool = False) -> dict:
    """기체 n 의 {name: (value, mav_type, src)}. base 면 baseline 을 먼저 넣고 config/fc_params.yaml 값으로 덮는다."""
    c = yaml.safe_load(open(os.path.join(ROOT, "config", "fc_params.yaml"), encoding="utf-8"))
    out = baseline() if base else {}
    groups = ["common", "per_vehicle"] + (["rc"] if rc else [])
    for g in groups:
        for name, d in (c.get(g) or {}).items():
            v = d["value"]
            if isinstance(v, str):
                v = eval(v.replace("{n}", str(int(n))), {"__builtins__": {}})   # "10+{n}" -> 11
            typ = REAL32 if d.get("type") == "float" else INT32
            out[name] = (float(v) if typ == REAL32 else int(v), typ, str(d.get("src", "")))
    return out


def qgc_file(n: int, t: dict, path: str):
    lines = [f"# Onboard parameters for Vehicle {n}", "#", "# Stack: PX4 Pro", "# Vehicle: Multi-Rotor",
             "# written by scripts/field/fc_params.py from config/fc_params.yaml", "#",
             "# Vehicle-Id Component-Id Name Value Type"]
    for name, (v, typ, _) in t.items():
        lines.append(f"{n}\t1\t{name}\t{v:.6f}\t{typ}" if typ == REAL32 else f"{n}\t1\t{name}\t{v}\t{typ}")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def connect(port, baud):
    from pymavlink import mavutil
    m = mavutil.mavlink_connection(port, baud=baud, source_system=254)
    hb = m.wait_heartbeat(timeout=10)
    if hb is None:
        raise SystemExit(f"no heartbeat on {port} (is it the FC's USB, and QGC closed?)")
    return m


def read(m, name, timeout=3.0):
    m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
    end = time.time() + timeout
    while time.time() < end:
        msg = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
        if msg is not None and msg.param_id.rstrip("\x00") == name:
            return msg.param_value, msg.param_type
    return None, None


def as_value(raw, typ):
    """PX4 는 INT32 값을 float 필드에 bit 그대로 담아 보낸다 (MAV_PARAM_EXT 는 쓰지 않는다)."""
    import struct
    if typ == INT32:
        return struct.unpack("<i", struct.pack("<f", raw))[0]
    return raw


def as_raw(v, typ):
    import struct
    if typ == INT32:
        return struct.unpack("<f", struct.pack("<i", int(v)))[0]
    return float(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, choices=(1, 2, 3))
    ap.add_argument("--port", default=None, help="FC USB, 예: /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--no-rc", action="store_true", help="RC_MAP_* 는 그대로 둔다")
    ap.add_argument("--baseline", action="store_true",
                    help="처음부터 설정하는 기체: 기존 Q250 기체(SWORL) 설정을 먼저 넣는다 (config/fc_baseline/)")
    ap.add_argument("--save", metavar="FILE", help="모든 파라미터를 QGC 형식으로 백업하고 끝낸다")
    ap.add_argument("--diff", action="store_true", help="읽기만: --apply 가 바꿀 것을 보여 준다")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--reboot", action="store_true", help="--apply 뒤 재부팅 (UXRCE_DDS_* / SER_* 는 재부팅해야 적용된다)")
    ap.add_argument("--qgc", metavar="FILE", help="이 기체의 QGC 파라미터 파일을 쓰고 끝낸다")
    a = ap.parse_args(argv)
    t = targets(a.n, rc=not a.no_rc, base=a.baseline)
    if a.qgc:
        qgc_file(a.n, t, a.qgc)
        print(f"[fc_params] wrote {a.qgc} ({len(t)} parameters) -> QGC: Parameters, Tools, Load from file")
        return 0
    if not a.port:
        ap.error("--port is needed (or --qgc FILE)")
    m = connect(a.port, a.baud)
    print(f"[fc_params] vehicle {a.n}: connected to system {m.target_system} on {a.port}")
    if a.save:
        m.mav.param_request_list_send(m.target_system, m.target_component)
        got, end = {}, time.time() + 30.0
        while time.time() < end:
            msg = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1.0)
            if msg is None:
                if got:
                    break
                continue
            got[msg.param_id.rstrip("\x00")] = (as_value(msg.param_value, msg.param_type), msg.param_type, "")
            if len(got) >= msg.param_count:
                break
        qgc_file(m.target_system, got, a.save)
        print(f"[fc_params] saved {len(got)} parameters to {a.save}")
        return 0
    changes, bad = [], []
    for name, (v, typ, src) in t.items():
        raw, rtyp = read(m, name)
        if raw is None:
            bad.append(name)
            print(f"  {name:18s} NOT FOUND on this firmware")
            continue
        cur = as_value(raw, rtyp)
        same = abs(float(cur) - float(v)) < 1e-6
        print(f"  {name:18s} {cur!s:>10} -> {v!s:>10}  {'(same)' if same else 'CHANGE'}   {src}")
        if not same:
            changes.append((name, v, rtyp))
    if not a.apply:
        print(f"[fc_params] {len(changes)} to change (read-only; --apply to set them)")
        return 1 if bad else 0
    for name, v, typ in changes:
        m.mav.param_set_send(m.target_system, m.target_component, name.encode(), as_raw(v, typ), typ)
        time.sleep(0.15)
        raw, rtyp = read(m, name)
        ok = raw is not None and abs(float(as_value(raw, rtyp)) - float(v)) < 1e-6
        print(f"  set {name:18s} = {v}  {'OK' if ok else 'NOT CONFIRMED'}")
        if not ok:
            bad.append(name)
    if a.reboot and not bad:
        m.mav.command_long_send(m.target_system, m.target_component, 246, 0, 1, 0, 0, 0, 0, 0, 0)
        print("[fc_params] reboot sent (UXRCE_DDS_* / SER_* take effect after it)")
    print("[fc_params] done" if not bad else f"[fc_params] PROBLEMS: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
