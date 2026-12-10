#!/usr/bin/env python3
"""numpy 시뮬레이션 · SITL · 실기 공통 실행 진입점.

    python3 main.py --mode numpy --profile config/profiles/numpy_default.yaml [--controller baseline_pd|lqr|lqi|hinf|mpc|smc|adp]
                    [--att-controller px4|baseline_pd|lqr|lqi|sdre|sdre_lqi|smc|adp] [--wiring px4|A|att|C|D] [--pos-hz 50|100]
                    [--attack off|on|gamma2|gamma16|sine|<profile>] [--sensor-noise off|pegasus|real [--sensor-noise-scale K]]
                    [--set key=value ...] [--duration S] [--out DIR] [--seed N]
    위치 루프만 시험 (자세는 PX4):  --controller lqr --wiring att --att-controller px4
      (att: 자체 위치 루프 + 역산 후 vehicle_attitude_setpoint, 자세는 PX4 attitude/rate loop. A: 역산도 PX4 가 한다)
    ROS_DOMAIN_ID=<profile ros.domain_id> python3 main.py --mode sitl --profile config/profiles/sitl_C.yaml
    python3 main.py --mode field --profile config/profiles/field_A.yaml     (실기, 사람 조종사)

numpy 모드는 numpy + pyyaml 만 쓴다. sitl/field 는 아래 거부 검사를 통과한 뒤에 ros2_pegasus_isaac.node 를 import 한다.
  sitl : ROS_DOMAIN_ID 가 profile 의 ros.domain_id 와 같아야 한다. 같은 domain 에서 다른 Isaac 시뮬레이션 작업이 돌면
         거부한다(ros2_pegasus_isaac/host_guard.py, config/sitl_env.yaml). ros.localhost_only 면 ROS_LOCALHOST_ONLY=1.
  field: pilot surrogate, field_c_allowed 가 false 인 C/D, ext_force 공격을 거부한다. 실효 한계를 config/field_caps.yaml 의
         hard cap 과 비교한다(이 파일은 profile 에 속하지 않아 --set 으로 바꿀 수 없다).
  공통 : wiring D 는 rotor geometry 가 있는 normalizer(isaac_phys)가 필요하다. 제어기를 한 번 만들어 보아
         (이 주기용 gain 이 있고 그 dt 로 설계되었는지) traceback 대신 거부 메시지를 낸다.
출력 폴더에 config_resolved.yaml, 명령줄, git hash(있으면)를 남긴다.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from attack.presets import apply_preset  # noqa: E402

from common.params import (effective_cmd_filter, get_dotted, load_profile, load_yaml, resolved_for_dump,  # noqa: E402
                           set_dotted, td_ff_budget, validate_rates)

EXIT_OK, EXIT_REFUSED, EXIT_NOT_IMPLEMENTED, EXIT_FAILED = 0, 2, 4, 3
SITL_ENV_YAML = os.path.join(ROOT, "config", "sitl_env.yaml")
FIELD_CAPS_YAML = os.path.join(ROOT, "config", "field_caps.yaml")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("numpy", "sitl", "field"), required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--controller", choices=("baseline_pd", "lqr", "lqi", "hinf", "mpc", "smc", "adp"), help="위치 제어기")
    ap.add_argument("--att-controller", choices=("px4", "baseline_pd", "lqr", "lqi", "sdre", "sdre_lqi", "smc", "adp"),
                    help="자세 제어기 (기본은 --controller 를 따른다: lqr|lqi|hinf|mpc 면 lqr, 그 밖에는 같은 이름. "
                         "px4 는 PX4 가 자세를 잡으며 wiring px4|A|att 에서만 쓴다)")
    ap.add_argument("--wiring", choices=("px4", "A", "att", "C", "D"),
                    help="px4 위치 setpoint | A 가속 | att 자세 setpoint | C thrust+torque | D 모터")
    ap.add_argument("--pos-hz", type=int, choices=(50, 100), help="위치 루프 주기 [Hz] (자세는 100 Hz)")
    ap.add_argument("--attack", help="off | on | gamma2 | gamma16 | sine (이름 붙은 공격, attack/presets.py) | "
                                     "<profile 이름> (opt|step|pulse|burst|ramp|ou)")
    ap.add_argument("--sensor-noise", choices=("off", "pegasus", "real"),
                    help="numpy 전용: config/sensor_noise.yaml 의 센서 잡음 profile (기본은 vehicle yaml 의 sensor 블록). "
                         "SITL 잡음은 Isaac launcher 에서 정한다 (ros2_pegasus_isaac/pegasus_sensors.py)")
    ap.add_argument("--sensor-noise-scale", type=float, help="profile 의 모든 sigma 에 곱하는 배율 (0 잡음 없음, 1 실기 수준, 2-3 가혹 조건)")
    ap.add_argument("--traj", help="trajectory pattern 덮어쓰기")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="점 표기 키 덮어쓰기, 값은 YAML 로 읽는다")
    ap.add_argument("--duration", type=float)
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int)
    return ap.parse_args(argv)


def compose(a) -> dict:
    sets = list(a.set)
    if a.pos_hz is not None:
        sets.append(f"position.rate_hz={a.pos_hz}")
    cfg = load_profile(a.profile, sets)
    if a.controller:
        cfg["controller"] = a.controller
    if a.att_controller:
        cfg["att_controller"] = a.att_controller
    if a.wiring:
        cfg["wiring"] = a.wiring
    if a.traj:
        cfg["trajectory"]["pattern"] = a.traj
    if a.attack:
        if a.attack == "off":
            cfg["attack"]["enabled"] = False
        elif a.attack == "on":
            cfg["attack"]["enabled"] = True
        elif apply_preset(cfg["attack"], a.attack):      # gamma2 | gamma16 | sine (attack/presets.py)
            pass
        else:
            cfg["attack"]["enabled"] = True
            cfg["attack"]["profile"] = a.attack
    if a.seed is not None:
        set_dotted(cfg, "sim.seed", a.seed)
    if a.sensor_noise:
        set_dotted(cfg, "sim.sensor_noise", a.sensor_noise)
    if a.sensor_noise_scale is not None:
        set_dotted(cfg, "sim.sensor_noise_scale", a.sensor_noise_scale)
    sim = cfg.get("sim") or {}
    if sim.get("sensor_noise") is False:                  # YAML 1.1 은 따옴표 없는 off 를 False 로 읽는다 (profile, --set)
        set_dotted(cfg, "sim.sensor_noise", "off")
    if sim.get("sensor_noise_scale") is not None and not (cfg.get("sim") or {}).get("sensor_noise"):
        raise ValueError("--sensor-noise-scale / sim.sensor_noise_scale needs a profile (--sensor-noise off|pegasus|real): "
                         "the vehicle yaml's own sensor block is not scaled" if a.mode == "numpy" else
                         "--sensor-noise-scale / sim.sensor_noise_scale is numpy-only: in SITL give the scale to "
                         "make_sensors('<profile>', scale=K) in the Isaac launcher; the real vehicle has its own sensors")
    if (cfg.get("sim") or {}).get("sensor_noise") and a.mode == "numpy":
        from common.params import apply_sensor_noise, apply_set
        cfg = apply_sensor_noise(cfg)                     # profile 을 먼저 적용한다 (이름 · scale 이 틀리면 ValueError)
        for expr in sets:                                 # 그 뒤 명령줄의 plant_vehicle.sensor.* --set 이 우선한다
            if expr.split("=", 1)[0].strip().startswith("plant_vehicle.sensor."):
                apply_set(cfg, expr)
    validate_rates(cfg)
    effective_cmd_filter(cfg)            # input_hold / td.h0 가 어디에도 없으면 ValueError
    return cfg


def field_cap_violations(cfg: dict, caps: dict) -> list:
    """실효 field 설정을 config/field_caps.yaml 의 상한과 비교한다. [] 면 모두 상한 안."""
    bad = []
    for key, cap in (caps.get("max") or {}).items():
        v = get_dotted(cfg, key)
        vals = v if isinstance(v, (list, tuple)) else [v]
        caps_v = cap if isinstance(cap, (list, tuple)) else [cap] * len(vals)
        for x, c in zip(vals, caps_v):
            if x is None or float(x) > float(c):
                bad.append(f"{key}={v} > cap {cap}")
                break
    for key, lo in (caps.get("min") or {}).items():
        v = get_dotted(cfg, key)
        if v is None or float(v) < float(lo):
            bad.append(f"{key}={v} < cap {lo}")
    for key, cap in (caps.get("required_max") or {}).items():
        v = get_dotted(cfg, key)
        if v is None or float(v) > float(cap):
            bad.append(f"{key}={v} must be set and <= {cap}")
    if (cfg.get("attack") or {}).get("enabled"):
        for key, cap in (caps.get("max_if_attack") or {}).items():
            v = get_dotted(cfg, key)
            if v is None or float(v) > float(cap):
                bad.append(f"{key}={v} > field attack cap {cap}")
    return bad


def sitl_refuse_reason(cfg: dict, env=None, procs=None):
    """--mode sitl 의 ROS domain 과 같은 호스트의 다른 Isaac 작업을 검사한다. ROS import 전에 판단하며 None 이면 진행."""
    from ros2_pegasus_isaac import host_guard
    env = os.environ if env is None else env
    want = (cfg.get("ros") or {}).get("domain_id")
    if want is None:
        return ("profile ros.domain_id is null: set it to the ROS domain of the SITL stack's XRCE agent / PX4 "
                "(UXRCE_DDS_DOM_ID), e.g. --set ros.domain_id=<N>, and export the same ROS_DOMAIN_ID")
    have = str(env.get("ROS_DOMAIN_ID", "")).strip()
    if not have:
        return (f"ROS_DOMAIN_ID is not set (unset = domain 0, used by other simulators on this host). "
                f"Run with: ROS_DOMAIN_ID={int(want)} python3 main.py ...")
    try:
        have_i = int(have)
    except ValueError:
        return f"ROS_DOMAIN_ID={have!r} is not an integer"
    if have_i != int(want):
        return f"ROS_DOMAIN_ID={have_i} differs from the profile's ros.domain_id={int(want)}"
    rhukf, procs_f = host_guard.load_guard_cfg(SITL_ENV_YAML)
    markers = host_guard.queue_markers(host_guard.scan() if procs is None else procs, rhukf, procs_f, ignore=host_guard.load_ignore(SITL_ENV_YAML))
    clash = host_guard.domain_clash(markers, have_i)
    if clash or (have_i == 0 and markers):
        return (f"RHUKF simulator processes are alive in ROS domain {have_i} (or unknown): this node could command "
                f"their vehicle.\n{host_guard.describe(clash or markers)}")
    return None


def refuse_reason(cfg: dict, mode: str):
    """ROS 를 import 하기 전에 판단하는 안전 거부 사유. None 이면 진행."""
    node = cfg.get("node", {})
    if mode == "field":
        if node.get("pilot_surrogate", {}).get("enable", False):
            return "field mode refuses the pilot surrogate (node.pilot_surrogate.enable must be false)"
        if cfg["wiring"] in ("C", "D") and not cfg.get("field_c_allowed", False):
            return "field wiring C/D refused: field_c_allowed is false (bench check not passed)"
        if cfg["wiring"] == "D":
            return "wiring D is SITL only"
        if cfg["wiring"] == "att":
            return "wiring att is SITL/numpy only (field: wiring A, or C after the bench check)"
        if cfg.get("attack", {}).get("enabled") and cfg["attack"].get("site") == "ext_force":
            return "attack site ext_force exists only in the numpy sim"
        bad = field_cap_violations(cfg, load_yaml(FIELD_CAPS_YAML))
        if bad:
            return "field limits exceed the hard caps of config/field_caps.yaml: " + "; ".join(bad)
    if mode == "numpy" and cfg.get("attack", {}).get("enabled") and cfg["attack"].get("trigger", "window") != "window":
        return "attack.trigger rc (the pilot's switch) needs a sitl/field node; the numpy sim uses attack.window"
    if mode == "sitl" and cfg.get("attack", {}).get("enabled") and cfg["attack"].get("site") == "ext_force":
        return "attack site ext_force exists only in the numpy sim"
    if mode in ("sitl", "field") and (cfg.get("sim") or {}).get("sensor_noise"):
        return ("--sensor-noise / sim.sensor_noise is numpy-only: in SITL the raw Pegasus sensors are set in the Isaac "
                "launcher (config.sensors = ros2_pegasus_isaac.pegasus_sensors.make_sensors('<profile>')); "
                "the real vehicle has its own sensors")
    if mode == "numpy" and cfg["wiring"] not in ("px4", "A", "att", "C", "D"):
        return f"unknown wiring {cfg['wiring']}"
    from controllers.base import att_wiring_conflict
    why = att_wiring_conflict(cfg)
    if why:
        return why
    if cfg["wiring"] == "D" and get_dotted(cfg, "vehicle.normalization.mode") != "isaac_phys":
        return ("wiring D (our own mixer -> actuator_motors) needs the rotor geometry of an isaac_phys vehicle; "
                f"normalization.mode is {get_dotted(cfg, 'vehicle.normalization.mode')!r}")
    if mode == "sitl":
        return sitl_refuse_reason(cfg)
    return None


def preflight_controllers(cfg: dict):
    """제어기를 한 번 만들어 본다(gain 은 __init__ 에서 읽는다). 오류 문자열 또는 None 을 돌려준다."""
    from controllers.base import make_controllers
    try:
        pos, _ = make_controllers(cfg)
    except (ValueError, FileNotFoundError) as e:
        from controllers.base import attitude_controller_name
        kind = {"mpc": "hinf"}.get(cfg.get("controller"), cfg.get("controller"))    # game MPC 는 hinf gain 을 쓴다
        kind = kind if kind in ("lqr", "lqi", "hinf") else None                     # 설계 명령에 붙일 블록
        akind = attitude_controller_name(cfg)
        akind = "lqi" if akind in ("lqi", "sdre_lqi") else None       # lqr 은 기본, sdre 는 lqr 블록을 쓴다
        if not (isinstance(e, FileNotFoundError) or "gains" in str(e)):     # wiring · output_frame 오류에는 설계 안내를 붙이지 않는다
            return f"{type(e).__name__}: {e}"
        return (f"{type(e).__name__}: {e}  -> run: python3 scripts/design_gains.py --profile {cfg['_meta']['profile']}"
                f" --pos-hz {cfg['position']['rate_hz']}" + (f" --kind {kind}" if kind else "")
                + (f" --att-kind {akind}" if akind else ""))
    from attack.worst_case import make_attacker
    try:                                        # attack.opt.source 의 값 · gamma · gain · site 오류, 또는 유한한 최악 공격이 없을 때
        dt_chk = validate_rates(cfg)["dt_pos"]
        make_attacker(pos, cfg, dt_chk)
    except ValueError as e:
        return f"attack opt: {e}"
    return None


def git_hash() -> str:
    try:
        return subprocess.run(["git", "--no-optional-locks", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or "none"
    except Exception:  # noqa: BLE001
        return "none"


def write_provenance(out_dir: str, cfg: dict, argv):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_for_dump({k: v for k, v in cfg.items() if k != "sources"}), f, sort_keys=False)
    with open(os.path.join(out_dir, "command.txt"), "w", encoding="utf-8") as f:
        f.write("python3 main.py " + " ".join(argv) + "\n" + f"git {git_hash()}\n")


def banner(cfg: dict, mode: str):
    r = validate_rates(cfg)
    cf = effective_cmd_filter(cfg)
    att = cfg["attack"]
    from controllers.base import attitude_controller_name
    att_name = attitude_controller_name(cfg)
    print(f"[uav_lqr_hinf] mode={mode} profile={cfg['name']} target={cfg['target']} controller={cfg['controller']} "
          f"att_controller={att_name}{' (PX4 flies the attitude)' if att_name == 'px4' else ''} wiring={cfg['wiring']}")
    print(f"[uav_lqr_hinf] rates: position {r['pos_hz']} Hz (dt {r['dt_pos']:.3f} s, every {r['hold_ticks']} attitude "
          f"tick{'s' if r['hold_ticks'] > 1 else ''}), attitude {r['att_hz']} Hz")
    src = f" (from rate preset {r['pos_hz']}: {', '.join(cf['_from_preset'])})" if cf["_from_preset"] else ""
    print(f"[uav_lqr_hinf] derivative: {cf['generator']} input_hold={cf['input_hold']} z1={cf['z1_source']} "
          f"td r={cf['td']['r']} h0={cf['td'].get('h0')}{src} | frame={cfg['attitude']['output_frame']} | trajectory="
          f"{cfg['trajectory']['pattern']} | attack="
          + (f"{att['profile']}@{att['site']} gain {att.get('gain')} window {att['window']} |w|<={att.get('w_max')}"
             if att.get("enabled") else "off"))
    if mode == "numpy":
        sim = cfg.get("sim") or {}
        sn = sim.get("sensor_noise")
        print(f"[uav_lqr_hinf] sensor noise: " + (f"profile {sn} x{float(sim.get('sensor_noise_scale', 1.0)):g} "
                                                 f"(config/sensor_noise.yaml, EKF2-output level)" if sn else
                                                 "vehicle yaml sensor block (no --sensor-noise)"))
    b = td_ff_budget(cfg)
    if b and not b["ok"]:
        print(f"[uav_lqr_hinf] WARNING: derivative feed-forward budget exceeded: J*r = {b['J_times_limit']} N m > "
              f"{b['frac']} x tau_body_max = {b['budget']} N m (CMD_FILTER §4 rule 3; r_max {b['r_max']})")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    a = parse_args(argv)
    try:
        cfg = compose(a)
    except ValueError as e:
        print(f"[uav_lqr_hinf] config error: {e}", file=sys.stderr)
        return EXIT_REFUSED
    why = refuse_reason(cfg, a.mode)
    if why:
        print(f"[uav_lqr_hinf] REFUSED: {why}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        why = preflight_controllers(cfg)
    except NotImplementedError as e:                  # __init__ 에서 NotImplementedError 를 내는 미구현 제어기
        print(f"[uav_lqr_hinf] controller not implemented yet: {e}", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
    if why:
        print(f"[uav_lqr_hinf] REFUSED (controller gains): {why}", file=sys.stderr)
        return EXIT_REFUSED
    banner(cfg, a.mode)
    ts = time.strftime("%Y%m%d_%H%M%S")
    att_tag = f"_att-{cfg['att_controller']}" if cfg.get("att_controller") else ""
    out = a.out or os.path.join(ROOT, "results", a.mode, f"{cfg['name']}_{cfg['controller']}{att_tag}_{cfg['wiring']}_"
                                f"p{cfg['position']['rate_hz']}_{ts}")
    write_provenance(out, cfg, argv)
    if a.mode == "numpy":
        from sim.runner import run
        try:
            res = run(cfg, out_dir=out, duration=a.duration, seed=a.seed)
        except NotImplementedError as e:
            print(f"[uav_lqr_hinf] controller not implemented yet: {e}", file=sys.stderr)
            if any(k in str(e) for k in ("AttitudeLQR", "AttitudeLQI", "AttitudeHinf")):
                from controllers.base import PX4_ATT_WIRINGS
                hint = ("--att-controller px4 (PX4 flies the attitude in this wiring)" if cfg["wiring"] in PX4_ATT_WIRINGS
                        else "--wiring att --att-controller px4 (PX4 attitude) or --att-controller baseline_pd")
                print(f"[uav_lqr_hinf] to test the position loop alone: {hint}", file=sys.stderr)
            return EXIT_NOT_IMPLEMENTED
        m = res.metrics
        keys = ("rms_pos_m", "max_pos_err_m", "rms_att_deg", "peak_tau_n", "sat_motor_ratio", "pos_steps_per_s",
                "diverged")
        print("[uav_lqr_hinf] metrics: " + "  ".join(f"{k}={m.get(k):.6f}" if isinstance(m.get(k), float)
                                                   else f"{k}={m.get(k)}" for k in keys))
        if m.get("diverged"):
            print(f"[uav_lqr_hinf] stopped: {m.get('diverge_reason')}")
        print(f"[uav_lqr_hinf] outputs: {out}")
        return EXIT_FAILED if m.get("diverged") else EXIT_OK
    if os.environ.get("UAVCTL_NO_ROS"):           # tests/conftest.py 가 설정한다. 시험 중에는 ROS node 를 띄우지 않는다
        print("[uav_lqr_hinf] REFUSED: UAVCTL_NO_ROS is set (test environment) -- ROS node not started", file=sys.stderr)
        return EXIT_REFUSED
    ros = cfg.get("ros") or {}
    if a.mode == "sitl" and ros.get("localhost_only", True):
        os.environ["ROS_LOCALHOST_ONLY"] = "1"                  # Humble
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"   # Jazzy
        print("[uav_lqr_hinf] SITL: ROS_LOCALHOST_ONLY=1 / ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST "
              "(set ros.localhost_only: false if PX4 topics do not appear)")
    from ros2_pegasus_isaac.node import main as node_main   # rclpy/px4_msgs 는 여기서 처음 import 한다
    return int(node_main(cfg, a.mode, out))


if __name__ == "__main__":
    sys.exit(main())
