#!/usr/bin/env python3
"""Isaac Sim(이 PC)에서 UAV 4 대 containment 비행. 비행마다 시뮬레이터 세션을 새로 띄운다.

    python3 scripts/run_isaac_containment.py --check                     guard 만 (0 = 통과, 3 = 거부)
    python3 scripts/run_isaac_containment.py --sets hinf --scenarios none --name smoke
    python3 scripts/run_isaac_containment.py                             position 제어기 여섯 개 x {none, atk}
    python3 scripts/run_isaac_containment.py --traj lawnmower --pictures

같은 PC 의 다른 Isaac 실험 큐가 살아 있으면 날지 않는다. 비행마다 먼저 ros2_pegasus_isaac/isaac_launch.sh 의
guard(--check)를 돌리고, 거부하면 일괄 실행 전체를 멈춘다(guard 는 우회하지 않는다). 비행 하나는
MicroXRCEAgent + isaac_multi.py 를 새 세션 하나에 띄우고(setsid, config/sitl_env.yaml 의 ROS_DOMAIN_ID, UAVCTL_LAUNCH_ID),
모든 기체의 PX4 topic 을 기다린 뒤 containment 노드(ros2_pegasus_isaac.multi_main)를 돌리고, 그 세션의 PID 만 끈다.
출력: results/portfolio_isaac/<name>/runs/<set>/<scenario>/{multi.npz, metrics.json, uav<i>/flight.csv, sim/...}.
scripts/portfolio_containment.py --plot-only 가 읽는 배치와 같다(status.json 도 여기서 쓴다).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

ROS_SETUP = "set +u; source /opt/ros/humble/setup.bash; source ~/colcon_ws/install/setup.bash"
PROFILE = os.path.join(ROOT, "config", "profiles", "sitl_multi_local45.yaml")
SETS = ("lqr", "lqi", "adp", "hinf", "mpc", "smc")
PROBE = r'''
import sys, time, rclpy
from rclpy.node import Node
want = sys.argv[1].split(",")
rclpy.init(); n = Node("uavctl_probe"); t0 = time.time(); ok = False
while time.time() - t0 < float(sys.argv[2]):
    names = [x for x, _ in n.get_topic_names_and_types()]
    ok = all(any(x.startswith(w) for x in names) for w in want)
    if ok: break
    time.sleep(1.0)
n.destroy_node(); rclpy.shutdown(); sys.exit(0 if ok else 4)
'''


# sim-to-real 정합 기체의 PX4 파라미터 (값은 RHUKF simulator, 연구실 Isaac 시뮬레이터 run_sim.py 의 PX4 한계값).
# config/vehicle_isaac45_local.yaml 의 정규화가 가정하는 thrust curve 선형화(THR_MDL_FAC)와, PX4 자체 position
# 제어기(이륙, 위치 유지, 착륙)에 주는 실기 한계값이다. ATK_* 는 config/sitl_env.yaml 그대로 둔다(allocator attack 꺼짐).
TWIN_PX4 = {"THR_MDL_FAC": 0.78, "MPC_XY_VEL_MAX": 2.0, "MPC_XY_CRUISE": 2.0, "MPC_VEL_MANUAL": 2.0, "MPC_XY_VEL_ALL": 2.0,
            "MPC_Z_VEL_ALL": 3.0, "MPC_Z_VEL_MAX_UP": 3.0, "MPC_Z_VEL_MAX_DN": 2.25, "MPC_Z_V_AUTO_UP": 3.0, "MPC_Z_V_AUTO_DN": 2.25,
            "MPC_TKO_SPEED": 1.8, "MPC_ACC_HOR_MAX": 5.0, "MPC_JERK_AUTO": 4.0, "MPC_JERK_MAX": 8.0, "MPC_XY_P": 0.95,
            "MPC_XY_VEL_P_ACC": 1.8, "MPC_LAND_SPEED": 1.5, "MPC_ACC_HOR": 3.0, "MC_RR_INT_LIM": 0.30, "MC_PR_INT_LIM": 0.30,
            "MPC_TILTMAX_AIR": 45.0}


def twin_args(cfg: dict) -> str:
    """profile 의 plant vehicle 파일로 정합 기체를 만드는 isaac_multi.py 옵션."""
    import yaml
    inc = cfg["_meta"]["includes"]
    path = inc.get("plant_vehicle") or inc["vehicle"]
    v = yaml.safe_load(open(path, encoding="utf-8"))
    pl = v["plant"]
    val = lambda node: node["value"]                                             # noqa: E731
    if "twin_coupling_K" not in pl:
        raise ValueError(f"{path} has no plant.twin_coupling_K: it is not the sim-to-real aligned vehicle")
    j = lambda xs: ",".join(f"{float(x):g}" for x in xs)                           # noqa: E731
    return (f"--twin-mass {float(val(v['mass'])):g} --twin-inertia={j(val(pl['inertia_total']))} --twin-k={j(val(pl['twin_coupling_K']))} "
            f"--twin-rk {float(val(pl['kf'])):g} --twin-cm {float(val(pl['km'])):g} --twin-drag={j(val(pl['drag_body']))} "
            f"--twin-motor-tau {float(val(pl['motor_tau'])):g}")


def sh(cmd, **kw):
    return subprocess.run(["bash", "-c", cmd], **kw)


def guard() -> tuple:
    r = sh(f"{ROS_SETUP}; cd {shlex.quote(ROOT)} && ros2_pegasus_isaac/isaac_launch.sh --check", capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def guard_wait(max_wait: float, log=None) -> tuple:
    """guard 가 거부하는 동안 15 s 마다 최대 max_wait s 까지 다시 확인한다. 다른 세션의 짧은 명령(원격 서버 ssh,
    분석 스크립트)은 금방 끝나기 때문이다. 거부하는 동안에는 아무것도 띄우지 않는다."""
    t0, told = time.time(), False
    while True:
        ok, why = guard()
        if ok or time.time() - t0 >= max_wait:
            return ok, why
        if log and not told:
            log(f"guard refused, re-checking for up to {max_wait:.0f} s:\n{why}")
            told = True
        time.sleep(15.0)


def session_pids(sid: int) -> list:
    out = subprocess.run(["ps", "-eo", "pid=,sid="], capture_output=True, text=True).stdout
    return [int(a) for a, b in (ln.split() for ln in out.splitlines() if ln.strip()) if int(b) == sid]


def stop_session(sid: int, log, keep_logs_to: str | None = None):
    rootfs = set()
    for pid in session_pids(sid):
        try:
            if open(f"/proc/{pid}/comm").read().strip() == "px4":
                rootfs.add(os.path.realpath(f"/proc/{pid}/cwd"))
        except OSError:
            pass
    if keep_logs_to:                                   # 끄기 전에 복사한다. Pegasus 의 TemporaryDirectory 가
        for k, d in enumerate(sorted(rootfs)):         # Isaac 이 끝날 때 PX4 작업 폴더를 지운다
            if os.path.isdir(os.path.join(d, "log")):
                subprocess.run(["cp", "-r", os.path.join(d, "log"), os.path.join(keep_logs_to, f"px4_log_{k}")])
    for sig, wait in ((signal.SIGTERM, 8.0), (signal.SIGKILL, 3.0)):
        for pid in session_pids(sid):
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        t0 = time.time()
        while session_pids(sid) and time.time() - t0 < wait:
            time.sleep(0.2)
    for d in rootfs:                                   # Pegasus 가 만든 PX4 작업 폴더 (/tmp/tmp* 만)
        if d.startswith("/tmp/tmp") and os.path.isdir(d):
            subprocess.run(["rm", "-rf", "--one-file-system", d])
    log(f"session {sid} stopped ({len(rootfs)} PX4 work folders removed)")


def flight(a, key: str, scenario: str, out: str, env_cfg: dict, log) -> str:
    """시뮬레이터 세션 하나 + 노드 run 하나. ok | refused | sim_fail | node_fail | diverged 를 돌려준다."""
    if not a.dry:
        ok, why = guard_wait(a.guard_wait, log)
        if not ok:
            log(f"REFUSED by the guard:\n{why}")
            return "refused"
    from common.params import load_profile
    from portfolio_containment import TRAJ
    t0, t1 = a.window or TRAJ[a.traj][2]
    dur = float(a.duration or TRAJ[a.traj][1])
    if a.experiment == "one_vs_four":                  # scripts/portfolio_one_vs_four.py: 한 대 공격 대 네 대 공격
        import portfolio_one_vs_four as p14
        sets = p14.overrides(argparse.Namespace(traj=a.traj, set=a.set, window=[t0, t1], uav=a.uav), scenario)
        sets.append(f"sim.duration={dur:g}")
    else:
        sets = list(TRAJ[a.traj][0]) + list(a.set or [])
        sets.append(f"sim.duration={dur:g}")
        if scenario == "none":
            sets.append("attack.enabled=false")
        else:
            if scenario == "atk0":
                t0, t1 = 0.0, dur
            sets += ["attack.enabled=true", "attack.profile=sine", f"attack.window.t0={t0:g}", f"attack.window.t1={t1:g}"]
            if a.phase and a.phase != "same":
                sets.append(f"multi.attack_phase_deg=[{a.phase}]")
    if a.att == "cases":                               # 이 조합의 자체 attitude 제어기 (wiring C profile)
        from portfolio_containment import CASES
        sets.append("att_controller=" + next(at for k, _, at, _, _ in CASES if k == key))
    cfg = load_profile(a.profile, sets)
    spawn = ";".join(f"{p[0]:g},{p[1]:g}" for p in cfg["multi"]["start_p"])
    n = len(cfg["multi"]["start_p"])
    os.makedirs(out, exist_ok=True)
    sim_dir = os.path.join(out, "sim")
    os.makedirs(sim_dir, exist_ok=True)
    domain = int(env_cfg["ros_domain_id"])
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), UAVCTL_LAUNCH_ID=time.strftime("%Y%m%d_%H%M%S"), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("ROS_LOCALHOST_ONLY", None)                # XRCE agent 가 localhost 전용이 아니라서 이 변수가 있으면 노드가 PX4 topic 을 못 본다
    env.update({k: str(v) for k, v in (env_cfg.get("env") or {}).items()})
    env.pop("SIMCLOCK_UKF", None)
    twin = "--no-lockstep" if str(cfg.get("wiring", "A")).upper() in ("C", "D") else ""
    if a.vehicle == "twin":
        twin += " " + twin_args(cfg)
        env.update({f"PX4_PARAM_{k}": str(v) for k, v in TWIN_PX4.items()})
    for kv in a.px4_param or []:
        k, v = kv.split("=", 1)
        env[f"PX4_PARAM_{k}"] = v
    shots = (f"--shot-every {a.shot_every:g} --shot-from {a.shot_from:g} --width {a.shot_size[0]} --height {a.shot_size[1]}"
             if a.pictures else "")
    head = "" if a.gui else "--headless"
    speed = min(a.speed, a.mpc_speed) if key == "mpc" else a.speed     # MPC 의 QP 는 tick 마다 벽시계 시간이 더 든다
    sim_cmd = (f"{ROS_SETUP}; MicroXRCEAgent udp4 -p 8888 > {shlex.quote(sim_dir)}/agent.log 2>&1 & "
               f"cd {shlex.quote(ROOT)} && exec \"$HOME/isaacsim/python.sh\" ros2_pegasus_isaac/isaac_multi.py "
               f"--spawn-ne={shlex.quote(spawn)} {head} --env={shlex.quote(a.env)} --speed {speed:g} "
               f"--out {shlex.quote(sim_dir)} --max-time {a.sim_max:g} --physics-hz {a.physics_hz:g} {shots} {twin}")
    if a.dry:
        log(f"DRY {key}/{scenario}\n  sim : {sim_cmd}\n  node: python3 -m ros2_pegasus_isaac.multi_main --controller {key} --out {out} "
            + " ".join(f"--set {x}" for x in sets) + f"\n  env : ROS_DOMAIN_ID={domain} " + " ".join(f"{k}={v}" for k, v in (env_cfg.get("env") or {}).items()))
        return "dry"
    with open(os.path.join(sim_dir, "engine.log"), "w") as lf:
        sim = subprocess.Popen(["bash", "-c", sim_cmd], env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               start_new_session=True)
    sid = sim.pid
    log(f"{key}/{scenario}: simulator session {sid}, waiting for {n} PX4 instances (domain {domain})")
    status = "sim_fail"
    try:
        want = ",".join(["/fmu/out/vehicle_status"] + [f"/px4_{i}/fmu/out/vehicle_status" for i in range(1, n)])
        want += "," + ",".join(["/fmu/out/vehicle_attitude"] + [f"/px4_{i}/fmu/out/vehicle_attitude" for i in range(1, n)])
        r = sh(f"{ROS_SETUP}; python3 -c {shlex.quote(PROBE)} {shlex.quote(want)} {a.ready_timeout:g}", env=env)
        if r.returncode != 0 or sim.poll() is not None:
            log(f"{key}/{scenario}: PX4 topics did not appear (see {sim_dir}/engine.log)")
            return "sim_fail"
        time.sleep(a.settle)                           # EKF origin 설정과 preflight check 를 기다린다
        node_cmd = (f"{ROS_SETUP}; cd {shlex.quote(ROOT)} && exec python3 -u -m ros2_pegasus_isaac.multi_main "
                    f"--profile {shlex.quote(a.profile)} --controller {key} --out {shlex.quote(out)} "
                    + " ".join(f"--set {shlex.quote(s)}" for s in sets))
        with open(os.path.join(out, "node.log"), "w") as nf:
            try:
                rc = subprocess.run(["bash", "-c", node_cmd], env=env, stdout=nf, stderr=subprocess.STDOUT,
                                    timeout=(a.node_timeout + dur) / min(speed, 1.0)).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        met = {}
        try:
            met = json.load(open(os.path.join(out, "metrics.json"), encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if rc != 0 or not os.path.exists(os.path.join(out, "multi.npz")):
            status = "node_fail"
        else:
            status = "diverged" if met.get("diverged") else "ok"
        log(f"{key}/{scenario}: node exit {rc}, mission {met.get('mission_s', 0.0):.1f} s, {status} {met.get('diverge_reason', '')}")
    finally:
        stop_session(sid, log)
        time.sleep(3.0)
    return status


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS, help="position 제어기 (기본 profile 에서는 PX4 가 attitude 를 맡는다)")
    ap.add_argument("--experiment", default="sine", choices=("sine", "one_vs_four"),
                    help="sine: none / atk (/ atk0), UAV 마다 다른 위상. one_vs_four: scripts/portfolio_one_vs_four.py")
    ap.add_argument("--kinds", nargs="+", default=["g20", "g16", "sine"], choices=("g20", "g16", "sine"),
                    help="one_vs_four: attack 종류 (gamma-2 최악, gamma-1.6 최악, sine)")
    ap.add_argument("--uav", type=int, default=1, help="one_vs_four: 한 대 공격 시나리오에서 공격받는 UAV")
    ap.add_argument("--scenarios", nargs="+", help="기본: none atk (sine) | none + 종류마다 4 대, 그다음 1 대 (one_vs_four)")
    ap.add_argument("--resume", action="store_true", help="이 폴더에서 이미 ok 인 비행은 건너뛴다")
    ap.add_argument("--vehicle", default="stock", choices=("stock", "twin"),
                    help="stock: Pegasus 기본 Iris. twin: profile 의 plant vehicle 파일로 만든 sim-to-real 정합 기체 "
                         "(질량, 관성, COM, rotor 상수, 모터 지연, PX4 파라미터)")
    ap.add_argument("--px4-param", action="append", default=[], metavar="NAME=VALUE", help="모든 PX4 instance 에 줄 추가 파라미터")
    ap.add_argument("--att", choices=("profile", "cases"), default="profile",
                    help="cases: scripts/portfolio_containment.py CASES 의 조합별 attitude 제어기 "
                         "(lqr / lqi / hinf / mpc -> sdre, adp -> adp, smc -> smc). wiring C profile 이 필요하다")
    ap.add_argument("--hold-queue", action="store_true",
                    help="같은 PC 에서 대기 중인 다른 큐 드라이버를 일괄 실행 내내 기다리게 한다. 그 드라이버는 'bin/px4' "
                         "프로세스가 없으면 시작하는데, 두 비행 사이에 1 분쯤 그런 프로세스가 없다. 명령줄에 그 문자열이 "
                         "든 자리표시 프로세스를 이 일괄 실행 동안 살려 둔다")
    ap.add_argument("--traj", default="helix", choices=("helix", "lawnmower", "waypoint"))
    ap.add_argument("--window", nargs=2, type=float)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--phase", default="0,75,150,225")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--profile", default=PROFILE)
    ap.add_argument("--name")
    ap.add_argument("--out")
    ap.add_argument("--env", default="Flat Plane")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--physics-hz", type=float, default=200.0,
                    help="Isaac 물리 주기 (isaac_multi.py --physics-hz). 200 = 실기 FC 의 5 ms 격자. 샘플 간격은 "
                         "평균 10 ms 이고 일부는 5/15 ms 쌍이다")
    ap.add_argument("--mpc-speed", type=float, default=0.4, help="game MPC 비행의 실시간 배속 상한")
    ap.add_argument("--pictures", action="store_true", help="장면의 viewport 그림을 저장한다 (느려진다)")
    ap.add_argument("--shot-size", nargs=2, type=int, default=[1600, 900], metavar=("W", "H"), help="그림 크기 [px]")
    ap.add_argument("--shot-every", type=float, default=8.0)
    ap.add_argument("--shot-from", type=float, default=30.0)
    ap.add_argument("--ready-timeout", type=float, default=300.0)
    ap.add_argument("--settle", type=float, default=15.0)
    ap.add_argument("--node-timeout", type=float, default=330.0, help="임무 시간 외에 노드 run 에 더 주는 벽시계 시간 [s]")
    ap.add_argument("--sim-max", type=float, default=600.0)
    ap.add_argument("--dry", action="store_true", help="비행마다 띄울 명령만 출력하고 아무것도 띄우지 않는다")
    ap.add_argument("--retries", type=int, default=1, help="실패한 비행의 추가 시도 횟수 (거부된 경우는 제외)")
    ap.add_argument("--guard-wait", type=float, default=600.0, help="거부하는 guard 를 다시 확인하는 최대 시간 [s]")
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))        # 멈춘 일괄 실행도 'finally' 를 돌려 시뮬레이터를 끈다
    ok, why = guard() if (a.check or a.dry) else guard_wait(a.guard_wait)
    print(f"[isaac_containment] guard: {'clear' if ok else 'REFUSED'}\n{why}")
    if a.check or (not ok and not a.dry):
        return 0 if ok else 3
    import yaml
    env_cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "sitl_env.yaml"), encoding="utf-8"))
    if a.experiment == "one_vs_four":
        import portfolio_one_vs_four as p14
        a.scenarios = a.scenarios or p14.scenarios(a.kinds)
    else:
        a.scenarios = a.scenarios or ["none", "atk"]
        bad = [x for x in a.scenarios if x not in ("none", "atk", "atk0")]
        if bad:
            ap.error(f"--scenarios {bad}: the sine experiment has none | atk | atk0")
    out_dir = a.out or os.path.join(ROOT, "results", "portfolio_isaac",
                                    a.name or (f"one_vs_four_{a.traj}" if a.experiment == "one_vs_four" else a.traj))
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "batch.log"), "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    hold = None
    if a.hold_queue and not a.dry:
        me = os.getpid()
        hold = subprocess.Popen(["bash", "-c", f'exec -a "uavctl-hold bin/px4 (uav_lqr_hinf Isaac batch {me} in progress)" '
                                 f'bash -c \'while kill -0 "$1" 2>/dev/null; do sleep 5; done\' _ {me}'],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                                env=dict(os.environ, UAVCTL_LAUNCH_ID="hold"))
        log(f"queue hold placeholder pid {hold.pid} (ends with this batch)")
    from portfolio_containment import TRAJ
    status = {}
    sp = os.path.join(out_dir, "status.json")
    if os.path.exists(sp):
        try:
            status = json.load(open(sp, encoding="utf-8")).get("status", {})
        except ValueError:
            status = {}
    args_saved = {"profile": a.profile, "set": a.set, "window": list(a.window or TRAJ[a.traj][2]),
                  "duration": float(a.duration or TRAJ[a.traj][1]), "seed": None, "phase": a.phase, "traj": a.traj, "mode": "isaac",
                  "experiment": a.experiment, "kinds": a.kinds, "uav": a.uav, "vehicle": a.vehicle, "att": a.att,
                  "wiring": __import__("common.params", fromlist=["load_profile"]).load_profile(a.profile, [])["wiring"]}
    # one_vs_four: 시나리오 단위로 돈다 (모든 제어기가 공격 없음과 네 대 공격 비행을 먼저 마친다)
    order = ([(k, sc) for sc in a.scenarios for k in a.sets] if a.experiment == "one_vs_four"
             else [(k, sc) for k in a.sets for sc in a.scenarios])
    for key, sc in order:
        if True:
            if a.resume and status.get(f"{key}/{sc}") == "ok" and os.path.exists(os.path.join(out_dir, "runs", key, sc, "multi.npz")):
                log(f"{key}/{sc}: already ok, skipped (--resume)")
                continue
            st = "sim_fail"
            for attempt in range(1 + max(a.retries, 0)):
                st = flight(a, key, sc, os.path.join(out_dir, "runs", key, sc), env_cfg, log)
                if st in ("ok", "refused", "dry"):
                    break
                log(f"{key}/{sc}: attempt {attempt + 1} -> {st}")
            status[f"{key}/{sc}"] = st
            with open(sp, "w", encoding="utf-8") as f:
                json.dump({"status": status, "args": args_saved}, f, ensure_ascii=False, indent=1)
            if st == "refused":
                log("stopping the batch: the guard refused")
                if hold is not None:
                    hold.terminate()
                return 3
    if hold is not None:
        hold.terminate()
    log(f"batch done: {status}")
    return 0 if all(v == "ok" for v in status.values()) else 3


if __name__ == "__main__":
    sys.exit(main())
