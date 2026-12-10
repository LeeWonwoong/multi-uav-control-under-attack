"""기체 한 대의 containment node 진입점 (기체별 node 형태, swarm_node.py):

    ROS_DOMAIN_ID=<px4_domain_base + n> python3 -m ros2_pegasus_isaac.swarm_main --uav n --profile P --controller K
                                                                                   --mode sitl|field --out DIR
SITL 에서는 scripts/run_isaac_swarm.py 가 PX4 instance 마다 하나씩 띄우고, field 에서는 Jetson 마다 손으로 하나씩 띄운다.
거부 조건: ROS_DOMAIN_ID 가 이 기체의 PX4 domain 이 아님, 공용 domain 이 PX4 domain 이나 0 과 겹침,
SITL 에서 host guard 가 다른 RL 작업의 프로세스를 봄, field 모드에서 단일 기체 field 규칙(main.py)에 걸림."""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uav", type=int, required=True, help="기체 번호 (1 부터)")
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "sitl_swarm_local45.yaml"))
    ap.add_argument("--controller", required=True)
    ap.add_argument("--mode", choices=("sitl", "field"), default="sitl")
    ap.add_argument("--pilot", choices=("surrogate", "human"), default="surrogate",
                    help="SITL 전용. surrogate = node 가 arm / 이륙 / 착륙을 한다. human = 사람이 실제 조종기로 한다 "
                         "(ros2_pegasus_isaac/rc_bridge.py, field 와 같은 절차). field 모드는 항상 human")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from common.params import load_profile
    from ros2_pegasus_isaac.swarm_core import px4_domain, swarm_cfg
    cfg = load_profile(a.profile, a.set)
    cfg["controller"] = a.controller
    n = len(cfg["multi"]["start_p"])
    i = a.uav - 1
    if not 0 <= i < n:
        print(f"[swarm_main] REFUSED: --uav {a.uav} outside 1..{n}", file=sys.stderr)
        return 2
    sw = swarm_cfg(cfg)
    want, have = px4_domain(cfg, i), os.environ.get("ROS_DOMAIN_ID", "")
    doms = {px4_domain(cfg, k) for k in range(n)}
    if have != str(want):
        print(f"[swarm_main] REFUSED: ROS_DOMAIN_ID is '{have}', UAV {a.uav}'s PX4 domain is {want} "
              f"(= UXRCE_DDS_DOM_ID of that PX4, multi.swarm.px4_domain_base + n)", file=sys.stderr)
        return 2
    if int(sw["domain_id"]) in doms or int(sw["domain_id"]) == 0:
        print(f"[swarm_main] REFUSED: multi.swarm.domain_id {sw['domain_id']} must differ from 0 and the PX4 domains "
              f"{sorted(doms)}", file=sys.stderr)
        return 2
    os.environ.pop("ROS_LOCALHOST_ONLY", None)        # XRCE agent 와 다른 기체가 localhost 밖에 있다
    if a.mode == "field":
        import main as top
        why = top.refuse_reason(cfg, "field") or top.preflight_controllers(cfg)
        if why:
            print(f"[swarm_main] REFUSED (field rules): {why}", file=sys.stderr)
            return 2
    else:
        from ros2_pegasus_isaac import host_guard
        rhukf, procs_f = host_guard.load_guard_cfg(os.path.join(ROOT, "config", "sitl_env.yaml"))
        ignore = host_guard.load_ignore(os.path.join(ROOT, "config", "sitl_env.yaml"))
        markers = host_guard.queue_markers(host_guard.scan(), rhukf, procs_f, ignore=ignore)
        if markers:
            print(f"[swarm_main] REFUSED: RHUKF simulator processes alive:\n{host_guard.describe(markers)}", file=sys.stderr)
            return 3
    os.makedirs(a.out, exist_ok=True)
    from ros2_pegasus_isaac.swarm_node import run
    t0 = time.time()
    rc = run(cfg, i, a.mode, a.out, pilot=(a.mode == "sitl" and a.pilot == "surrogate"))
    print(f"[swarm_main] UAV {a.uav}: exit {rc} after {time.time() - t0:.0f} s", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
