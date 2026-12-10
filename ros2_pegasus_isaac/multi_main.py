"""containment node 진입점 (SITL): python3 -m ros2_pegasus_isaac.multi_main --profile ... --out DIR.
시뮬레이터가 뜬 뒤 scripts/run_isaac_containment.py 가 띄운다. ROS_DOMAIN_ID 가 profile 의 ros.domain_id 와 다르면 거부한다
(domain 0 은 같은 머신의 다른 RL 작업이 쓴다). host guard 가 그 작업의 프로세스를 보아도 거부한다."""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "sitl_multi_local45.yaml"))
    ap.add_argument("--controller", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from common.params import load_profile
    cfg = load_profile(a.profile, a.set)
    cfg["controller"] = a.controller
    want = str((cfg.get("ros") or {}).get("domain_id", ""))
    have = os.environ.get("ROS_DOMAIN_ID", "")
    if want == "" or have != want or have in ("", "0"):
        print(f"[multi_main] REFUSED: ROS_DOMAIN_ID is '{have}', the profile needs '{want}' (never 0: shared with other simulators)", file=sys.stderr)
        return 2
    if (cfg.get("ros") or {}).get("localhost_only", True):
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
    from ros2_pegasus_isaac import host_guard
    rhukf, procs_f = host_guard.load_guard_cfg(os.path.join(ROOT, "config", "sitl_env.yaml"))
    ignore = host_guard.load_ignore(os.path.join(ROOT, "config", "sitl_env.yaml"))
    for _ in range(9):                                  # 다른 작업의 짧은 명령은 금방 끝나므로 최대 2 분 기다린다
        markers = host_guard.queue_markers(host_guard.scan(), rhukf, procs_f, ignore=ignore)
        if not markers:
            break
        time.sleep(15.0)
    if markers:
        print(f"[multi_main] REFUSED: RHUKF simulator processes alive:\n{host_guard.describe(markers)}", file=sys.stderr)
        return 3
    from ros2_pegasus_isaac.multi_node import main as node_main
    return node_main(cfg, a.out)


if __name__ == "__main__":
    sys.exit(main())
