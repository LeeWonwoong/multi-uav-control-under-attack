"""Host guard: 공유 GPU 머신에서 RHUKF RL 작업 큐(또는 그 저장소에서 띄운 프로세스)가 돌고 있는지, 어느 ROS domain 인지 본다.

ROS 없이 읽기만 한다: /proc/<pid>/{comm,cmdline,cwd,environ,stat} 만 읽는다. 쓰는 곳:
  * main.py --mode sitl (ROS import 전): 자기 ROS_DOMAIN_ID 가 큐가 쓰는 domain 이면 거부
  * ros2_pegasus_isaac/isaac_launch.sh (아무것도 띄우기 전): queue marker 가 하나라도 있으면 거부
runner(python*, script 를 돌리는 shell, timeout, px4, MicroXRCEAgent, kit) 프로세스가 다음 중 하나에 해당하면 queue marker 다:
cwd 가 rhukf_dir 아래, command line 에 rhukf_dir 또는 EXTRA_MARK 경로, command line 이 sitl_env.yaml 의
guard.queue_markers_f pattern 과 맞음(RHUKF 고유 이름만 넣으므로 isaac5_q250 참고 스택의 kit / px4 / agent 는 marker 가 아니다),
조상 중에 marker 가 있음(RHUKF run_sim 이 띄운 PX4 등).
제외: 이 프로세스와 그 조상(launcher, 사용자 shell), UAVCTL_LAUNCH_ID 를 가진 프로세스(자체 isaac_launch.sh 세션이 띄운 것).
대화형 shell, 편집기, tail/less 는 runner 가 아니다.
sitl_env.yaml guard.ignore 에 적힌 프로세스(큐와 무관하다고 확인한 남은 보조 프로세스)도 제외하되, pid 와 start time 이
둘 다 맞을 때만이다. 재사용된 pid 나 다시 시작한 script 는 다시 잡힌다.

    python3 -m ros2_pegasus_isaac.host_guard [--config config/sitl_env.yaml]      exit 3 = marker 있음, 0 = 없음
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass

SHELLS = ("bash", "sh", "dash", "zsh")
RUNNER_COMM = ("timeout", "px4", "MicroXRCEAgent", "kit", "python.sh")
EXTRA_MARK = ()


@dataclass
class Proc:
    pid: int
    ppid: int
    comm: str
    cmdline: str
    cwd: str | None
    domain: int | None          # 환경의 ROS_DOMAIN_ID (없으면 0). None = environ 을 읽지 못함
    launch_id: str | None       # UAVCTL_LAUNCH_ID (자체 isaac_launch.sh 세션 표식)
    start: int | None = None    # 시작 시각, 부팅 뒤 clock tick (/proc/<pid>/stat 의 22 번째 field)


def _read(path, mode="r"):
    with open(path, mode) as f:
        return f.read()


def read_proc(pid: int, proc_root: str = "/proc") -> Proc | None:
    base = os.path.join(proc_root, str(pid))
    try:
        comm = _read(os.path.join(base, "comm")).strip()
        cmd = _read(os.path.join(base, "cmdline"), "rb").replace(b"\0", b" ").decode("utf-8", "replace").strip()
        stat = _read(os.path.join(base, "stat"))
        fields = stat[stat.rfind(")") + 2:].split()
        ppid = int(fields[1])
    except (OSError, ValueError, IndexError):
        return None
    try:
        start = int(fields[19])
    except (ValueError, IndexError):
        start = None
    try:
        cwd = os.readlink(os.path.join(base, "cwd"))
    except OSError:
        cwd = None
    domain, launch = None, None
    try:
        env = _read(os.path.join(base, "environ"), "rb").split(b"\0")
        kv = dict(e.split(b"=", 1) for e in env if b"=" in e)
        d = kv.get(b"ROS_DOMAIN_ID", b"").decode().strip()
        domain = int(d) if d else 0
        launch = kv.get(b"UAVCTL_LAUNCH_ID", b"").decode() or None
    except (OSError, ValueError):
        pass
    return Proc(pid=pid, ppid=ppid, comm=comm, cmdline=cmd, cwd=cwd, domain=domain, launch_id=launch, start=start)


def scan(proc_root: str = "/proc") -> list:
    out = []
    try:
        names = os.listdir(proc_root)
    except OSError:
        return out
    for n in names:
        if n.isdigit():
            p = read_proc(int(n), proc_root)
            if p is not None:
                out.append(p)
    return out


def _is_runner(p: Proc) -> bool:
    c = p.comm
    if c.startswith("python") or c in RUNNER_COMM or c.startswith("isaac"):
        return True
    if c in SHELLS:                       # script 를 돌리는 shell (대화형이나 'bash -c ...' 는 제외)
        args = p.cmdline.split()[1:]
        return bool(args) and not args[0].startswith("-")
    return False


def queue_markers(procs: list, rhukf_dir: str, procs_f: str | None = None, self_pid: int | None = None,
                  ignore=()) -> list:
    """ignore (load_ignore() 결과)의 (pid, start time) 쌍: 그 프로세스는 marker 가 아니다(자식은 스스로 조건에 맞으면 marker).
    문자열: command line 에 그 문자열이 든 shell 은 대기 중인 큐 구동 script 로 보고, 자손이 모두 'sleep' 인 동안은
    marker 가 아니다(실행을 시작하면 다시 marker 가 된다)."""
    rhukf = os.path.realpath(rhukf_dir).rstrip("/")
    skip = {(int(x[0]), int(x[1])) for x in (ignore or ()) if not isinstance(x, str)}
    parked = [x for x in (ignore or ()) if isinstance(x, str)]
    kids = {}
    for q_ in procs:
        kids.setdefault(q_.ppid, []).append(q_)

    def waiting(p):
        if not (parked and p.comm in SHELLS and any(x in p.cmdline for x in parked)):
            return False
        stack = list(kids.get(p.pid, []))
        while stack:
            c = stack.pop()
            if c.comm != "sleep":
                return False
            stack += kids.get(c.pid, [])
        return True
    pat = re.compile(procs_f) if procs_f else None
    by_pid = {p.pid: p for p in procs}
    me = os.getpid() if self_pid is None else int(self_pid)
    ancestors = set()
    q = me
    while q in by_pid and q not in ancestors and q > 1:
        ancestors.add(q)
        q = by_pid[q].ppid
    ancestors.add(me)

    def direct(p):
        if p.pid in ancestors or p.launch_id or not _is_runner(p):
            return False
        if (p.start is not None and (p.pid, p.start) in skip) or waiting(p):
            return False
        cwd = os.path.realpath(p.cwd) if p.cwd else ""
        return bool(cwd == rhukf or cwd.startswith(rhukf + "/") or rhukf in p.cmdline
                    or any(m in p.cmdline for m in EXTRA_MARK) or (pat is not None and pat.search(p.cmdline)))

    marked = {p.pid for p in procs if direct(p)}
    changed = True
    while changed:                        # marker 의 자손 (예: run_sim 이 cwd /tmp/tmpX 로 띄운 px4)
        changed = False
        for p in procs:
            if (p.pid not in marked and p.ppid in marked and p.pid not in ancestors and not p.launch_id
                    and not (p.start is not None and (p.pid, p.start) in skip)):
                marked.add(p.pid)
                changed = True
    return [by_pid[i] for i in sorted(marked)]


def domain_clash(markers: list, domain: int) -> list:
    """ROS domain 이 자기 domain 과 같은 marker. domain 을 모르면 fail closed 로 포함한다."""
    return [m for m in markers if m.domain is None or int(m.domain) == int(domain)]


def describe(ps: list, limit: int = 8) -> str:
    rows = [f"  pid {p.pid} [{p.comm}] domain {p.domain if p.domain is not None else '?'}: {p.cmdline[:120]}"
            for p in ps[:limit]]
    if len(ps) > limit:
        rows.append(f"  ... and {len(ps) - limit} more")
    return "\n".join(rows)


def load_guard_cfg(path: str) -> tuple:
    """config/sitl_env.yaml 에서 (rhukf_dir, queue_markers_f). RHUKF 고유 pattern 이며 launcher 의 procs_f 와 다르다."""
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        c = yaml.safe_load(f) or {}
    return os.path.expanduser(str(c["rhukf_dir"])), (c.get("guard") or {}).get("queue_markers_f")


def load_ignore(path: str) -> list:
    """sitl_env.yaml guard.ignore 의 [(pid, starttime), ...] (큐와 무관하다고 확인한 프로세스) 와 guard.ignore_parked 문자열."""
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        c = yaml.safe_load(f) or {}
    g = c.get("guard") or {}
    return [(int(e["pid"]), int(e["starttime"])) for e in (g.get("ignore") or [])] + [str(x) for x in (g.get("ignore_parked") or [])]


def main(argv=None) -> int:
    import argparse
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(root, "config", "sitl_env.yaml"))
    a = ap.parse_args(argv)
    rhukf, procs_f = load_guard_cfg(a.config)
    procs, ignore = scan(), load_ignore(a.config)
    hits = queue_markers(procs, rhukf, procs_f, ignore=ignore)
    skipped = [p for p in procs if (p.start is not None and (p.pid, p.start) in set(ignore))
               or (p.comm in SHELLS and any(isinstance(x, str) and x in p.cmdline for x in ignore) and p not in hits)]
    if skipped:
        print(f"[host_guard] skipped by guard.ignore (confirmed leftovers, {len(skipped)}):\n{describe(skipped)}")
    if hits:
        print(f"[host_guard] RHUKF simulator processes alive ({len(hits)}):\n{describe(hits)}")
        return 3
    print("[host_guard] no RHUKF simulator processes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
