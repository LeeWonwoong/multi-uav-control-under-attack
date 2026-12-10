#!/usr/bin/env python3
"""hotspot 이 주소를 다시 나눠 준 뒤 세 Jetson 을 찾는다 (휴대폰 hotspot 기본 대역 172.20.10.x).

    python3 scripts/field/find_jetsons.py --learn     # config/field_hosts.yaml 이 맞을 때 한 번: Jetson 마다
                                                      #   serial number 를 기억한다 (cat /proc/device-tree/serial-number)
    python3 scripts/field/find_jetsons.py             # 172.20.10.1-14 를 훑어 어느 주소가 어느 기체인지 보여 준다
    python3 scripts/field/find_jetsons.py --update    # 훑은 뒤 새 주소를 config/field_hosts.yaml 에 쓴다

모든 Jetson 에 비밀번호 없는 ssh key 가 있어야 한다 (ssh-copy-id). 주소가 Jetson 사이에서 바뀌므로 ~/.ssh/config 에
"Host 172.20.10.*  StrictHostKeyChecking no  UserKnownHostsFile /dev/null" 도 둔다 (docs/FIELD_SETUP.md).
Jetson 에서는 serial number 를 읽는 `cat` 과 `hostname` 만 실행한다.
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOSTS = os.path.join(ROOT, "config", "field_hosts.yaml")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", "-o", "StrictHostKeyChecking=no",
       "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR"]
REMOTE = "tr -d '\\0' < /proc/device-tree/serial-number 2>/dev/null || cat /sys/class/net/wlan0/address; echo; hostname"


def ident(target: str):
    """user@address 에 있는 Jetson 의 (serial, hostname). 응답이 없으면 None."""
    try:
        r = subprocess.run(SSH + [target, REMOTE], capture_output=True, text=True, timeout=12)
    except Exception:  # noqa: BLE001
        return None
    lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    return (lines[0], lines[-1]) if r.returncode == 0 and len(lines) >= 2 else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--learn", action="store_true", help="field_hosts 에 적힌 주소의 serial number 를 기억한다")
    ap.add_argument("--update", action="store_true", help="찾은 주소를 field_hosts 에 쓴다")
    ap.add_argument("--net", default="172.20.10.", help="주소 앞부분 (기본: 휴대폰 hotspot 의 172.20.10.)")
    ap.add_argument("--last", type=int, default=14, help="<net>1 .. <net>LAST 를 훑는다")
    a = ap.parse_args(argv)
    text = open(HOSTS, encoding="utf-8").read()
    h = yaml.safe_load(text)
    keys = ("uav1", "uav2", "uav3")
    user = next((str(h[k]).split("@")[0] for k in keys if "@" in str(h.get(k, ""))), "quad")
    if a.learn:
        ser = {}
        for k in keys:
            got = ident(str(h[k]))
            if got is None:
                print(f"[find_jetsons] {k} {h[k]}: no answer (ssh key? address?) -> nothing written")
                return 1
            ser[k] = got[0]
            print(f"  {k} {h[k]:24s} serial {got[0]}  host {got[1]}")
        if len(set(ser.values())) != 3:
            print("[find_jetsons] two entries answered with the same serial: the addresses are not three Jetsons")
            return 1
        block = "serials:                 # find_jetsons.py --learn (Jetson serial numbers, used to follow moving addresses)\n" + \
            "".join(f'  {k}: "{ser[k]}"\n' for k in keys)
        text = re.sub(r"(?ms)^serials:.*?(?=^\S|\Z)", "", text).rstrip("\n") + "\n" + block
        open(HOSTS, "w", encoding="utf-8").write(text)
        print(f"[find_jetsons] remembered 3 serial numbers in {HOSTS}")
        return 0
    want = {str(v): k for k, v in (h.get("serials") or {}).items()}
    addrs = [f"{a.net}{i}" for i in range(1, a.last + 1)]
    with ThreadPoolExecutor(max_workers=len(addrs)) as ex:
        found = dict(zip(addrs, ex.map(lambda ip: ident(f"{user}@{ip}"), addrs)))
    new = {}
    for ip, got in found.items():
        if got is None:
            continue
        k = want.get(got[0])
        print(f"  {ip:15s} serial {got[0]}  host {got[1]:20s} -> {k or 'unknown (run --learn first?)'}")
        if k:
            new[k] = f"{user}@{ip}"
    if not want:
        print("[find_jetsons] no serials in field_hosts.yaml yet: run --learn once while the addresses are right")
        return 1
    for k in keys:
        old = str(h.get(k, ""))
        mark = "same" if new.get(k) == old else ("NOT FOUND" if k not in new else f"was {old}")
        print(f"  {k}: {new.get(k, '-'):24s} ({mark})")
    if a.update and new:
        for k, v in new.items():
            text = re.sub(rf'(?m)^{k}: "[^"]*"', f'{k}: "{v}"', text)
        open(HOSTS, "w", encoding="utf-8").write(text)
        print(f"[find_jetsons] wrote {len(new)} addresses into {HOSTS}")
    return 0 if len(new) == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
