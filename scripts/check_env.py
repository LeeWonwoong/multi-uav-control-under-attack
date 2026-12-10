#!/usr/bin/env python3
"""실행 환경 확인: python / numpy / scipy / pyyaml / pytest / matplotlib 버전을 출력한다.
--ros 를 주면 `import rclpy, px4_msgs.msg` 도 시험한다(import 만 하고 아무것도 띄우지 않는다)."""
from __future__ import annotations

import argparse
import importlib
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ros", action="store_true")
    a = ap.parse_args(argv)
    print(f"python {sys.version.split()[0]}  ({sys.executable})")
    mods = ["numpy", "yaml", "scipy", "pytest", "matplotlib"] + (["rclpy", "px4_msgs.msg"] if a.ros else [])
    ok = True
    for m in mods:
        try:
            mod = importlib.import_module(m)
            print(f"  {m:14s} {getattr(mod, '__version__', 'ok')}  {getattr(mod, '__file__', '')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {m:14s} MISSING ({type(e).__name__}: {e})")
            ok = ok and m not in ("numpy", "yaml")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
