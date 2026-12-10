#!/usr/bin/env python3
"""실행 기록 하나(numpy run.csv 또는 노드 flight.csv)를 그린다. matplotlib 이 없으면 그리지 않고 끝낸다.

    python3 scripts/plot_run.py results/numpy/<run>/run.csv [--out fig.png]
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from common.logging import read_log  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot_run] matplotlib not available, skipping plots")
        return 0
    L = read_log(a.csv)
    t = L["t"]
    fig, ax = plt.subplots(5, 1, figsize=(9, 12), sharex=True, constrained_layout=True)
    for i, (c, r, lab) in enumerate((("x", "ref_x", "N"), ("y", "ref_y", "E"), ("z", "ref_z", "D"))):
        ax[0].plot(t, L[c], color=f"C{i}", lw=1.2, label=f"{lab}")
        ax[0].plot(t, L[r], color=f"C{i}", lw=0.8, ls="--")
    ax[0].set_ylabel("position [m]")
    ax[0].legend(loc="upper right", frameon=False, ncol=3)
    e = np.sqrt((L["x"] - L["ref_x"]) ** 2 + (L["y"] - L["ref_y"]) ** 2 + (L["z"] - L["ref_z"]) ** 2)
    ax[1].plot(t, e, color="C0", lw=1.2)
    ax[1].set_ylabel("|p - p_ref| [m]")
    for i, (c, r) in enumerate((("th1", "thd1"), ("th2", "thd2"))):
        ax[2].plot(t, np.degrees(L[c]), color=f"C{i}", lw=1.2, label=["roll", "pitch"][i])
        ax[2].plot(t, np.degrees(L[r]), color=f"C{i}", lw=0.8, ls="--")
    ax[2].set_ylabel("attitude [deg]")
    ax[2].legend(loc="upper right", frameon=False)
    for i, c in enumerate(("tn1", "tn2", "tn3")):
        ax[3].plot(t, L[c], color=f"C{i}", lw=1.0, label=c)
    ax[3].set_ylabel("tau_n [-]")
    ax[3].legend(loc="upper right", frameon=False, ncol=3)
    for i, c in enumerate(("atk_x", "atk_y", "atk_z")):
        ax[4].plot(t, L[c], color=f"C{i}", lw=1.0, label=c)
    ax[4].set_ylabel("attack w [m/s^2]")
    ax[4].set_xlabel("t [s]")
    for x in ax:
        x.grid(True, alpha=0.3)
        x.spines[["top", "right"]].set_visible(False)
    out = a.out or os.path.splitext(a.csv)[0] + ".png"
    fig.savefig(out, dpi=120)
    print(f"[plot_run] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
