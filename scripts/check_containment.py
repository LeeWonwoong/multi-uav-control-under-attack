#!/usr/bin/env python3
"""containment 그래프와 결합된 position loop 의 설계 단계 검사. numpy 만 쓴다.

    python3 scripts/check_containment.py                      # config/profiles/numpy_multi.yaml, profile 의 position 이득
    python3 scripts/check_containment.py --pos-hz 100 --set 'multi.adjacency=[[0,0,0,0],[1,0,0,0],[0,1,0,1],[1,0,0,0]]'   # 사각형 계층 그래프
    python3 scripts/check_containment.py --neighbor-trust 0.5    # 이웃의 실제 위치를 절반만 믿는다

누가 누구를 듣는지, c, L + G, 가중치 W = (L + G)^-1 G, leader offset 에 대한 각 UAV 의 자리를 출력한다. 이어서
position 제어기 이득으로 한 축의 쌓은 오차 eps_i = x_i - r_i 의 결합 루프를 본다(controllers.containment.network_model.
기본은 이웃이 reference 가속도를 broadcast 하는 경우, 비교용은 명령 전체를 broadcast 하는 경우 multi.neighbor_ff):
    eig(H~), 가장 큰 폐루프 극, attack w 에서 z = [eps; u_fb], eps(이웃 평균 r_i 까지 거리),
    delta = H~^-1 eps(자기 자리 W x0 까지 거리)로 가는 L2 이득, UAV 한 대의 attack 이 다른 기체로 번지는 정도,
    모든 UAV 가 각자의 최악 attack w_i = L eps_i 를 받을 때 가장 큰 극.
controllers/containment.py 가 구현되지 않았으면 exit 4, 그래프가 잘못되면 exit 2.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from common.params import load_profile, validate_rates  # noqa: E402


def sup_gain(Acl, Bw, C, n_freq: int = 4000) -> float:
    """단위원 위 sigma_max(C (zI - Acl)^-1 Bw) 의 상한 = 안정한 이산 시스템의 L2 이득."""
    th = np.unique(np.r_[np.logspace(-6, np.log10(np.pi), n_freq), np.linspace(1e-3, np.pi, n_freq)])
    eye = np.eye(Acl.shape[0])
    return float(max(np.linalg.svd(C @ np.linalg.solve(z * eye - Acl, Bw), compute_uv=False)[0] for z in np.exp(1j * th)))


def is_hierarchical(A) -> bool:
    """UAV 그래프에 순환이 없으면 True (각 UAV 가 앞 순서의 기체만 듣도록 순서를 매길 수 있다)."""
    A = np.asarray(A) != 0
    left = list(range(A.shape[0]))
    while left:
        free = [i for i in left if not any(A[i, j] for j in left if j != i)]
        if not free:
            return False
        left = [i for i in left if i not in free]
    return True


def hears(A, G, i, beta: float = 1.0) -> str:
    """설정에 적힌 그래프(A, G)에서 UAV i 가 듣는 대상. 1 이 아닌 가중치는 앞에 적는다. neighbour trust beta < 1 이면
    이웃 가중치를 그 기체의 현재 위치와 자리로 나눈다: 'L1, 0.5 UAV 2, 0.5 spot 2'."""
    w = lambda x: "" if abs(x - 1.0) < 1e-12 else f"{x:.3g} "       # noqa: E731
    who = [f"{w(G[i, f])}L{f + 1}" for f in np.nonzero(G[i])[0]]
    for j in np.nonzero(A[i])[0]:
        who += [f"{w(share * A[i, j])}{name} {j + 1}" for share, name in ((beta, "UAV"), (1.0 - beta, "spot")) if share > 0.0]
    return ", ".join(who)


def report(cfg: dict, out=print) -> dict:
    from attack.worst_case import game_rules, own_worst_gain
    from controllers.base import make_position_controller
    from controllers.containment import graph_matrices, network_model
    from common.params import vehicle_params
    from sim.multi_runner import multi_config, trusted_graph

    A0, G0, offsets = multi_config(cfg)[:3]                 # 설정에 적힌 그래프
    A, G, beta = trusted_graph(cfg)                         # UAV 가 실제로 쓰는 가중치 (neighbour trust 적용)
    m = graph_matrices(A, G)
    N, F = G.shape
    c, W, Hn = m["c"], m["W"], m["Hn"]
    hier = is_hierarchical(A)
    out(f"graph: N = {N} UAVs, F = {F} virtual leaders, {'hierarchical (no cycle)' if hier else 'has a cycle'}")
    if beta < 1.0:
        out(f"neighbour trust beta = {beta:g}: {1 - beta:g} of each neighbour weight moved to its spot (spot j = row j of W)")
    for i in range(N):
        out(f"  UAV {i + 1} hears {hears(A0, G0, i, beta):28s} c = {c[i]:g}")
    out("L + G =")
    whole = np.allclose(m["LG"], np.round(m["LG"]))
    for row in m["LG"]:
        out("  [" + " ".join(f"{x:5.0f}" if whole else f"{x:6.2f}" for x in row) + " ]")
    out("W = (L + G)^-1 G: weights on L1..L%d (rows sum to 1)   |  spot [m NED]" % F)
    X = np.round(W @ offsets, 9) + 0.0                      # + 0.0: 출력에 '-0.00' 이 나오지 않게 한다
    for i in range(N):
        out(f"  UAV {i + 1}  [" + " ".join(f"{x:6.3f}" for x in W[i]) + f" ]   ({X[i, 0]:6.2f}, {X[i, 1]:6.2f}, {X[i, 2]:6.2f})")
    pairs = list(itertools.combinations(range(N), 2))
    sep = {p: float(np.linalg.norm(X[p[0]] - X[p[1]])) for p in pairs}
    pmin = min(sep, key=sep.get)
    out(f"  smallest spacing {sep[pmin]:.3f} m (UAV {pmin[0] + 1} - UAV {pmin[1] + 1})")

    rates = validate_rates(cfg)
    dt = rates["dt_pos"]
    veh = vehicle_params(cfg["vehicle"], cfg.get("sources", {}).get("vehicle"))
    K = np.asarray(make_position_controller(cfg["controller"], cfg["position"], veh, dt).K, dtype=float)
    if K.shape[1] != 6:
        raise ValueError(f"the coupled-loop check is written for e = [e_p; e_v] (K with 6 columns), got {K.shape[1]} "
                         f"(--controller {cfg['controller']})")
    K1 = np.array([[K[0, 0], K[0, 3]]])
    gamma, Qd, Rd, Td = game_rules(cfg)
    try:
        L = own_worst_gain(K, dt, gamma, Qd, Rd, Td)
        L1 = np.array([[L[0, 0], L[0, 3]]])
    except ValueError:
        L1 = None
    res = {"c": c, "W": W, "Hn": Hn, "spots": X, "min_spacing": sep[pmin], "hierarchical": hier, "neighbor_trust": beta}
    single = network_model(np.eye(1), K1, dt)
    res["single"] = {"pole": float(np.abs(np.linalg.eigvals(single[0])).max()), "l2": sup_gain(*single)}
    ev = np.abs(np.linalg.eigvals(Hn))
    smax = float(np.linalg.svd(Hn, compute_uv=False)[0])
    out(f"coupled loop, one axis: position {cfg['controller']} {rates['pos_hz']} Hz, k_p {K1[0, 0]:.3f}, k_v {K1[0, 1]:.3f}")
    out(f"  eig(H~) |lambda| {ev.min():.2f} .. {ev.max():.2f}     sigma_max(H~) {smax:.3f}")
    out(f"  {'':32s}{'single UAV':>11s}{'reference FF':>15s}{'command FF':>15s}")
    Hi2 = np.kron(np.linalg.inv(Hn), np.eye(2))            # delta = (H~^-1 (x) I) eps: 자리 W x0 까지 거리
    blk = lambda i: np.eye(2 * N)[2 * i:2 * i + 2]         # noqa: E731  UAV i 의 두 상태
    rows = {}
    for key, ff in (("ref", False), ("cmd", True)):
        Acl, Bw, C = network_model(Hn, K1, dt, ff)
        r = {"pole": float(np.abs(np.linalg.eigvals(Acl)).max())}
        stable = r["pole"] < 1.0
        r["l2"] = sup_gain(Acl, Bw, C) if stable else float("inf")
        r["l2_eps"] = sup_gain(Acl, Bw, np.eye(2 * N)) if stable else float("inf")
        r["l2_delta"] = sup_gain(Acl, Bw, Hi2) if stable else float("inf")
        if L1 is not None:
            r["pole_atk"] = float(np.abs(np.linalg.eigvals(Acl + Bw @ np.kron(np.eye(N), L1))).max())
        r["own"], r["oth_eps"], r["oth_delta"] = [], [], []
        for k in range(N):
            b_k = Bw[:, k:k + 1]
            r["own"].append(sup_gain(Acl, b_k, blk(k)) if stable else float("inf"))
            oth = [i for i in range(N) if i != k]
            r["oth_eps"].append(max([sup_gain(Acl, b_k, blk(i)) for i in oth], default=0.0) if stable else float("inf"))
            r["oth_delta"].append(max([sup_gain(Acl, b_k, blk(i) @ Hi2) for i in oth], default=0.0) if stable else float("inf"))
        rows[key] = r
    res.update(rows)
    res["single"]["l2_eps"] = sup_gain(single[0], single[1], np.eye(2))
    line = lambda name, a, b, c: out(f"  {name:32s}{a:>11s}{b:>15s}{c:>15s}")   # noqa: E731
    f4, f3 = (lambda v: f"{v:.4f}"), (lambda v: f"{v:.3f}")                      # noqa: E731
    line("largest closed-loop pole", f4(res["single"]["pole"]), f4(rows["ref"]["pole"]), f4(rows["cmd"]["pole"]))
    line("L2 gain w -> [eps; u_fb]", f3(res["single"]["l2"]), f3(rows["ref"]["l2"]), f3(rows["cmd"]["l2"]))
    line("L2 gain w -> eps   (to r_i)", f3(res["single"]["l2_eps"]), f3(rows["ref"]["l2_eps"]), f3(rows["cmd"]["l2_eps"]))
    line("L2 gain w -> delta (to spot)", f3(res["single"]["l2_eps"]), f3(rows["ref"]["l2_delta"]), f3(rows["cmd"]["l2_delta"]))
    if L1 is not None:
        line(f"pole, own worst attacks (g {gamma:g})", "", f4(rows["ref"]["pole_atk"]), f4(rows["cmd"]["pole_atk"]))
    out("  attack on ONE UAV -> largest gain to another UAV's eps / delta (own: %.3f)" % rows["ref"]["own"][0])
    for k in range(N):
        line(f"  UAV {k + 1}", "", f"{rows['ref']['oth_eps'][k]:.3f} / {rows['ref']['oth_delta'][k]:.3f}",
             f"{rows['cmd']['oth_eps'][k]:.3f} / {rows['cmd']['oth_delta'][k]:.3f}")
    out("  eps_i   = x_i - r_i        distance to the average of what UAV i hears")
    out("  delta_i = x_i - (W x0)_i   distance to its own spot")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "numpy_multi.yaml"))
    ap.add_argument("--controller", choices=("lqr", "hinf"), help="이득을 검사할 position 제어기 (기본: profile)")
    ap.add_argument("--pos-hz", type=int, choices=(50, 100))
    ap.add_argument("--neighbor-trust", type=float, metavar="BETA", help="multi.neighbor_trust, 범위 [0, 1] (기본: config/multi.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    sets = list(a.set) + ([f"position.rate_hz={a.pos_hz}"] if a.pos_hz else [])
    sets += [f"multi.neighbor_trust={a.neighbor_trust:g}"] if a.neighbor_trust is not None else []
    try:
        cfg = load_profile(a.profile, sets)
        if a.controller:
            cfg["controller"] = a.controller
        report(cfg)
    except NotImplementedError as e:
        print(f"[check_containment] controller not implemented yet: {e}", file=sys.stderr)
        return 4
    except (ValueError, FileNotFoundError) as e:
        print(f"[check_containment] REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
