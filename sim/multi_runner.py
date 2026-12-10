"""numpy 다중 UAV containment runner.  N 개 plant 를 한 프로세스에서 돌리고 ROS 없이 동작한다.

각 UAV 는 sim/runner.py 의 단일 기체 스택을 그대로 쓴다: 자기 QuadPlant, 위치 제어기, attack injector, 역산,
미분기, 자세 제어기 (flight.pipeline.ControlPipeline).  달라지는 것은 위치 기준뿐이다.  attitude tick (100 Hz) 마다 UAV i 에 대해:

    leaders   x0_f(t) = 공통 궤적 (config/trajectory.yaml) + multi.leaders.offsets[f]             (가상 리더 F 개)
    r_i       = (1/c_i) (sum_j a_ij x_j + sum_f g_if x0_f)          controllers.containment.ContainmentReference.ref
                                                                    (a_ij, g_if: multi.neighbor_trust 를 적용한
                                                                    multi.adjacency 와 multi.pinning, 아래 trusted_graph)
    r_i_ddot  = (1/c_i) (sum_j a_ij a_j + sum_f g_if a0_f)          a_j = UAV j 가 직전 position step 에 보낸 값
                                                                    (multi.neighbor_ff): 'reference' r_j_ddot (기본)
                                                                    | 'command' a_cmd_j - a_drag_j | 'none' 0
    pipe_i.tick(state_i, Ref(r_i, r_i_dot, r_i_ddot))               a_cmd_i = r_i_ddot + FF_drag - K (x_i - r_i)
    attack    a_bar_i = a_cmd_i + w_i                               (multi.attack_uavs 의 UAV 에 config/attack.yaml 적용,
                                                                    profile opt / source own 이면 w_i = L (x_i - r_i))

이웃의 위치 · 속도는 이웃 자신의 센서가 이 tick 에 잰 값이다 (통신 지연 없음).  한 tick 의 기준은 어느 UAV 도 자기 값을
갱신하기 전에 직전 broadcast 로 모두 만든다.  그래서 결과가 UAV 를 진행시키는 순서에 의존하지 않는다.

out_dir 출력: uav<i>/run.csv, run.npz, metrics.json (단일 기체 로그, 기준 = r_i), multi.npz (모든 UAV 를 한 시간축에),
metrics.json, config_resolved.yaml.
"""
from __future__ import annotations

import copy
import itertools
import json
import os
from dataclasses import dataclass

import numpy as np
import yaml

from attack.injector import AttackInjector
from common.logging import FlightLog
from common.params import apply_sensor_noise, plant_vehicle_params, resolved_for_dump, validate_rates, vehicle_params
from common.types import Ref
from controllers.base import make_controllers
from flight.pipeline import ControlPipeline, row_from_tick
from plant.quad import ActuatorInput, QuadPlant
from reference import make_trajectory

from .metrics import summarize
from .runner import _actuator_input


NEIGHBOR_FF = ("reference", "command", "none")


@dataclass
class MultiResult:
    out_dir: str
    npz_path: str
    metrics: dict


def attacked_set(spec, n: int) -> list:
    """multi.attack_uavs 를 정렬된 0 기반 index 로 바꾼다.  입력은 'all' | 'none' | 1 기반 UAV 번호 목록."""
    if spec is None or spec == "all":
        return list(range(n))
    if spec in ("none", False):
        return []
    try:
        ids = sorted({int(x) for x in spec})
    except (TypeError, ValueError):
        raise ValueError(f"multi.attack_uavs must be 'all', 'none' or a list of UAV numbers 1..{n}, got {spec!r}") from None
    bad = [x for x in ids if not 1 <= x <= n]
    if bad:
        raise ValueError(f"multi.attack_uavs: UAV numbers must be 1..{n}, got {bad}")
    return [x - 1 for x in ids]


def multi_config(cfg: dict):
    """검증한 multi 블록 배열: (adjacency (N,N), pinning (N,F), offsets (F,3), start_p (N,3), home (3,), yaw)."""
    m = cfg.get("multi")
    if not m:
        raise ValueError("profile has no 'multi' block (include config/multi.yaml, e.g. config/profiles/numpy_multi.yaml)")
    A = np.asarray(m["adjacency"], dtype=float)
    G = np.asarray(m["pinning"], dtype=float)
    lead = m.get("leaders") or {}
    off = np.asarray(lead.get("offsets"), dtype=float)
    p0 = np.asarray(m["start_p"], dtype=float)
    n = A.shape[0]
    if A.ndim != 2 or A.shape != (n, n):
        raise ValueError(f"multi.adjacency must be square (N, N), got {A.shape}")
    if G.ndim != 2 or G.shape[0] != n:
        raise ValueError(f"multi.pinning must be (N, F) with N = {n}, got {G.shape}")
    if off.shape != (G.shape[1], 3):
        raise ValueError(f"multi.leaders.offsets must be (F, 3) with F = {G.shape[1]}, got {off.shape}")
    if p0.shape != (n, 3):
        raise ValueError(f"multi.start_p must be (N, 3) with N = {n}, got {p0.shape}")
    home = np.asarray(lead.get("home", [0.0, 0.0, -5.0]), dtype=float)
    neighbor_trust(cfg)
    return A, G, off, p0, home, float(lead.get("yaw", 0.0))


def neighbor_trust(cfg: dict) -> float:
    """multi.neighbor_trust: beta in [0, 1].  1 (기본) 이면 multi.adjacency 와 multi.pinning 가중치를 그대로 쓴다."""
    raw = (cfg.get("multi") or {}).get("neighbor_trust", 1.0)
    try:
        beta = float(raw)
    except (TypeError, ValueError):
        beta = float("nan")
    if isinstance(raw, bool) or not 0.0 <= beta <= 1.0:
        raise ValueError(f"multi.neighbor_trust must be a number in [0, 1], got {raw!r}")
    return beta


def trusted_graph(cfg: dict):
    """UAV 가 실제로 쓰는 (adjacency, pinning, beta).  multi_config 의 그래프에 multi.neighbor_trust 를 적용한다.

    beta = 1 이면 그래프를 그대로 돌려준다.  1 보다 작으면 각 이웃 가중치의 (1 - beta) 몫을 그 이웃의 설 자리,
    즉 리더 쪽으로 옮긴다 (controllers.containment.trust_weights).
    """
    A, G = multi_config(cfg)[:2]
    beta = neighbor_trust(cfg)
    if beta < 1.0:
        from controllers.containment import trust_weights
        Ab, Gb = (np.asarray(x, dtype=float) for x in trust_weights(A, G, beta))
        if Ab.shape != A.shape or Gb.shape != G.shape:
            raise TypeError(f"trust_weights must return (A_beta {A.shape}, G_beta {G.shape}), got {Ab.shape} and {Gb.shape}")
        A, G = Ab, Gb
    return A, G, beta


def hull_distance(p, lead) -> np.ndarray:
    """시각마다 p (T, 3) 에서 리더 lead (T, F, 3) 의 convex hull 까지 거리 [m].  작은 F 에서 정확하다: hull 은 리더의
    affinely independent 부분집합이 만드는 simplex 들의 합집합이므로 (Caratheodory), 투영점의 barycentric 가중치가
    모두 음이 아닌 부분집합 가운데 가장 작은 거리가 답이다."""
    p = np.asarray(p, dtype=float)
    lead = np.asarray(lead, dtype=float)
    T, F = lead.shape[0], lead.shape[1]
    best = np.full(T, np.inf)
    for m in range(1, min(F, 4) + 1):
        for S in itertools.combinations(range(F), m):
            base = lead[:, S[0]]
            if m == 1:
                best = np.minimum(best, np.linalg.norm(p - base, axis=1))
                continue
            D = lead[:, S[1:]] - base[:, None, :]                       # (T, m-1, 3)
            gram = D @ np.swapaxes(D, 1, 2)                             # (T, m-1, m-1)
            det = np.linalg.det(gram)
            scale = np.maximum(np.trace(gram, axis1=1, axis2=2) / (m - 1), 1e-12) ** (m - 1)
            ok = det > 1e-9 * scale                                     # 이 시각에 affinely independent
            if not ok.any():
                continue
            rhs = (D @ (p - base)[:, :, None])[:, :, 0]                 # (T, m-1)
            mu = np.zeros((T, m - 1))
            mu[ok] = np.linalg.solve(gram[ok], rhs[ok][:, :, None])[:, :, 0]
            lam0 = 1.0 - mu.sum(axis=1)
            inside = ok & (lam0 >= -1e-9) & np.all(mu >= -1e-9, axis=1)
            proj = base + (mu[:, :, None] * D).sum(axis=1)
            d = np.linalg.norm(p - proj, axis=1)
            best = np.where(inside, np.minimum(best, d), best)
    return best


def run_multi(cfg: dict, out_dir: str = "results/containment/run", duration: float | None = None,
              seed: int | None = None) -> MultiResult:
    from controllers.containment import ContainmentReference

    rates = validate_rates(cfg)
    cfg = apply_sensor_noise(cfg)
    _, _, offsets, start_p, home, yaw0 = multi_config(cfg)
    A, G, beta = trusted_graph(cfg)
    N, F = G.shape
    m = cfg["multi"]
    cref = ContainmentReference(A, G)
    veh = vehicle_params(cfg["vehicle"], cfg.get("sources", {}).get("vehicle"))
    vp = plant_vehicle_params(cfg)
    sim = cfg.get("sim", {})
    seed = int(sim.get("seed", 0) if seed is None else seed)
    plant_hz = int(sim.get("plant_hz", 1000))
    att_hz, pos_hz = rates["att_hz"], rates["pos_hz"]
    if plant_hz % att_hz != 0 or 1_000_000 % plant_hz != 0:
        raise ValueError(f"plant_hz={plant_hz} must be a multiple of attitude.rate_hz={att_hz} (integer us step)")
    n_att = plant_hz // att_hz
    us_step = 1_000_000 // plant_hz
    dt_p = 1.0 / plant_hz
    wiring = cfg["wiring"]
    neighbor_ff = m.get("neighbor_ff", "reference")
    neighbor_ff = {True: "reference", False: "none"}.get(neighbor_ff, neighbor_ff)   # YAML boolean 도 받는다
    if neighbor_ff not in NEIGHBOR_FF:
        raise ValueError(f"multi.neighbor_ff must be one of {NEIGHBOR_FF}, got {neighbor_ff!r}")
    attacked = attacked_set(m.get("attack_uavs", "all"), N) if cfg["attack"].get("enabled") else []
    acc_max = float(cfg["position"]["limits"]["acc_max"])
    phases = m.get("attack_phase_deg")              # sine attack 의 UAV 별 위상 [deg] (None 이면 모두 같은 신호)
    if phases is not None and len(phases) != N:
        raise ValueError(f"multi.attack_phase_deg must list one angle per UAV ({N}), got {phases!r}")

    traj = make_trajectory(cfg["trajectory"])
    traj.start(home, yaw0)
    if duration is None:
        duration = sim.get("duration")
        td = traj.duration()
        if duration is None or (np.isfinite(td) and td < duration):
            duration = td if np.isfinite(td) else 60.0
    duration = float(duration)
    n_steps = int(round(duration * plant_hz))
    diverge_m = float(sim.get("diverge_m", 50.0))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_for_dump({k: v for k, v in cfg.items() if k != "sources"}), f, sort_keys=False)

    plants, pipes, injectors, logs, atts = [], [], [], [], []
    for i in range(N):
        cfg_i = dict(cfg, attack=dict(copy.deepcopy(cfg["attack"]), enabled=i in attacked))
        if phases is not None:
            cfg_i["attack"]["sine"] = dict(cfg_i["attack"].get("sine") or {}, phase0=float(np.radians(float(phases[i]))))
        pos_ctrl, att_ctrl = make_controllers(cfg_i, veh)
        plant = QuadPlant(vp, sim, seed + i)
        plant.reset(start_p[i], yaw0)
        inj = AttackInjector(cfg_i["attack"], pos_ctrl, seed + i)
        pipe = ControlPipeline(cfg_i, veh, pos_ctrl, att_ctrl, inj, seed + i)
        st = plant.measure(0.0)
        st.t_att_us = 0
        pipe.reset(st)
        meta = {"mode": "numpy-multi", "uav": i + 1, "n_uav": N, "profile": cfg.get("name"), "controller": cfg["controller"],
                "att_controller": getattr(att_ctrl, "name", "?"), "wiring": wiring, "pos_hz": pos_hz, "att_hz": att_hz,
                "plant_hz": plant_hz, "trajectory": cfg["trajectory"]["pattern"], "seed": seed + i,
                "attack": (cfg["attack"]["profile"] + "@" + cfg["attack"]["site"]) if i in attacked else "off",
                "neighbor_ff": neighbor_ff, "neighbor_trust": beta}
        d = os.path.join(out_dir, f"uav{i + 1}")
        os.makedirs(d, exist_ok=True)
        logs.append(FlightLog(os.path.join(d, "run.csv"), meta, keep_arrays=True))
        plants.append(plant); pipes.append(pipe); injectors.append(inj); atts.append(att_ctrl)

    cmds = [ActuatorInput(kind="tq", tau_n=np.zeros(3), thr_n=veh.hover_thrust) for _ in range(N)]
    a_bc = np.zeros((N, 3))                         # 각 UAV 가 직전 position step 에 보낸 가속도
    rec = {k: [] for k in ("t", "p", "v", "r", "rv", "ra", "lead", "w", "on", "ufb", "dhat", "cw", "acmd")}
    states = [None] * N
    diverged, reason = False, ""
    tick = 0
    for k in range(n_steps):
        t = k * dt_p
        if k % n_att == 0:
            for i in range(N):
                states[i] = plants[i].measure(t)
                states[i].t_att_us = k * us_step
            P = np.array([s.p for s in states])
            V = np.array([s.v for s in states])
            lr = traj.ref(t)
            LP, LV, LA = lr.p + offsets, np.tile(lr.v, (F, 1)), np.tile(lr.a, (F, 1))
            refs = [cref.ref(i, t, P, V, a_bc, LP, LV, LA, yaw0) for i in range(N)]
            a_new = a_bc.copy()
            row_w, row_on, row_u, row_x = np.zeros((N, 3)), np.zeros(N, bool), np.zeros((N, 3)), np.zeros((3, N, 3))
            truth = np.array([pl.truth()["p"] for pl in plants])
            for i in range(N):
                ref = refs[i]
                if not isinstance(ref, Ref):
                    raise TypeError(f"ContainmentReference.ref must return common.types.Ref, got {type(ref).__name__}")
                try:
                    out = pipes[i].tick(states[i], ref, ours=True, t_traj=t)
                except FloatingPointError as e:
                    diverged, reason = True, f"UAV {i + 1}: non-finite command: {e}"
                    break
                cmds[i] = _actuator_input(wiring, out, ref)
                if out.pos_step:
                    if neighbor_ff == "reference":
                        a_new[i] = np.asarray(ref.a, float)
                    elif neighbor_ff == "command":
                        a = np.asarray(out.acmd.a_cmd, float) - np.asarray(out.acmd.info.get("a_drag", np.zeros(3)), float)
                        n_a = float(np.linalg.norm(a))
                        a_new[i] = a if n_a <= acc_max else a * (acc_max / n_a)
                    if i in attacked:
                        logs[i].attack_row(t, out.atk.w, out.atk.on)
                row_w[i], row_on[i], row_u[i] = out.atk.w, out.atk.on, out.acmd.u_fb
                info = out.acmd.info        # 제어기 부가 정보: DOB 추정값, critic 가중치 (없으면 0)
                row_x[:, i] = info.get("d_hat", np.zeros(3)), info.get("W", np.zeros(3)), out.acmd.a_cmd
                logs[i].row(row_from_tick(out, states[i], ref, wiring, "TRACK", t, t, tick, gt_p=truth[i],
                                          att_ctrl=atts[i]))
                if not np.all(np.isfinite(truth[i])) or not np.all(np.isfinite(out.tq.tau_norm)):
                    diverged, reason = True, f"UAV {i + 1}: non-finite state/command"
                    break
                if float(np.linalg.norm(truth[i] - ref.p)) > diverge_m:
                    diverged, reason = True, f"UAV {i + 1}: |p - r| > {diverge_m} m"
                    break
            if diverged:
                break
            a_bc = a_new
            rec["t"].append(t); rec["p"].append(truth); rec["v"].append(V)
            rec["r"].append(np.array([r.p for r in refs])); rec["rv"].append(np.array([r.v for r in refs]))
            rec["ra"].append(np.array([r.a for r in refs])); rec["lead"].append(LP)
            rec["w"].append(row_w); rec["on"].append(row_on); rec["ufb"].append(row_u)
            rec["dhat"].append(row_x[0]); rec["cw"].append(row_x[1]); rec["acmd"].append(row_x[2])
            tick += 1
        for i in range(N):
            plants[i].step(dt_p, cmds[i], injectors[i].ext_accel(t, states[i]))

    arr = {k: np.asarray(v, dtype=float) for k, v in rec.items()}
    settle = float(sim.get("settle_s", 0.0))
    per_uav = []
    for i in range(N):
        a_i = logs[i].to_arrays()
        d = os.path.join(out_dir, f"uav{i + 1}")
        logs[i].close(os.path.join(d, "run.npz"))
        extra = {"diverged": diverged, "diverge_reason": reason, "uav": i + 1, "pos_hz": pos_hz, "att_hz": att_hz,
                 "controller": cfg["controller"], "att_controller": getattr(atts[i], "name", "?"), "wiring": wiring,
                 "attacked": i in attacked}
        mi = summarize(a_i, settle, extra) if a_i else {"diverged": True, **extra}
        with open(os.path.join(d, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(mi, f, indent=2, default=float)
        per_uav.append(mi)
    metrics = containment_metrics(arr, cref.W, settle) if len(arr["t"]) else {}
    metrics.update({"diverged": diverged, "diverge_reason": reason, "n_uav": N, "n_leader": F, "pos_hz": pos_hz,
                    "att_hz": att_hz, "controller": cfg["controller"],
                    "att_controller": getattr(atts[0], "name", "?"), "wiring": wiring, "neighbor_ff": neighbor_ff,
                    "neighbor_trust": beta, "attacked_uavs": [i + 1 for i in attacked], "trajectory": cfg["trajectory"]["pattern"],
                    "attack": (cfg["attack"]["profile"] + "@" + cfg["attack"]["site"]) if attacked else "off",
                    "c": [float(x) for x in cref.c], "settle_s": settle, "duration": duration,
                    "rms_pos_m": [mi.get("rms_pos_m") for mi in per_uav],
                    "rms_att_deg": [mi.get("rms_att_deg") for mi in per_uav]})
    npz_path = os.path.join(out_dir, "multi.npz")
    np.savez_compressed(npz_path, W=cref.W, c=cref.c, offsets=offsets, start_p=start_p, **arr)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)
    return MultiResult(out_dir=out_dir, npz_path=npz_path, metrics=metrics)


def containment_metrics(arr: dict, W, settle: float) -> dict:
    """multi.npz 배열 (참값 위치) 로 containment 지표를 구한다.  이름에 따로 없으면 t >= settle 구간."""
    t, p, r, lead = arr["t"], arr["p"], arr["r"], arr["lead"]
    T, N = p.shape[0], p.shape[1]
    k = t >= settle
    if not k.any():
        k = np.ones(T, bool)
    eps = np.linalg.norm(p - r, axis=2)                                  # (T, N) |p_i - r_i|
    place = np.linalg.norm(p - np.einsum("nf,tfk->tnk", np.asarray(W, float), lead), axis=2)   # 설 자리 W x0 까지
    hull = np.stack([hull_distance(p[:, i], lead) for i in range(N)], axis=1)
    pairs = list(itertools.combinations(range(N), 2))
    sep = np.stack([np.linalg.norm(p[:, i] - p[:, j], axis=1) for i, j in pairs], axis=1) if pairs else np.zeros((T, 0))
    out = {"eps_rms_m": [float(np.sqrt(np.mean(eps[k, i] ** 2))) for i in range(N)],
           "eps_max_m": [float(eps[k, i].max()) for i in range(N)],
           "place_rms_m": [float(np.sqrt(np.mean(place[k, i] ** 2))) for i in range(N)],
           "hull_rms_m": [float(np.sqrt(np.mean(hull[k, i] ** 2))) for i in range(N)],
           "hull_max_m": [float(hull[k, i].max()) for i in range(N)],
           "eps_rms_all_m": float(np.sqrt(np.mean(eps[k] ** 2))), "place_rms_all_m": float(np.sqrt(np.mean(place[k] ** 2))),
           "hull_max_all_m": float(hull[k].max())}
    if pairs:
        j = int(np.argmin(sep.min(axis=0)))
        out.update({"min_spacing_m": float(sep.min()), "min_spacing_pair": [pairs[j][0] + 1, pairs[j][1] + 1],
                    "min_spacing_t": float(t[int(np.argmin(sep[:, j]))]),
                    "min_spacing_settled_m": float(sep[k].min())})
    tol = 0.10                                                           # m, 설 자리 10 cm 안이면 도착으로 본다
    late = place.max(axis=1) > tol
    out["t_arrive_s"] = float(t[np.nonzero(late)[0][-1] + 1]) if late.any() and not late[-1] else (0.0 if not late.any() else None)
    return out
