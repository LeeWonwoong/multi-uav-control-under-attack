"""numpy 다중 주기 폐루프 runner.  ROS 없이 동작한다.

plant step (1/plant_hz) 위의 정수 스케줄러: plant_hz/attitude.rate_hz step 마다 attitude tick 이 돌고, position step 은
flight.scheduler.LoopScheduler 가 고른 attitude tick 안에서 돈다 (pos_hz 50 이면 2 tick 마다, 100 이면 매 tick).
순서는 position 먼저, 그다음 attitude (노드와 같은 순서, docs/TOPICS.md §2).  명령은 tick 사이에 ZOH 로 유지하고
plant 는 plant_hz 로 RK4 적분한다.  runner 는 자체 attitude 시계로 돌고 (노드 att_trigger 'timer' 와 같음),
plant 센서 모델은 센서 주기로 샘플을 유지한다.

wiring 별 ActuatorInput:
    C   'tq'  (PX4 allocator 모사)
    D   'mot' (자체 mixer 의 u_i: f_i 에서 thrust curve, Normalizer.own_motor_command)
    A   'acc' (PX4 PositionControl/attitude/rate 모사)
    att 'att' (자체 Theta_d 와 thrust, PX4 attitude/rate 모사. att_controller px4 면 자체 자세 루프는 꺼진다)
    px4 'pos'
sim.ladder: node.procedure.tq_start_time 까지 'att', 그 뒤 C/D.  유한하지 않은 명령 (pipeline 의 FloatingPointError) 은
발산처럼 런을 멈춘다 (metrics diverge_reason).
out_dir 출력: run.csv (+ run_attack.csv), run.npz, metrics.json, config_resolved.yaml.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import yaml

from attack.injector import AttackInjector
from common.frames import euler_to_quat
from common.logging import FlightLog
from common.params import apply_sensor_noise, plant_vehicle_params, resolved_for_dump, validate_rates, vehicle_params
from controllers.base import make_controllers
from flight.pipeline import ControlPipeline, row_from_tick
from plant.quad import ActuatorInput, QuadPlant
from reference import make_trajectory

from .metrics import summarize


@dataclass
class RunResult:
    out_dir: str
    npz_path: str
    csv_path: str
    metrics: dict


def _actuator_input(mode: str, out, ref) -> ActuatorInput:
    go, tq = out.go, out.tq
    if mode == "C":
        return ActuatorInput(kind="tq", tau_n=tq.tau_norm.copy(), thr_n=tq.thr_norm)
    if mode == "D":
        return ActuatorInput(kind="mot", u_motor=tq.u_motor_pred.copy())
    if mode == "A":
        return ActuatorInput(kind="acc", acc_sp=go.a_lim.copy(), yaw_sp=go.yaw)
    if mode == "att":
        return ActuatorInput(kind="att", q_d=euler_to_quat(go.theta_d), thr_att=go.thr)
    if mode == "px4":
        return ActuatorInput(kind="pos", p_sp=ref.p.copy(), v_sp=ref.v.copy(), a_ff=ref.a.copy(), yaw_sp=ref.yaw)
    raise ValueError(f"unknown wiring {mode!r}")


def run(cfg: dict, pos_ctrl=None, att_ctrl=None, out_dir: str = "results/numpy/run", duration: float | None = None,
        seed: int | None = None) -> RunResult:
    rates = validate_rates(cfg)
    cfg = apply_sensor_noise(cfg)          # sim.sensor_noise 프로필을 plant_vehicle.sensor 에 넣는다 (config/sensor_noise.yaml)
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
    if pos_ctrl is None or att_ctrl is None:
        p_, a_ = make_controllers(cfg, veh)
        pos_ctrl = pos_ctrl or p_
        att_ctrl = att_ctrl or a_
    traj = make_trajectory(cfg["trajectory"])
    p0 = np.asarray(sim.get("start_p", [0.0, 0.0, -5.0]), dtype=float)
    yaw0 = float(sim.get("start_yaw", 0.0))
    plant = QuadPlant(vp, sim, seed)
    plant.reset(p0, yaw0)
    traj.start(p0, yaw0)
    injector = AttackInjector(cfg["attack"], pos_ctrl, seed)
    pipe = ControlPipeline(cfg, veh, pos_ctrl, att_ctrl, injector, seed)
    st = plant.measure(0.0)
    st.t_att_us = 0
    pipe.reset(st)
    wiring = cfg["wiring"]
    ladder = bool(sim.get("ladder", False)) and wiring in ("C", "D")
    tq_start = float(cfg["node"]["procedure"]["tq_start_time"])
    if duration is None:
        duration = sim.get("duration")
        td = traj.duration()
        if duration is None or (np.isfinite(td) and td < duration):
            duration = td if np.isfinite(td) else 60.0
    duration = float(duration)
    n_steps = int(round(duration * plant_hz))
    diverge_m = float(sim.get("diverge_m", 50.0))
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "run.csv")
    npz_path = os.path.join(out_dir, "run.npz")
    meta = {"mode": "numpy", "profile": cfg.get("name"), "target": cfg.get("target"), "controller": cfg["controller"],
            "att_controller": getattr(att_ctrl, "name", "?"), "wiring": wiring, "pos_hz": pos_hz, "att_hz": att_hz, "plant_hz": plant_hz, "hold_ticks": rates["hold_ticks"],
            "generator": pipe.cf["generator"], "input_hold": pipe.cf["input_hold"], "frame": att_ctrl.output_frame,
            "attack": (cfg["attack"]["profile"] + "@" + cfg["attack"]["site"]) if cfg["attack"].get("enabled") else "off",
            "trajectory": cfg["trajectory"]["pattern"], "seed": seed,
            "sensor_noise": f"{sim.get('sensor_noise') or 'vehicle-yaml'}x{float(sim.get('sensor_noise_scale', 1.0)):g}",
            "motor_pred": "own_mixer" if wiring == "D" else "px4_alloc"}
    log = FlightLog(csv_path, meta, keep_arrays=True)
    with open(os.path.join(out_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_for_dump({k: v for k, v in cfg.items() if k != "sources"}), f, sort_keys=False)

    cmd = ActuatorInput(kind="tq", tau_n=np.zeros(3), thr_n=veh.hover_thrust)
    mode_prev = None
    diverged, reason = False, ""
    tick = 0
    for k in range(n_steps):
        t = k * dt_p
        if k % n_att == 0:
            st = plant.measure(t)
            st.t_att_us = k * us_step
            mode = "att" if (ladder and t < tq_start) else wiring
            if ladder and mode_prev == "att" and mode != "att":
                pipe.handover(st)
            mode_prev = mode
            ref = traj.ref(t)
            try:
                out = pipe.tick(st, ref, ours=True, t_traj=t)
            except FloatingPointError as e:        # 제어기 · 역산 입력이 유한하지 않으면 발산처럼 멈춘다
                diverged, reason = True, f"non-finite command: {e}"
                break
            cmd = _actuator_input(mode, out, ref)
            if out.pos_step and cfg["attack"].get("enabled"):
                log.attack_row(t, out.atk.w, out.atk.on)
            tr = plant.truth()
            log.row(row_from_tick(out, st, ref, mode, "TRACK", t, t, tick, gt_p=tr["p"], att_ctrl=att_ctrl))
            tick += 1
            if not np.all(np.isfinite(tr["p"])) or not np.all(np.isfinite(out.tq.tau_norm)):
                diverged, reason = True, "non-finite state/command"
                break
            if float(np.linalg.norm(tr["p"] - ref.p)) > diverge_m:
                diverged, reason = True, f"|p - p_ref| > {diverge_m} m"
                break
        plant.step(dt_p, cmd, injector.ext_accel(t, st))
    arrays = log.to_arrays()
    log.close(npz_path)
    extra = {"diverged": diverged, "diverge_reason": reason, "pos_hz": pos_hz, "att_hz": att_hz,
             "controller": cfg["controller"], "att_controller": meta["att_controller"], "wiring": wiring, "frame": att_ctrl.output_frame,
             "trajectory": cfg["trajectory"]["pattern"],
             "attack": meta["attack"], "sensor_noise": meta["sensor_noise"], "sched_n_pos": pipe.sched.n_pos,
             "sched_n_att": pipe.sched.n_att}
    metrics = summarize(arrays, float(sim.get("settle_s", 0.0)), extra) if arrays else {"diverged": True, **extra}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)
    return RunResult(out_dir=out_dir, npz_path=npz_path, csv_path=csv_path, metrics=metrics)
