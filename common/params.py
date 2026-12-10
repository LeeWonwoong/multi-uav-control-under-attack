"""YAML 읽기, profile 조합, vehicle 파라미터 (ROS 없음, numpy + pyyaml 만).

vehicle leaf 형식은 {value: <v>, unit: <str>, src: <str>} 이다. flatten_sources() 가 이를 값과 {dotted.key: src}
표로 나눈다. profile (config/profiles/*.yaml) 은 다른 파일을 include 하고 점 표기 키를 덮어쓸 수 있다.
CLI 는 --set key=value 로 더 덮어쓴다 (value 는 YAML 로 해석).
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

import numpy as np
import yaml

LEAF_KEYS = {"value", "unit", "src", "note"}
VEHICLE_META_KEYS = ("name", "target", "description")


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return {} if d is None else d


def is_leaf(d) -> bool:
    return isinstance(d, dict) and "value" in d and set(d.keys()) <= LEAF_KEYS


def flatten_sources(d, prefix: str = ""):
    """{value, unit, src} leaf 를 값으로 푼다. (values, sources{dotted: src}) 를 돌려준다."""
    sources = {}

    def rec(x, pre):
        if is_leaf(x):
            if "src" in x:
                sources[pre] = x["src"]
            return copy.deepcopy(x["value"])
        if isinstance(x, dict):
            return {k: rec(v, f"{pre}.{k}" if pre else str(k)) for k, v in x.items()}
        return copy.deepcopy(x)

    return rec(d, prefix), sources


def iter_leaves(d, prefix: str = ""):
    """풀지 않은 YAML 트리의 leaf 마다 (dotted_key, node) 를 낸다. {value,..} dict 하나가 leaf 하나다."""
    if is_leaf(d) or not isinstance(d, dict):
        yield prefix, d
        return
    for k, v in d.items():
        yield from iter_leaves(v, f"{prefix}.{k}" if prefix else str(k))


def get_dotted(cfg: dict, key: str, default=None):
    cur = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_dotted(cfg: dict, key: str, value) -> None:
    parts = key.split(".")
    cur = cfg
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def apply_set(cfg: dict, expr: str) -> None:
    """덮어쓰기 'a.b.c=yaml_value' 하나를 제자리에서 적용한다."""
    if "=" not in expr:
        raise ValueError(f"--set expects key=value, got {expr!r}")
    key, val = expr.split("=", 1)
    set_dotted(cfg, key.strip(), yaml.safe_load(val))


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class VehicleParams:
    """제어기와 normalizer 가 아는 기체 정보 (참고 구현의 VehicleParams + YAML 블록)."""
    name: str
    target: str
    mass: float
    g: float
    inertia: np.ndarray
    hover_thrust: float
    C_F: float | None = None
    G: np.ndarray | None = None
    norm: dict = field(default_factory=dict)
    plant: dict = field(default_factory=dict)
    sensor: dict = field(default_factory=dict)
    px4_params: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)

    @property
    def I(self):
        return np.diag(np.asarray(self.inertia, dtype=float))


def vehicle_params(cfg_vehicle: dict, sources: dict | None = None) -> VehicleParams:
    """풀린 vehicle dict (또는 {value,src} leaf 가 남은 원본) 를 VehicleParams 로."""
    v = cfg_vehicle
    if any(is_leaf(x) for x in v.values() if isinstance(x, dict)):
        v, src = flatten_sources(v)
        sources = {**src, **(sources or {})}
    G = v.get("G")
    return VehicleParams(
        name=str(v.get("name", "")), target=str(v.get("target", "")),
        mass=float(v["mass"]), g=float(v["g"]), inertia=np.asarray(v["inertia"], dtype=float),
        hover_thrust=float(v["hover_thrust"]),
        C_F=None if v.get("C_F") is None else float(v["C_F"]),
        G=None if G is None else np.asarray(G, dtype=float),
        norm=copy.deepcopy(v.get("normalization", {})), plant=copy.deepcopy(v.get("plant", {})),
        sensor=copy.deepcopy(v.get("sensor", {})), px4_params=copy.deepcopy(v.get("px4_params", {})),
        sources=dict(sources or {}))


def plant_vehicle_params(cfg: dict) -> VehicleParams:
    """numpy plant 가 쓰는 기체 (sim.plant_vehicle). 없으면 제어기 기체."""
    return vehicle_params(cfg.get("plant_vehicle") or cfg["vehicle"],
                          cfg.get("sources", {}).get("plant_vehicle"))


# ---------------------------------------------------------------------------- rates
def validate_rates(cfg: dict) -> dict:
    """position 주기는 position.allowed_rates_hz 중 하나이고 attitude.rate_hz 를 나누어떨어지게 해야 한다.
    {'att_hz', 'pos_hz', 'hold_ticks', 'dt_att', 'dt_pos'} 를 돌려주고, 아니면 ValueError."""
    att = cfg["attitude"]["rate_hz"]
    pos = cfg["position"]["rate_hz"]
    allowed = cfg["position"].get("allowed_rates_hz", [pos])
    if not isinstance(pos, (int, float)) or isinstance(pos, bool) or float(pos) != int(pos):
        raise ValueError(f"position.rate_hz must be an integer Hz, got {pos!r}")
    if not isinstance(att, (int, float)) or float(att) != int(att) or int(att) <= 0:
        raise ValueError(f"attitude.rate_hz must be a positive integer Hz, got {att!r}")
    att, pos = int(att), int(pos)
    if pos not in [int(a) for a in allowed]:
        raise ValueError(f"position.rate_hz={pos} not in allowed_rates_hz {allowed}")
    if pos <= 0 or att % pos != 0:
        raise ValueError(f"position.rate_hz={pos} must divide attitude.rate_hz={att} exactly")
    return {"att_hz": att, "pos_hz": pos, "hold_ticks": att // pos, "dt_att": 1.0 / att, "dt_pos": 1.0 / pos}


def _dotted_keys(d: dict, prefix: str = ""):
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            yield from _dotted_keys(v, key)
        else:
            yield key


def effective_cmd_filter(cfg: dict) -> dict:
    """rate preset 을 기본값으로 깔고 그 위에 최상위 키를 덮은 cmd_filter.

    rate_presets[<pos_hz>] 가 주기에 따라 다른 키 (input_hold, td.h0) 를 준다. cmd_filter 최상위에도 쓴 키
    (YAML 수정이나 --set cmd_filter.td.h0=[...]) 는 두 주기 모두에서 이긴다. use_rate_preset: false 면 preset 을
    쓰지 않는다. '_from_preset' 은 preset 에서 온 키 목록이다 (main.py 가 출력한다).
    input_hold (generator td 면 td.h0 도) 가 어디에도 없으면 ValueError."""
    raw = copy.deepcopy(cfg["cmd_filter"])
    pos = int(cfg["position"]["rate_hz"])
    presets = raw.pop("rate_presets", {}) or {}
    pre = (presets.get(pos, presets.get(str(pos))) or {}) if raw.get("use_rate_preset", True) else {}
    cf = deep_merge(pre, raw)
    cf["_pos_hz"] = pos
    cf["_from_preset"] = [k for k in _dotted_keys(pre) if get_dotted(raw, k) is None]
    missing = [k for k in ("input_hold",) if k not in cf]
    if cf.get("generator", "td") == "td" and "h0" not in (cf.get("td") or {}):
        missing.append("td.h0")
    if missing:
        raise ValueError(f"cmd_filter: {missing} not set for position {pos} Hz: add them to cmd_filter.rate_presets"
                         f"[{pos}] or to the top level of cmd_filter (use_rate_preset={raw.get('use_rate_preset', True)})")
    return cf


def td_ff_budget(cfg: dict, veh_inertia=None) -> dict:
    """미분 generator 의 feed-forward 토크 예산 (docs/CMD_FILTER.md §4 규칙 3).
        ratio_i = J(0)_ii * acc_limit_i / (ff_budget_frac * attitude.limits.tau_body_max_i)   (J(0) = I, hover)
    acc_limit 은 td.r (td) 또는 cf.acc_lim (cf). ratio <= 1 이면 feed-forward 만으로는 actuation 사슬의 토크 clip 의
    ff_budget_frac 을 넘지 못한다. 한계가 없는 generator 면 {}."""
    cf = effective_cmd_filter(cfg)
    gen = cf.get("generator", "td")
    if gen == "td":
        lim = cf["td"]["r"]
    elif gen == "cf":
        lim = cf["cf"]["acc_lim"]
    else:
        return {}
    frac = float((cf.get("td") or {}).get("ff_budget_frac", 0.5))
    J = np.asarray(cfg["vehicle"]["inertia"] if veh_inertia is None else veh_inertia, dtype=float)
    tau = np.asarray(cfg["attitude"]["limits"]["tau_body_max"], dtype=float)
    lim = np.broadcast_to(np.asarray(lim, dtype=float), (3,))
    ratio = J * lim / (frac * tau)
    return {"generator": gen, "acc_limit": lim.tolist(), "frac": frac, "J_times_limit": (J * lim).tolist(),
            "budget": (frac * tau).tolist(), "ratio": ratio.tolist(), "ok": bool(np.all(ratio <= 1.0 + 1e-12)),
            "r_max": (frac * tau / J).tolist()}


# ---------------------------------------------------------------------------- profiles
INCLUDE_KEYS = ("vehicle", "position", "attitude", "cmd_filter", "attack", "trajectory", "node", "sitl_env")


def load_profile(path: str, overrides=()) -> dict:
    """profile 을 조합한다. include (profile 파일 기준 상대 경로), profile 'overrides', CLI 덮어쓰기 순서로 적용한다.

    결과 키: name, target, wiring, controller, att_controller, field_c_allowed, vehicle (풀린 값), position, attitude,
    cmd_filter, attack, trajectory, node, [sitl_env], sim, plant_vehicle (풀린 값, numpy 전용), sources, _meta.
    """
    path = os.path.abspath(path)
    prof = load_yaml(path)
    base = os.path.dirname(path)
    cfg = {"name": prof.get("name", os.path.splitext(os.path.basename(path))[0]),
           "target": prof.get("target"), "wiring": prof.get("wiring", "C"),
           "controller": prof.get("controller", "baseline_pd"),
           "att_controller": prof.get("att_controller"),   # None 이면 controller 를 따른다 (controllers/base.py)
           "field_c_allowed": bool(prof.get("field_c_allowed", False)),
           "ros": copy.deepcopy(prof.get("ros") or {}),     # SITL: {domain_id, localhost_only} (main.py 가 검사)
           "sources": {}, "_meta": {"profile": path, "includes": {}}}
    for key, rel in (prof.get("include") or {}).items():
        p = os.path.normpath(os.path.join(base, rel))
        raw = load_yaml(p)
        vals, src = flatten_sources(raw)
        cfg[key] = vals
        if src:
            cfg["sources"][key] = src
        cfg["_meta"]["includes"][key] = p
    sim = copy.deepcopy(prof.get("sim") or {})
    if sim.get("plant_vehicle"):
        p = os.path.normpath(os.path.join(base, sim["plant_vehicle"]))
        vals, src = flatten_sources(load_yaml(p))
        cfg["plant_vehicle"] = vals
        cfg["sources"]["plant_vehicle"] = src
        cfg["_meta"]["includes"]["plant_vehicle"] = p
    cfg["sim"] = sim
    for k, v in (prof.get("overrides") or {}).items():
        set_dotted(cfg, k, v)
    for expr in overrides or ():
        apply_set(cfg, expr)
    for k in ("position", "attitude"):
        if k not in cfg:
            raise ValueError(f"profile {path} does not include '{k}'")
    validate_rates(cfg)
    return cfg


SENSOR_NOISE_YAML = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config",
                                 "sensor_noise.yaml")
SENSOR_NOISE_PROFILES = ("off", "pegasus", "real")
_SCALED_SUFFIXES = ("_sigma", "_density", "_random_walk")


def _scale_noise(d: dict, scale: float) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _scale_noise(v, scale)
        elif k.endswith(_SCALED_SUFFIXES) or k == "noise_pa":
            out[k] = (np.asarray(v, dtype=float) * scale).tolist() if isinstance(v, (list, tuple)) else float(v) * scale
        else:
            out[k] = copy.deepcopy(v)
    return out


def sensor_noise_profile(name: str, part: str, scale: float = 1.0, path: str | None = None) -> dict:
    """config/sensor_noise.yaml 의 profile `name` 에서 part 'numpy' (plant_vehicle.sensor 키) 또는 'sitl' (Pegasus raw
    센서) 를 꺼내 *_sigma / *_density / *_random_walk / noise_pa 에 모두 `scale` 을 곱한다. 시정수, 주기, 지연은
    그대로다. scale 0 은 잡음 없음, 1 은 실기 수준, 2-3 은 가혹 조건."""
    scale = float(scale)
    if not (scale >= 0.0 and np.isfinite(scale)):
        raise ValueError(f"sensor-noise scale must be a finite number >= 0, got {scale}")
    vals, _ = flatten_sources(load_yaml(path or SENSOR_NOISE_YAML))
    profs = vals.get("profiles") or {}
    if name not in profs:
        raise ValueError(f"unknown sensor-noise profile {name!r} (one of {sorted(profs)})")
    if part not in profs[name]:
        raise ValueError(f"sensor-noise profile {name!r} has no {part!r} part")
    return _scale_noise(profs[name][part], scale)


def sensor_noise_default_scale(name: str, path: str | None = None) -> float:
    """scale 을 주지 않았을 때 쓰는 값. profile 의 default_scale (config/sensor_noise.yaml), 없으면 1.0.
    'real' 의 기본은 0.5 다."""
    vals, _ = flatten_sources(load_yaml(path or SENSOR_NOISE_YAML))
    prof = (vals.get("profiles") or {}).get(name) or {}
    return float(prof.get("default_scale", 1.0))


def apply_sensor_noise(cfg: dict) -> dict:
    """numpy run 용. plant_vehicle.sensor 블록에 profile cfg['sim']['sensor_noise'] (sim.sensor_noise_scale 배) 를
    넣은 cfg 사본을 돌려준다. profile 이 없거나 이미 적용했으면 cfg 그대로다. main.py 는 이것을 먼저 적용하고
    plant_vehicle.sensor.* --set 을 다시 적용하므로 명시한 --set 이 이긴다."""
    sim = cfg.get("sim") or {}
    name = sim.get("sensor_noise")
    if not name or sim.get("sensor_noise_applied"):
        return cfg
    scale = sim.get("sensor_noise_scale")
    if scale is None:                                  # scale 을 안 주면 profile 기본값 ('real' 은 0.5)
        scale = sensor_noise_default_scale(str(name))
    prof = sensor_noise_profile(str(name), "numpy", scale)
    out = dict(cfg)
    out["plant_vehicle"] = copy.deepcopy(cfg["plant_vehicle"])
    out["plant_vehicle"].setdefault("sensor", {}).update(prof)
    out["sim"] = dict(sim, sensor_noise_applied=True, sensor_noise_scale=float(scale))
    return out


def resolved_for_dump(cfg: dict) -> dict:
    """yaml.safe_dump 에 넣을 수 있는 순수 python 사본 (numpy 배열은 list 로)."""
    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    return conv(cfg)
