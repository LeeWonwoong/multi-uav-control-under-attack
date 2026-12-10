"""position controller 마다 그 제어기에 대한 최악 attack 을 구한다.

설계 모델 e+ = A e + B (u + w) (matched attack, B_w = B) 위의 고정 선형 되먹임 u = -K e 에 대해 attacker 는
H-inf 설계와 같은 game cost 를 최대화한다.

    J = sum_k ( e'Qe + u'Ru - gamma^2 w'Tw ),    u = -K e 고정

최대화하는 쪽의 Riccati 식 하나가 된다.

    X   = Q_K + Acl' X Acl + Acl' X B (gamma^2 T - B'XB)^-1 B'X Acl,    Acl = A - B K,   Q_K = Q_e + K'RK
    w*  = L_K e,    L_K = (gamma^2 T - B'XB)^-1 B'X Acl

제어기 설계 cost 에 w 항이 없어도 된다. w 와 gamma 는 시험 규칙이고 모든 제어기에 똑같이 쓴다.
gamma 가 T^1/2 w 에서 z = [Q^1/2 e; R^1/2 u] 까지 폐루프 L2 gain 보다 클 때만 유한한 최악 attack 이 있다.
그 아래에서는 attacker 가 cost 를 끝없이 키울 수 있다 (UnboundedWorstCase). K 가 같은 gamma 의 H-inf game gain 이면
L_K 는 game 의 L 과 같다 (saddle point, tests/test_worst_case.py).

주입하는 attack 은 정확히 L_K e 여야 한다. attack.gain x attack.opt.scale 은 1 이어야 하고 (yaml 의 gain 1.5 는 sine
attack 용 값이다. 1.5 L_K e 는 gamma 로 값을 매긴 최악 attack 이 아니고 gamma 1.6 에서 LQR/LQI 를 불안정하게 만든다),
site 는 accel_cmd 여야 한다 (ext_force 는 w_opt 를 plant 에 넣지 않는다). 둘 다 몰래 바꾸지 않고 거부한다.

LQI (K 가 9 열, e = [xi; e_p; e_v]): xi 의 성능 가중치는 0 이고 (cost 는 e_p, e_v, u 에 대한 것), attacker 는 xi 를
포함한 제어기 자신의 e 를 쓴다. numpy 만 쓴다 (닫힌 꼴 ZOH 모델, 실행 중 scipy 없음).

source 'game' (모든 제어기에 같은 gamma 2 최악 attack): attack.opt.gamma 에서 game saddle point 의 attacker 쪽,
w = L e, e = [p - p_r; v - v_r].

    P = Q + A' P (I + (B R^-1 B' - gamma^-2 B T^-1 B') P)^-1 A,     L = gamma^-2 T^-1 B' P (I + (...) P)^-1 A

(game_gains. 그 K 가 H-inf gain, 그 L 이 H-inf gains 파일의 L 이다.) 이 gain 은 시험하는 제어기와 무관하므로
고정 선형 되먹임이 아닌 제어기 (game MPC, SMC + DOB, ADP) 에도 쓸 수 있다.
"""
from __future__ import annotations

import math

import numpy as np

SOURCES = ("controller", "own", "game")


class UnboundedWorstCase(ValueError):
    """gamma 가 폐루프 L2 gain 이하라서 유한한 최악 attack 이 없다."""


def zoh_model(n_states: int, dt: float):
    """축 하나의 적분기 사슬을 정확히 ZOH 이산화하고 controllers.models.double_integrator 순서로 3 축을 쌓는다.
    6 상태 [e_p; e_v] 또는 9 상태 [xi; e_p; e_v] (xi_dot = e_p, e_p_dot = e_v, e_v_dot = u)."""
    h = float(dt)
    if n_states == 6:
        A1, B1 = np.array([[1.0, h], [0.0, 1.0]]), np.array([[h * h / 2.0], [h]])
    elif n_states == 9:
        A1 = np.array([[1.0, h, h * h / 2.0], [0.0, 1.0, h], [0.0, 0.0, 1.0]])
        B1 = np.array([[h ** 3 / 6.0], [h * h / 2.0], [h]])
    else:
        raise ValueError(f"own worst attack needs K with 6 or 9 columns ([e_p; e_v] or [xi; e_p; e_v]), got {n_states}")
    return np.kron(A1, np.eye(3)), np.kron(B1, np.eye(3))


def _weights(n: int, Q_diag, R_diag, T_diag):
    integral = n == 9
    Qe = np.diag(([0.0] * 3 if integral else []) + [float(x) for x in Q_diag])
    return Qe, np.diag([float(x) for x in R_diag]), np.diag([float(x) for x in T_diag])


def own_worst_gain(K, dt: float, gamma: float, Q_diag=(1.0,) * 6, R_diag=(1.0,) * 3, T_diag=(1.0,) * 3,
                   max_iter: int = 1_000_000, tol: float = 1e-12) -> np.ndarray:
    """attack 가격 gamma 에서 u = -K e 에 대한 최악 attack w = L_K e 의 L_K (3, n). dt 의 이산 ZOH 모델."""
    K = np.asarray(K, dtype=float)
    A, B = zoh_model(K.shape[1], dt)
    Qe, R, T = _weights(K.shape[1], Q_diag, R_diag, T_diag)
    Acl = A - B @ K
    Qk = Qe + K.T @ R @ K
    G2T = float(gamma) ** 2 * T
    X = np.zeros_like(Qk)
    for _ in range(int(max_iter)):
        M = G2T - B.T @ X @ B
        if np.min(np.linalg.eigvalsh(0.5 * (M + M.T))) <= 0.0:
            raise UnboundedWorstCase(f"no bounded worst attack at gamma {gamma:g}: it is at or below the closed-loop "
                                     f"L2 gain {l2_gain(K, dt, Q_diag, R_diag, T_diag):.4f}")
        Xn = Qk + Acl.T @ X @ Acl + Acl.T @ X @ B @ np.linalg.solve(M, B.T @ X @ Acl)
        if not np.all(np.isfinite(Xn)):
            raise UnboundedWorstCase(f"worst-attack Riccati diverged at gamma {gamma:g}")
        if np.max(np.abs(Xn - X)) <= tol * max(1.0, float(np.max(np.abs(Xn)))):
            X = Xn
            break
        X = Xn
    else:
        raise UnboundedWorstCase(f"worst-attack Riccati did not converge at gamma {gamma:g} (too close to the L2 gain)")
    L = np.linalg.solve(G2T - B.T @ X @ B, B.T @ X @ Acl)
    if np.max(np.abs(np.linalg.eigvals(Acl + B @ L))) >= 1.0:
        raise UnboundedWorstCase(f"worst attack at gamma {gamma:g} is not the stabilizing solution")
    return L


def l2_gain(K, dt: float, Q_diag=(1.0,) * 6, R_diag=(1.0,) * 3, T_diag=(1.0,) * 3, n_freq: int = 6000) -> float:
    """단위원 위 sigma_max(G) 의 상한. G: T^1/2 w 에서 z = [Q^1/2 e; R^1/2 u] 까지, u = -K e (샘플 단위).
    유한한 최악 attack 이 있는 가장 작은 attack 가격 gamma 다."""
    K = np.asarray(K, dtype=float)
    A, B = zoh_model(K.shape[1], dt)
    Qe, R, T = _weights(K.shape[1], Q_diag, R_diag, T_diag)
    Acl = A - B @ K
    C = np.vstack([np.sqrt(Qe), -np.sqrt(R) @ K])
    Bt = B @ np.diag(1.0 / np.sqrt(np.diag(T)))
    th = np.unique(np.r_[np.logspace(-6, np.log10(np.pi), n_freq), np.linspace(1e-3, np.pi, n_freq)])
    eye = np.eye(Acl.shape[0])
    return float(max(np.linalg.svd(C @ np.linalg.solve(z * eye - Acl, Bt), compute_uv=False)[0]
                     for z in np.exp(1j * th)))


def _opt(cfg: dict) -> dict:
    return ((cfg.get("attack") or {}).get("opt") or {})


def own_source(cfg: dict) -> bool:
    """제어기마다 자기 최악 attack 을 넣는 run 이면 True. opt attack 이 켜졌는데 source 를 모르면 ValueError
    (오타가 몰래 'controller' 로 넘어가지 않게 한다)."""
    a = cfg.get("attack") or {}
    if not (bool(a.get("enabled", False)) and a.get("profile") == "opt"):
        return False
    src = str(_opt(cfg).get("source", "controller"))
    if src not in SOURCES:
        raise ValueError(f"attack.opt.source must be one of {SOURCES}, got {src!r}")
    return src == "own"


def game_rules(cfg: dict):
    """시험의 (gamma, Q_diag, R_diag, T_diag). gamma 는 attack.opt.gamma, 가중치는 position.hinf 블록 (game) 값."""
    h = (cfg.get("position") or {}).get("hinf") or {}
    g = _opt(cfg).get("gamma", h.get("gamma", 2.0))
    try:
        gamma = float(g)
    except (TypeError, ValueError):
        raise ValueError(f"attack.opt.gamma must be a number > 0, got {g!r}") from None
    if not (math.isfinite(gamma) and gamma > 0.0):
        raise ValueError(f"attack.opt.gamma must be a finite number > 0, got {g!r}")
    return (gamma, h.get("Q_diag", [1.0] * 6), h.get("R_diag", [1.0] * 3), h.get("T_diag", [1.0] * 3))


def game_gains(dt: float, gamma: float, Q_diag=(1.0,) * 6, R_diag=(1.0,) * 3, T_diag=(1.0,) * 3,
               max_iter: int = 1_000_000, tol: float = 1e-13):
    """(K, L), 둘 다 (3, 6). ZOH double integrator 위 gamma game 의 saddle point u = -K e, w = L e."""
    A, B = zoh_model(6, dt)
    Q, R, T = _weights(6, Q_diag, R_diag, T_diag)
    Ri, Ti = np.linalg.inv(R), np.linalg.inv(T) / float(gamma) ** 2
    S = B @ (Ri - Ti) @ B.T
    eye = np.eye(6)
    P = Q.copy()
    for _ in range(int(max_iter)):
        if np.min(np.linalg.eigvalsh(float(gamma) ** 2 * T - B.T @ P @ B)) <= 0.0:
            raise UnboundedWorstCase(f"the game has no saddle point at gamma {gamma:g} (gamma^2 T - B'PB is not positive)")
        Pn = Q + A.T @ P @ np.linalg.solve(eye + S @ P, A)
        Pn = 0.5 * (Pn + Pn.T)
        if not np.all(np.isfinite(Pn)):
            raise UnboundedWorstCase(f"the game Riccati diverged at gamma {gamma:g}")
        done = np.max(np.abs(Pn - P)) <= tol * max(1.0, float(np.max(np.abs(Pn))))
        P = Pn
        if done:
            break
    else:
        raise UnboundedWorstCase(f"the game Riccati did not converge at gamma {gamma:g}")
    G = np.linalg.solve(eye + S @ P, A)
    K, L = Ri @ B.T @ P @ G, Ti @ B.T @ P @ G
    if np.max(np.abs(np.linalg.eigvals(A - B @ K + B @ L))) >= 1.0:
        raise UnboundedWorstCase(f"the game solution at gamma {gamma:g} is not the stabilizing one")
    return K, L


def _check_site_gain(cfg: dict, source: str):
    a = cfg.get("attack") or {}
    if str(a.get("site", "accel_cmd")) != "accel_cmd":
        raise ValueError(f"attack.opt.source '{source}' needs attack.site accel_cmd (ext_force never feeds the worst "
                         f"attack to the plant), got {a.get('site')!r}")
    mult = float(a.get("gain", 1.0)) * float(_opt(cfg).get("scale", 1.0))
    if abs(mult - 1.0) > 1e-9:
        raise ValueError(f"attack.opt.source '{source}' injects the worst attack at gamma only with attack.gain x "
                         f"attack.opt.scale = 1, got {mult:g}: add --set attack.gain=1.0 (and opt.scale 1.0)")


class GameAttacker:
    """game 의 attacker gain 으로 w = L e (H-inf 블록의 Q, R, T 와 attack.opt.gamma 의 saddle point).
    position controller 가 무엇이든 같은 gain 이다. e 는 이번 tick 의 [p - p_r; v - v_r]."""

    def __init__(self, pos_ctrl, cfg: dict, dt_pos: float):
        _check_site_gain(cfg, "game")
        self.gamma, Qd, Rd, Td = game_rules(cfg)
        self.K, self.L = game_gains(dt_pos, self.gamma, Qd, Rd, Td)

    def w(self, pos_ctrl, st=None, ref=None) -> np.ndarray:
        e = np.r_[np.asarray(st.p, dtype=float) - np.asarray(ref.p, dtype=float),
                  np.asarray(st.v, dtype=float) - np.asarray(ref.v, dtype=float)]
        return self.L @ e


def make_attacker(pos_ctrl, cfg: dict, dt_pos: float):
    """켜진 opt attack 의 attacker. OwnWorstAttacker ('own'), GameAttacker ('game'), None ('controller' 면
    제어기 자신의 worst_case_w() 를 쓰거나 attack 이 꺼짐). own_source() 처럼 ValueError 를 낸다."""
    a = cfg.get("attack") or {}
    if not (bool(a.get("enabled", False)) and a.get("profile") == "opt"):
        return None
    if own_source(cfg):
        return OwnWorstAttacker(pos_ctrl, cfg, dt_pos)
    return GameAttacker(pos_ctrl, cfg, dt_pos) if str(_opt(cfg).get("source", "controller")) == "game" else None


class OwnWorstAttacker:
    """w = L_K e. L_K 는 position controller 자신의 K 로 한 번 계산한다. e 는 같은 tick 의 제어기 오차다
    (LinearFeedback 이 compute() 안에서 self._e 에 둔다)."""

    def __init__(self, pos_ctrl, cfg: dict, dt_pos: float):
        a = cfg.get("attack") or {}
        if str(a.get("site", "accel_cmd")) != "accel_cmd":
            raise ValueError(f"attack.opt.source 'own' needs attack.site accel_cmd (ext_force never feeds the worst "
                             f"attack to the plant), got {a.get('site')!r}")
        mult = float(a.get("gain", 1.0)) * float(_opt(cfg).get("scale", 1.0))
        if abs(mult - 1.0) > 1e-9:
            raise ValueError(f"attack.opt.source 'own' injects the worst attack at gamma only with attack.gain x "
                             f"attack.opt.scale = 1, got {mult:g}: add --set attack.gain=1.0 (and opt.scale 1.0)")
        K = getattr(pos_ctrl, "K", None)
        if K is None or not hasattr(pos_ctrl, "_e"):
            raise ValueError(f"attack.opt.source 'own' needs a linear-feedback position controller with K and e "
                             f"(lqr | lqi | hinf), got {type(pos_ctrl).__name__}")
        self.gamma, Qd, Rd, Td = game_rules(cfg)
        self.L = own_worst_gain(K, dt_pos, self.gamma, Qd, Rd, Td)

    def w(self, pos_ctrl, st=None, ref=None) -> np.ndarray:
        return self.L @ np.asarray(pos_ctrl._e, dtype=float)
