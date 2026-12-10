"""gain 설계용 모델과 검사 도구.

controllers/design.py 가 gain 을 계산하고, 이 모듈은 설계 모델, ZOH 이산화, Riccati residual, 참고 구현
(docs/reference/singleUAV_offboard_adp.py 의 riccati_W, riccati_W_att)의 닫힌 해, gain 파일 I/O 를 둔다.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import yaml


class NoSaddlePoint(Exception):
    """gamma <= gamma*: game Riccati 식에 안정화 안장점 해가 없다."""


@dataclass
class GainResult:
    K: np.ndarray                 # (m, n) u = -K x
    P: np.ndarray                 # (n, n) Riccati 해
    eig_cl: np.ndarray            # 폐루프 고유값, 연속 eig(A - B K) 또는 이산 eig(Ad - Bd K)
    info: dict = field(default_factory=dict)


@dataclass
class GameResult:
    K: np.ndarray                 # (m, n) u* = -K x
    L: np.ndarray                 # (q, n) w* = L x
    P: np.ndarray
    eig_cl: np.ndarray            # eig(A - B K), 최악 공격 폐루프 eig(A - B K + Bw L) 은 info 에
    gamma: float
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------- models
    
def double_integrator(n_axes: int = 3, integral: bool = False):
    """위치 오차 모델 e_dot = A e + B u_fb (+ B w). e = [e_p; e_v], integral 이면 [int e_p; e_p; e_v]."""
    I = np.eye(n_axes)
    Z = np.zeros((n_axes,n_axes))
    if integral:
        A = np.block([[Z, I, Z], [Z, Z, I], [Z, Z, Z]])
        B = np.vstack([Z, Z, I])
    else:
        A = np.block([[Z, I], [Z, Z]])
        B = np.vstack([Z, I])
    return A, B


def attitude_double_integrator(I_diag, integral: bool = False):
    """호버 선형화 자세 모델 Theta_dd = u / I_i (J(0) = I). e = [e_Th; e_Thdot], integral 이면 앞에 int e_Th."""
    Iv = np.asarray(I_diag, dtype=float)
    A, B = double_integrator(3, integral)
    B = B @ np.diag(1.0 / Iv)
    return A, B


def _expm(M):
    """작은 행렬의 matrix exponential (scaling-squaring + 20 항 Taylor)."""
    nrm = float(np.max(np.sum(np.abs(M), axis=1))) if M.size else 0.0  # inf-norm
    # ||M / 2^k|| <= 0.5 가 되도록 줄여 Taylor 근사 오차를 작게 한다
    k = int(math.ceil(math.log2(nrm / 0.5))) if nrm > 0.5 else 0 
    A = M / (2.0 ** k)

    E = np.eye(len(M)); T = np.eye(len(M))
    for i in range(1, 21):
        T = T @ A / i; E = E + T
    for _ in range(k):
        E = E @ E
    return E


def c2d_zoh(A, B, h):  # ZOH 이산화, h = 샘플 주기 [s]
    from scipy.signal import cont2discrete

    """Exact ZOH discretization via the augmented exponential: expm([[A, B],[0, 0]] h) = [[Ad, Bd],[0, I]]."""
    A, B = np.atleast_2d(A).astype(float), np.atleast_2d(B).astype(float)
    n, m = B.shape
    # 확장 행렬 [[A, B], [0, 0]]
    M = np.zeros((n + m, n + m))

    M[:n, :n] = A
    M[:n, n:] = B

    E = _expm(M * float(h))
    return E[:n, :n], E[:n, n:]


# ---------------------------------------------------------------- residuals
def _rel(res, *scale):
    s = max([np.linalg.norm(x) for x in scale] + [1e-12])
    return float(np.linalg.norm(res) / s)


def are_residual(A, B, Q, R, P, discrete: bool) -> float:
    """CARE (A'P + PA - P B R^-1 B' P + Q) 또는 DARE (A'PA - P - A'PB (R + B'PB)^-1 B'PA + Q) 의
    상대 Frobenius residual."""
    A, B, Q, R, P = (np.atleast_2d(np.asarray(x, float)) for x in (A, B, Q, R, P))
    if discrete:
        S = R + B.T @ P @ B
        res = A.T @ P @ A - P - A.T @ P @ B @ np.linalg.solve(S, B.T @ P @ A) + Q
        return _rel(res, Q, P, A.T @ P @ A)
    res = A.T @ P + P @ A - P @ B @ np.linalg.solve(R, B.T @ P) + Q
    return _rel(res, Q, A.T @ P)


def game_residual(A, B, Bw, Q, R, T, gamma, P, discrete: bool) -> float:
    """game Riccati 의 상대 residual.
    연속: A'P + PA + Q - P (B R^-1 B' - gamma^-2 Bw T^-1 Bw') P
    이산: A'PA - P + Q - A'P G (Rb + G'PG)^-1 G'PA,  G = [B Bw], Rb = blkdiag(R, -gamma^2 T)"""
    A, B, Bw, Q, R, T, P = (np.atleast_2d(np.asarray(x, float)) for x in (A, B, Bw, Q, R, T, P))
    g2 = float(gamma) ** 2
    if discrete:
        G = np.hstack([B, Bw])
        Rb = np.block([[R, np.zeros((R.shape[0], T.shape[1]))], [np.zeros((T.shape[0], R.shape[1])), -g2 * T]])
        res = A.T @ P @ A - P + Q - A.T @ P @ G @ np.linalg.solve(Rb + G.T @ P @ G, G.T @ P @ A)
        return _rel(res, Q, P, A.T @ P @ A)
    S = B @ np.linalg.solve(R, B.T) - Bw @ np.linalg.solve(T, Bw.T) / g2
    res = A.T @ P + P @ A + Q - P @ S @ P
    return _rel(res, Q, A.T @ P)


# ---------------------------------------------------------------- 닫힌 해 (설계 검증용)
# 참고 구현 riccati_W (docs/reference/singleUAV_offboard_adp.py) 를 옮기고 블록 P 와 gain K 도 반환한다
def oracle_game_double_integrator(qp, qv, r, gamma, t=1.0) -> dict:
    """e = [e_p; e_v] (3 축), Q = diag(qp I, qv I), R = r I, T = t I, Bw = B 인 연속 game ARE 의 닫힌 해.
        k = 1/r - 1/(gamma^2 t),  p2 = sqrt(qp/k),  p3 = sqrt((2 p2 + qv)/k),  p1 = k p2 p3
        P = [[p1 I, p2 I],[p2 I, p3 I]],  K = R^-1 B'P = [p2/r I, p3/r I],  W* = [p1, p3, 2 p2]
    k <= 0, 곧 gamma <= gamma* = sqrt(r/t) 이면 NoSaddlePoint. gamma = inf 면 LQR 과 같다."""
    k = 1.0 / r - (0.0 if math.isinf(gamma) else 1.0 / (gamma ** 2 * t))
    if k <= 0:
        raise NoSaddlePoint(f"1/r - 1/(gamma^2 t) = {k:.3g} <= 0: gamma must exceed sqrt(r/t) = {math.sqrt(r / t):.4g}")
    p2 = math.sqrt(qp / k)
    p3 = math.sqrt((2.0 * p2 + qv) / k)
    p1 = k * p2 * p3
    I = np.eye(3)
    P = np.block([[p1 * I, p2 * I], [p2 * I, p3 * I]])
    K = np.hstack([p2 / r * I, p3 / r * I])
    L = np.hstack([p2 / (gamma ** 2 * t) * I, p3 / (gamma ** 2 * t) * I]) if not math.isinf(gamma) else np.zeros((3, 6))
    return {"Wstar": np.array([p1, p3, 2.0 * p2]), "P": P, "K": K, "L": L, "gamma_star": math.sqrt(r / t)}


# 참고 구현 riccati_W_att (docs/reference/singleUAV_offboard_adp.py) 를 옮기고 한 축의 P 와 K 도 반환한다
def oracle_att_lqr(qT, qO, r, J) -> dict:
    """자세 한 축의 연속 LQR 닫힌 해. e = [e_Th; e_Thdot], B = [0; 1/J], Q = diag(qT, qO), R = r:
        p2 = J sqrt(qT r),  p3 = J sqrt((2 p2 + qO) r),  p1 = p2 p3/(J^2 r),  K = [p2, p3]/(r J)."""
    p2 = J * math.sqrt(qT * r)
    p3 = J * math.sqrt((2.0 * p2 + qO) * r)
    p1 = p2 * p3 / (J * J * r)
    return {"Wbar": np.array([p1, p3, 2.0 * p2]), "P": np.array([[p1, p2], [p2, p3]]),
            "K": np.array([[p2, p3]]) / (r * J)}


# ---------------------------------------------------------------- gains file I/O
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gains_file(template: str, dt: float) -> str:
    """루프 주기에 맞는 gain 파일 절대 경로. YAML 템플릿의 '{hz}' 를 round(1/dt) 로 바꾸고, 상대 경로는 프로젝트 루트 기준.

    예: 'config/gains/position_lqr_{hz}hz.npz'. 50 Hz 와 100 Hz gain 이 따로 저장되므로 --pos-hz 를 바꿔도
    다른 주기의 설계를 덮어쓰지 않는다."""
    hz = int(round(1.0 / float(dt)))
    path = str(template).format(hz=hz)
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def save_gains(path: str, meta: dict, **arrays) -> None:
    """배열과 'meta_yaml' 을 npz 로 저장하고, 옆에 사람이 읽는 <path>.yaml 요약을 둔다. meta 에는 'dt' 가 있어야 한다."""
    if "dt" not in meta:
        raise ValueError("gains meta must contain 'dt' (discrete gains depend on the loop rate)")
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    meta_s = yaml.safe_dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in meta.items()})
    np.savez(path, meta_yaml=np.array(meta_s), **{k: np.asarray(v) for k, v in arrays.items()})
    summ = {"meta": yaml.safe_load(meta_s),
            "arrays": {k: np.asarray(v).tolist() for k, v in arrays.items()}}
    with open(os.path.splitext(path)[0] + ".yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(summ, f, sort_keys=False)


def load_gains(path: str, dt_expected: float | None = None, rtol: float = 1e-9) -> dict:
    """gain 파일을 읽는다. 파일의 dt 가 루프 dt 와 다르면(예: 100 Hz 루프에 50 Hz gain) ValueError,
    파일이 없으면 설계 명령을 담은 FileNotFoundError. main.py 는 둘 다 실행 거부로 처리한다."""
    if not os.path.exists(path):
        rate = f" for {int(round(1.0 / dt_expected))} Hz" if dt_expected else ""
        raise FileNotFoundError(f"{path}: no gains{rate} yet. Run scripts/design_gains.py [--pos-hz 50|100].")
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files if k != "meta_yaml"}
        meta = yaml.safe_load(str(z["meta_yaml"])) if "meta_yaml" in z.files else {}
    out["meta"] = meta
    if dt_expected is not None:
        dt = float(meta.get("dt", float("nan")))
        if not abs(dt - dt_expected) <= rtol * max(1.0, abs(dt_expected)):
            raise ValueError(f"{path}: gains were designed for dt={dt} but the loop runs at dt={dt_expected}. "
                             f"Re-run scripts/design_gains.py for this rate.")
    return out
