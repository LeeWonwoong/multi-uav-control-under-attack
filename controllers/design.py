"""위치 · 자세 gain 설계: LQR/LQI (CARE/DARE), H∞ zero-sum game Riccati, γ* 이분 탐색."""
from __future__ import annotations

from .models import GainResult, GameResult, NoSaddlePoint, are_residual, game_residual  # noqa: F401  (이 모듈의 반환 타입)
import numpy as np


def lqr(A, B, Q, R, discrete: bool) -> GainResult:
    """u = -K x 의 LQR gain. discrete 면 DARE 로 K = (R + B'PB)^-1 B'PA, 아니면 CARE 로 K = R^-1 B'P."""
    import scipy.linalg as sla

    if discrete : 
        P = sla.solve_discrete_are(A,B,Q,R)
        K = np.linalg.solve(R+B.T@P@B, B.T@P@A)
    else:
        P = sla.solve_continuous_are(A,B,Q,R)
        K = np.linalg.solve(R, B.T @ P)

    P = (P+P.T)/2

    eig_cl = np.linalg.eigvals(A-B@K)

    return GainResult (K=K, P=P, eig_cl=eig_cl, info={"residual" : are_residual(A,B,Q,R,P,discrete)})

def _stable(eig,discrete):
    eig = np.asarray(eig)
    return bool(np.all(np.abs(eig) < 1.0)) if discrete else bool(np.all(eig.real<0.0)) 

def game_riccati(A, B, Bw, Q, R, T, gamma, discrete: bool) -> GameResult:
    """H∞ zero-sum game Riccati 의 안장점 해. u* = -K x, w* = L x.

    비용 ∫ (x'Qx + u'Ru - γ² w'Tw) dt. 이산은 G = [B Bw], R_b = blkdiag(R, -γ²T) 로 DARE 하나를 푼다.
    P > 0, A - BK 안정, A - BK + Bw L 안정, (이산) γ²T - Bw'P Bw > 0 중 하나라도 어긋나면 NoSaddlePoint."""
    import scipy.linalg as sla

    m, q = B.shape[1], Bw.shape[1]  # 제어 입력 수, 공격 입력 수
    g2 = float(gamma)**2
    G = np.hstack([B,Bw])
    """
          ┌                                  ┐
  u 행  ↑ │   1   0   0   │   0   0   0      │
  (m=3) │ │   0   1   0   │   0   0   0      │   ← [ R  |  zeros((m,q)) ]
        ↓ │   0   0   1   │   0   0   0      │
          │ ──────────────┼───────────────── │
  w 행  ↑ │   0   0   0   │  -4   0   0      │
  (q=3) │ │   0   0   0   │   0  -4   0      │   ← [ zeros((q,m)) | -γ²T ]
        ↓ │   0   0   0   │   0   0  -4      │
          └                                  ┘
                    →  R_b : 6×6 = (m+q)×(m+q)

    """
    Rb = np.block([[R, np.zeros((m, q))], [np.zeros((q, m)), -g2 * T]])
    try:
        P = (sla.solve_discrete_are if discrete else sla.solve_continuous_are)(A, G, Q, Rb)
    except (np.linalg.LinAlgError, ValueError) as e:
        raise NoSaddlePoint(f"gamma={gamma}: {e}") from e
    
    if discrete:
        KL = np.linalg.solve(Rb+G.T@P@G,G.T@P@A)
        K = KL[:m]
        L = -KL[m:]
        
    else:
        K = np.linalg.solve(R,B.T @ P)
        L = np.linalg.solve(T,Bw.T @ P) / g2

    eig_cl = np.linalg.eigvals(A-B@K)
    eig_w = np.linalg.eigvals(A-B@K+Bw@L)
    bad = []

    if np.linalg.eigvalsh(P).min() <= 0.0:
        bad.append("P not >0")
    if not _stable(eig_cl, discrete):
        bad.append("A-BK unstable")
    if not _stable(eig_w, discrete):
        bad.append("A-Bk+B: unstable")
    if discrete and np.linalg.eigvalsh(g2 * T - Bw.T @ P @ Bw).min() <= 0.0:
        bad.append("gamma^2 T - Bw'P Bw not > 0")

    if bad:
        raise NoSaddlePoint(f"gamma={gamma}: " + ", ".join(bad))

    res = game_residual(A,B,Bw,Q,R,T,gamma,P,discrete)
    return GameResult(K=K, L=L, P=P, eig_cl=eig_cl, gamma=float(gamma),info={"residual" : res , "eig_worst" : eig_w})


def gamma_star(A, B, Bw, Q, R, T, lo: float, hi: float, tol: float = 1e-4, discrete: bool = False) -> float:
    """안정한 안장점이 존재하는 가장 작은 감쇠 수준 γ* 를 [lo, hi] 이분 탐색으로 찾는다 (오차 tol).

    feasible(γ) = game_riccati(...) 가 P > 0 이고 안정한 폐루프로 풀리는 것. 이중 적분기(Bw = B)는 γ* = sqrt(r/t)
    (models.oracle_game_double_integrator)로 확인할 수 있다."""

    def feasible(g):
        try: 
            game_riccati(A,B,Bw,Q,R,T,g,discrete) 
            return True
        except (NoSaddlePoint, np.linalg.LinAlgError):
            return False
    if not feasible(hi):
        raise NoSaddlePoint(f"no saddle point even at gamma={hi}")
    if feasible(lo):
        return float(lo)
    while hi - lo > tol:                            # 불변식: lo 는 안 됨, hi 는 됨
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    return float(hi)

def position_gains(cfg_position: dict, dt: float, kind: str = "lqr") -> dict:
    """위치 오차 이중 적분기의 gain. kind 는 config/position.yaml 블록 lqr | lqi | hinf.

    반환 {'K', 'P', 'eig_cl', 'meta'}, hinf 면 'L' 추가. 블록의 discrete 가 참이면 dt 로 ZOH 이산화해서 설계한다."""
    from .models import c2d_zoh, double_integrator

    c = cfg_position[kind]
    disc = bool(c["discrete"])
    integral = bool(c.get("integral",False))
    A , B = double_integrator(3,integral)
    q = (list(c["Qi_diag"]) if integral else []) + list(c["Q_diag"])
    Q,R = np.diag(q), np.diag(c["R_diag"])
    
    meta = {"dt": float(dt), "kind": kind, "integral": integral, "discrete": disc,
    "Q_diag": [float(x) for x in q], "R_diag": [float(x) for x in c["R_diag"]]}

    if disc :
        A, B = c2d_zoh(A,B,dt)

    if kind == "hinf":
        T = np.diag(c["T_diag"])
        gamma = float(c["gamma"])

        r = game_riccati(A,B,B,Q,R,T,gamma,disc)

        out = {"K": r.K, "L": r.L, "P": r.P}
        meta.update(gamma=float(c["gamma"]), T_diag=[float(x) for x in c["T_diag"]])

    else :  # LQR, LQI
        r = lqr(A,B,Q,R,disc)
        out = {"K": r.K, "P": r.P}

    meta["residual"] = float(r.info["residual"])
    out["eig_cl"] = np.abs(r.eig_cl) if disc else r.eig_cl.real
    out["meta"] = meta
    return out

def attitude_gains(cfg_attitude: dict, veh, dt: float, kind: str = "lqr") -> dict:
    """호버 선형화 자세 모델(models.attitude_double_integrator(veh.inertia))의 LQR/LQI gain.

    블록의 discrete 가 참이면 dt 로 ZOH 이산화한다. 반환 {'K': (3,6)|(3,9), 'P', 'eig_cl', 'meta': {'dt': dt, ...}}."""

    from .models import attitude_double_integrator, c2d_zoh
    
    c = cfg_attitude[kind]  # "lqr" | "lqi" 블록
    integral = bool(c.get("integral",False))
    
    A, B = attitude_double_integrator(veh.inertia, integral)  
    
    q = (list(c["Qi_diag"]) if integral else []) + list(c["Q_diag"])
    Q,R = np.diag(q), np.diag(c["R_diag"])
    disc = bool(c["discrete"])
    
    if disc :
        A,B = c2d_zoh(A,B,dt)
        
    meta = {"dt": float(dt), "kind": kind, "integral": integral, "discrete": disc,
            "frame": cfg_attitude["output_frame"], "inertia": [float(x) for x in veh.inertia],
            "Q_diag": [float(x) for x in q], "R_diag": [float(x) for x in c["R_diag"]]}
    
    r = lqr(A,B,Q,R,disc)
    
    out = {"K": r.K, "P": r.P}

    meta["residual"] = float(r.info["residual"])
    out["eig_cl"] = np.abs(r.eig_cl) if disc else r.eig_cl.real
    out["meta"] = meta
    return out
