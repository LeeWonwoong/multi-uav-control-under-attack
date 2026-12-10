"""위치 game MPC: H∞ zero-sum game 을 유한 구간 min-max 로 풀고, 가속 · 속도 제약을 건다.

축마다 e = [e_p; e_v], e_{k+1} = A1 e_k + B1 (u_k + w_k) (ZOH 이중 적분기), 예측 E = Phi e0 + Gam (U + W).
비용 J = E' Qb E + r U'U - gamma^2 t W'W, 종단 가중은 H∞ 설계의 P 블록이다. W 에 대해 최대화하면
(D = gamma^2 t I - M > 0 이 필요)
    W* = D^-1 (F e0 + M U),   M = Gam' Qb Gam,   F = Gam' Qb Phi
이고 남은 U 문제는 min U' Hg U + 2 (Fg e0)' U,  Hg = r I + M + M D^-1 M,  Fg = (I + M D^-1) F.
제약은 |a_ff + u_k| <= acc_max, 예측 속도 |v_k| <= vel_max 이다. 매 틱 OSQP 로 풀고 첫 칸만 쓴다.
P, K 에 축 교차항이 없어 축마다 따로 풀어도 같은 해다. 속도 한계는 축마다 걸리므로 대각선 방향 속도는 최대 sqrt(2) vel_max.
"""
from __future__ import annotations

import numpy as np

from common.types import AccelCmd, Ref, State

from .position_hinf import PositionHinf

class BoxQP:
    """min x'Hx + 2 g'x   s.t.  lo <= C x <= hi   (OSQP: P = 2H, q = 2g, A = C)"""

    def __init__(self, H, C, eps=1e-6, max_iter=4000, polish=True, time_limit=0.005):
        import osqp
        import scipy.sparse as sp
        self.H, self.C = np.asarray(H, float), np.asarray(C, float)
        n, m = self.H.shape[0], self.C.shape[0]
        self.prob = osqp.OSQP()
        self.prob.setup(P=sp.triu(sp.csc_matrix(2.0 * self.H), format="csc"), q=np.zeros(n),
                        A=sp.csc_matrix(self.C), l=np.full(m, -np.inf), u=np.full(m, np.inf),
                        eps_abs=float(eps), eps_rel=float(eps), max_iter=int(max_iter), polishing=bool(polish),
                        time_limit=float(time_limit), warm_starting=True, verbose=False)
        self.x = np.zeros(n)
        self.iters, self.res, self.status, self.ok = 0, 0.0, "", False

    def solve(self, g, lo, hi, x0=None):
        g, lo, hi = np.asarray(g, float), np.asarray(lo, float), np.asarray(hi, float)
        if not (np.all(np.isfinite(g)) and np.all(lo <= hi)):   # OSQP 는 잘못된 데이터에 오류만 출력하고 이전 경계로 풀어 버린다
            self.ok, self.status = False, "bad data"
            return self.x
        self.prob.update(q=2.0 * g, l=lo, u=hi)
        if x0 is not None:
            self.prob.warm_start(x=np.asarray(x0, float))
        r = self.prob.solve(raise_error=False)
        self.iters, self.status = int(r.info.iter), str(r.info.status)
        self.res = float(r.info.prim_res)
        self.ok = self.status in ("solved", "solved inaccurate") and r.x is not None and np.all(np.isfinite(r.x))
        if self.ok:
            self.x = np.asarray(r.x, float)
        return self.x                                    # ok 가 False 면 호출하는 쪽이 대체 명령을 쓴다
    
def prediction_matrices(A, B, N):
    """단일 입력 예측 행렬. E = [e_1; ...; e_N] = Phi e0 + Gam U,  Phi (nN, n), Gam (nN, N)."""

    n = A.shape[0]
    Ak = [np.linalg.matrix_power(A, k) for k in range(N + 1)]
    Phi = np.vstack(Ak[1:])  # [A; A^2; ...; A^N]
    Gam = np.zeros((n * N, N))
    for k in range(1, N + 1):
        for j in range(k):
            Gam[n * (k - 1):n * k, j] = (Ak[k - 1 - j] @ B).ravel()  # 블록 (k, j) = A^(k-1-j) B
    return Phi, Gam

class PositionMPC(PositionHinf):
    name = "mpc"
    gains_key = "hinf"

    def _load_extra(self, g):
        super()._load_extra(g)  # H∞ gain 파일의 최악 공격 gain L

        c, hc = self.cfg["mpc"], self.cfg["hinf"]
        self.N = int(c["horizon"])
        h,N = self.dt, self.N

        self.acc_max = np.asarray(c["acc_max"], float)
        self.vel_max = np.asarray(c["vel_max"], float) - float(c.get("vel_margin", 0.0))
        qp = c.get("qp", {})
        gam = float(hc["gamma"])

        Qd, Rd, Td = (np.asarray(hc[k],float) for k in ("Q_diag", "R_diag", "T_diag") )
        P = np.asarray(g["P"],float)
        A1,B1 = np.array([[1.0,h],[0.0,1.0]]), np.array([[h*h/2.0],[h]])
        self.Phi, self.Gam = prediction_matrices(A1,B1,N)

        self.Sv = self.Gam[1::2]                         # 예측의 속도 행: e_v,1..N = Sv U + Phiv e0
        self.Phiv = self.Phi[1::2]
        self.kk = np.arange(1, N + 1) * h
        self.Gunc, self.Hg, self.Fg, self.qp = [], [], [], []
        scale = 1.0 / h  # 속도 제약 행을 가속 단위로 맞춰 OSQP 조건수를 낮춘다
        Cmat = np.vstack([np.eye(N), scale * self.Sv])

        for i in range(3):
            ix = [i, 3+i]  # 이 축의 위치 · 속도 인덱스
            Pi = P[np.ix_(ix,ix)]
            Qb = np.kron(np.eye(N),np.diag(Qd[ix]))
            Qb[-2:, -2:] = Pi  # 종단 비용 = H∞ 의 P

            M = self.Gam.T @ Qb @ self.Gam
            F = self.Gam.T @ Qb @ self.Phi
            D = gam ** 2 * Td[i] * np.eye(N) - M
        
            if np.linalg.eigvalsh(D).min() <= 0.0:
                raise ValueError(f"mpc.horizon {N} is too long for gamma {gam:g}")
            Hg = Rd[i] * np.eye(N) + M + M @ np.linalg.solve(D, M)   # W* 를 대입한 U 의 Hessian
            Fg = (np.eye(N) + M@np.linalg.inv(D))@F

            self.Hg.append(Hg)
            self.Fg.append(Fg)
            self.Gunc.append(-np.linalg.solve(Hg, Fg))  # 제약 없는 해 U* = Gunc e0 (첫 행 = -K)
            self.qp.append(BoxQP(Hg, Cmat, eps=float(qp.get("eps", 1e-6)), max_iter=int(qp.get("max_iter", 4000)),
                                 time_limit=float(qp.get("time_limit_s", 0.005))))  # 축마다 OSQP 문제 하나
        self.scale = scale
        self.max_fail = int(c.get("max_fail_ticks", 5))   # QP 를 연달아 못 풀어도 버티는 틱 수 (넘으면 예외)
        if not 0 <= self.max_fail < N:
            raise ValueError(f"mpc.max_fail_ticks {self.max_fail} must be in [0, horizon {N})")
        self.u0 = np.zeros(3)
        self.active = np.zeros(3, bool)                   # 푼 해가 제약에 닿았나 (기록용)
        self.n_qp = self.n_call = self.n_fail = 0
        self.plan = [None, None, None]                    # 축마다 마지막으로 푼 U (N,)
        self.n_bad = np.zeros(3, int)                     # 축마다 연달아 못 푼 틱 수
        # 선택(기본 꺼짐): offset-free MPC. SMC 와 같은 DOB 로 외란 d 를 추정해 feed-forward 에서 뺀다.
        # MPC 에는 적분 동작이 없어 항력 · 추력 오차 같은 일정한 외란이 정상 상태 위치 오차로 남는다.
        b = c.get("dob") or {}
        self.use_dob = bool(b.get("enable", False))
        self.d_hat = np.zeros(3)
        self._dob_sat = False
        if self.use_dob:
            from .dob import DisturbanceObserver, InnerLoopModel
            self.dob = DisturbanceObserver(b.get("l", 4.0), self.dt, b.get("d_max", 3.0), tau_in=b.get("tau_in", 0.0))
            mdl = b.get("inner_model")
            self.dob_inner = InnerLoopModel(mdl["r"], mdl["h0"], self.dt) if mdl else None

    def reset(self, st: State, ref: Ref):
        super().reset(st, ref)
        self.plan = [None, None, None]                    # 제어를 넘겨받을 때 옛 계획을 버린다
        self.n_bad[:] = 0
        if self.use_dob:
            self.dob.reset(st.v)
            if self.dob_inner:
                self.dob_inner.reset()
            self.d_hat = np.zeros(3)
            self._dob_sat = False

    def compute(self, st: State, ref: Ref, dt):
        e = self.error(st, ref)
        self._e = e
        a_drag = self.drag_accel(st, ref)
        a_ff = a_drag + np.asarray(ref.a, float)
        if self.use_dob:                                  # 추정 외란을 feed-forward 에서 뺀다. QP 가속 상자에도 반영된다
            self.d_hat = self.dob.update(st.v, self._dob_sat)
            a_ff = a_ff - self.d_hat
        u = self.solve_u(e, a_ff, ref)
        a_cmd = a_ff + u
        if self.use_dob:
            n = float(np.linalg.norm(a_cmd))
            lim = float(self.cfg["limits"]["acc_max"])
            self._dob_sat = n > lim                        # actuation chain 이 자를 크기면 추정을 멈춘다 (SMC 와 같다)
            a_eff = a_cmd * (lim / n) if self._dob_sat else a_cmd
            a_model = a_eff - a_drag                      # 모델: v_dot = (a_r + u) + d, 항력은 feed-forward 가 지운다
            self.dob.set_input(self.dob_inner.step(a_model) if self.dob_inner else a_model)
        return AccelCmd(t=st.t, a_cmd=a_cmd, u_fb=u, info={"e": e, "a_drag": a_drag, "d_hat": self.d_hat.copy()})

    def solve_u(self, e, a_ff, ref):
        """축마다 QP min U'Hg U + 2 (Fg e0)'U  s.t.  lo <= C U <= hi 를 OSQP 로 풀고 첫 칸 u0 (3,) [m/s^2] 를 돌려준다."""
        N = self.N
        for i in range(3):
            e0 = np.array([e[i], e[3 + i]])
            # 가속 상자: 명령 전체 a_ff + u 에 건다 (a_ff 는 구간 동안 그대로 둔다)
            u_lo, u_hi = -self.acc_max[i] - a_ff[i], self.acc_max[i] - a_ff[i]
            # 속도: v = v_r + e_v 를 U 가 움직이는 몫 Sv U 에 대한 범위로 옮긴다
            v_ref = ref.v[i] + self.kk * ref.a[i]                                    # 기준 속도를 등가속으로 내다본다
            v_free = self.Phiv @ e0                                                  # U = 0 일 때의 속도 오차
            v_lo, v_hi = -self.vel_max[i] - v_ref - v_free, self.vel_max[i] - v_ref - v_free
            # 이미 한계를 넘었으면 "최대로 줄여서 닿는 곳"까지만 요구한다 (늘 풀 수 있는 문제로 만든다)
            reach = self.Sv.sum(axis=1)
            v_hi = np.maximum(v_hi, reach * u_lo)
            v_lo = np.minimum(v_lo, reach * u_hi)
            lo = np.r_[np.full(N, u_lo), self.scale * v_lo]
            hi = np.r_[np.full(N, u_hi), self.scale * v_hi]
            U = self.qp[i].solve(self.Fg[i] @ e0, lo, hi)                          # 직전 틱의 해에서 이어 푼다
            self.n_call += 1
            self.n_qp += 1
            if self.qp[i].ok:
                self.plan[i], self.n_bad[i] = U, 0
                u = U[0]
                CU = self.qp[i].C @ U
                self.active[i] = bool(np.any(CU < lo + 1e-6) or np.any(CU > hi - 1e-6))
            else:
                u = self.fallback(i, e0)
                self.active[i] = False
            self.u0[i] = min(max(u, u_lo), u_hi)
        return self.u0.copy()

    def fallback(self, i, e0):
        """QP 를 못 푼 틱에는 직전 계획에서 지금 몫을 쓴다 (명령이 튀지 않는다).
        max_fail 틱을 넘게 이어지면 예외를 던지고, node 는 그 틱에 PX4 위치 유지로 넘긴다."""
        self.n_fail += 1
        self.n_bad[i] += 1
        k = int(self.n_bad[i])
        if k > self.max_fail:
            raise RuntimeError(f"MPC axis {i}: QP not solved {k} ticks in a row ({self.qp[i].status})")
        if self.plan[i] is None:                         # 아직 계획이 없다 (넘겨받은 첫 틱): 제약 없는 해의 첫 칸
            return float(self.Gunc[i][0] @ e0)
        return float(self.plan[i][k])                    # k 틱 전에 세운 계획의 k 번째 칸 = 지금 몫