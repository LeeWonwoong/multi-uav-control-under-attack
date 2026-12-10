#!/usr/bin/env python3
"""
================================================================================
 singleUAV_offboard_adp.py — Q250 보안 추종 제어 (HJI/HJB 크리틱 + IIR/MH-LA 학습) 오프보드 노드
================================================================================
 한 파일, 15개 블록. 블록은 아래 신호 다섯 개로만 대화한다.

   x=[p;v] --[위치 제어기]--> u_chk --[공격]--> u_cmd --[자세 분해]--> (Th_d, F)
          --[미분기, 자세 제어기]--> tau_b --[플랫폼 정규화]--> (tau_n, F_n) --[PX4]-->

 파일 지도 (위에서 아래 순서)
   [ 1] CONFIG              실험 선택과 튜닝 수치. 전부 `이름 = 값` 상수 (run.sh 가 바꿔 쓴다)
   [ 2] VEHICLE             기체 파라미터. 플랫폼마다 다르다 (isaac 등가 기체 / 실측)
   [ 3] TRAJECTORY          ㄹ자(곡률 연속 모서리) / 원·나선 / 제자리, 속력 램프 C2.   t -> (p_r, v_r, a_r, yaw)
   [ 4] POSITION CONTROLLER HJI 크리틱.  (x, x_r, a_r) -> (e, u, mu_opt, u_chk)
   [ 5] ATTACK              FDI 공격.  (t, mu_opt) -> mu
   [ 6] ATTITUDE RESOLUTION 식 (10)(11). 중력은 여기서만 더한다.  (u_cmd, yaw) -> (Th_d, F)
   [ 7] DESIRED-ATT. DIFF.  Th_d 의 1·2차 미분, 선형 3차 (대역 DIFF_FN).  Th_d -> (dTh_d, ddTh_d)
   [ 8] ATTITUDE CONTROLLER HJB 크리틱 + 원고 피드포워드 I Th_d'' + C Th_d' (Th_d 는 공격 포함).  -> (e_att, u_t, tau_b)
   [ 9] LEARNING LAW        IIR(식 27) / MH-LA.  (rho, U) -> W
   [10] SAFETY              한계값과 판정
   [11] PLATFORM            isaac / real.  정규화, 조종사 대역, 진단
   [12] PX4 INTERFACE       토픽, 수신 -> VehicleState, 송신 함수          (ROS 의존은 여기와 [15] 뿐)
   [13] FLIGHT PROCEDURE    비행 단계 phase 와 제어 모드 ctrl_mode
   [14] LOGGING             CSV, attack.csv, 콘솔
   [15] NODE                tick() 이 블록도 그대로. main()

 비행 절차 (양 플랫폼 동일)
   IDLE  현재 위치를 setpoint 로 송신, 미분기 예열          (조종사가 OFFBOARD 로 전환할 때까지)
   ALIGN 전환 시점의 위치·heading 을 시작점으로 고정, ALIGN_TIME 유지
   TRACK 궤적 추종.  ctrl_mode: px4 / pos / att -> (TQ_START_TIME 뒤) tq
   HOLD  PX4 위치 제어로 한 점 유지.  궤적 완료(마지막 기준점) 또는 안전장치(현재 위치)
   DONE  조종사가 OFFBOARD 를 해제하면 기록을 닫고 끝낸다
   isaac 플랫폼에서는 [11] 의 조종사 대역이 시동·이륙·전환·착륙을 대신한다.
   대역의 각 단계에는 시간 제한(SIM_TIMEOUT)이 있다. 넘으면 이유를 출력하고 실패로 끝낸다 (종료코드 3).

 실행
   source /opt/ros/jazzy/setup.bash && source ~/ws_px4/install/setup.bash
   python3 singleUAV_offboard_adp.py
 블록 [3]~[10], [13], [14] 는 ROS 없이 import 할 수 있다 (재생 검증, 젠슨 계산 시간 측정).
================================================================================
"""

import math
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

NAN = float("nan")
G_ACC = 9.8          # 중력가속도 [m/s^2]  (옛 single_uav_sim.P.g 와 같은 값)


# ===========================================================================
#  [1] CONFIG  —  실험 선택과 튜닝 수치.  run.sh / auto.sh 가 `이름 = 값` 줄을 바꿔 쓴다.
# ===========================================================================
# ---- 실험 선택 ----------------------------------------------------------------
PLATFORM = "isaac"         # "isaac" | "real"
TRAJ = "bous"              # "bous" | "helix" | "hover"
CTRL_MODE = "tq"           # TRACK 에서 도달할 제어 모드: "px4" | "pos" | "att" | "tq"
LEARN_LAW_POS = "iir"      # 위치 크리틱 학습법: "iir"(식 27) | "mhla"
LEARN_LAW_ATT = "iir"      # 자세 크리틱 학습법
ATTACK = False
ATK_MODE = "sine"          # "sine"(다주파) | "opt"(최적 공격 mu*)

# ---- 위치 루프 (HJI) ----------------------------------------------------------
GAMMA = 2.0
Q_POS = 1.0
Q_VEL = 1.0
R_COST = 1.0
ALPHA_VEC = [60.0, 80.0, 80.0]           # 가중치별 학습률 (대각). phi = [|ep|^2, |ev|^2, ep.ev]
#   2026-11-10 [120, 10, 10] 에서 변경: 질량중심 보정 뒤 학습 자극이 줄어 다주파 비행 끝 |W-W*| 0.44 (기준 0.1).
#   기록된 e 로 식 (27) 재적분한 예측: 다주파 끝 0.009, 그리고 안정 조건 (Yang TCYB 2025 정리 2·3 + 이산화) 모두 만족 —
#   Gamma>0, 한 걸음 수축 dt rho'Gamma rho_n <= 0.20 (<1), V>0 (4 W1 W2 - W3^2 >= 2.41; 옛 값은 W1 이 -0.24 까지 내려가 위반),
#   위치 대역 sqrt(W3/2) <= 자세/3 (W3 <= 2.51 < 2.72), zeta >= 0.73
W_INIT_VEC = [1.40, 1.40, 1.61]          # None 이면 해석해 W*

# ---- 자세 루프 (HJB) ----------------------------------------------------------
QBAR_ATT = 400.0
QBAR_OM = 40.0
RBAR = 3257.9
BETA_VEC = [1000.0, 2.0, 20.0]           # 가중치별 학습률 (대각). phi_bar = [|e_Th|^2, |e_Om|^2, e_Th.e_Om]
#   2026-11-11 검토: 세 축이 W_bar 하나를 공유해 정답이 축마다 다르므로 (요는 롤 W_bar* 와 46 % 차이) 롤 W_bar* 정확 수렴 대신
#   근방 수렴 기준 (Yang TCYB 2025 정리 2·3): 안정 조건 유지 + W_bar/W_bar*_roll 0.5-1.5 + 비행 끝 20 s 변화 <= 2 %.
#   이 값 (비행 4 회 최악): 한 걸음 수축 0.004 (<1), 4 W1 W2 - W3^2 >= 4162, 롤 omega_n = sqrt(W3/(2 Rbar Ixx^2)) >= 3.56 rad/s
#   (기준 3.2 = 위치 대역 x3), 요 zeta 0.504 (W_bar0 와 같음), W_bar/W_bar* 0.79-0.87, u_t 포화 0 %, 끝 20 s 변화 <= 0.6 %.
#   정규화 (1+rho'rho)^2 때문에 실제 학습은 느리다: 유효 시정수 다주파 [211, 417, 1125] s, 공격 없음 수천 s (토크 구간 약 82 s).
#   [8000, 50, 200] 시험 비행 (tq_bous_*/20261111_130813, 131234): 끝 20 s 에 W_bar2 +5.8-7.9 % 로 자리 못 잡음, 회복 6.1 -> 7.6 s.
W_BAR_VEC = [151.8, 9.49, 40.0]          # None 이면 해석해 W_bar* (롤 축 기준)
DIFF_FN = 6.0                            # Th_d 미분기 대역 [Hz]  (선형 3차, wn^3/(s+wn)^3)
UT_MAX = 0.0876                          # 자세 피드백 u_t 포화 [N m]

# ---- MH-LA (한 곳에만) ---------------------------------------------------------
MHLA_T = 5                               # 유한 구간 [샘플]
MHLA_N = 6                               # 관측기 차원
MHLA_PHI = 20.0                          # 더미 상태 감쇠
MHLA_F_DIAG = [-8.0, -14.0, -20.0, -28.0, -38.0, -50.0]
MHLA_NAX = 7                             # 축당 후보점 수
MHLA_H0 = 0.05                           # 1단계 격자 간격
MHLA_STAGES = 4                          # 세분화 단계
MHLA_SHRINK = 3.0
MHLA_CQ = 1.0
MHLA_ESC_FAC = 10.0
MHLA_PREDICT = True
MHLA_CENTER_PREDICT = True

# ---- 공격 ---------------------------------------------------------------------
ATK_T0, ATK_T1 = 20.0, 50.0              # 궤적 시작 기준 공격 구간 [s]
ATK_RAMP = 0.5
ATK_GAIN = 1.5
ATK_AMP = (0.8, 0.8, 0.0)                # sine: 축별 크기 [m/s^2]
ATK_FREQ = ((0.2, 0.5), (0.3, 0.7), ())  # sine: 축별 주파수 [Hz]
ATK_OPT_SCALE = 1.0                      # opt: mu* 배율

# ---- 궤적 ---------------------------------------------------------------------
BOUS_LEG = 8.0                           # 직선 길이 [m] (북 방향)
BOUS_SPACING = 3.0                       # 줄 간격 [m] (동 방향)
BOUS_LEGS = 6
BOUS_SPEED = 0.7                         # [m/s]
BOUS_RAMP = 3.0                          # 시작·끝 속력 램프 [s]
BOUS_CORNER_R = 0.9                      # 모서리 원호 반지름 [m]
BOUS_BLEND = 0.6                         # 곡률 혼합 구간 길이 [m]  (0 이면 원호만)
CIRCLE_RADIUS = 5.0
CIRCLE_PERIOD = 45.0
CIRCLE_TURNS = 2.0
CIRCLE_RAMP = 3.0
HELIX_RATE = 0.067                       # 상승 속도 [m/s]  (0 이면 원)
HOVER_TIME = 20.0

# ---- 비행 절차 ------------------------------------------------------------------
PUB_HZ = 100.0
ALIGN_TIME = 2.0                         # OFFBOARD 진입 뒤 시작점 유지 [s]
TQ_START_TIME = 5.0                      # 궤적 진입 뒤 토크 인계 [s]

# ---- 안전 ---------------------------------------------------------------------
ACC_LIMIT = 5.0                          # 가속도 명령 크기 상한 [m/s^2]
TILT_MAX_DEG = 35.0
THRUST_MIN, THRUST_MAX = 0.05, 0.90
TQ_LIMIT_XY, TQ_LIMIT_Z = 0.1752, 0.0148 # 동체 토크 상한 [N m]
ATT_ABORT_DEG = 15.0                     # 토크 모드에서 이 자세 오차를 넘으면 PX4 로
STALE_SEC = 0.3                          # 위치 수신이 이보다 오래 끊기면 PX4 로

# ---- 기록 ---------------------------------------------------------------------
LOG_PATH = "./tq_q250_log.csv"           # attack.csv 는 같은 이름에 _attack 접미사
STATUS_PERIOD = 2.0

# ---- isaac 플랫폼 전용: 조종사 대역 ---------------------------------------------------
SIM_TAKEOFF_ALT = 5.0                    # 자동 이륙 고도 [m]
SIM_HOLD_BEFORE_LAND = 3.0               # HOLD 뒤 착륙 명령까지 [s]
# 조종사 대역 단계별 시간 제한 [s] — 넘으면 이유를 출력하고 실패로 끝낸다 (종료코드 3). 1/3 지나면 경고.
SIM_TIMEOUT = {"data": 60.0,      # PX4 데이터가 아예 안 온다
               "wait": 60.0,      # 위치 추정이 유효해지지 않는다
               "arm": 30.0,       # 시동 거부
               "takeoff": 15.0,   # 자동 이륙 모드 진입 거부
               "climb": 60.0,     # 이륙 고도 도달·정지 못 함
               "offboard": 10.0,  # OFFBOARD 전환 거부
               "start": 10.0,     # OFFBOARD 인데 노드 비행 절차가 시작하지 않음
               "land": 20.0}      # 착륙 모드 진입 거부

# PX4 상수
NAV_OFFBOARD, NAV_LOITER, NAV_TAKEOFF, NAV_LAND = 14, 4, 17, 18
ARMING_ARMED = 2
ARM_NAMES = {1: "DISARMED", 2: "ARMED", 3: "STANDBY_ERROR", 4: "SHUTDOWN"}
NAV_NAMES = {0: "MANUAL", 1: "ALTCTL", 2: "POSCTL", 3: "AUTO.MISSION", 4: "AUTO.LOITER",
             5: "AUTO.RTL", 10: "ACRO", 12: "DESCEND", 13: "TERMINATION", 14: "OFFBOARD",
             15: "STAB", 17: "AUTO.TAKEOFF", 18: "AUTO.LAND", 19: "AUTO.FOLLOW_TARGET",
             20: "AUTO.PRECLAND", 21: "ORBIT", 22: "AUTO.VTOL_TAKEOFF"}


# ===========================================================================
#  [2] VEHICLE  —  제어기가 아는 기체.  플랫폼마다 다르다.
# ===========================================================================
@dataclass
class VehicleParams:
    name: str
    mass: float                 # [kg]
    inertia: tuple              # Ixx, Iyy, Izz [kg m^2]  (제어기 명목 관성)
    hover_thrust: float         # 정규화 호버 추력 (||u|| = g 일 때 보내는 값)
    C_F: float = None           # 추력 권한 [N]            (real 정규화에 사용)
    G: tuple = None             # 각가속도 권한 [rad/s^2]  (real 정규화에 사용)

    @property
    def I(self):
        return np.diag(np.asarray(self.inertia, dtype=float))


VEHICLES = {
    # Isaac 등가 기체: iris 형상이라 관성이 크고, 호버 추력과 각가속도 권한 G 만 실기와 맞춤
    "isaac": VehicleParams("Q250 (Isaac 등가)", 1.34, (0.0219, 0.0226, 0.0369), 0.335),
    # 실측 (2026-08-12 비행 11회, 2026-09-30 보고)
    "real":  VehicleParams("Q250 (실측)", 1.34, (0.0169, 0.020, 0.0369), 0.33,
                           C_F=40.2, G=(192.5, 164.0, 37.3)),
}


# ===========================================================================
#  [3] TRAJECTORY  —  t -> Ref(p_r, v_r, a_r, yaw).  NED.  start() 뒤에는 t 의 순수 함수.
# ===========================================================================
@dataclass
class Ref:
    p: np.ndarray
    v: np.ndarray
    a: np.ndarray
    yaw: float

    @property
    def x_r(self):
        return np.hstack([self.p, self.v])


def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _ramp_profile(t, ramp, te):
    """속력 배율 k(t) (0->1->0, smootherstep 6u^5-15u^4+10u^3), 그 미분, 적분 S_k(t)=∫k.  te=None 이면 끝 램프 없음.
    smootherstep 은 k 가 2번 미분 연속 -> 기준 가속도의 저크가 연속 -> 기준 자세의 2차 미분(피드포워드)이 유한.
    (옛 smoothstep 은 램프 양 끝에서 저크가 튀어 피드포워드가 한 샘플 임펄스가 됐다.)  램프 적분은 0.5 ramp 로 같다."""
    if ramp <= 0.0:
        k, kd = (1.0, 0.0) if (te is None or t < te) else (0.0, 0.0)
        return k, kd, (t if te is None else min(t, te))
    k_ = lambda u: u**3 * (10.0 - 15.0*u + 6.0*u*u)
    kd_ = lambda u: 30.0 * u*u * (1.0 - u)**2 / ramp
    S_ = lambda u: ramp * u**4 * (2.5 - 3.0*u + u*u)
    if t < ramp:
        u = max(t, 0.0) / ramp
        return k_(u), kd_(u), S_(u)
    if te is None or t <= te - ramp:
        return 1.0, 0.0, 0.5*ramp + (t - ramp)
    if t < te:
        u = (te - t) / ramp
        return k_(u), -kd_(u), (te - ramp) - S_(u)
    return 0.0, 0.0, te - ramp


class Trajectory:
    """공통 틀. start(home, yaw) 로 시작점을 받고, ref(t), done(t), end_point() 를 제공한다."""
    name = "base"

    def start(self, home, yaw):
        self.home = np.asarray(home, dtype=float)
        self.yaw = float(yaw)

    def ref(self, t):
        raise NotImplementedError

    def done(self, t):
        raise NotImplementedError

    def end_point(self):
        raise NotImplementedError

    def describe(self):
        return self.name


def corner_table(R, Lb, turn=math.pi / 2, ds=1e-3):
    """곡률 연속 모서리 (혼합 Lb -> 원호 -> 혼합 Lb). 시작 (0,0) 헤딩 0, 끝 헤딩 turn.
    k(s): 0 -> 1/R (smoothstep) / 1/R / 1/R -> 0.  Lb=0 이면 원호와 같다.
    반환 표: s, x, y, psi, k, S(총길이), d(꼭짓점-접점 거리 = x_end = y_end)."""
    kmax = 1.0 / R
    La = turn / kmax - Lb
    if La < 0.0:
        raise ValueError(f"BOUS_BLEND 가 너무 길다: <= R*pi/2 = {R*turn:.3f} m")
    S = 2.0 * Lb + La
    n = int(round(S / ds)) + 1
    s = np.linspace(0.0, S, n)
    k = np.full(n, kmax)
    if Lb > 0.0:
        m1 = s <= Lb
        k[m1] = kmax * _smoothstep(s[m1] / Lb)
        m3 = s >= Lb + La
        k[m3] = kmax * _smoothstep((S - s[m3]) / Lb)
    psi = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(s))])
    cx, cy = np.cos(psi), np.sin(psi)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (cx[1:] + cx[:-1]) * np.diff(s))])
    y = np.concatenate([[0.0], np.cumsum(0.5 * (cy[1:] + cy[:-1]) * np.diff(s))])
    return dict(s=s, x=x, y=y, psi=psi, k=k, S=S, d=float(x[-1]))


class Boustrophedon(Trajectory):
    """ㄹ자: 북으로 L, 동으로 S 간격, LEGS 줄. 모서리는 곡률 연속. 시작점 = 궤적 원점."""
    name = "bous"

    def __init__(self, leg=None, spacing=None, legs=None, speed=None, ramp=None, corner_r=None, blend=None):
        # 기본값은 호출 시점의 CONFIG 상수 (정의 시점이 아니라) — 실행 스크립트가 바꾼 값이 반영되도록
        self.L = BOUS_LEG if leg is None else leg
        self.S = BOUS_SPACING if spacing is None else spacing
        self.n = BOUS_LEGS if legs is None else legs
        self.v = BOUS_SPEED if speed is None else speed
        self.ramp = BOUS_RAMP if ramp is None else ramp
        self.R = BOUS_CORNER_R if corner_r is None else corner_r
        self.blend = BOUS_BLEND if blend is None else blend
        self.tab = corner_table(self.R, self.blend)
        self.d = self.tab["d"]
        if 2.0 * self.d > self.S + 1e-9:
            raise ValueError(f"모서리 접점 거리 {self.d:.3f} m 가 줄 간격 {self.S} m 에 안 들어간다")
        self._build()

    def _build(self):
        # 꼭짓점 폴리라인 (원점 기준) -> 원시 구간 목록.  기하는 시작점과 무관하므로 생성 때 한 번만.
        wp = [np.zeros(2)]
        for i in range(self.n):
            sgn = 1.0 if i % 2 == 0 else -1.0
            wp.append(wp[-1] + np.array([sgn * self.L, 0.0]))
            if i < self.n - 1:
                wp.append(wp[-1] + np.array([0.0, self.S]))
        prims, cur = [], wp[0].copy()
        for i in range(1, len(wp) - 1):
            din = wp[i] - wp[i - 1]; din /= np.linalg.norm(din)
            dout = wp[i + 1] - wp[i]; dout /= np.linalg.norm(dout)
            a0 = wp[i] - self.d * din
            seg = float(np.linalg.norm(a0 - cur))
            if seg > 1e-9:
                prims.append(("line", cur.copy(), din.copy(), seg))
            sgn = 1.0 if (din[0] * dout[1] - din[1] * dout[0]) > 0 else -1.0
            e1, e2 = din.copy(), sgn * np.array([-din[1], din[0]])
            prims.append(("corner", a0.copy(), e1, e2, self.tab["S"]))
            cur = wp[i] + self.d * dout
        last = wp[-1] - cur
        seg = float(np.linalg.norm(last))
        if seg > 1e-9:
            prims.append(("line", cur.copy(), last / seg, seg))
        self.prims = prims
        self.plen = float(sum(p[-1] for p in prims))
        self.te = self.plen / self.v + self.ramp

    def start(self, home, yaw):
        super().start(home, yaw)

    def _geom(self, sig):
        """경로 길이 sig 에서 (원점 기준 위치, 단위접선, 곡률 법선 벡터 k*n)."""
        s_ = max(0.0, min(sig, self.plen))
        for p in self.prims:
            if s_ <= p[-1] or p is self.prims[-1]:
                break
            s_ -= p[-1]
        s_ = min(max(s_, 0.0), p[-1])
        if p[0] == "line":
            _, p0, dvec, _ = p
            return p0 + s_ * dvec, dvec.copy(), np.zeros(2)
        _, a0, e1, e2, _ = p
        tab = self.tab
        xl = np.interp(s_, tab["s"], tab["x"]); yl = np.interp(s_, tab["s"], tab["y"])
        psi = np.interp(s_, tab["s"], tab["psi"]); k = np.interp(s_, tab["s"], tab["k"])
        pos = a0 + xl * e1 + yl * e2
        T = math.cos(psi) * e1 + math.sin(psi) * e2
        N = -math.sin(psi) * e1 + math.cos(psi) * e2
        return pos, T, k * N

    def ref(self, t):
        k, kd, Sk = _ramp_profile(t, self.ramp, self.te)
        sig = self.v * Sk
        sd, sdd = self.v * k, self.v * kd
        xy, T, N = self._geom(sig)
        p = np.array([self.home[0] + xy[0], self.home[1] + xy[1], self.home[2]])
        v = np.array([T[0] * sd, T[1] * sd, 0.0])
        a = np.array([N[0] * sd * sd + T[0] * sdd, N[1] * sd * sd + T[1] * sdd, 0.0])
        return Ref(p, v, a, self.yaw)

    def done(self, t):
        return t >= self.te

    def end_point(self):
        xy = self._geom(self.plen)[0]
        return np.array([self.home[0] + xy[0], self.home[1] + xy[1], self.home[2]])

    def describe(self):
        return (f"ㄹ자 — 직선 {self.L:.1f} m x {self.n} 줄, 간격 {self.S:.1f} m, 속력 {self.v:.2f} m/s, "
                f"모서리 R={self.R:.2f} m + 혼합 {self.blend:.2f} m (접점 {self.d:.2f} m), "
                f"경로 {self.plen:.1f} m, {self.te:.0f} s")


class CircleHelix(Trajectory):
    """원 (HELIX_RATE=0) 또는 나선. 시작점이 원 위(각도 0)에 오도록 중심 = 시작점 - R (북쪽)."""
    name = "helix"

    def __init__(self, radius=None, period=None, turns=None, ramp=None, rate=None):
        self.R = CIRCLE_RADIUS if radius is None else radius
        self.period = CIRCLE_PERIOD if period is None else period
        self.turns = CIRCLE_TURNS if turns is None else turns
        self.ramp = CIRCLE_RAMP if ramp is None else ramp
        self.rate = HELIX_RATE if rate is None else rate
        self.w = 2.0 * math.pi / self.period
        self.theta_end = 2.0 * math.pi * self.turns

    def start(self, home, yaw):
        super().start(home, yaw)
        self.c = np.array([self.home[0] - self.R, self.home[1]])

    def ref(self, t):
        k, kd, Sk = _ramp_profile(t, self.ramp, None)
        th = min(self.w * Sk, self.theta_end)
        we, wd = self.w * k, self.w * kd
        if th >= self.theta_end:
            we = wd = 0.0
        hz, hv, ha = -self.rate * th / self.w, -self.rate * k, -self.rate * kd
        ct, st = math.cos(th), math.sin(th)
        p = np.array([self.c[0] + self.R * ct, self.c[1] + self.R * st, self.home[2] + hz])
        v = np.array([-self.R * we * st, self.R * we * ct, hv])
        a = np.array([-self.R * (wd * st + we * we * ct), self.R * (wd * ct - we * we * st), ha])
        return Ref(p, v, a, self.yaw)

    def done(self, t):
        return self.w * _ramp_profile(t, self.ramp, None)[2] >= self.theta_end

    def end_point(self):
        th = self.theta_end
        return np.array([self.c[0] + self.R * math.cos(th), self.c[1] + self.R * math.sin(th),
                         self.home[2] - self.rate * th / self.w])

    def describe(self):
        tot = self.rate * self.theta_end / self.w
        return (f"{'나선' if self.rate else '원'} — R={self.R:.1f} m, 주기 {self.period:.0f} s, "
                f"{self.turns:g} 바퀴" + (f", 상승 {self.rate:.3f} m/s (총 {tot:.1f} m)" if self.rate else ""))


class Hover(Trajectory):
    """제자리 유지 (첫 인계 시험용)."""
    name = "hover"

    def __init__(self, duration=None):
        self.T = HOVER_TIME if duration is None else duration

    def ref(self, t):
        return Ref(self.home.copy(), np.zeros(3), np.zeros(3), self.yaw)

    def done(self, t):
        return t >= self.T

    def end_point(self):
        return self.home.copy()

    def describe(self):
        return f"제자리 유지 {self.T:.0f} s"


def make_trajectory(name):
    return {"bous": Boustrophedon, "helix": CircleHelix, "hover": Hover}[name]()


# ===========================================================================
#  공통 수학 (제어기 블록이 공유)
# ===========================================================================
def riccati_W(qp, qv, r, gamma, tt=1.0):
    """위치 루프 해석해 W*(gamma).  V=e'Pe, P=[[p1 I,p2 I],[p2 I,p3 I]].
        k = 1/r - 1/(gamma^2 t),  p2 = sqrt(qp/k),  p3 = sqrt((2 p2 + qv)/k),  p1 = k p2 p3
        W* = [p1, p3, 2 p2],  kp = W3/(2r), kv = W2/r"""
    k = 1.0 / r - 1.0 / (gamma ** 2 * tt)
    if k <= 0:
        raise ValueError("1/r - 1/(gamma^2 t) 가 0 이하다. GAMMA 를 키울 것.")
    p2 = math.sqrt(qp / k)
    p3 = math.sqrt((2.0 * p2 + qv) / k)
    p1 = k * p2 * p3
    return np.array([p1, p3, 2.0 * p2])


def riccati_W_att(qT, qO, r, J):
    """자세 루프 해석해 W_bar* (HJB, B_bar=[0;1/J]).
        p2 = J sqrt(qT r),  p3 = J sqrt((2 p2 + qO) r),  p1 = p2 p3/(J^2 r),  W_bar* = [p1, p3, 2 p2]"""
    p2 = J * math.sqrt(qT * r)
    p3 = J * math.sqrt((2.0 * p2 + qO) * r)
    p1 = p2 * p3 / (J * J * r)
    return np.array([p1, p3, 2.0 * p2])


def compute_J(Th, I_bar):
    """오일러각 좌표계의 일반화 관성행렬  J = T' I T."""
    Ixx, Iyy, Izz = I_bar[0, 0], I_bar[1, 1], I_bar[2, 2]
    sp, cp = math.sin(Th[0]), math.cos(Th[0])
    st, ct = math.sin(Th[1]), math.cos(Th[1])
    return np.array([
        [Ixx, 0.0, -Ixx * st],
        [0.0, Iyy * cp ** 2 + Izz * sp ** 2, (Iyy - Izz) * sp * cp * ct],
        [-Ixx * st, (Iyy - Izz) * sp * cp * ct,
         Ixx * st ** 2 + Iyy * sp ** 2 * ct ** 2 + Izz * cp ** 2 * ct ** 2],
    ])


def compute_C(Th, Th_dot, I_bar):
    """코리올리 / 구심 행렬."""
    Ixx, Iyy, Izz = I_bar[0, 0], I_bar[1, 1], I_bar[2, 2]
    phi, th = Th[0], Th[1]
    dphi, dth = Th_dot[0], Th_dot[1]
    sp, cp, c2p = math.sin(phi), math.cos(phi), math.cos(2.0 * phi)
    st, ct = math.sin(th), math.cos(th)
    C11 = 0.0
    C12 = (Iyy - Izz) * sp * cp * dth
    C13 = -(Ixx + 0.5 * (Iyy - Izz) * c2p) * ct * dth
    C21 = 0.0
    C22 = 2.0 * (Izz - Iyy) * sp * cp * dphi
    C23 = ((Iyy - Izz) * c2p + 0.5 * Ixx) * ct * dphi \
        - 0.5 * (Iyy - Izz) * sp * cp * st * dth
    C31 = -Ixx * ct * dth
    C32 = (Iyy - Izz) * c2p * ct * dphi - (Iyy - Izz) * sp * cp * st * dth
    C33 = 2.0 * (Iyy - Izz) * sp * cp * ct ** 2 * dphi \
        + 2.0 * st * ct * (Ixx - Iyy * sp ** 2 - Izz * cp ** 2) * dth
    return np.array([[C11, C12, C13], [C21, C22, C23], [C31, C32, C33]])


def T_euler(Th):
    """오일러각 변화율 -> 동체 각속도 야코비안.  omega = T(Th) Th_dot"""
    sx, cx = math.sin(Th[0]), math.cos(Th[0])
    sy, cy = math.sin(Th[1]), math.cos(Th[1])
    return np.array([[1.0, 0.0, -sy],
                     [0.0, cx, sx * cy],
                     [0.0, -sx, cx * cy]])


def euler_rate(Th, omega):
    """동체 각속도 -> 오일러각 변화율.  Th_dot = T^-1 omega"""
    try:
        return np.linalg.solve(T_euler(Th), omega)
    except np.linalg.LinAlgError:
        return np.zeros(3)


def quat_to_euler(w, x, y, z):
    """쿼터니언 (w,x,y,z) -> NED 오일러 (roll, pitch, yaw)."""
    return np.array([
        math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))),
        math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))])


def euler_to_quat(r, p, y):
    """ZYX 오일러 -> 쿼터니언 (w, x, y, z).  PX4 q_d 형식."""
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return [cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy]


# ===========================================================================
#  [9] LEARNING LAW  —  공통 인터페이스 step(rho, U) -> W.   (제어기보다 먼저 정의)
# ===========================================================================
class IIRLaw:
    """식 (27) 정규화 경사법 (무한 기억).  MH-LA 의 생성기와 같은 식이다.
        dW/dt = -lr ( rho_bar rho' W + rho_bar U ),   rho_bar = rho/(1+rho'rho)^2"""
    name = "iir"

    def __init__(self, W0, dt, lr):
        self.W = np.asarray(W0, dtype=float).copy()
        self.dt = float(dt)
        self.lr = np.asarray(lr, dtype=float)
        self.xi = 0.0           # 정규화 벨만 잔차 (진단)

    def step(self, rho, U):
        psi = np.asarray(rho, dtype=float)
        psi_bar = psi / (1.0 + float(psi @ psi)) ** 2
        xi = float(self.W @ psi) + float(U)
        self.W = self.W - self.dt * self.lr * psi_bar * xi
        self.xi = xi / (1.0 + float(psi @ psi))
        return self.W


class MHLAConfig:
    """MH-LA 설계 파라미터 (CONFIG 의 MHLA_* 로 채운다)."""

    def __init__(self, M=3, v0=0.0):
        # 호출 시점의 CONFIG 상수를 읽는다 (실행 스크립트가 바꾼 값이 반영되도록)
        self.M, self.v0 = M, v0
        self.n, self.T, self.phi = int(MHLA_N), int(MHLA_T), float(MHLA_PHI)
        self.F_diag = tuple(MHLA_F_DIAG)
        self.n_ax, self.h0, self.n_stage, self.shrink = int(MHLA_NAX), float(MHLA_H0), int(MHLA_STAGES), float(MHLA_SHRINK)
        self.cQ, self.esc_fac = float(MHLA_CQ), float(MHLA_ESC_FAC)
        self.predict, self.center_predict = bool(MHLA_PREDICT), bool(MHLA_CENTER_PREDICT)


class MHLA:
    """MH-LA (유한 기억 학습).  원고 식 (36)-(40), 이산 역사상 (50).
    생성기(=IIR 식)를 함께 적분하고, 최근 T 구간의 입출력만으로 가중치를 복원한다."""
    name = "mhla"

    def __init__(self, W0, dt, lr, cfg=None):
        self.c = c = cfg or MHLAConfig()
        self.dt = float(dt)
        self.lr = np.asarray(lr, dtype=float)
        M, n, T = c.M, c.n, c.T

        # --- 상태공간 상수
        self.B_fm = np.vstack([np.eye(M), np.zeros((1, M))])        # (M+1) x M
        self.C_fm = np.hstack([np.eye(M), np.ones((M, 1))])         # M x (M+1)

        # --- 관측기 이득.  G 는 J0 로 정규화해 Pi 의 앞 M 열이 [I;I]*Phi 꼴이 되게 한다
        F = np.diag(np.array(c.F_diag, dtype=float))
        fd = np.diag(F)
        J0 = np.diag((np.exp(fd * T * self.dt) - 1.0) / fd)
        self.G = np.linalg.solve(J0, np.vstack([np.eye(M), np.eye(M)]))   # n x M
        self.H = self.G.copy()
        self.expF = np.stack([np.diag(np.exp(fd * m * self.dt)) for m in range(T + 1)], axis=0)

        # --- 후보점 격자 오프셋
        off = np.arange(-(c.n_ax - 1) // 2, (c.n_ax - 1) // 2 + 1, dtype=float)
        O1, O2, O3 = np.meshgrid(off, off, off, indexing="ij")
        self.Off = np.vstack([O1.flatten(order="F"), O2.flatten(order="F"), O3.flatten(order="F")])

        # --- 상태
        W0 = np.asarray(W0, dtype=float).reshape(M)
        self.xstate = np.append(W0, c.v0)       # 생성기 상태 Xw = [W ; v]
        self.xprev = self.xstate.copy()         # 직전 추정 (격자 중심)
        self.ybuf = np.zeros((M, T + 1))
        self.ubuf = np.zeros((M, T + 1))
        self.Abuf = np.zeros((T + 1, M, M))
        self.k = 0
        self.W = W0.copy()

        # --- 진단
        self.sig = 0.0            # sigma_min(Pi) — 복원 가능성 지표
        self.escaped = False      # 격자 확장이 일어났는가
        self.xi = 0.0
        self.diag = dict(n=0, ms=0.0, ms_max=0.0, esc=0, fb=0, sig_min=float("inf"))

    def _step(self, psi, U):
        c = self.c
        M, n, T, dt = c.M, c.n, c.T, self.dt
        self.k += 1

        # ---- [갱신법] 정규화 회귀자
        psi = np.asarray(psi, dtype=float).reshape(M)
        psi_bar = psi / (1.0 + float(psi @ psi)) ** 2

        # ---- [상태공간] A11, 입력 u, 출력 y
        lr = self.lr
        A11 = -(lr.reshape(-1, 1) if lr.ndim else lr) * np.outer(psi_bar, psi)   # 대각 학습률: 행마다 곱함
        u = -lr * psi_bar * float(U)
        y = self.C_fm @ self.xstate

        self.ybuf = np.hstack([self.ybuf[:, 1:], y.reshape(M, 1)])
        self.ubuf = np.hstack([self.ubuf[:, 1:], u.reshape(M, 1)])
        self.Abuf = np.concatenate([self.Abuf[1:], A11[None, :, :]], axis=0)

        # ---- [전이행렬] 뒤에서 앞으로 역방향 계산
        Phi11 = np.zeros((T + 1, M, M)); Phi11[T] = np.eye(M)
        Phi44 = np.ones(T + 1)
        Iv = np.zeros((M + 1, T + 1))
        for j in range(T - 1, -1, -1):
            Psi11 = np.eye(M) + self.Abuf[j] * dt
            Psi44 = 1.0 - c.phi * dt
            Phi11[j] = np.linalg.solve(Psi11, Phi11[j + 1])
            Phi44[j] = Phi44[j + 1] / Psi44
            Blk = np.zeros((M + 1, M + 1)); Blk[:M, :M] = Psi11; Blk[M, M] = Psi44
            Iv[:, j] = np.linalg.solve(Blk, Iv[:, j + 1] - dt * (self.B_fm @ self.ubuf[:, j]))

        # ---- [적분] zeta, Pi, nu (사다리꼴)
        zeta = np.zeros(n); Pi_t = np.zeros((n, M + 1)); nut = np.zeros(n)
        onesM = np.ones((M, 1))
        for j in range(T + 1):
            wq = 1.0 - 0.5 * (j == 0 or j == T)
            E = self.expF[T - j]
            zeta += wq * dt * (E @ (self.G @ self.ybuf[:, j] + self.H @ self.ubuf[:, j]))
            blk = np.hstack([self.G @ Phi11[j], (self.G @ onesM) * Phi44[j]])
            Pi_t += wq * dt * (E @ blk)
            nut += wq * dt * (E @ (self.G @ (self.C_fm @ Iv[:, j]) + self.H @ self.ubuf[:, j]))

        # ---- [Q] 다단 국소 후보 격자로 비선형 역사상
        sig = float(np.linalg.svd(Pi_t[:, :M], compute_uv=False)[-1])
        self.sig = sig
        self.escaped = False
        rad = (c.n_ax - 1) / 2.0
        ctr = self.xprev[:M].copy()
        if c.center_predict and self.k > 1:
            ctr = ctr + dt * (self.Abuf[-2] @ ctr + self.ubuf[:, -2])
        h = c.h0
        xhat = self.xprev.copy()
        for st in range(c.n_stage):
            Xl = np.vstack([ctr[:, None] + h * self.Off, c.v0 * np.ones((1, self.Off.shape[1]))])
            qT = Pi_t @ Xl + nut[:, None]
            dist = np.linalg.norm(qT - zeta[:, None], axis=0)
            if st == 0 and dist.min() > 0.9 * sig * rad * h:
                self.escaped = True
                h *= c.esc_fac
                Xl = np.vstack([ctr[:, None] + h * self.Off, c.v0 * np.ones((1, self.Off.shape[1]))])
                qT = Pi_t @ Xl + nut[:, None]
                dist = np.linalg.norm(qT - zeta[:, None], axis=0)
            d = c.cQ * sig * h + dist
            w = (d.min() / d) ** (n + 2)
            xhat = (Xl @ w) / w.sum()
            ctr = xhat[:M].copy()
            h /= c.shrink
        self.xprev = xhat

        # ---- [최종] 구간이 채워지기 전에는 생성기 값, 한 스텝 예측
        W = xhat[:M] if self.k > T + 1 else self.xstate[:M].copy()
        if c.predict:
            W = W + dt * (A11 @ W + u)

        # ---- [생성기] dXw = Aw Xw + Bw Uw
        Aw_x = np.append(A11 @ self.xstate[:M], -c.phi * self.xstate[M])
        self.xstate = self.xstate + dt * (Aw_x + np.append(u, 0.0))
        return W

    def step(self, rho, U):
        """한 스텝 + 진단. 출력이 비정상(nan/inf)이면 생성기 값(= IIR 갱신 후 값)으로 대체하고 센다."""
        t0 = time.perf_counter()
        W = self._step(rho, U)
        ms = (time.perf_counter() - t0) * 1e3
        d = self.diag
        d["n"] += 1; d["ms"] += ms; d["ms_max"] = max(d["ms_max"], ms)
        d["esc"] += int(self.escaped)
        if self.k > self.c.T + 1:
            d["sig_min"] = min(d["sig_min"], float(self.sig))
        if not np.all(np.isfinite(W)):
            d["fb"] += 1
            W = self.xstate[:len(W)].copy()
        self.W = np.asarray(W, dtype=float)
        psi = np.asarray(rho, dtype=float)
        self.xi = (float(U) + float(self.W @ psi)) / (1.0 + float(psi @ psi))     # 진단용
        return self.W


def make_law(name, W0, dt, lr):
    if name == "iir":
        return IIRLaw(W0, dt, lr)
    if name == "mhla":
        return MHLA(W0, dt, lr, MHLAConfig())
    raise ValueError(f"모르는 학습법: {name}")


# ===========================================================================
#  [4] POSITION CONTROLLER  —  HJI 크리틱.  플랜트를 모른다.
# ===========================================================================
class PositionHJI:
    """위치 루프: 보안 제어 u, 최적 공격 mu*, 회귀 벡터 rho, 비용 U, 가중치 W.
    모델은 이중 적분기 (A, B).  중력은 여기서 더하지 않는다 ([6] 에서만)."""

    def __init__(self, dt, gamma, Q, R, T, law_name, lr, W0):
        self.dt = float(dt)
        self.gamma = float(gamma)
        self.Q, self.R, self.T = np.asarray(Q, float), np.asarray(R, float), np.asarray(T, float)
        self.A = np.block([[np.zeros((3, 3)), np.eye(3)], [np.zeros((3, 3)), np.zeros((3, 3))]])
        self.B = np.vstack([np.zeros((3, 3)), np.eye(3)])
        self.law = make_law(law_name, W0, dt, lr)
        # 진단
        self.last_rho = np.zeros(3)
        self.last_U = 0.0

    @property
    def W(self):
        return self.law.W

    def step(self, x, x_r, a_r, learn=True):
        """반환: (e, u, mu_opt, u_chk).  u_chk = u + a_r  (중력 없음)"""
        e = x - x_r
        ep, ev = e[0:3], e[3:6]
        Gphi = np.vstack([np.hstack([2.0 * ep, np.zeros(3)]),
                          np.hstack([np.zeros(3), 2.0 * ev]),
                          np.hstack([ev, ep])])
        gV = Gphi.T @ self.W
        Bt_gV = self.B.T @ gV
        u = -0.5 * np.linalg.solve(self.R, Bt_gV)                    # 보안 제어 정책
        w = 0.5 / self.gamma ** 2 * np.linalg.solve(self.T, Bt_gV)   # 최적 FDI 공격
        e_dot = self.A @ e + self.B @ u + self.B @ w
        rho = Gphi @ e_dot
        U = float(e @ self.Q @ e + u @ self.R @ u - self.gamma ** 2 * (w @ self.T @ w))
        if learn:
            self.law.step(rho, U)
        self.last_rho = rho.copy()
        self.last_U = U
        return e, u, w, u + a_r


# ===========================================================================
#  [5] ATTACK  —  FDI 공격 신호.  위치 루프 가상 제어입력에 더해진다.
# ===========================================================================
class FDIAttack:
    def __init__(self, enabled, mode, t0, t1, ramp, gain, amp, freq, opt_scale):
        self.enabled, self.mode = enabled, mode
        self.t0, self.t1, self.ramp, self.gain = t0, t1, ramp, gain
        self.amp, self.freq, self.opt_scale = amp, freq, opt_scale
        self.on = 0

    def step(self, t, mu_opt):
        """t: 궤적 시작 기준 시각.  반환 mu (NED, m/s^2)."""
        if not self.enabled:
            self.on = 0
            return np.zeros(3)
        if t < self.t0 or t > self.t1:
            g, self.on = 0.0, 0
        else:
            r = max(self.ramp, 1e-6)
            g, self.on = min(1.0, (t - self.t0) / r, (self.t1 - t) / r), 1
        if self.mode == "sine":
            ua = np.zeros(3); tt = t - self.t0
            for k in range(3):
                fs = self.freq[k]
                if fs:
                    ua[k] = self.amp[k] / len(fs) * sum(
                        math.sin(2.0 * math.pi * fq * tt + 1.3 * j) for j, fq in enumerate(fs))
        elif self.mode == "opt":
            ua = self.opt_scale * np.asarray(mu_opt, dtype=float)
        else:
            raise ValueError(f"모르는 공격: {self.mode}")
        return self.gain * g * ua


# ===========================================================================
#  [6] ATTITUDE RESOLUTION  —  식 (10)(11).  중력은 여기서만 더한다.
# ===========================================================================
def accel_to_attitude(u_ned, yaw_ned, veh, tilt_max_deg=None, thrust_min=None, thrust_max=None):
    """NED 가속도 명령 -> (목표 오일러각 NED, 정규화 추력).
        u_enu = [u_E, u_N, -u_D] + [0, 0, g]
        psi = pi/2 - yaw_ned
        theta_xd = arcsin((u1 S_psi - u2 C_psi)/||u||),  theta_yd = arctan((u1 C_psi + u2 S_psi)/u3)
        F = hover_thrust * ||u|| / g     (||u|| = g 이면 호버 추력)
    NED 오일러:  roll = theta_xd,  pitch = -theta_yd"""
    tilt_max_deg = TILT_MAX_DEG if tilt_max_deg is None else tilt_max_deg
    thrust_min = THRUST_MIN if thrust_min is None else thrust_min
    thrust_max = THRUST_MAX if thrust_max is None else thrust_max
    ue = np.array([u_ned[1], u_ned[0], -u_ned[2] + G_ACC])
    n = float(np.linalg.norm(ue))
    if n < 1e-6:
        return np.array([0.0, 0.0, yaw_ned]), veh.hover_thrust
    psi = math.pi / 2.0 - yaw_ned
    sx = (ue[0] * math.sin(psi) - ue[1] * math.cos(psi)) / n
    thx = math.asin(max(-1.0, min(1.0, sx)))
    thy = math.atan2(ue[0] * math.cos(psi) + ue[1] * math.sin(psi), ue[2])
    lim = math.radians(tilt_max_deg)
    thx = max(-lim, min(lim, thx))
    thy = max(-lim, min(lim, thy))
    thr = veh.hover_thrust * n / G_ACC
    thr = max(thrust_min, min(thrust_max, thr))
    return np.array([thx, -thy, yaw_ned]), thr


# ===========================================================================
#  [7] DESIRED-ATTITUDE DIFFERENTIATOR  —  목표 자세 Th_d 의 1·2차 미분 (선형 3차)
# ===========================================================================
class AttitudeDiff:
    """선형 3차 미분기.  축마다  x''' = wn^3 (Th_d - x) - 3 wn^2 x' - 3 wn x''   (wn = 2 pi fn)
    전달함수 wn^3/(s+wn)^3 를 통과한 Th_d 의 1·2차 미분을 (dTh_d, ddTh_d) 로 낸다.
    tick 사이 입력을 고정한 정확한 이산화 (ZOH, 행렬지수 1 회 계산).  첫 입력에서 x = Th_d, x' = x'' = 0 으로 시작.
    출력은 tick 구간 평균 ((x_k+1 - x_k)/dt, (x'_k+1 - x'_k)/dt): 끝 순간 값은 계단 입력 때문에 x'' 에 치우침이 남는다
    (기울기 입력에서 0 이 아님). 구간 평균은 치우침이 없고, 계단 입력의 반 샘플 지연과 상쇄되어 시각 t_k 에 맞는다.
    step(Th_d) -> (dTh_d, ddTh_d)"""

    def __init__(self, dt, fn):
        self.dt, self.fn = float(dt), float(fn)
        wn = 2.0 * math.pi * self.fn
        M = np.zeros((4, 4))
        M[0, 1] = 1.0; M[1, 2] = 1.0
        M[2, :3] = [-wn ** 3, -3.0 * wn ** 2, -3.0 * wn]
        M[2, 3] = wn ** 3                               # 입력 열 (ZOH 를 위한 확장 행렬)
        E = _expm(M * self.dt)
        self.Ad, self.Bd = E[:3, :3], E[:3, 3]
        self.z = None                                   # 축마다 [x, x', x''] (3 x 3)

    def step(self, Th_d):
        u = np.asarray(Th_d, float)
        if self.z is None:
            self.z = np.zeros((3, 3)); self.z[:, 0] = u
        z0 = self.z
        self.z = z0 @ self.Ad.T + np.outer(u, self.Bd)
        return (self.z[:, 0] - z0[:, 0]) / self.dt, (self.z[:, 1] - z0[:, 1]) / self.dt


def _expm(M):
    """행렬지수 (스케일링·제곱 + 테일러 16 항).  작은 행렬 전용."""
    nrm = float(np.max(np.sum(np.abs(M), axis=1)))
    k = int(math.ceil(math.log2(nrm / 0.5))) if nrm > 0.5 else 0
    A = M / (2.0 ** k)
    E = np.eye(len(M)); T = np.eye(len(M))
    for i in range(1, 17):
        T = T @ A / i; E = E + T
    for _ in range(k):
        E = E @ E
    return E


# ===========================================================================
#  [8] ATTITUDE CONTROLLER  —  HJB 크리틱 + 원고 피드포워드
# ===========================================================================
class AttitudeHJB:
    """자세 루프.  원고 u_a = u_bar + I(Th) Th_d'' + C(Th, Th') Th_d'
        피드백 u_t (= u_bar, HJB 크리틱) + 피드포워드 u_ff = J Th_d'' + C Th_d'.
        Th_d 는 위치 루프 가상 입력(공격 mu 포함)을 분해한 목표 자세 [6], Th_d', Th_d'' 는 미분기 [7] 의 두 출력.
    반환 동체 토크 tau_b = T^-T (u_t + u_ff)."""

    def __init__(self, dt, I_bar, Q_bar, R_bar, ut_max, law_name, lr, Wb0, veh):
        self.dt = float(dt)
        self.I = np.asarray(I_bar, float)
        self.Q_bar, self.R_bar = np.asarray(Q_bar, float), np.asarray(R_bar, float)
        self.ut_max = float(ut_max)
        self.law = make_law(law_name, Wb0, dt, lr)
        self.veh = veh
        # 진단
        self.last_rho = np.zeros(3); self.last_U = 0.0
        self.u_t = np.zeros(3); self.u_ff = np.zeros(3); self.tau_fb = np.zeros(3); self.tau_ff = np.zeros(3)

    @property
    def W_bar(self):
        return self.law.W

    def feedback(self, Th, Th_dot, Th_d, dTh_d, learn):
        """HJB 피드백 u_t (오일러각 일반화 토크) 와 자세 오차.  가중치 갱신은 learn 일 때만."""
        e_Th = Th - Th_d
        e_Om = Th_dot - dTh_d
        e_bar = np.hstack([e_Th, e_Om])
        J = compute_J(Th, self.I)
        C = compute_C(Th, Th_dot, self.I)
        A_bar = np.block([[np.zeros((3, 3)), np.eye(3)], [np.zeros((3, 3)), -np.linalg.solve(J, C)]])
        B_bar = np.vstack([np.zeros((3, 3)), np.linalg.inv(J)])
        Gphb = np.vstack([np.hstack([2.0 * e_Th, np.zeros(3)]),
                          np.hstack([np.zeros(3), 2.0 * e_Om]),
                          np.hstack([e_Om, e_Th])])
        gVb = Gphb.T @ self.W_bar
        u_t = -0.5 * np.linalg.solve(self.R_bar, B_bar.T @ gVb)
        u_t = np.clip(u_t, -self.ut_max, self.ut_max)
        eb_dot = A_bar @ e_bar + B_bar @ u_t
        rho = Gphb @ eb_dot
        U = float(e_bar @ self.Q_bar @ e_bar + u_t @ self.R_bar @ u_t)
        if learn:
            self.law.step(rho, U)
        self.last_rho = rho.copy(); self.last_U = U
        return e_bar, u_t, J, C

    def step(self, Th, Th_dot, Th_d, dTh_d, ddTh_d, learn):
        """반환: (e_att(3), u_t, tau_b).  tau_b 는 피드백 + 피드포워드의 동체 토크."""
        e_bar, u_t, J, C = self.feedback(Th, Th_dot, Th_d, dTh_d, learn)
        u_ff = J @ np.asarray(ddTh_d, float) + C @ np.asarray(dTh_d, float)
        T = T_euler(Th)
        try:
            tau_fb = np.linalg.solve(T.T, u_t)
            tau_ff = np.linalg.solve(T.T, u_ff)
        except np.linalg.LinAlgError:
            tau_fb = np.zeros(3); tau_ff = np.zeros(3)
        self.u_t, self.u_ff, self.tau_fb, self.tau_ff = u_t, u_ff, tau_fb, tau_ff
        return e_bar[:3].copy(), u_t, tau_fb + tau_ff


# ===========================================================================
#  [10] SAFETY  —  한계값과 판정
# ===========================================================================
class Safety:
    def __init__(self):
        self.acc_limit = ACC_LIMIT
        self.tq_lim = np.array([TQ_LIMIT_XY, TQ_LIMIT_XY, TQ_LIMIT_Z])
        self.att_abort = math.radians(ATT_ABORT_DEG)
        self.stale_sec = STALE_SEC

    def clip_acc(self, a):
        n = float(np.linalg.norm(a))
        return a * (self.acc_limit / n) if n > self.acc_limit else a

    def clip_torque(self, tau_b):
        return np.clip(tau_b, -self.tq_lim, self.tq_lim)

    def att_exceeded(self, e_att):
        return float(np.linalg.norm(e_att[:2])) > self.att_abort

    def stale(self, st, now):
        return st.t_rx is not None and (now - st.t_rx) > self.stale_sec


# ===========================================================================
#  [11] PLATFORM  —  isaac / real.  노드 입장에서 다른 것은 이 블록뿐이다.
# ===========================================================================
class IsaacPlatform:
    """Isaac Sim + PX4 SITL.
      정규화   : 명목 토크 -> 관성비 -> Pegasus 로터 모델 역 -> PX4 믹서 역  (Saxion px4InverseSITL 방식)
      조종사 대역 : 시동, 자동 이륙, OFFBOARD 전환, 착륙 명령을 사람 대신 보낸다
      진단     : 실시간 배율 RTF"""
    name = "isaac"
    # Pegasus / PX4 SITL 내부 상수 (Q250 등가 기체, 런처 isaac_pegasus_q250*.py 와 일치해야 한다)
    KF_ROTOR = 8.3058e-06                       # 추력 계수 (추력 권한 40.2 N)
    KM_ROTOR = 3.24e-7                          # 요 반토크 계수 (요 G 37.3)  = 런처 Q250_KM
    W_SCALE, W_ZERO = 1000.0, 100.0             # Pegasus 모터 사상  w = W_SCALE u + W_ZERO
    THR_MDL_FAC = 0.78                          # PX4 THR_MDL_FAC: t = f u^2 + (1-f) u
    ROTOR_XY_PX4 = [(0.1515, 0.245), (-0.1515, -0.1875), (0.1515, -0.245), (-0.1515, 0.1875)]   # PX4 가 믿는 위치 FRD
    # Pegasus 실제 로터 위치 FRD [m], 총 질량중심 기준 (= 실행 중 로터 위치 − 질량중심. 런처 [6-6] `[질량중심]` 출력, 2026-11-10)
    #   몸체 원점 기준 USD 값 [(0.1380, 0.2067), (-0.1251, -0.2188), (0.1380, -0.2026), (-0.1242, 0.2223)] 을 쓰면
    #   프로펠러 질량으로 옮겨진 질량중심 (+0.584, +0.160) mm 와 PhysX 가 관절 위치로 옮긴 로터(최대 0.62 mm) 때문에
    #   호버에서 외란 약 (+0.004, −0.008) N m 가 생겨 위치 오차 0.3 m 가 남았다 (docs/code_review_20261110.md A)
    ROTOR_XY_PHYS = [(0.13702, 0.20658), (-0.12558, -0.21885), (0.13773, -0.20338), (-0.12508, 0.22184)]
    ROTOR_KM = [0.05, 0.05, -0.05, -0.05]       # PX4 CA_ROTORi_KM
    I_TOTAL = [0.0219, 0.0226, 0.0369]          # Isaac 기체 총관성 (프로펠러 포함)

    def __init__(self, veh):
        self.veh = veh
        self.takeoff_alt = SIM_TAKEOFF_ALT
        self.hold_before_land = SIM_HOLD_BEFORE_LAND
        self._build_mixer()
        self.pilot_stage = "wait"       # wait -> arm -> takeoff -> climb -> offboard -> flying -> hold -> land -> done
        self.pilot_t = 0.0              # 재시도 간격용
        self.stage_t = 0.0              # 현재 단계에 머문 시간 (시간 제한용)
        self.stage_warned = False
        self.nodata_t = 0.0
        self.rtf_t0 = None; self.rtf = NAN
        self.last_u = np.zeros(4)

    # ---- 정규화 ------------------------------------------------------------
    def _thr_inv(self, t):
        f = self.THR_MDL_FAC
        if f < 1e-6:
            return t
        return (-(1.0 - f) + (max((1.0 - f) ** 2 + 4.0 * f * max(t, 0.0), 0.0)) ** 0.5) / (2.0 * f)

    def _build_mixer(self):
        a = np.array([0.0, 0.0, -1.0]); ct = 6.5
        B = np.zeros((6, 4)); A = np.zeros((4, 4))
        sgn = [1.0 if k > 0 else -1.0 for k in self.ROTOR_KM]
        for i, ((px, py), km) in enumerate(zip(self.ROTOR_XY_PX4, self.ROTOR_KM)):
            p = np.array([px, py, 0.0])
            B[0:3, i] = ct * np.cross(p, a) - ct * km * a
            B[3:6, i] = ct * a
        for i, (px, py) in enumerate(self.ROTOR_XY_PHYS):
            A[:, i] = [-py * self.KF_ROTOR, px * self.KF_ROTOR, sgn[i] * self.KM_ROTOR, self.KF_ROTOR]
        mix = np.linalg.pinv(B)
        rp = lambda c: np.sqrt(np.sum(mix[:, c] ** 2) / (np.sum(np.abs(mix[:, c]) > 1e-3) / 2.0))
        s_rp = max(rp(0), rp(1)); s_y = mix[:, 2].max()
        s_t = np.sum(np.abs(mix[:, 5])) / np.sum(np.abs(mix[:, 5]) > 1e-7)
        M = np.c_[mix[:, 0] / s_rp, mix[:, 1] / s_rp, mix[:, 2] / s_y, -mix[:, 5] / s_t]
        self.Minv = np.linalg.inv(M)
        self.Ainv = np.linalg.inv(A)
        self.iratio = np.asarray(self.I_TOTAL, float) / np.diag(self.veh.I)

    def normalize(self, tau_b, thr):
        """(동체 토크 [N m], 정규화 추력) -> (PX4 정규화 토크 [-1,1]^3, 정규화 추력 [0,1])"""
        tau_r = self.iratio * tau_b
        w_h = self.W_SCALE * self._thr_inv(float(thr)) + self.W_ZERO
        F = 4.0 * self.KF_ROTOR * w_h * w_h
        w2 = np.maximum(self.Ainv @ np.r_[tau_r, F], 0.0)
        u = (np.sqrt(w2) - self.W_ZERO) / self.W_SCALE
        t_mot = self.THR_MDL_FAC * u * u + (1.0 - self.THR_MDL_FAC) * u
        c = self.Minv @ t_mot
        self.last_u = u
        return np.clip(c[:3], -1.0, 1.0), float(np.clip(c[3], 0.0, 1.0))

    # ---- 조종사 대역 ------------------------------------------------------------
    PILOT_HELP = {
        "data": "PX4 토픽이 안 온다 — PX4 SITL 과 MicroXRCEAgent(DDS) 가 실행 중인지, ROS_DOMAIN_ID 가 같은지 확인",
        "wait": "위치 추정이 유효해지지 않는다 — PX4 터미널의 EKF/GPS 메시지, Isaac 시뮬레이션이 재생(Play) 중인지 확인",
        "arm": "시동 거부 — PX4 터미널의 'Arming denied' / 'Preflight Fail' 이유 확인 (예: Battery unhealthy 면 PX4 재시작)",
        "takeoff": "자동 이륙 모드로 안 들어간다 — PX4 터미널의 'Takeoff denied' 등 이유 확인",
        "climb": "이륙 고도에 도달하거나 멈추지 못한다 — Isaac 화면에서 기체가 뜨는지, PX4 nav_state 확인",
        "offboard": "OFFBOARD 전환 거부 — setpoint 가 PX4 에 닿는지 (DDS 에이전트, 토픽 이름) 확인",
        "start": "OFFBOARD 인데 노드가 시작하지 않는다 — 위 '[전환]' 메시지와 '이미 OFFBOARD 상태' 경고 확인",
        "land": "착륙 모드로 안 들어간다 — PX4 터미널 확인",
    }

    def _go(self, stage):
        self.pilot_stage, self.pilot_t, self.stage_t, self.stage_warned = stage, 0.0, 0.0, False

    def _timeout(self, key, t, fsm, say, link=None):
        """시간 제한 검사. 1/3 지나면 한 번 경고, 다 지나면 실패로 끝낸다 (공중이면 착륙 명령)."""
        lim = SIM_TIMEOUT[key]
        if t >= lim:
            if link is not None:
                link.cmd_land()
            fsm.fail(f"조종사 대역 '{key}' 단계 {lim:.0f} s 초과. {self.PILOT_HELP[key]}")
            self.pilot_stage = "done"
            return True
        if t >= lim / 3.0 and not self.stage_warned:
            self.stage_warned = True
            say("warn", f"조종사 대역: '{key}' 단계 {t:.0f} s 째 진행 안 됨 ({lim:.0f} s 에 중단). {self.PILOT_HELP[key]}")
        return False

    def no_data(self, fsm, dt, say):
        """PX4 상태·위치를 아직 하나도 못 받았을 때 (노드 tick 이 일찍 돌아가는 경우)."""
        self.nodata_t += dt
        if self.pilot_stage == "wait":
            self._timeout("data", self.nodata_t, fsm, say)

    def pilot_step(self, fsm, st, link, dt, say):
        """사람 조종사가 할 일을 명령으로 대신한다.  노드의 상태 기계는 이것을 모른다.
        say(level, msg): 노드의 출력 함수.  각 단계에 시간 제한 (SIM_TIMEOUT)."""
        self.pilot_t += dt
        self.stage_t += dt
        s = self.pilot_stage
        if s == "wait":
            if st.ok and st.xy_valid and st.z_valid and fsm.phase is Phase.IDLE and self.stage_t > 2.0:
                self._go("arm")
                self.ground_z = st.p[2]
                if not st.armed:
                    link.cmd_arm(); say("info", "조종사 대역: 시동")
            else:
                self._timeout("wait", self.stage_t, fsm, say)
        elif s == "arm":
            if st.armed:
                self._go("takeoff")
                link.cmd_takeoff(st.ref_alt + self.takeoff_alt); say("info", f"조종사 대역: 자동 이륙 {self.takeoff_alt:.1f} m")
            elif not self._timeout("arm", self.stage_t, fsm, say) and self.pilot_t > 2.0:
                self.pilot_t = 0.0; link.cmd_arm()
        elif s == "takeoff":
            if st.nav_state == NAV_TAKEOFF:
                self._go("climb")
            elif not self._timeout("takeoff", self.stage_t, fsm, say, link) and self.pilot_t > 2.0:
                self.pilot_t = 0.0; link.cmd_takeoff(st.ref_alt + self.takeoff_alt)
        elif s == "climb":
            # 이륙이 끝나면 PX4 는 AUTO.LOITER 로 간다. 고도가 맞고 멈추면 OFFBOARD 전환
            alt_ok = abs((self.ground_z - st.p[2]) - self.takeoff_alt) < 0.5
            if st.nav_state == NAV_LOITER and alt_ok and np.linalg.norm(st.v) < 0.3 and self.stage_t > 1.0:
                self._go("offboard")
                link.cmd_offboard(); say("info", "조종사 대역: OFFBOARD 전환")
            else:
                self._timeout("climb", self.stage_t, fsm, say, link)
        elif s == "offboard":
            if st.nav_state == NAV_OFFBOARD:
                self._go("flying")
            elif not self._timeout("offboard", self.stage_t, fsm, say, link) and self.pilot_t > 1.0:
                self.pilot_t = 0.0; link.cmd_offboard()
        elif s == "flying":
            if fsm.phase is Phase.HOLD:
                self._go("hold")
            elif fsm.phase is Phase.IDLE:
                self._timeout("start", self.stage_t, fsm, say, link)
        elif s == "hold":
            if self.stage_t >= self.hold_before_land:
                self._go("land")
                link.cmd_land(); say("info", "조종사 대역: 착륙 명령 (OFFBOARD 해제)")
        elif s == "land":
            if st.nav_state == NAV_LAND or fsm.phase is Phase.DONE:
                self.pilot_stage = "done"
            elif not self._timeout("land", self.stage_t, fsm, say) and self.pilot_t > 1.0:
                self.pilot_t = 0.0; link.cmd_land()

    # ---- 진단 ------------------------------------------------------------
    def diag(self, st, now):
        if st.t_px4 is None:
            return
        if self.rtf_t0 is None:
            self.rtf_t0 = (st.t_px4, now); return
        d_wall = now - self.rtf_t0[1]
        if d_wall > 1.0:
            self.rtf = ((st.t_px4 - self.rtf_t0[0]) / 1e6) / d_wall

    def status_extra(self):
        return f"RTF={self.rtf:.2f}  대역={self.pilot_stage}"

    def describe(self):
        return (f"Isaac/PX4 SITL — phys 정규화 (KF {self.KF_ROTOR:g}, KM {self.KM_ROTOR:g}, "
                f"관성비 {np.round(self.iratio, 3)}), 조종사 대역 이륙 {self.takeoff_alt:.1f} m")


class RealPlatform:
    """실기체 (Pixhawk 6C Mini + Jetson).
      정규화 : 실측 권한.  tau_n = (tau_b / I) / G,  추력은 호버 추력 기준으로 이미 정규화됨
      조종사 : 사람 (RC).  대역 없음"""
    name = "real"

    def __init__(self, veh):
        if veh.G is None:
            raise ValueError("real 플랫폼에는 VehicleParams.G 가 필요하다")
        self.veh = veh
        self.G = np.asarray(veh.G, float)
        self.I_diag = np.diag(veh.I)

    def normalize(self, tau_b, thr):
        alpha = tau_b / self.I_diag                 # 각가속도 [rad/s^2]
        return np.clip(alpha / self.G, -1.0, 1.0), float(np.clip(thr, 0.0, 1.0))

    def pilot_step(self, fsm, st, link, dt, say):
        pass                    # 실기체: 사람 조종사가 한다

    def no_data(self, fsm, dt, say):
        pass                    # 실기체: 데이터가 올 때까지 기다린다

    def diag(self, st, now):
        pass

    def status_extra(self):
        return ""

    def describe(self):
        return f"실기체 — 권한 정규화 (C_F {self.veh.C_F:g} N, G {self.G})"


def make_platform(name, veh):
    return {"isaac": IsaacPlatform, "real": RealPlatform}[name](veh)


# ===========================================================================
#  [13] FLIGHT PROCEDURE  —  비행 단계 phase 와 제어 모드 ctrl_mode
# ===========================================================================
class Phase(Enum):
    IDLE = auto()
    ALIGN = auto()
    TRACK = auto()
    HOLD = auto()
    DONE = auto()


class FlightProcedure:
    """phase: 비행의 어느 단계인가.  ctrl_mode: PX4 계층을 어디까지 우리가 대신하는가 (px4/pos/att/tq).
    조종사(또는 대역)가 OFFBOARD 로 넣으면 시작하고, 해제하면 끝난다."""

    def __init__(self, traj, ctrl_mode_target, dt):
        self.traj = traj
        self.target = ctrl_mode_target
        self.dt = float(dt)
        self.align_time, self.tq_start = ALIGN_TIME, TQ_START_TIME
        self.phase = Phase.IDLE
        self.ctrl_mode = "px4"
        self.t_phase = 0.0
        self.t_traj = 0.0
        self.start_p = None; self.yaw = 0.0
        self.hold_p = None
        self.reason = ""
        self.safety_trip = False
        self.tq_reached = False        # 토크 권한까지 넘긴 적이 있는가 (기록·요약용)
        self.failed = False            # 비행 절차를 진행하지 못하고 끝났는가 (조종사 대역 시간 초과 등)
        self.events = []            # (레벨, 메시지) — 노드가 꺼내 출력한다
        self.seen_not_ob = False    # 시동된 상태에서 OFFBOARD 가 아닌 모드를 본 적이 있는가 (진입 '순간' 을 잡기 위해)
        self._warned_stale_ob = False

    def _say(self, msg, level="info"):
        self.events.append((level, msg))

    def _to(self, phase, msg=""):
        self.phase, self.t_phase = phase, 0.0
        if msg:
            self._say(msg, "warn" if phase in (Phase.HOLD, Phase.DONE) else "info")

    def update(self, st):
        """매 주기 상태 전이.  st: VehicleState"""
        self.t_phase += self.dt
        in_ob = st.nav_state == NAV_OFFBOARD
        if self.phase is Phase.IDLE:
            # 시작 조건: 시동된 기체가 OFFBOARD 가 아닌 모드(조종사의 Position 등)에 있다가 OFFBOARD 로 '들어오는 순간'.
            #   노드를 켰을 때 이미 OFFBOARD 였던 경우(이전 실행이 남긴 상태, 땅 위 시동 해제 등)는 시작하지 않는다.
            if st.ok and st.armed and not in_ob:
                self.seen_not_ob = True
            if in_ob and not self.seen_not_ob and not self._warned_stale_ob:
                self._warned_stale_ob = True
                self._say("PX4 가 이미 OFFBOARD 상태다 (이전 실행이 남긴 상태). 시작하지 않고 기다린다 — "
                          "시동 후 다른 모드에서 OFFBOARD 로 전환해야 시작한다.", "warn")
            if st.ok and st.xy_valid and st.z_valid and st.armed and in_ob and self.seen_not_ob:
                self.start_p = st.p.copy(); self.yaw = st.heading
                self.traj.start(self.start_p, self.yaw)
                self._to(Phase.ALIGN, f"OFFBOARD 진입. 시작점 NED ({st.p[0]:.2f}, {st.p[1]:.2f}, {st.p[2]:.2f}), "
                                      f"heading {math.degrees(self.yaw):.1f} deg. {self.align_time:.0f} s 정렬")
            return
        if self.phase is Phase.DONE:
            return
        if not st.armed:
            self.reason = self.reason or "시동 해제 (착륙 또는 추락)"
            self._to(Phase.DONE, "시동이 해제됐다. 종료한다.")
            return
        if not in_ob:
            self.reason = self.reason or "조종사가 OFFBOARD 해제"
            self._to(Phase.DONE, f"OFFBOARD 이탈 ({NAV_NAMES.get(st.nav_state, st.nav_state)}). 종료한다.")
            return
        if self.phase is Phase.ALIGN:
            if self.t_phase >= self.align_time:
                self.t_traj = 0.0
                self.ctrl_mode = {"px4": "px4", "pos": "pos", "att": "att", "tq": "att"}[self.target]
                self._to(Phase.TRACK, f"궤적 시작 ({self.traj.describe()}). 제어 모드 {self.ctrl_mode}"
                                      + (f", {self.tq_start:.0f} s 뒤 토크 인계" if self.target == "tq" else ""))
            return
        if self.phase is Phase.TRACK:
            self.t_traj += self.dt
            if self.target == "tq" and self.ctrl_mode == "att" and self.t_traj >= self.tq_start:
                self.ctrl_mode = "tq"; self.tq_reached = True
                self._say("토크 권한 인계. PX4 에는 제어 배분만 남는다.", "warn")
            if self.traj.done(self.t_traj):
                self.hold_p = self.traj.end_point()
                self.ctrl_mode = "px4"
                self.reason = "궤적 완료"
                self._to(Phase.HOLD, f"궤적 완료. 마지막 기준점에서 PX4 위치 제어로 유지한다. "
                                     f"조종사는 Position 모드로 전환 후 착륙할 것.")
            return
        # HOLD: 아무것도 하지 않는다. 조종사가 해제할 때까지.

    def fail(self, reason):
        """비행 절차를 더 진행할 수 없다 (시뮬레이터 조종사 대역의 시간 초과 등).  실패로 끝낸다."""
        if self.phase is Phase.DONE:
            return
        self.failed = True
        self.reason = f"실패: {reason}"
        self.phase, self.t_phase = Phase.DONE, 0.0
        self._say(f"실패 — {reason}", "error")

    def trip(self, reason, p_now):
        """안전장치: 우리 계층을 전부 내리고 현재 위치에서 PX4 위치 제어로."""
        if self.phase in (Phase.ALIGN, Phase.TRACK):
            self.hold_p = np.asarray(p_now, float).copy()
            self.ctrl_mode = "px4"
            self.safety_trip = True
            self.reason = f"안전장치: {reason}"
            self._to(Phase.HOLD, f"안전장치 작동 ({reason}). PX4 위치 제어로 되돌린다. "
                                 f"조종사는 Position 모드로 전환 후 착륙할 것.", )
            self.events[-1] = ("error", self.events[-1][1])

    @property
    def tracking(self):
        return self.phase is Phase.TRACK

    @property
    def ours(self):
        """우리 제어기가 명령을 만드는가 (px4 기준선이 아닌 TRACK)"""
        return self.phase is Phase.TRACK and self.ctrl_mode != "px4"

    def command(self):
        """보낼 명령 종류: 'pos' | 'acc' | 'att' | 'tq' | None"""
        if self.phase in (Phase.IDLE, Phase.ALIGN, Phase.HOLD):
            return "pos"
        if self.phase is Phase.TRACK:
            return {"px4": "pos", "pos": "acc", "att": "att", "tq": "tq"}[self.ctrl_mode]
        return None


# ===========================================================================
#  [14] LOGGING  —  CSV, attack.csv, 콘솔 요약
# ===========================================================================
LOG_HEADER = ("t,state,ctrl_mode,nav,armed,x,y,z,ref_x,ref_y,ref_z,err,"
              "vx,vy,vz,ref_vx,ref_vy,ref_vz,ax,ay,az,ufb_x,ufb_y,ufb_z,W1,W2,W3,mode,"
              "xi,psi1,psi2,psi3,Ucost,sig,dWstar,thd1,thd2,thd3,th1,th2,th3,thr,"
              "wb1,wb2,wb3,ua1,ua2,ua3,tb1,tb2,tb3,eth1,eth2,eth3,sigatt,tqon,tn1,tn2,tn3,dWbstar,"
              "phib1,phib2,phib3,Ubcost,atk_x,atk_y,atk_z,t_traj,tick_ms,"
              "n_pos,n_att,n_rate,age_pos,age_att,age_rate,ts_pos,ts_att,ts_rate,"
              "dthd1,dthd2,dthd3,ddthd1,ddthd2,ddthd3,uff1,uff2,uff3\n")


class FlightLog:
    """CSV 열 'state' 에는 비행 단계(phase) 이름이 들어간다 (IDLE/ALIGN/TRACK/HOLD/DONE). 옛 분석 도구와의 호환을 위해 열 이름은 state 로 둔다."""
    def __init__(self, path):
        self.path = path
        self.f = open(path, "w", buffering=1)
        self.f.write(LOG_HEADER)
        self.fa = open(str(path).replace(".csv", "_attack.csv"), "w", buffering=1)
        self.fa.write("t,ax,ay,az,on,W1,W2,W3,Wb1,Wb2,Wb3\n")
        self.cnt_prev = {k: 0 for k in SAMPLE_KEYS}     # 직전 행의 새 샘플 누적 수

    @staticmethod
    def _v(a, fmt=".4f"):
        return ",".join(format(float(x), fmt) for x in a)

    def row(self, t, fsm, st, ref, err, u_cmd, u_fb, pos, att, Th_d, thr, e_att, tau_b, tau_n,
            Wstar, Wbstar, mu, tick_ms, now, dTh_d, ddTh_d):
        v = self._v
        sig_pos = getattr(pos.law, "sig", 0.0)          # MH-LA 면 sigma_min(Pi), IIR 이면 0 (옛 열과 같은 뜻)
        sig_att = getattr(att.law, "sig", att.law.xi)   # MH-LA 면 sigma_min, IIR 이면 잔차 xi
        self.f.write(
            f"{t:.3f},{fsm.phase.name},{fsm.ctrl_mode},{st.nav_state},{int(st.armed)},"
            f"{v(st.p, '.6f')},{v(ref.p)},{err:.4f},{v(st.v, '.6f')},{v(ref.v)},{v(u_cmd)},{v(u_fb)},"
            f"{v(pos.W, '.8f')},{int(fsm.ours)},{pos.law.xi:.6e},{v(pos.last_rho, '.6e')},{pos.last_U:.6e},"
            f"{sig_pos:.6e},{float(np.linalg.norm(pos.W - Wstar)):.6e},"
            f"{v(Th_d)},{v(st.Th, '.6f')},{thr:.4f},{v(att.W_bar, '.8f')},{v(att.u_t + att.u_ff)},{v(tau_b)},"
            f"{v(e_att)},{sig_att:.6e},{int(fsm.ctrl_mode == 'tq')},{v(tau_n)},"
            f"{float(np.linalg.norm(att.W_bar - Wbstar)):.6e},{v(att.last_rho, '.6e')},{att.last_U:.6e},"
            f"{v(mu)},{fsm.t_traj:.3f},{tick_ms:.3f},{self._samples(st, now)},"
            f"{v(dTh_d, '.6f')},{v(ddTh_d, '.6f')},{v(att.u_ff, '.6f')}\n")

    def _samples(self, st, now):
        """새 샘플 수 n (직전 행 이후), 샘플 나이 age [ms], PX4 timestamp_sample 원값 ts [us].
        age = (tick 시각 - 수신 시각)[노드 monotonic] + (timestamp - timestamp_sample)[PX4 시계].
        두 시계가 달라 직접 빼지 않는다. PX4 발행 -> 노드 수신 구간(DDS poll 대기, 전송)은 빠지므로 하한이다."""
        n, age, ts = [], [], []
        for k in SAMPLE_KEYS:
            c = st.cnt[k]; n.append(str(c - self.cnt_prev[k])); self.cnt_prev[k] = c
            rx = st.rx[k]
            age.append("nan" if rx is None else f"{(now - rx) * 1e3 + st.lag[k] / 1e3:.3f}")
            ts.append("nan" if st.ts[k] is None else str(st.ts[k]))
        return ",".join(n + age + ts)

    def attack_row(self, t, mu, on, W, Wb):
        self.fa.write(f"{t:.3f},{self._v(mu)},{on},{self._v(W, '.5f')},{self._v(Wb, '.5f')}\n")

    def close(self):
        for f in (self.f, self.fa):
            if f and not f.closed:
                f.close()


# ===========================================================================
#  [12] PX4 INTERFACE  —  ROS 2 의존은 이 블록과 [15] 뿐
# ===========================================================================
SAMPLE_KEYS = ("pos", "att", "rate")   # vehicle_local_position / vehicle_attitude / vehicle_angular_velocity


@dataclass
class VehicleState:
    ok: bool = False                  # 상태·위치 메시지를 모두 받았는가
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    Th: np.ndarray = field(default_factory=lambda: np.zeros(3))      # NED 오일러
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))   # FRD 각속도
    nav_state: int = -1
    armed: bool = False
    failsafe: bool = False
    xy_valid: bool = False
    z_valid: bool = False
    heading: float = 0.0
    ref_alt: float = 0.0              # 로컬 원점 고도 AMSL (자동 이륙 명령용)
    t_rx: float = None                # 위치 수신 시각 (monotonic)
    t_px4: int = None                 # PX4 타임스탬프 [us]
    # 샘플 기록용 (제어에는 쓰지 않는다). 키는 SAMPLE_KEYS
    ts: dict = field(default_factory=lambda: {k: None for k in SAMPLE_KEYS})   # timestamp_sample [us]
    lag: dict = field(default_factory=lambda: {k: 0 for k in SAMPLE_KEYS})     # timestamp - timestamp_sample [us]
    rx: dict = field(default_factory=lambda: {k: None for k in SAMPLE_KEYS})   # 수신 시각 (monotonic)
    cnt: dict = field(default_factory=lambda: {k: 0 for k in SAMPLE_KEYS})     # 새 샘플 누적 수

    @property
    def x(self):
        return np.hstack([self.p, self.v])


try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy
    from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleStatus,
                              VehicleLocalPosition, VehicleAttitudeSetpoint, VehicleAttitude,
                              VehicleAngularVelocity, VehicleThrustSetpoint, VehicleTorqueSetpoint)
    ROS_OK = True
except ImportError:          # ROS 없는 환경 (재생 검증, 젠슨 계산 시간 측정)
    ROS_OK = False
    Node = object


class PX4Link:
    """토픽 연결, 수신 -> VehicleState, 송신 함수.  PX4 는 NED / FRD."""

    def __init__(self, node):
        self.node = node
        self.log = node.get_logger()
        qos = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT,
                         durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                         history=QoSHistoryPolicy.KEEP_LAST, depth=5)
        r = self._resolve
        self.pub_ocm = node.create_publisher(OffboardControlMode, r("/fmu/in/offboard_control_mode", "px4_msgs/msg/OffboardControlMode"), qos)
        self.pub_sp = node.create_publisher(TrajectorySetpoint, r("/fmu/in/trajectory_setpoint", "px4_msgs/msg/TrajectorySetpoint"), qos)
        self.pub_cmd = node.create_publisher(VehicleCommand, r("/fmu/in/vehicle_command", "px4_msgs/msg/VehicleCommand"), qos)
        self.pub_att = node.create_publisher(VehicleAttitudeSetpoint, r("/fmu/in/vehicle_attitude_setpoint", "px4_msgs/msg/VehicleAttitudeSetpoint"), qos)
        self.pub_thr = node.create_publisher(VehicleThrustSetpoint, r("/fmu/in/vehicle_thrust_setpoint", "px4_msgs/msg/VehicleThrustSetpoint"), qos)
        self.pub_tq = node.create_publisher(VehicleTorqueSetpoint, r("/fmu/in/vehicle_torque_setpoint", "px4_msgs/msg/VehicleTorqueSetpoint"), qos)
        node.create_subscription(VehicleStatus, r("/fmu/out/vehicle_status", "px4_msgs/msg/VehicleStatus"), self._cb_status, qos)
        node.create_subscription(VehicleLocalPosition, r("/fmu/out/vehicle_local_position", "px4_msgs/msg/VehicleLocalPosition"), self._cb_pos, qos)
        node.create_subscription(VehicleAttitude, r("/fmu/out/vehicle_attitude", "px4_msgs/msg/VehicleAttitude"), self._cb_att, qos)
        node.create_subscription(VehicleAngularVelocity, r("/fmu/out/vehicle_angular_velocity", "px4_msgs/msg/VehicleAngularVelocity"), self._cb_rate, qos)
        self.st = VehicleState()
        self._have_status = False; self._have_pos = False

    def _resolve(self, base, type_str):
        for _ in range(20):
            for name, types in self.node.get_topic_names_and_types():
                if type_str in types and (name == base or name.startswith(base + "_v")):
                    self.log.info(f"topic: {name}")
                    return name
            time.sleep(0.25)
        self.log.warn(f"topic 못 찾음, {base} 로 진행")
        return base

    def warn_extra_publishers(self):
        n = self.node.count_publishers(self.pub_sp.topic_name)
        if n > 1:
            self.log.error(f"'{self.pub_sp.topic_name}' 발행자 {n} 개. 명령이 충돌한다. 다른 노드를 끌 것.")

    def _us(self):
        return int(self.node.get_clock().now().nanoseconds / 1000)

    # ---- 수신 -------------------------------------------------------------
    def _cb_status(self, m):
        self.st.nav_state = int(m.nav_state)
        self.st.armed = int(m.arming_state) == ARMING_ARMED
        self.st.failsafe = bool(getattr(m, "failsafe", False))
        self._have_status = True
        self.st.ok = self._have_status and self._have_pos

    def _cb_pos(self, m):
        self.st.p = np.array([m.x, m.y, m.z], dtype=float)
        self.st.v = np.array([m.vx, m.vy, m.vz], dtype=float)
        self.st.xy_valid, self.st.z_valid = bool(m.xy_valid), bool(m.z_valid)
        self.st.heading = float(getattr(m, "heading", 0.0))
        self.st.ref_alt = float(getattr(m, "ref_alt", 0.0))
        self.st.t_rx = time.monotonic()
        self.st.t_px4 = int(m.timestamp)
        self._sample("pos", m)
        self._have_pos = True
        self.st.ok = self._have_status and self._have_pos

    def _cb_att(self, m):
        q = m.q
        self.st.Th = quat_to_euler(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        self._sample("att", m)

    def _cb_rate(self, m):
        self.st.omega = np.array([float(m.xyz[0]), float(m.xyz[1]), float(m.xyz[2])])
        self._sample("rate", m)

    def _sample(self, k, m):
        """기록용: timestamp_sample 이 바뀌었을 때만 새 샘플로 센다."""
        ts = int(m.timestamp_sample); st = self.st
        if ts != st.ts[k]:
            st.cnt[k] += 1
        st.ts[k] = ts; st.lag[k] = int(m.timestamp) - ts; st.rx[k] = time.monotonic()

    def read(self):
        return self.st

    # ---- 송신 -------------------------------------------------------------
    def send_mode(self, kind):
        """kind: 'pos' | 'acc' | 'att' | 'tq'.  PX4 는 True 인 층부터 아래를 담당한다."""
        m = OffboardControlMode()
        m.timestamp = self._us()
        m.position = (kind == "pos")
        m.velocity = False
        m.acceleration = (kind == "acc")
        m.attitude = (kind == "att")
        m.body_rate = False
        if hasattr(m, "thrust_and_torque"):
            m.thrust_and_torque = (kind == "tq")
        if hasattr(m, "direct_actuator"):
            m.direct_actuator = False
        self.pub_ocm.publish(m)

    def send_pos(self, p, v=None, a=None, yaw=0.0):
        m = TrajectorySetpoint()
        m.timestamp = self._us()
        m.position = [float(p[0]), float(p[1]), float(p[2])]
        m.velocity = [float(x) for x in v] if v is not None else [NAN, NAN, NAN]
        if hasattr(m, "acceleration"):
            m.acceleration = [float(x) for x in a] if a is not None else [NAN, NAN, NAN]
        if hasattr(m, "jerk"):
            m.jerk = [NAN, NAN, NAN]
        m.yaw = float(yaw)
        if hasattr(m, "yawspeed"):
            m.yawspeed = NAN
        self.pub_sp.publish(m)

    def send_acc(self, a, yaw=0.0):
        m = TrajectorySetpoint()
        m.timestamp = self._us()
        m.position = [NAN, NAN, NAN]
        m.velocity = [NAN, NAN, NAN]
        m.acceleration = [float(a[0]), float(a[1]), float(a[2])]
        if hasattr(m, "jerk"):
            m.jerk = [NAN, NAN, NAN]
        m.yaw = float(yaw)
        if hasattr(m, "yawspeed"):
            m.yawspeed = NAN
        self.pub_sp.publish(m)

    def send_att(self, Th_d, thr):
        m = VehicleAttitudeSetpoint()
        m.timestamp = self._us()
        m.q_d = [float(v) for v in euler_to_quat(*Th_d)]
        m.thrust_body = [0.0, 0.0, -float(thr)]
        for f, v in (("roll_body", Th_d[0]), ("pitch_body", Th_d[1]), ("yaw_body", Th_d[2]), ("yaw_sp_move_rate", 0.0)):
            if hasattr(m, f):
                setattr(m, f, float(v))
        self.pub_att.publish(m)

    def send_tq(self, tau_n, thr_n):
        mt = VehicleTorqueSetpoint()
        mt.timestamp = self._us()
        mt.xyz = [float(v) for v in tau_n]
        self.pub_tq.publish(mt)
        mf = VehicleThrustSetpoint()
        mf.timestamp = self._us()
        mf.xyz = [0.0, 0.0, -float(thr_n)]
        self.pub_thr.publish(mf)

    def send_cmd(self, command, p1=0.0, p2=0.0, p3=0.0, p4=0.0, p5=NAN, p6=NAN, p7=NAN):
        """p5, p6 (위도, 경도) 와 p7 (고도) 는 NaN 이면 PX4 가 현재값을 쓴다. 0 을 보내면 안 된다."""
        m = VehicleCommand()
        m.timestamp = self._us()
        m.param1, m.param2, m.param3, m.param4 = float(p1), float(p2), float(p3), float(p4)
        m.param5, m.param6, m.param7 = float(p5), float(p6), float(p7)
        m.command = int(command)
        m.target_system = 1; m.target_component = 1
        m.source_system = 1; m.source_component = 1
        m.from_external = True
        self.pub_cmd.publish(m)

    # 조종사 대역이 쓰는 명령 (isaac 플랫폼)
    def cmd_arm(self):
        self.send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)

    def cmd_offboard(self):
        self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

    def cmd_takeoff(self, alt_amsl):
        self.send_cmd(VehicleCommand.VEHICLE_CMD_NAV_TAKEOFF, p7=alt_amsl)

    def cmd_land(self):
        self.send_cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)


# ===========================================================================
#  [15] NODE  —  tick() 이 블록도 그대로
# ===========================================================================
def build_controllers(dt, veh):
    """CONFIG 와 기체로 제어기·학습법을 만든다 (ROS 없이도 호출 가능 — 재생 검증용)."""
    Q = np.diag([Q_POS] * 3 + [Q_VEL] * 3)
    R = np.eye(3) * R_COST
    Tm = np.eye(3)
    Wstar = riccati_W(Q_POS, Q_VEL, R_COST, GAMMA)
    W0 = np.asarray(W_INIT_VEC, float) if W_INIT_VEC is not None else Wstar.copy()
    pos = PositionHJI(dt, GAMMA, Q, R, Tm, LEARN_LAW_POS, ALPHA_VEC, W0)

    Q_bar = np.diag([QBAR_ATT] * 3 + [QBAR_OM] * 3)
    R_bar = np.eye(3) * RBAR
    Wbstar = riccati_W_att(QBAR_ATT, QBAR_OM, RBAR, float(veh.I[0, 0]))
    Wb0 = np.asarray(W_BAR_VEC, float) if W_BAR_VEC is not None else Wbstar.copy()
    att = AttitudeHJB(dt, veh.I, Q_bar, R_bar, UT_MAX, LEARN_LAW_ATT, BETA_VEC, Wb0, veh)
    diff = AttitudeDiff(dt, DIFF_FN)
    return pos, att, diff, Wstar, Wbstar


class OffboardADPNode(Node):

    def __init__(self):
        super().__init__("single_uav_offboard_adp")
        self.dt = 1.0 / PUB_HZ
        self.veh = VEHICLES[PLATFORM]
        self.traj = make_trajectory(TRAJ)
        self.pos, self.att, self.diff, self.Wstar, self.Wbstar = build_controllers(self.dt, self.veh)
        self.attack = FDIAttack(ATTACK, ATK_MODE, ATK_T0, ATK_T1, ATK_RAMP, ATK_GAIN, ATK_AMP, ATK_FREQ, ATK_OPT_SCALE)
        self.safety = Safety()
        self.platform = make_platform(PLATFORM, self.veh)
        self.fsm = FlightProcedure(self.traj, CTRL_MODE, self.dt)
        self.link = PX4Link(self)
        self.log = FlightLog(LOG_PATH)

        self.t_total = 0.0
        self.t_status = 0.0
        self.tick_ms = 0.0; self.tick_ms_max = 0.0; self.tick_over = 0
        self.prev_nav = None; self.prev_arm = None; self.prev_fs = None
        self.finished = False
        # 마지막 계산값 (기록용)
        self.ref = Ref(np.zeros(3), np.zeros(3), np.zeros(3), 0.0)
        self.u_cmd = np.zeros(3); self.u_fb = np.zeros(3); self.mu = np.zeros(3)
        self.Th_d = np.zeros(3); self.thr = self.veh.hover_thrust
        self.dTh_d = np.zeros(3); self.ddTh_d = np.zeros(3)
        self.e_att = np.zeros(3); self.tau_b = np.zeros(3); self.tau_n = np.zeros(3)

        self._print_settings()
        self.link.warn_extra_publishers()
        self.timer = self.create_timer(self.dt, self.tick)

    # ------------------------------------------------------------------ 출력
    def _say(self, level, msg):
        # rclpy 로거는 '코드 한 줄 = 한 등급' 이다. 등급마다 다른 줄에서 불러야 한다.
        lg = self.get_logger()
        if level == "error":
            lg.error(msg)
        elif level == "warn":
            lg.warning(msg)
        else:
            lg.info(msg)

    def _print_settings(self):
        L = self.get_logger().info
        L("=" * 72)
        L(f"  singleUAV_offboard_adp  —  플랫폼 {PLATFORM} ({self.veh.name}),  제어 모드 {CTRL_MODE},  궤적 {TRAJ}")
        L(f"  {self.platform.describe()}")
        L(f"  학습법 위치 {LEARN_LAW_POS} / 자세 {LEARN_LAW_ATT},  공격 {'ON ' + ATK_MODE if ATTACK else 'OFF'}"
          + (f" (구간 {ATK_T0:.0f}-{ATK_T1:.0f} s, 세기 {ATK_GAIN:g})" if ATTACK else ""))
        L(f"  위치: gamma={GAMMA:g}  Q=({Q_POS:g},{Q_VEL:g})  R={R_COST:g}  alpha={ALPHA_VEC}")
        L(f"        W0 = {np.round(self.pos.W, 3)}   W*(gamma) = {np.round(self.Wstar, 3)}")
        L(f"  자세: Qbar=({QBAR_ATT:g},{QBAR_OM:g})  Rbar={RBAR:g}  beta={BETA_VEC}")
        L(f"        피드포워드 I Th_d'' + C Th_d' (원고),  Th_d 미분기 선형 3차 fn={DIFF_FN:g} Hz")
        L(f"        Wb0 = {np.round(self.att.W_bar, 3)}   Wb*(roll) = {np.round(self.Wbstar, 3)}")
        if "mhla" in (LEARN_LAW_POS, LEARN_LAW_ATT):
            L(f"  MH-LA: T={MHLA_T} 샘플 ({MHLA_T * self.dt * 1000:.0f} ms), n={MHLA_N}, 격자 {MHLA_NAX}^3 x {MHLA_STAGES}단, h0={MHLA_H0}")
        L(f"  절차: 정렬 {ALIGN_TIME:.0f} s, 토크 인계 {TQ_START_TIME:.0f} s,  {PUB_HZ:.0f} Hz")
        L(f"  안전: |a|<={ACC_LIMIT} m/s^2, 기울기<={TILT_MAX_DEG:.0f} deg, 토크<=({TQ_LIMIT_XY},{TQ_LIMIT_Z}) Nm, "
          f"자세 오차>{ATT_ABORT_DEG:.0f} deg 또는 위치 수신 끊김>{STALE_SEC} s 이면 PX4 위치 제어로")
        L(f"  기록: {LOG_PATH}")
        L("=" * 72)
        L("  대기 중 — 조종사가 OFFBOARD 로 전환하면 시작한다." if PLATFORM == "real" else "  대기 중 — 조종사 대역이 시동·이륙·전환한다.")

    def _watch(self, st):
        if not st.ok:
            return
        nav, arm, fs = st.nav_state, st.armed, st.failsafe
        if self.prev_nav is None:
            self.prev_nav, self.prev_arm, self.prev_fs = nav, arm, fs
            self._say("info", f"초기 상태: nav={NAV_NAMES.get(nav, nav)}  armed={arm}  failsafe={fs}")
            return
        if nav != self.prev_nav:
            self._say("warn", f"[전환] nav_state: {NAV_NAMES.get(self.prev_nav)} -> {NAV_NAMES.get(nav, nav)}")
            self.prev_nav = nav
        if arm != self.prev_arm:
            self._say("warn", f"[전환] armed: {self.prev_arm} -> {arm}")
            self.prev_arm = arm
        if fs != self.prev_fs:
            self._say("error" if fs else "info", f"[전환] failsafe: {self.prev_fs} -> {fs}")
            self.prev_fs = fs

    def _print_status(self, st):
        err = float(np.linalg.norm(st.p - self.ref.p)) if self.fsm.tracking else 0.0
        self._say("info",
                  f"t={self.t_total:6.1f}s [{self.fsm.phase.name:5s}/{self.fsm.ctrl_mode:3s}]  alt={-st.p[2]:5.2f} m  "
                  f"err={err:5.2f} m  |a|={np.linalg.norm(self.u_cmd):4.2f}  "
                  f"W=[{self.pos.W[0]:.2f} {self.pos.W[1]:.2f} {self.pos.W[2]:.2f}]  "
                  f"tick {self.tick_ms:.2f} ms (max {self.tick_ms_max:.2f})  {self.platform.status_extra()}")

    # ------------------------------------------------------------------ 주기
    def tick(self):
        t0 = time.perf_counter()
        now = time.monotonic()
        self.t_total += self.dt
        st = self.link.read()                                           # [12]
        self._watch(st)
        self.t_status += self.dt
        if self.t_status >= STATUS_PERIOD:
            self.t_status = 0.0
            self._print_status(st)
        if not st.ok:
            self.platform.no_data(self.fsm, self.dt, self._say)                       # [11] 시간 제한
            self._flush_events()
            if self.fsm.phase is Phase.DONE and not self.finished:
                self._finish()
            return
        self.platform.diag(st, now)                                     # [11]

        # ---- 안전: 수신 끊김
        if self.fsm.phase in (Phase.ALIGN, Phase.TRACK) and self.safety.stale(st, now):     # [10]
            self.fsm.trip("위치 수신 끊김", st.p)

        # ---- 비행 절차
        self.fsm.update(st)                                             # [13]
        fsm = self.fsm

        # ---- 기준
        if fsm.tracking:
            ref = self.traj.ref(fsm.t_traj)                             # [3]
        else:
            yaw = fsm.yaw if fsm.start_p is not None else st.heading
            hold = fsm.hold_p if fsm.phase is Phase.HOLD else (fsm.start_p if fsm.phase is Phase.ALIGN else st.p)
            ref = Ref(np.asarray(hold, float).copy(), np.zeros(3), np.zeros(3), yaw)
        self.ref = ref

        # ---- 위치 루프, 공격, 자세 분해 (우리 제어기가 명령을 만들 때만. 그 외엔 예열용 수평 자세)
        if fsm.ours:
            e, u, mu_opt, u_chk = self.pos.step(st.x, ref.x_r, ref.a, learn=True)    # [4]+[9]
            mu = self.attack.step(fsm.t_traj, mu_opt)                                # [5]
            u_cmd = self.safety.clip_acc(u_chk + mu)                                 # [10]
            self.u_fb = u
        else:
            mu = np.zeros(3); u = np.zeros(3)
            u_cmd = ref.a.copy()
            self.u_fb = np.zeros(3)
        self.mu, self.u_cmd = mu, u_cmd
        Th_d, thr = accel_to_attitude(u_cmd, ref.yaw, self.veh)                       # [6]
        # ---- 자세 루프 (항상 계산 = 그림자, 학습과 발행은 tq 에서만)
        dTh_d, ddTh_d = self.diff.step(Th_d)                                          # [7]
        Th_dot = euler_rate(st.Th, st.omega)
        learn_att = fsm.tracking and fsm.ctrl_mode == "tq"
        e_att, u_t, tau_b = self.att.step(st.Th, Th_dot, Th_d, dTh_d, ddTh_d, learn_att)                 # [8]+[9]
        self.Th_d, self.thr, self.e_att, self.tau_b = Th_d, thr, e_att, tau_b
        self.dTh_d, self.ddTh_d = dTh_d, ddTh_d

        # ---- 안전: 자세 오차 (토크 모드에서만)
        if fsm.tracking and fsm.ctrl_mode == "tq" and self.safety.att_exceeded(e_att):   # [10]
            self.fsm.trip(f"자세 오차 {math.degrees(np.linalg.norm(e_att[:2])):.1f} deg 초과", st.p)
            ref = Ref(fsm.hold_p.copy(), np.zeros(3), np.zeros(3), ref.yaw); self.ref = ref

        # ---- 송신
        cmd = fsm.command()                                                           # [13]
        tau_n = np.zeros(3)
        if cmd == "pos":
            self.link.send_mode("pos")
            if fsm.tracking:        # px4 기준선: 속도·가속도까지 준다
                self.link.send_pos(ref.p, ref.v, ref.a, ref.yaw)
            else:
                self.link.send_pos(ref.p, None, None, ref.yaw)
        elif cmd == "acc":
            self.link.send_mode("acc"); self.link.send_acc(u_cmd, ref.yaw)
        elif cmd == "att":
            self.link.send_mode("att"); self.link.send_att(Th_d, thr)
        elif cmd == "tq":
            tau_n, thr_n = self.platform.normalize(self.safety.clip_torque(tau_b), thr)   # [10][11]
            self.link.send_mode("tq"); self.link.send_tq(tau_n, thr_n)
        self.tau_n = tau_n

        # ---- 조종사 대역 (isaac), 메시지, 기록
        self.platform.pilot_step(fsm, st, self.link, self.dt, self._say)             # [11]
        self._flush_events()

        self.tick_ms = (time.perf_counter() - t0) * 1e3
        self.tick_ms_max = max(self.tick_ms_max, self.tick_ms)
        if self.tick_ms > self.dt * 1e3:
            self.tick_over += 1
        err = float(np.linalg.norm(st.p - ref.p))
        self.log.row(self.t_total, fsm, st, ref, err, u_cmd, self.u_fb, self.pos, self.att, Th_d, thr,
                     e_att, tau_b, tau_n, self.Wstar, self.Wbstar, mu, self.tick_ms, now,
                     self.dTh_d, self.ddTh_d)                                                  # [14]
        if fsm.tracking:
            self.log.attack_row(fsm.t_traj, mu, self.attack.on, self.pos.W, self.att.W_bar)

        if fsm.phase is Phase.DONE and not self.finished:
            self._finish()

    def _flush_events(self):
        for level, msg in self.fsm.events:
            self._say(level, msg)
        self.fsm.events.clear()

    # ------------------------------------------------------------------ 종료
    def _finish(self):
        self.finished = True
        L = self.get_logger().info
        L("=" * 72)
        L(f"  종료: {self.fsm.reason}   총 {self.t_total:.1f} s,  궤적 {self.fsm.t_traj:.1f} s")
        L(f"  제어 모드 : {CTRL_MODE}{'  (안전장치 작동함)' if self.fsm.safety_trip else ''}")
        L(f"  토크 인계 : {'수행' if self.fsm.tq_reached else '안 함'}")
        if self.fsm.failed:
            self.get_logger().error("  판정      : 실패 — 비행 절차를 진행하지 못했다 (종료코드 3). 이유는 위 '실패 —' 줄")
        L(f"  최종 W    : {np.round(self.pos.W, 4)}   (W* {np.round(self.Wstar, 4)})")
        L(f"  최종 W_bar: {np.round(self.att.W_bar, 3)}   (Wb* {np.round(self.Wbstar, 3)})")
        L(f"  주기 계산 : 최대 {self.tick_ms_max:.2f} ms,  {self.dt*1e3:.0f} ms 초과 {self.tick_over} 회")
        for nm, law in (("위치", self.pos.law), ("자세", self.att.law)):
            d = getattr(law, "diag", None)
            if d and d["n"]:
                L(f"  MH-LA {nm}: 스텝 {d['n']}  계산 평균 {d['ms']/d['n']:.3f} ms  최대 {d['ms_max']:.2f} ms  "
                  f"격자확장 {d['esc']}  대체 {d['fb']}  sigma_min {d['sig_min']:.3e}")
        L("=" * 72)
        self.log.close()
        self.timer.cancel()
        if ROS_OK and rclpy.ok():
            rclpy.shutdown()


def main():
    if not ROS_OK:
        raise SystemExit("rclpy / px4_msgs 가 없다. ROS 2 환경을 source 할 것.")
    rclpy.init()
    node = OffboardADPNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().warn("중단됨. setpoint 스트림이 끊긴다.")
    finally:
        node.log.close()
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()
    if node.fsm.failed:
        sys.exit(3)             # run.sh / auto.sh 가 실패로 판정한다


if __name__ == "__main__":
    main()
