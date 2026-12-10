#!/usr/bin/env python
"""
================================================================================
 Isaac Sim + Pegasus 런처  —  Q250 등가 기체 (화면 있음/없음 한 파일)
================================================================================
하는 일: 가상 세계를 띄우고 Q250 등가 기체를 만들고, Pegasus 를 통해 PX4 SITL 에 연결한다.
궤적·제어 로직은 없다. 그건 호스트의 ROS 2 노드(singleUAV_offboard_adp.py)가 맡는다.

검증된 조합 (acsl-Z6-G5)
  Ubuntu 24.04.2 / nvidia-driver-580-open 580.178.04   <- 595.x 는 Isaac RTX 와 비호환
  Isaac Sim 5.1.0 (nvcr.io/nvidia/isaac-sim:5.1.0)
  Pegasus  v5.1.0
  PX4      v1.16.2  (호스트 빌드)
  ROS 2    Jazzy + px4_msgs release/1.16

--------------------------------------------------------------------------------
 실행 순서  (순서가 바뀌면 연결되지 않는다)
--------------------------------------------------------------------------------
 [1] 에이전트        micro-xrce-dds-agent udp4 -p 8888
 [2] 이 런처         ./start_isaac.sh q250         화면 있음 (ISAAC_HEADLESS=0)
                     ./start_isaac.sh q250h        화면 없음 (ISAAC_HEADLESS=1, auto.sh 는 ~/isaac.sh q250h)
                     -> "Waiting for first heartbeat" 반복 시작까지 대기
 [3] PX4 SITL        ./start_px4.sh q250           (파라미터 폴더 ~/px4_run_q250)
                     -> [2] 의 heartbeat 반복이 멈추면 연결 성공
 [4] 노드            ./run.sh <실험이름> -n         (또는 ./auto.sh <실험이름>)

 왜 이 순서인가
   Pegasus 가 TCP 4560 을 열고 PX4 가 접속한다. Isaac 이 먼저 떠 있지 않으면 PX4 는
   "Waiting for simulator to accept connection" 에서 멈추고 pxh> 도 뜨지 않는다.
   PX4 는 부팅하면서 UDP 8888 로 에이전트에 접속한다. 에이전트가 먼저 떠 있어야
   /fmu/... 토픽이 생긴다.

--------------------------------------------------------------------------------
 구간
--------------------------------------------------------------------------------
 [1] Isaac 시작            SimulationApp (화면 켜기/끄기: 환경 변수 ISAAC_HEADLESS)
 [2] 모듈 불러오기
 [3] Q250 등가 기체 값      질량·관성·추력 계수·항력·모터 지연
 [4] 모터 지연 추력 모델     Pegasus 추력 모델에 1차 지연 추가
 [5] 환경·연결 설정          환경, 기체 형상, PX4 연결 방식
 [6] 런처                   세계 생성 → 기체 설정 → 기체 생성 → 물성 덮어쓰기 → 실행 반복문
 [7] 진입점
================================================================================
"""

# ===========================================================================
#  [1] Isaac 시작
#      Isaac(Kit) 런타임을 먼저 띄운다. 이 줄 이전에는 omni / pegasus 를 import 할 수 없다.
#      화면 켜기/끄기는 실행할 때 환경 변수로 정한다 (start_isaac.sh / ~/isaac.sh 가 넣어 준다).
#        ISAAC_HEADLESS=0 (기본)  화면 있음   -> ./start_isaac.sh q250
#        ISAAC_HEADLESS=1         화면 없음   -> ./start_isaac.sh q250h  (auto.sh 반복 실험)
#      실행 인자(--headless) 대신 환경 변수를 쓰는 이유: Isaac 이 실행 인자를 자기 옵션으로 읽는다.
# ===========================================================================
import os
from isaacsim import SimulationApp

HEADLESS = os.environ.get("ISAAC_HEADLESS", "0") == "1"
RENDER_EVERY = 4                       # 물리 4번(16 ms)마다 화면 1장 ([6-5])
simulation_app = SimulationApp({"headless": HEADLESS})


# ===========================================================================
#  [2] 모듈 불러오기
# ===========================================================================
import carb                                               # Isaac 로그 출력
import omni.timeline                                      # 시뮬레이션 재생·정지
import omni.usd                                           # USD 무대(stage) 접근
from pxr import UsdPhysics, Gf                            # 질량·관성 덮어쓰기
from pxr import Usd, UsdGeom, PhysicsSchemaTools          # 질량중심 진단 ([6-6])

# 검증본과 같은 경로. deprecation 경고가 나오지만 동작에는 문제없다.
from omni.isaac.core.world import World                   # 물리 세계 (시간, 물리 계산)

import numpy as _np
from scipy.spatial.transform import Rotation              # 초기 방향 각도 변환

from pegasus.simulator.params import ROBOTS, SIMULATION_ENVIRONMENTS    # 기체 형상·환경 목록
from pegasus.simulator.logic.backends.px4_mavlink_backend import (      # PX4 연결 (MAVLink, TCP 4560)
    PX4MavlinkBackend,
    PX4MavlinkBackendConfig,
)
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig
from pegasus.simulator.logic.thrusters.quadratic_thrust_curve import QuadraticThrustCurve   # 추력 = kf w^2
from pegasus.simulator.logic.dynamics.linear_drag import LinearDrag     # 선형 공기 저항
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface


# ===========================================================================
#  [3] Q250 등가 기체 값
#      실기체 Q250 실측(추력 권한 40.2 N, 각가속도 권한 G 192.5/164/37.3)에 맞춘 값.
#      형상은 Iris 를 쓰고(아래 [5]), 몸체 질량·관성만 이 값으로 덮어쓴다([6]).
#      프로펠러는 Iris 위치에 따로 붙어 있어 총질량·총관성은 몸체 값보다 크다.
#
#      노드(singleUAV_offboard_adp.py, IsaacPlatform)와 같아야 하는 값:
#        KF_ROTOR = Q250_KF,  KM_ROTOR = Q250_KM,  I_TOTAL = 총관성(아래 주석)
# ===========================================================================
Q250_MASS = 1.222                        # 몸체 질량 [kg]   (프로펠러 약 0.118 kg 더해 총 1.340 kg)
Q250_I    = (0.0165, 0.0206, 0.0295)     # 몸체 관성 [kg m^2] (프로펠러 포함 총 0.0219 / 0.0226 / 0.0369)
Q250_KF   = 8.3058e-6                    # 추력 계수     [N/(rad/s)^2]
Q250_KM   = 3.24e-7                      # 요 반토크 계수 [Nm/(rad/s)^2]  (요 G 37.3, PX4 효과 행렬로 확인)
Q250_DRAG = [0.35, 0.40, 0.0]            # 선형 항력 계수 (앞뒤, 좌우, 위아래)

Q250_MOTOR_TAU = 0.014                   # 모터 1차 지연 [s]  (실측 전체 지연 23 ms)


# ===========================================================================
#  [4] 모터 지연 추력 모델
#      Pegasus 추력 모델은 회전수 명령이 즉시 반영된다. 실제 모터처럼 1차 지연을 건 뒤
#      원래 계산(QuadraticThrustCurve.update)으로 넘긴다.
#        w_lag <- w_lag + dt / (tau + dt) * (w_cmd - w_lag)
# ===========================================================================
class LaggedQuadraticThrustCurve(QuadraticThrustCurve):
    """Pegasus 추력 모델은 지연이 없다. 회전수 명령에 1차 지연을 건 뒤 원래 계산으로 넘긴다."""
    def __init__(self, config, tau):
        super().__init__(config)
        self._tau = float(tau)
        self._w_lag = None

    def update(self, state, dt):
        ref = _np.asarray(self._input_reference, dtype=float)
        if self._w_lag is None or dt is None or dt <= 0.0:
            self._w_lag = ref.copy()                                        # 첫 호출: 명령으로 초기화
        else:
            self._w_lag = self._w_lag + dt / (self._tau + dt) * (ref - self._w_lag)
        saved = self._input_reference
        self._input_reference = [float(w) for w in self._w_lag]            # 지연된 회전수로 잠시 바꿔
        try:
            return super().update(state, dt)                                # 원래 추력 계산
        finally:
            self._input_reference = saved                                   # 명령은 원래대로 되돌림


# ===========================================================================
#  [5] 환경·연결 설정
# ===========================================================================
ENVIRONMENT = "Curved Gridroom"          # 바닥·벽이 있는 방
VEHICLE_MODEL = "Iris"                   # 기체 '형상'(모양, 모터 위치)만 Iris. 질량·관성은 [6] 에서 Q250 으로
SPAWN_POSITION = [0.0, 0.0, 0.07]        # 바닥에서 7 cm 위
SPAWN_YAW_DEG = 0.0

# PX4 에 '외부 MAVLink 시뮬레이터에 붙는다'고 알리는 이름. Gazebo 를 띄우지 않는다.
# (gazebo-classic_iris / gz_x500 을 쓰면 PX4 가 Gazebo 를 기다리며 붙지 않는다.)
# 실제 기체 설정(Q250)은 PX4 파라미터 폴더 ~/px4_run_q250 에 있다.
PX4_AIRFRAME = "none_iris"

# Pegasus 의 PX4 자동실행은 ROMFS 의 rcS 를 가리켜 이 환경에서는 PX4 가 바로 죽고
# ([px4] <defunct>), 임시 폴더를 써서 param save 도 휘발된다. 반드시 False 로 두고
# 호스트에서 따로 실행한다 (start_px4.sh q250).
PX4_AUTOLAUNCH = False


# ===========================================================================
#  [6] 런처
# ===========================================================================
class IsaacPegasusLauncher:

    def __init__(self):
        # ---- [6-1] 세계 생성 -------------------------------------------------
        #  Pegasus 기본 세계 설정: 물리 1/250 s, 화면 1/60 s.
        #  이 설정은 그대로 두고 [6-5] 에서 물리를 1번씩 돌린다. world.step(render=True) 를 쓰면 한 번에
        #  물리 int(16.7/4) = 4번을 몰아 돌려 센서값이 16 ms 마다 4 개씩 묶여 나간다 (2026-11-09 측정으로 확인).
        self.timeline = omni.timeline.get_timeline_interface()

        self.pg = PegasusInterface()
        self.pg._world = World(**self.pg._world_settings)
        self.world = self.pg.world

        self.pg.load_environment(SIMULATION_ENVIRONMENTS[ENVIRONMENT])

        # ---- [6-2] 기체 설정: 추력([4] + Q250 계수), 항력, PX4 연결 -------------
        config = MultirotorConfig()
        config.thrust_curve = LaggedQuadraticThrustCurve({"num_rotors": 4,
            "rotor_constant": [Q250_KF] * 4, "rolling_moment_coefficient": [Q250_KM] * 4,
            "rot_dir": [-1, -1, 1, 1], "min_rotor_velocity": [0] * 4, "max_rotor_velocity": [1100] * 4},
            Q250_MOTOR_TAU)
        config.drag = LinearDrag(Q250_DRAG)
        config.backends = [PX4MavlinkBackend(PX4MavlinkBackendConfig({
            "vehicle_id": 0,
            "px4_autolaunch": PX4_AUTOLAUNCH,
            "px4_dir": self.pg.px4_path,
            "px4_vehicle_model": PX4_AIRFRAME,
            "enable_lockstep": False,       # PX4 와 시간을 맞물리지 않는다. 대신 [6-5] 가 실제 시간에 맞춘다
        }))]

        # ---- [6-3] 기체 생성 (Iris 형상) -------------------------------------
        self.vehicle = Multirotor(
            "/World/quadrotor",
            ROBOTS[VEHICLE_MODEL],
            0,
            SPAWN_POSITION,
            Rotation.from_euler("XYZ", [0.0, 0.0, SPAWN_YAW_DEG], degrees=True).as_quat(),
            config=config,
        )

        # ---- [6-4] 몸체 질량·관성을 Q250 값으로 덮어쓰고 적용 확인 ----------------
        _body = omni.usd.get_context().get_stage().GetPrimAtPath("/World/quadrotor/body")
        _m = UsdPhysics.MassAPI.Apply(_body)
        _m.GetMassAttr().Set(Q250_MASS)
        _m.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*Q250_I))
        carb.log_warn(f"Q250 플랜트: 질량 {Q250_MASS}, 관성 {Q250_I}, kf {Q250_KF}, km {Q250_KM}")
        self.world.reset()
        _th = getattr(self.vehicle, "_thrusters", None)
        carb.log_warn(f"Q250 확인: 추력모델 {type(_th).__name__} tau={getattr(_th, '_tau', '없음')}  "
                      f"kf={getattr(_th, '_rotor_constant', '?')}  km={getattr(_th, '_rolling_moment_coefficient', '?')}  "
                      f"USD 질량={_m.GetMassAttr().Get()}  USD 관성={_m.GetDiagonalInertiaAttr().Get()}")
        self._com_q = {}                    # [6-6] 부품별 (질량, 질량중심) PhysX 질의 결과
        self._com_query()
        self.stop_sim = False

        carb.log_warn("=" * 72)
        carb.log_warn(f"  vehicle   : {VEHICLE_MODEL} @ {SPAWN_POSITION}")
        carb.log_warn(f"  airframe  : {PX4_AIRFRAME}   autolaunch = {PX4_AUTOLAUNCH}")
        carb.log_warn("  PX4 는 호스트에서 수동 실행할 것 (파일 상단 [3] 참조).")
        carb.log_warn("  'Waiting for first heartbeat' 가 멈추면 연결 성공.")
        carb.log_warn("=" * 72)

    # ---- [6-5] 실행 반복문 ----------------------------------------------------
    #  한 걸음 = world.step(render=False) = 물리 1번 (4 ms) -> 시뮬레이션 시간이 실제 시간보다 앞서면 대기.
    #  RENDER_EVERY 걸음마다 world.render() (그리는 동안 물리를 멈춰 두므로 시간이 진행되지 않는다).
    #  물리 한 번마다 Pegasus 가 센서값을 PX4 로 보내고 모터 명령을 받는다 -> 센서값이 4 ms 마다 1 개씩 나간다.
    #  10 s 마다 실측 RTF, 늦은 걸음 비율(대기 없이 넘어간 걸음), 최대 지연을 콘솔에 남긴다.
    #  정상: RTF 1.000, 늦은 걸음 약 25 % (화면 그리는 걸음), 최대 지연 약 4 ms 이하.
    def run(self):
        self.timeline.play()
        import time as _t
        _w0, _s0 = _t.monotonic(), self.world.current_time
        carb.log_warn(f"{'화면 없음' if HEADLESS else '화면 있음'} + 실시간 제한 (시뮬레이션 시간이 실제 시간을 앞서지 않게)"
                      f"  걸음 = 물리 1번, 화면 {RENDER_EVERY} 걸음마다")
        _k = 0
        _com_next = self.COM_REPORT_T                        # [6-6] 질량중심 진단: 응답이 다 오면 1 회 출력
        _rw, _rs, _n, _late, _lag = _w0, _s0, 0, 0, 0.0       # 10 s 보고용
        while simulation_app.is_running() and not self.stop_sim:
            self.world.step(render=False)
            _k += 1
            if _k % RENDER_EVERY == 0:
                self.world.render()
            _now = _t.monotonic()
            _ahead = (self.world.current_time - _s0) - (_now - _w0)    # 시뮬레이션이 앞선 시간
            _n += 1
            if _ahead > 0.0:
                _t.sleep(_ahead)
            else:
                _late += 1; _lag = max(_lag, -_ahead)
            if _now - _rw >= 10.0:
                carb.log_warn(f"[걸음] RTF {(self.world.current_time - _rs) / (_now - _rw):.3f}  "
                              f"걸음 {_n}  늦은 걸음 {100.0 * _late / _n:.1f} %  최대 지연 {_lag * 1e3:.1f} ms")
                _rw, _rs, _n, _late, _lag = _now, self.world.current_time, 0, 0, 0.0
            if _com_next is not None and self.world.current_time - _s0 >= _com_next:
                try:
                    _ok = self._com_report(last=_com_next >= self.COM_GIVEUP_T)
                except Exception as e:                       # 진단이 시뮬레이션을 멈추지 않게
                    carb.log_warn(f"[질량중심] 출력 실패: {e!r}"); _ok = True
                _com_next = None if _ok or _com_next >= self.COM_GIVEUP_T else _com_next + 1.0
        carb.log_warn("closing simulation app.")
        self.timeline.stop()
        simulation_app.close()

    # ---- [6-6] 질량중심 진단 (출력만. 물리·제어는 바꾸지 않는다) ---------------------
    #  노드 IsaacPlatform.ROTOR_XY_PHYS 는 몸체 원점 기준 로터 위치다. 프로펠러(질량 미지정 -> PhysX 가 형상으로 계산)
    #  때문에 총 질량중심이 원점에서 벗어나면 호버에서 일정한 외란 토크가 생긴다 (docs/code_review_20261110.md A).
    #  시작할 때 PhysX 질의로 부품별 질량·질량중심을 받고(응답은 화면 걸음 때 들어온다),
    #  COM_REPORT_T 뒤 실행 중 로터 위치와 함께 한 번 출력한다. 좌표는 몸체 FRD, mm.
    #    회전 평균: 프로펠러가 돌면 축에서 벗어난 질량중심이 평균되어 축 위에 온다 (Pegasus 는 화면용으로 관절을 돌린다)
    #    정지     : PhysX 가 계산한 그대로
    #  외란 예측 = 노드가 τ = 0 을 명령할 때(ROTOR_XY_PHYS 로 배분한 추력) 실제 질량중심 기준으로 생기는 롤·피치 토크.
    COM_PARTS = ["body", "rotor0", "rotor1", "rotor2", "rotor3"]
    COM_REPORT_T = 1.0                      # 시작 뒤 첫 출력 시도 [s] (바닥에 앉아 물리가 도는 상태). 응답이 덜 왔으면 1 s 마다 재시도
    COM_GIVEUP_T = 30.0                     # 이때까지 응답이 다 안 오면 포기
    NODE_ROTOR_XY_PHYS = [(0.1380, 0.2067), (-0.1251, -0.2188), (0.1380, -0.2026), (-0.1242, 0.2223)]  # 노드와 같은 값, FRD [m]
    NODE_ROTOR_SGN = [1.0, 1.0, -1.0, -1.0]                                                         # 노드 ROTOR_KM 부호
    HOVER_TAU_OBS = (+0.0036, -0.0081)      # 관측 외란 롤·피치 [N m] (호버 토크 구간 -τ_b 평균, 코드 검토 A)

    def _com_query(self):
        from omni.physx import get_physx_property_query_interface
        from omni.physx.bindings._physx import PhysxPropertyQueryResult, PhysxPropertyQueryMode
        sid = omni.usd.get_context().get_stage_id()
        for part in self.COM_PARTS:
            def _cb(r, part=part):
                if r.result == PhysxPropertyQueryResult.VALID:
                    self._com_q[part] = (float(r.mass), [float(c) for c in r.center_of_mass])
            get_physx_property_query_interface().query_prim(
                stage_id=sid, prim_id=PhysicsSchemaTools.sdfPathToInt(f"/World/quadrotor/{part}"),
                query_mode=PhysxPropertyQueryMode.QUERY_RIGID_BODY_WITH_COLLIDERS,
                rigid_body_fn=_cb, timeout_ms=10000)

    def _com_report(self, last=False):
        """출력했으면 True. 질의 응답이 덜 왔으면 False (마지막 시도면 알리고 끝낸다)."""
        if len(self._com_q) < len(self.COM_PARTS):
            if last:
                carb.log_warn(f"[질량중심] PhysX 질의 응답 {len(self._com_q)}/{len(self.COM_PARTS)} — 출력 생략")
            return False
        stage = omni.usd.get_context().get_stage()
        X = lambda part: UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/quadrotor/{part}")) \
            .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        to_body = X("body").GetInverse()
        frd = lambda v: _np.array([v[0], -v[1], -v[2]]) * 1e3          # 몸체 FLU [m] -> FRD [mm]
        M, c_spin, c_stat, rotor = 0.0, _np.zeros(3), _np.zeros(3), []
        for part in self.COM_PARTS:
            m, com = self._com_q[part]
            Xp = X(part) * to_body                                       # 부품 -> 몸체 (USD 행벡터 규약)
            stat = frd(Xp.Transform(Gf.Vec3d(*com)))
            spin = stat if part == "body" else frd(Xp.Transform(Gf.Vec3d(0.0, 0.0, com[2])))
            if part != "body":
                rotor.append(frd(Xp.Transform(Gf.Vec3d(0.0, 0.0, 0.0))))
            M += m; c_spin += m * spin; c_stat += m * stat
        c_spin /= M; c_stat /= M
        T = M * 9.80665
        # 노드 배분 (τ = 0, 총추력 T): 행 [τx, τy, τz/KF, F] = [-y, x, sgn KM/KF, 1] f
        A = _np.array([[-y for _, y in self.NODE_ROTOR_XY_PHYS], [x for x, _ in self.NODE_ROTOR_XY_PHYS],
                       [s * Q250_KM / Q250_KF for s in self.NODE_ROTOR_SGN], [1.0] * 4])
        f = _np.linalg.solve(A, [0.0, 0.0, 0.0, T])
        def tau(c):                                                      # 실제 로터 위치, 질량중심 c [mm] 기준
            r = [(p[:2] - c[:2]) * 1e-3 for p in rotor]
            return (sum(-ri[1] * fi for ri, fi in zip(r, f)), sum(ri[0] * fi for ri, fi in zip(r, f)))
        carb.log_warn("[질량중심] 부품 질량 kg: " + "  ".join(f"{p} {self._com_q[p][0]:.4f}" for p in self.COM_PARTS)
                      + f"  총 {M:.4f}")
        for i, (p, (nx, ny)) in enumerate(zip(rotor, self.NODE_ROTOR_XY_PHYS)):
            carb.log_warn(f"[질량중심] rotor{i} 위치 FRD mm 실행 중 ({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f})"
                          f"  노드 ({nx * 1e3:+.2f}, {ny * 1e3:+.2f})  차이 ({p[0] - nx * 1e3:+.2f}, {p[1] - ny * 1e3:+.2f})")
        for name, c in (("회전 평균", c_spin), ("정지", c_stat)):
            tx, ty = tau(c)
            carb.log_warn(f"[질량중심] 총 질량중심 FRD mm {name} ({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f})"
                          f"  -> 호버 외란 예측 롤 {tx:+.4f} 피치 {ty:+.4f} N m (추력 {T:.2f} N)")
        carb.log_warn(f"[질량중심] 관측 외란 롤 {self.HOVER_TAU_OBS[0]:+.4f} 피치 {self.HOVER_TAU_OBS[1]:+.4f} N m (호버 -τ_b 평균)")
        return True


# ===========================================================================
#  [7] 진입점
# ===========================================================================
def main():
    IsaacPegasusLauncher().run()


if __name__ == "__main__":
    main()
