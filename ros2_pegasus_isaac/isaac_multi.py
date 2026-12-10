#!/usr/bin/env python3
"""Isaac Sim 4.5 + Pegasus v4.5.1: 쿼드로터 N 대, 기체마다 PX4 SITL instance 하나 (다중 UAV containment SITL).

Isaac 의 python 으로만 실행한다:   ~/isaacsim/python.sh ros2_pegasus_isaac/isaac_multi.py --spawn-ne "..."
(보통 host guard 확인 뒤 scripts/run_isaac_containment.py 가 띄운다). PegasusSimulator/examples/2_px4_multi_vehicle.py 가 바탕이다:
기본 Iris 기체와 Pegasus 에 설정된 PX4 airframe, 기체마다 PX4 자동 실행(-i <id>: vehicle 0 은 /fmu/..., vehicle k > 0 은
/px4_k/fmu/..., MAV_SYS_ID k + 1). 더한 것: spawn 위치, real-time 상한, ground truth 기록(npz), 장면 viewport 그림.

좌표: Isaac world 는 ENU (x east, y north, z up). --spawn-ne 는 NORTH,EAST 쌍 [m] (config/multi.yaml start_p 의 NED 값)을
받아 각 기체를 그 위치 지면에 북쪽을 보게 놓는다.
"""
import argparse
import os
import signal
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--spawn-ne", required=True, help="'N,E;N,E;...' 기체별 지면 위치 [m]")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--env", default="Flat Plane", help="Pegasus SIMULATION_ENVIRONMENTS key")
ap.add_argument("--speed", type=float, default=1.0, help="real-time 상한 (벽시계 1 s 당 sim 시간 [s])")
ap.add_argument("--out", default=".", help="gt.npz 와 그림을 저장할 폴더")
ap.add_argument("--shot-every", type=float, default=0.0, help="viewport 그림 간격 [sim s] (0 = 찍지 않음)")
ap.add_argument("--shot-from", type=float, default=20.0, help="첫 그림을 찍는 sim 시각 [s]")
ap.add_argument("--max-time", type=float, default=600.0, help="이 sim 시간 [s] 이 지나면 멈춘다")
ap.add_argument("--twin-mass", type=float, default=0.0,
                help="sim-to-real 정합 기체의 비행 총질량 [kg] (0 = Pegasus 기본 Iris, 1.62 kg). 이 값을 주면 "
                     "--twin-inertia, --twin-k, --twin-cm, --twin-rk, --twin-drag, --twin-motor-tau 도 쓴다 "
                     "(RHUKF simulator run_sim.py 의 _apply_body_calib, _apply_com_align, _install_motor_lag 절차)")
ap.add_argument("--twin-inertia", default="", help="rotor 를 포함한 총 관성 Ixx,Iyy,Izz [kg m^2]")
ap.add_argument("--twin-k", default="0,0", help="COM 을 옮겨 맞출 torque-thrust coupling K_roll,K_pitch [N m/N]")
ap.add_argument("--twin-rk", type=float, default=8.54858e-6, help="rotor thrust 상수 [N/(rad/s)^2]")
ap.add_argument("--twin-cm", type=float, default=1.0e-6, help="rotor rolling moment 계수 [N m/(rad/s)^2]")
ap.add_argument("--twin-drag", default="0.5,0.3,0.0", help="body 선형 drag x,y,z [N/(m/s)]")
ap.add_argument("--twin-motor-tau", type=float, default=0.0, help="motor 1차 지연 [s] (0 = 없음)")
ap.add_argument("--trim-wander", default="",
                help="모든 기체 body 에 천천히 움직이는 trim torque 를 각가속도로 건다: 'ROLL,PITCH' "
                     "= 반주기 안에 움직이는 폭 [rad/s^2] (그 peak-to-peak 의 사인. torque = 총 관성 x 값이므로 "
                     "--twin-inertia 가 필요하다). 실기 측정값은 4 s 안에 2.3-5.1 (median), "
                     "4.3-10.2 (90 %%), 6.7-14.0 (max) rad/s^2. 기체가 지면에 있을 때는 꺼진다.")
ap.add_argument("--trim-wander-period", type=float, default=8.0, help="사인 주기 [s] (8 = 4 s 안에 한 번 변한다)")
ap.add_argument("--trim-wander-seed", type=int, default=0, help="roll, pitch 위상의 seed. 기체 i 는 seed + i")
ap.add_argument("--trim-wander-file", default="",
                help="사인 대신 실기에서 기록한 trim 을 재생한다 (trim_<ulog>.csv, 50 Hz, PX4 가 attitude 를 "
                     "제어한 행; ros2_pegasus_isaac/trim_record.py). --trim-wander-file-mean keep 이 아니면 "
                     "평균을 빼고 움직임만 쓴다")
ap.add_argument("--trim-wander-file-t0", type=float, default=10.0, help="기체 0 의 sim 시각 0 에 대응하는 기록 시각 [s]")
ap.add_argument("--trim-wander-file-stride", type=float, default=90.0, help="기체 i 는 기록에서 i x 이 값 [s] 만큼 뒤에서 시작한다")
ap.add_argument("--trim-wander-file-mean", default="remove", choices=("remove", "keep"))
ap.add_argument("--trim-wander-scale", type=float, default=1.0, help="재생하는 기록의 배율")
ap.add_argument("--no-lockstep", action="store_true",
                help="physics step 마다 PX4 actuator 메시지를 기다리지 않는다. thrust / torque setpoint 가 밖에서 "
                     "올 때(wiring C) 필요하다: 그때 PX4 allocator 는 setpoint 가 도착할 때만 돌므로, lockstep 이면 "
                     "simulator, PX4, node 가 서로를 기다린다 (참고 launcher 도 lockstep 을 끈다)")
ap.add_argument("--physics-hz", type=float, default=200.0,
                help="physics 주기 (곧 IMU / HIL_SENSOR 주기). 200 Hz = 실기 FC 의 5 ms 격자 (IMU_INTEG_RATE "
                     "200). PX4 로 가는 dt 는 정수 us 로 반올림한다(_exact_dt). 측정값: attitude sample 간격이 "
                     "51-98 %% 동안 10 ms, 나머지는 5/15 ms 쌍, 평균은 정확히 10 ms (Pegasus 기본 250 Hz 는 8/12 ms)")
ap.add_argument("--px4-domains", default="",
                help="'11,12,...': 각 기체의 PX4 를 띄울 때 주는 ROS_DOMAIN_ID (PX4 rcS 가 UXRCE_DDS_DOM_ID 로 "
                     "옮긴다), 기체마다 하나. 기체별 node 형태(ros2_pegasus_isaac/swarm_node.py)로, 실기 FC 마다 "
                     "Jetson 이 붙은 구성과 같다. 비우면 모든 PX4 가 이 프로세스의 ROS_DOMAIN_ID 를 쓴다")
ap.add_argument("--sensor-noise", default="pegasus", choices=("pegasus", "off", "real"),
                help="센서 모델: pegasus (기본, 잡음 거의 없음), off, real (config/sensor_noise.yaml real.sitl, "
                     "실기 Q250 에서 잰 값; ros2_pegasus_isaac/pegasus_sensors.py)")
ap.add_argument("--sensor-noise-scale", type=float, default=None, help="profile 배율 (기본: profile 에 적힌 값, real 은 0.5)")
ap.add_argument("--sensor-noise-file", default=None, help="실험용 다른 sensor_noise.yaml (같은 구조). 기본 config/sensor_noise.yaml")
ap.add_argument("--sensor-seed", type=int, default=None, help="기체 i 는 seed + i 를 쓴다")
ap.add_argument("--follow", action="store_true",
                help="창이 있을 때 viewport camera 가 렌더 프레임마다 기체들의 중심을 부드럽게 따라간다. "
                     "보는 방향은 --follow-az / --follow-el")
ap.add_argument("--follow-az", type=float, default=250.0, help="deg, camera 가 있는 쪽의 방위 (ENU: 0 = east, "
                "90 = north, 180 = west, 270 = south). 250 은 남남서쪽으로, 동-상 평면에 선 삼각형 대형이 정면으로 보인다")
ap.add_argument("--follow-el", type=float, default=22.0, help="수평선 위 각도 [deg]")
ap.add_argument("--follow-dist", type=float, default=0.0, help="중심에서의 거리 [m] (0 = 기체 분포 폭의 2.5 배, 최소 6)")
ap.add_argument("--width", type=int, default=1600)
ap.add_argument("--height", type=int, default=900)
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless, "width": args.width, "height": args.height})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
from omni.isaac.core.world import World  # noqa: E402
from pegasus.simulator.logic.backends.px4_mavlink_backend import PX4MavlinkBackend, PX4MavlinkBackendConfig  # noqa: E402
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface  # noqa: E402
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig  # noqa: E402
from pegasus.simulator.params import ROBOTS, SIMULATION_ENVIRONMENTS  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

TWIN = args.twin_mass > 0.0
if TWIN:
    from omni.isaac.core.prims import RigidPrimView  # noqa: E402
    from pegasus.simulator.logic.dynamics import LinearDrag  # noqa: E402
    from pegasus.simulator.logic.thrusters import QuadraticThrustCurve  # noqa: E402
    from pxr import Gf, UsdPhysics  # noqa: E402


def say(msg):
    carb.log_warn(f"[isaac_multi] {msg}")
    print(f"[isaac_multi] {msg}", flush=True)


class App:
    def __init__(self):
        self.spawn = [tuple(float(x) for x in s.split(",")) for s in args.spawn_ne.split(";") if s.strip()]
        self.n = len(self.spawn)
        os.makedirs(args.out, exist_ok=True)
        self.timeline = omni.timeline.get_timeline_interface()
        self.pg = PegasusInterface()
        self.pg._world_settings["physics_dt"] = 1.0 / float(args.physics_hz)
        self.pg._world = World(**self.pg._world_settings)
        self.world = self.pg.world
        env = args.env if args.env in SIMULATION_ENVIRONMENTS else "Flat Plane"
        self.pg.load_environment(SIMULATION_ENVIRONMENTS[env])
        say(f"environment '{env}', {self.n} vehicles, PX4 {self.pg.px4_path} airframe {self.pg.px4_default_airframe}, "
            f"physics {args.physics_hz:g} Hz, sensors {args.sensor_noise}"
            + (f" x{args.sensor_noise_scale:g}" if args.sensor_noise_scale is not None else ""))
        self.vehicles = []
        for i, (north, east) in enumerate(self.spawn):
            cfg = MultirotorConfig()
            if TWIN:                                              # 정합 기체의 rotor 상수와 drag
                cfg.thrust_curve = QuadraticThrustCurve({"rotor_constant": [args.twin_rk] * 4,
                                                         "rolling_moment_coefficient": [args.twin_cm] * 4})
                cfg.drag = LinearDrag([float(x) for x in args.twin_drag.split(",")])
            if args.sensor_noise != "pegasus":          # 실기에서 잰 센서 잡음 모델
                sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                from ros2_pegasus_isaac.pegasus_sensors import make_sensors
                cfg.sensors = make_sensors(args.sensor_noise, scale=args.sensor_noise_scale, path=args.sensor_noise_file,
                                           seed=None if args.sensor_seed is None else args.sensor_seed + i)
            cfg.backends = [PX4MavlinkBackend(PX4MavlinkBackendConfig({
                "vehicle_id": i, "px4_autolaunch": True, "px4_dir": self.pg.px4_path,
                "px4_vehicle_model": self.pg.px4_default_airframe, "enable_lockstep": not args.no_lockstep}))]
            self._exact_dt(cfg.backends[0])
            if args.px4_domains:
                self._domain_on_launch(cfg.backends[0], int(args.px4_domains.split(",")[i]))
            v = Multirotor("/World/quadrotor", ROBOTS["Iris"], i, [east, north, 0.07],
                           Rotation.from_euler("XYZ", [0.0, 0.0, 90.0], degrees=True).as_quat(), config=cfg)
            self.vehicles.append(v)
        self.world.reset()
        self.dt = float(self.pg._world_settings.get("physics_dt", 1.0 / 250.0))
        if TWIN:
            self._twin()
        self.wander = None
        if args.trim_wander_file:
            self._trim_replay()
        elif args.trim_wander:
            self._trim_wander()
        self.stop = False
        self.rec = {"t": [], "p": [], "v": [], "q": [], "trim": []}
        self._markers()
        if args.shot_every > 0:
            self._lights()
        self.draw = None

    @staticmethod
    def _exact_dt(backend):
        """Pegasus 는 physics dt 를 float32 로 backend 에 넘기고 PX4 clock 을 int(dt * 1e6) us 만큼 진행시킨다.
        float32(1/200) * 1e6 = 4999.9999 -> 4999 us 라 두 step 이 9998 us 로 uXRCE-DDS client 의 10 ms 간격보다 조금 짧고,
        그래서 sample 간격이 5 / 10 / 15 ms 로 흔들린다(측정). dt 를 정수 us 로 반올림해 넘긴다
        (+0.5 us 는 int() 가 그 아래로 내려가지 않게 하는 여유): 정확히 5000 us."""
        orig = backend.update

        def update(dt):
            return orig((round(float(dt) * 1e6) + 0.5) * 1e-6)
        backend.update = update

    @staticmethod
    def _domain_on_launch(backend, domain):
        """Pegasus 는 backend.start() 안에서 이 프로세스의 환경으로 PX4 를 띄운다(px4_launch_tool.py 는 Popen 시점의
        os.environ 을 쓴다). PX4 rcS 는 ROS_DOMAIN_ID 를 UXRCE_DDS_DOM_ID 로 복사하므로 그 호출 동안만 값을 바꾼다."""
        orig = backend.start

        def start():
            old = os.environ.get("ROS_DOMAIN_ID")
            os.environ["ROS_DOMAIN_ID"] = str(domain)
            try:
                return orig()
            finally:
                if old is None:
                    os.environ.pop("ROS_DOMAIN_ID", None)
                else:
                    os.environ["ROS_DOMAIN_ID"] = old
        backend.start = start
        say(f"PX4 of this vehicle will join ROS domain {domain}")

    def _markers(self):
        """지면의 출발점 원판 (그림 보조용, 실패해도 비행에는 영향 없음)."""
        try:
            from omni.isaac.core.objects import VisualCylinder
            colors = [(0.16, 0.47, 0.84), (0.92, 0.41, 0.20), (0.11, 0.69, 0.48), (0.93, 0.63, 0.0)]
            for i, (north, east) in enumerate(self.spawn):
                VisualCylinder(prim_path=f"/World/start_marker_{i}", position=np.array([east, north, 0.005]), radius=0.35,
                               height=0.01, color=np.array(colors[i % len(colors)]))
        except Exception as e:  # noqa: BLE001
            say(f"markers skipped: {e}")

    def _twin(self):
        """모든 기체를 sim-to-real 정합 기체로 만든다: 총질량과 관성(rotor link 포함), 측정한 torque-thrust coupling 을
        내는 COM, motor 1차 지연. RHUKF simulator run_sim.py 와 같은 절차를 옮겨 쓴다(import 하지 않음):
        body = 총량 - rotor 몫을 USD attribute 와 PhysX view 양쪽에 쓰고, 다시 읽어 기록한다."""
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        m_tot = float(args.twin_mass)
        I_tot = np.array([float(x) for x in args.twin_inertia.split(",")])
        K = [float(x) for x in args.twin_k.split(",")]
        for i, v in enumerate(self.vehicles):
            pre = v._stage_prefix
            try:
                body = RigidPrimView(prim_paths_expr=pre + "/body", name=f"twin_body_{i}")
                rotors = RigidPrimView(prim_paths_expr=pre + "/rotor[0-3]", name=f"twin_rotors_{i}")
                self.world.scene.add(body); self.world.scene.add(rotors)
                body.initialize(); rotors.initialize()
                rm = np.asarray(rotors.get_masses(), dtype=float).ravel()
                ri = np.asarray(rotors.get_inertias(), dtype=float).reshape(len(rm), 9)
                rp, _ = rotors.get_world_poses()
                bp, bq = body.get_world_poses()
                bq = np.asarray(bq, dtype=float).reshape(4)                       # w, x, y, z
                Rb = Rotation.from_quat([bq[1], bq[2], bq[3], bq[0]]).as_matrix()
                rel = (np.asarray(rp, dtype=float).reshape(len(rm), 3) - np.asarray(bp, dtype=float).reshape(3)) @ Rb   # body FLU
                I_r = ri[:, [0, 4, 8]].sum(axis=0)
                for j in range(len(rm)):
                    x, y, z = rel[j]
                    I_r = I_r + rm[j] * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
                m_r = float(rm.sum())
                m_body, I_body = m_tot - m_r, I_tot - I_r
                if m_body <= 0.0 or np.any(I_body <= 0.0):
                    raise ValueError(f"body mass / inertia not physical after the rotor share ({m_body:.4f}, {I_body})")
                c = rel.mean(axis=0)                                              # rotor 중심, body FLU
                f = m_body / m_tot
                com = np.array([c[0] - K[1] / f, c[1] - K[0] / f, c[2]])          # run_sim.py _apply_com_align 과 같은 식
                prim = stage.GetPrimAtPath(pre + "/body")
                api = UsdPhysics.MassAPI(prim) if prim.HasAPI(UsdPhysics.MassAPI) else UsdPhysics.MassAPI.Apply(prim)
                api.CreateMassAttr().Set(float(m_body))
                api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*[float(x) for x in I_body]))
                api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*[float(x) for x in com]))
                body.set_masses(np.array([m_body], dtype=np.float32))
                body.set_inertias(np.array([[I_body[0], 0, 0, 0, I_body[1], 0, 0, 0, I_body[2]]], dtype=np.float32))
                body.set_coms(np.array([com], dtype=np.float32))
                rb_m = float(np.asarray(body.get_masses()).ravel()[0])
                rb_I = np.asarray(body.get_inertias()).ravel()[[0, 4, 8]]
                rb_c = np.asarray(body.get_coms()[0]).ravel()[:3]
                ok = abs(rb_m + m_r - m_tot) < 1e-3 and np.all(np.abs(rb_I + I_r - I_tot) < 1e-5) and np.all(np.abs(rb_c - com) < 1e-5)
                say(f"twin {i} {'OK' if ok else 'MISMATCH'}: total {rb_m + m_r:.4f} kg (body {rb_m:.4f} + rotors {m_r:.4f}), "
                    f"I {np.round(rb_I + I_r, 6).tolist()}, rotor centroid FLU {np.round(c, 5).tolist()}, COM FLU {np.round(rb_c, 5).tolist()}")
            except Exception as e:  # noqa: BLE001
                say(f"twin {i} FAILED: {e}")
                raise
            if args.twin_motor_tau > 0.0:
                self._motor_lag(v._thrusters, float(args.twin_motor_tau))
        say(f"twin: rotor k {args.twin_rk:.5e}, moment c {args.twin_cm:.5e}, drag {args.twin_drag}, motor lag {1e3 * args.twin_motor_tau:.0f} ms")

    def _trim_wander(self):
        """실기의 trim torque 는 비행 중 움직이고(각가속도로 4 s 안에 median 2.3-5.1 rad/s^2, 최대 6.7-14.0),
        attitude 제어기의 DOB 가 이를 따라가야 한다. 여기서는 roll, pitch 에 주어진 peak-to-peak [rad/s^2] 와 주기의
        사인을 torque I_total * 값으로 body(FLU)에 건다. 기체마다 위상이 다르고, 지면 위 0.3 m 에서 0.8 m 사이에서 서서히 켠다."""
        if not TWIN:
            raise SystemExit("--trim-wander needs the aligned vehicle (--twin-mass, --twin-inertia): the torque is inertia x it")
        pp = np.array([float(x) for x in args.trim_wander.split(",")] + [0.0])[:3]
        I_tot = np.array([float(x) for x in args.twin_inertia.split(",")])
        w = 2.0 * np.pi / float(args.trim_wander_period)
        self.wander = {"acc": np.zeros((self.n, 3))}
        for i, v in enumerate(self.vehicles):
            ph = np.random.default_rng(int(args.trim_wander_seed) + i).uniform(0.0, 2.0 * np.pi, 3)

            def step(dt, i=i, v=v, ph=ph):
                z = float(v._state.position[2])
                a = min(max((z - 0.3) / 0.5, 0.0), 1.0) * 0.5 * pp * np.sin(w * float(self.world.current_time) + ph)
                self.wander["acc"][i] = a
                if np.any(a != 0.0):
                    v.apply_torque([float(x) for x in I_tot * a], "/body")

            self.world.add_physics_callback(v._stage_prefix + "/trim_wander", step)
        say(f"trim wander: sine, peak-to-peak roll {pp[0]:g} / pitch {pp[1]:g} rad/s^2, period {args.trim_wander_period:g} s "
            f"(torque amplitude {np.round(0.5 * pp * I_tot, 4).tolist()} N m), seed {args.trim_wander_seed}")

    def _trim_replay(self):
        """_trim_wander 와 같은 torque 경로를 쓰되 각가속도는 실기 기록에서 가져온다(trim_record.py: d = -trim, body FLU).
        기체마다 기록의 다른 구간을 쓴다."""
        if not TWIN:
            raise SystemExit("--trim-wander-file needs the aligned vehicle (--twin-mass, --twin-inertia): the torque is inertia x it")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import trim_record
        rec = trim_record.load(args.trim_wander_file, args.trim_wander_file_mean)
        I_tot = np.array([float(x) for x in args.twin_inertia.split(",")])
        sc = float(args.trim_wander_scale)
        self.wander = {"acc": np.zeros((self.n, 3))}
        for i, v in enumerate(self.vehicles):
            off = float(args.trim_wander_file_t0) + i * float(args.trim_wander_file_stride)

            air = [None]                                       # 기체가 처음 0.3 m 를 넘은 sim 시각

            def step(dt, i=i, v=v, off=off, air=air):
                z, now = float(v._state.position[2]), float(self.world.current_time)
                if air[0] is None and z > 0.3:
                    air[0] = now
                # 이륙 뒤 3 s 에 걸쳐 켠다. 기록은 움직임 중간에서 시작하므로 상승하는 0.3 s 안에 켜면 실기가 겪지 않은
                # torque step 이 된다 (PX4 가 제어하는 기체도 이륙 중 0.3-0.6 m 옆으로 밀렸다)
                ramp = 0.0 if air[0] is None else min((now - air[0]) / 3.0, 1.0)
                a = ramp * min(max((z - 0.3) / 0.5, 0.0), 1.0) * trim_record.sample(rec, off + now, sc)
                self.wander["acc"][i] = a
                if np.any(a != 0.0):
                    v.apply_torque([float(x) for x in I_tot * a], "/body")

            self.world.add_physics_callback(v._stage_prefix + "/trim_wander", step)
        say(f"trim wander: record {os.path.basename(args.trim_wander_file)} ({rec['t'][-1]:.0f} s, mean {args.trim_wander_file_mean}: "
            f"roll {rec['mean_trim'][0]:+.1f} / pitch {rec['mean_trim'][1]:+.1f} rad/s^2), scale {sc:g}, "
            f"vehicle i from record time {args.trim_wander_file_t0:g} + {args.trim_wander_file_stride:g} i s")

    @staticmethod
    def _motor_lag(tc, tau):
        """rotor 속도 reference 에 거는 1차 지연 (run_sim.py 의 _install_motor_lag, 가속 · 감속 대칭)."""
        tc._raw_ref = list(tc._input_reference)
        tc._lag_state = np.asarray(tc._input_reference, dtype=float).copy()
        orig_update = tc.update

        def set_ref(ref):
            tc._raw_ref = list(ref)

        def update(state, dt):
            raw = np.asarray(tc._raw_ref, dtype=float)
            tc._lag_state += (dt / (tau + dt)) * (raw - tc._lag_state)
            tc._input_reference = list(tc._lag_state)
            return orig_update(state, dt)

        tc.set_input_reference = set_ref
        tc.update = update

    def _lights(self):
        """그림용 sky dome 과 sun (기본 환경은 headless 실행에서 검게 렌더된다)."""
        try:
            import omni.usd
            from pxr import Gf, UsdGeom, UsdLux
            stage = omni.usd.get_context().get_stage()
            dome = UsdLux.DomeLight.Define(stage, "/World/uavctl_sky")
            dome.CreateIntensityAttr(900.0)
            dome.CreateColorAttr(Gf.Vec3f(0.72, 0.84, 1.0))
            sun = UsdLux.DistantLight.Define(stage, "/World/uavctl_sun")
            sun.CreateIntensityAttr(2600.0)
            sun.CreateAngleAttr(1.5)
            UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(38.0, 22.0, 0.0))
            say("lights added (sky dome + sun)")
        except Exception as e:  # noqa: BLE001
            say(f"lights skipped: {e}")

    def _trails(self, seconds=22.0):
        """최근 몇 초 동안의 비행 경로를 색 선으로 그린다 (그림 보조용)."""
        try:
            if self.draw is None:
                try:
                    from isaacsim.core.utils.extensions import enable_extension
                    enable_extension("isaacsim.util.debug_draw")
                    from isaacsim.util.debug_draw import _debug_draw
                except Exception:  # noqa: BLE001
                    from omni.isaac.core.utils.extensions import enable_extension
                    enable_extension("omni.isaac.debug_draw")
                    from omni.isaac.debug_draw import _debug_draw
                self.draw = _debug_draw.acquire_debug_draw_interface()
            n = int(seconds * 50)
            P = np.array(self.rec["p"][-n::3])
            if len(P) < 3:
                return
            colors = [(0.16, 0.47, 0.84, 1.0), (0.92, 0.41, 0.20, 1.0), (0.11, 0.69, 0.48, 1.0), (0.93, 0.63, 0.0, 1.0)]
            self.draw.clear_lines()
            for i in range(P.shape[1]):
                a = [tuple(float(x) for x in q) for q in P[:-1, i]]
                b = [tuple(float(x) for x in q) for q in P[1:, i]]
                self.draw.draw_lines(a, b, [colors[i % 4]] * len(a), [4.0] * len(a))
        except Exception as e:  # noqa: BLE001
            say(f"trails skipped: {e}")

    def _state(self):
        P, V, Q = [], [], []
        for v in self.vehicles:
            s = v.state
            P.append(np.asarray(s.position, float)); V.append(np.asarray(s.linear_velocity, float))
            Q.append(np.asarray(s.attitude, float))
        return np.array(P), np.array(V), np.array(Q)

    def _camera(self, P, wide):
        c = P.mean(axis=0)
        span = float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), 3.0))
        d = (2.0 if wide else 0.95) * span
        eye = [c[0] - 0.85 * d, c[1] - 0.85 * d, c[2] + (0.42 if wide else 0.30) * d]
        try:
            self.pg.set_viewport_camera(eye, [float(c[0]), float(c[1]), float(c[2])])
        except Exception as e:  # noqa: BLE001
            say(f"camera: {e}")

    def _follow(self, P):
        """추적 camera: target = 기체들의 중심, eye 는 고정 방위. 둘 다 low-pass 를 걸어 떨리지 않게 한다."""
        c = P.mean(axis=0)
        span = float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), np.ptp(P[:, 2]), 1.0))
        d = args.follow_dist if args.follow_dist > 0 else max(6.0, 2.5 * span)
        f = getattr(self, "_fol", None)
        if f is None:
            f = self._fol = {"c": c.copy(), "d": d}
        a = 0.12                                              # 렌더 프레임(~25 Hz)마다 적용, 시정수 ~0.3 s
        f["c"] += a * (c - f["c"])
        f["d"] += a * (d - f["d"])
        az, el = np.radians(args.follow_az), np.radians(args.follow_el)
        off = f["d"] * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        try:
            self.pg.set_viewport_camera([float(x) for x in f["c"] + off], [float(x) for x in f["c"]])
        except Exception as e:  # noqa: BLE001
            if not getattr(self, "_fol_warned", False):
                self._fol_warned = True
                say(f"follow camera: {e}")

    def _shot(self, name):
        try:
            from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
            capture_viewport_to_file(get_active_viewport(), os.path.join(args.out, name))
        except Exception as e:  # noqa: BLE001
            say(f"picture {name} failed: {e}")

    def run(self):
        self.timeline.play()
        t_sim, k, t_wall0 = 0.0, 0, time.perf_counter()
        # pacing 기준점. sim 이 뒤처지면 기준점을 다시 잡아서, 따라잡으려고 real time 보다 빨리 돌지 않게 한다
        # (누적 시간 기준 상한은 느린 이륙 뒤 1.01-1.03 x 로 빨라진다)
        a_sim, a_wall = 0.0, t_wall0
        win = {"sim": 0.0, "wall": t_wall0, "late": 0, "steps": 0, "lag_max": 0.0}
        next_shot = args.shot_from if args.shot_every > 0 else float("inf")
        pending = None                                        # (남은 렌더 프레임 수, 파일 이름)
        n_shot = 0
        say("running")
        while simulation_app.is_running() and not self.stop and t_sim < args.max_time:
            render = (not args.headless and k % 8 == 0) or pending is not None
            self.world.step(render=render)
            try:                                              # render step 은 physics 를 dt 보다 더 진행시킬 수 있다
                t_sim = float(self.world.current_time)
            except Exception:  # noqa: BLE001
                t_sim += self.dt
            k += 1
            if k % 5 == 0:                                    # 50 Hz ground truth
                P, V, Q = self._state()
                self.rec["t"].append(t_sim); self.rec["p"].append(P); self.rec["v"].append(V); self.rec["q"].append(Q)
                if self.wander is not None:
                    self.rec["trim"].append(self.wander["acc"].copy())
            if args.follow and render and pending is None:
                P, _, _ = self._state()
                self._follow(P)
            if pending is not None:
                pending[0] -= 1
                if pending[0] == 4:                           # camera 이동 뒤 renderer 가 안정될 프레임을 기다리고 찍는다
                    self._shot(pending[1])
                if pending[0] <= 0:
                    pending = None
            elif t_sim >= next_shot:
                P, _, _ = self._state()
                wide = n_shot % 2 == 0
                self._trails()
                self._camera(P, wide)
                pending = [34, f"scene_{n_shot:03d}_{'wide' if wide else 'near'}_t{t_sim:05.1f}.png"]
                n_shot += 1
                next_shot += args.shot_every if not wide else 0.6
            now = time.perf_counter()
            win["steps"] += 1
            if t_sim - win["sim"] >= 10.0:                    # sim 10 s 마다 구간 real-time factor 출력
                P, _, _ = self._state()
                say(f"t {t_sim:6.1f} s  rtf(10 s) {(t_sim - win['sim']) / max(now - win['wall'], 1e-9):.3f}  "
                    f"late steps {100.0 * win['late'] / max(win['steps'], 1):.0f} %  max lag {1e3 * win['lag_max']:.0f} ms"
                    f"  rtf(all) {t_sim / max(now - t_wall0, 1e-9):.3f}  alt " + " ".join(f"{z:.1f}" for z in P[:, 2]))
                self.save()
                win = {"sim": t_sim, "wall": now, "late": 0, "steps": 0, "lag_max": 0.0}
            lag = (t_sim - a_sim) / args.speed - (now - a_wall)
            if lag > 0.0:
                time.sleep(min(lag, 0.02))
            elif lag < -0.05:                                 # 50 ms 넘게 뒤처지면 따라잡지 않고 기준점을 다시 잡는다
                win["late"] += 1
                win["lag_max"] = max(win["lag_max"], -lag)
                a_sim, a_wall = t_sim, now
        self.save()
        say("closing")
        self.timeline.stop()
        simulation_app.close()

    def save(self):
        if self.rec["t"]:
            np.savez_compressed(os.path.join(args.out, "gt.npz"), t=np.array(self.rec["t"]), p_enu=np.array(self.rec["p"]),
                                v_enu=np.array(self.rec["v"]), q=np.array(self.rec["q"]), spawn_ne=np.array(self.spawn),
                                **({"trim_acc": np.array(self.rec["trim"])} if self.rec["trim"] else {}))


def main():
    app = App()

    def _sig(signum, frame):
        app.stop = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    app.run()


if __name__ == "__main__":
    main()
    sys.exit(0)
