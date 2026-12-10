# 토픽·신호 지도 (TOPICS)

무엇이 어디로 흐르는지 한 곳에 모은다. 신호는 기준, 위치 루프, 목표각, 자세 루프, 정규화, PX4 순서로 흐른다.

출처 표기:
- 참고 노드 = `docs/reference/singleUAV_offboard_adp.py`, 참고 launcher = `docs/reference/isaac_pegasus_q250.py`.
- `PX4/` = PX4 v1.16.2 소스, `MSG/` = px4_msgs v1.16.2 메시지 정의(필드 이름의 기준).
- (계산) = 이 저장소 코드로 계산한 값, (조사) = 소스를 읽어 확인한 것, (미확인) = 아직 확인하지 않은 것.

isaac5_q250 스택은 ROS 2 Jazzy + px4_msgs release/1.16 이다(참고 launcher 머리말). 같은 v1.16 계열이라 필드가 같다고 보지만 미확인이다.

---

## 0. 한눈에

```
 PX4 (EKF2) ──► vehicle_local_position ──► p, v, valid, reset ─┐  (위치 루프 입력)
            ──► vehicle_attitude ────────► q → Θ ─────────────┼─► 자세 틱 트리거 (새 timestamp_sample)
            ──► vehicle_angular_velocity ► ω (FRD) ───────────┤      (C 전환 때 없으면 거부 → state_source: odometry)
            ──► vehicle_status_v1 ───────► armed, nav_state ──┘  (비행 절차·발행 게이트)
 ┌──────────────────────── ControllerNode (한 프로세스) ────────────────────────────┐
 │ 위치 틱 50|100 Hz (자세 틱 2|1번마다): Ref ─► PositionController ─► a_cmd ─► Attack ─► clip ─► ā │
 │                ā ─► accel_to_attitude ─► (Θ_d, F, thr)  ── ZOH 20|10 ms ──┐       │
 │ 자세 틱 100 Hz: TD(Θ_d) ─► AttRef ─► AttitudeController ─► u_att          │          │
 │                ActuationChain: Wᵀ → clip → Normalizer → (τ_n, thr_n), 예측 u₁..u₄, f₁..f₄ │
 └──────────────┬──────────────────────────────────────────────────────────────┘
   ctrl_mode px4 ─► /fmu/in/trajectory_setpoint (p[,v,a])        + OCM position
   ctrl_mode A   ─► /fmu/in/trajectory_setpoint (acceleration)   + OCM acceleration
   ctrl_mode att ─► /fmu/in/vehicle_attitude_setpoint            + OCM attitude
   ctrl_mode C   ─► /fmu/in/vehicle_thrust_setpoint → /fmu/in/vehicle_torque_setpoint + OCM thrust_and_torque
   ctrl_mode D   ─► /fmu/in/actuator_motors                      + OCM direct_actuator
   SITL 대역     ─► /fmu/in/vehicle_command (arm, takeoff, offboard, land)
   디버그        ─► /uavctl/*  (로그·PlotJuggler 전용, 제어 경로 아님)
```

---

## 1. 외부 PX4 토픽

### 1-1. 공통 규칙
- **이름 접미사**: `MESSAGE_VERSION ≠ 0` 이면 `_v<N>` 이 붙는다(조사: `PX4/src/modules/uxrce_dds_client/utilities.hpp`).
  - 여기서 해당하는 것은 VehicleStatus 하나뿐이다. MESSAGE_VERSION 이 1 이라(`MSG/VehicleStatus.msg`) `/fmu/out/vehicle_status_v1` 이 된다.
  - 이름 확정은 참고 노드의 리졸버(`PX4Link._resolve`)를 옮겨 쓴다. 그래프에서 `base` 또는 `base_v*` 를 찾고, 5 s 안에 못 찾으면 `base` 로 진행한다.
- **QoS**: 참고 노드와 같이 BEST_EFFORT / TRANSIENT_LOCAL / KEEP_LAST 5 를 쓴다.
  - 연구실의 기존 현장 노드는 VOLATILE 을 쓴다. 둘 다 비행 실적이 있다(조사). 설정 키는 `node.yaml: qos.durability` 다.
- **송신 상한**: PX4 → ROS 는 토픽당 **최대 100 Hz** 다(`PX4/src/modules/uxrce_dds_client/dds_topics.h.em`).
  - 연구실의 실기 lowbw 펌웨어는 패치로 일부 토픽을 20 Hz 로 묶는다. 이 저장소의 실기 펌웨어 토픽 목록은 `config/px4_firmware/dds_topics_lqr_field.yaml` 이다.
- **타임스탬프**: 보낼 때 `timestamp` 는 노드 시계 µs 로 채운다(참고 노드 방식).
  - thrust·torque 의 `timestamp_sample` 에는 그 명령을 만든 vehicle_attitude 의 `timestamp_sample` 을 넣는다. ulog 에서 지연을 재기 위해서다.
  - timestamp=0 으로 보내면 PX4 가 수신 시각으로 채운다(조사).
- **좌표**: px4_msgs 는 NED / FRD 이고 쿼터니언은 [w,x,y,z] FRD→NED 다(`MSG/VehicleAttitude.msg`).

### 1-2. 구독 (PX4 → 노드)
가용성 열: **I5** = isaac5_q250(참고 launcher), **L45** = isaac45_local(RHUKF 시뮬레이터: 연구실 Isaac 4.5 시뮬레이터 `run_sim.py`, DDS 목록 패치), **F** = 실기 lowbw 펌웨어.

| 토픽 | 타입 | 내용·좌표 | I5 | L45 | F | 쓰는 곳 |
|---|---|---|---|---|---|---|
| `/fmu/out/vehicle_status_v1` | VehicleStatus | arming_state(ARMED 2), nav_state, nav_state_user_intention(OFFBOARD 14) (`MSG/VehicleStatus.msg`) | 있음 | 있음 | 있음 | 절차, 발행 게이트 |
| `/fmu/out/vehicle_local_position` | VehicleLocalPosition | x,y,z·vx,vy,vz NED, xy/z_valid, heading, ref_alt, xy/z_reset_counter (`MSG/VehicleLocalPosition.msg`) | ≤100 Hz | ≤100 Hz | **20 Hz** | 위치 루프 상태, 끊김 판정 |
| `/fmu/out/vehicle_attitude` | VehicleAttitude | q FRD→NED (`MSG/VehicleAttitude.msg`) | ≤100 Hz | ≤100 Hz | **20 Hz** | Θ, **자세 틱 트리거** |
| `/fmu/out/vehicle_angular_velocity` | VehicleAngularVelocity | xyz FRD rad/s 바이어스 보정, xyz_derivative (`MSG/VehicleAngularVelocity.msg`) | **미확인** (stock 은 주석, `PX4/…/dds_topics.yaml`) | 있음 (패치, `dds_topics.yaml`) | **없음** | ω, G 식별의 ω̇ |
| `/fmu/out/vehicle_odometry` | VehicleOdometry | position·velocity NED, q, angular_velocity FRD (조사) | 있음 (stock, `dds_topics.yaml`) | 있음 | 20 Hz | `state_source: odometry` 일 때 대체 입력 |
| `/fmu/out/vehicle_torque_setpoint` | VehicleTorqueSetpoint | 정규화 FRD | 미확인 (stock 에 없음) | 있음 (패치, `dds_topics.yaml`) | 100 Hz | C 전환 트림: 직전 1 s 평균 τ_n 을 `Normalizer.denormalize` 로 N·m 로 바꿔 `AttitudeController.reset(trim_body=…)` 에 준다(없으면 None). thrust 쪽은 구독하지 않는다 |
| `/fmu/out/actuator_motors` | ActuatorMotors | control[0:4] = 할당 출력 u_i (THR_MDL_FAC 적용 전) | 미확인 | 있음 (패치, `dds_topics.yaml`) | 없음 | 믹서 예측 대조 (없으면 ulog) |
| `/gt/odometry` | nav_msgs/Odometry | ENU 위치·속도(월드), [x,y,z,w] ENU/FLU, FLU 각속도, 50 Hz sim 시간 (RHUKF 시뮬레이터) | 없음 | 있음 | 없음 | `gt_monitor.py` 평가 전용, 제어 경로 금지 |

- **`state_source` 설정**(`node.yaml`):
  - `split`(기본): 참고 노드와 같이 local_position + attitude + angular_velocity 를 쓴다. **자동 대체는 없다**: C·D 전환 순간 angular_velocity 샘플이 0 개면 안전장치로 PX4 hold 하고, 운용자가 `odometry` 로 바꿔 다시 띄운다(`node_core.py`). 전환 뒤 각속도가 끊기면(벽시계 50 ms 또는 자세 샘플보다 50 ms 뒤처짐) 역시 안전장치다.
  - `odometry`: vehicle_odometry 하나로 p, v, q, ω 를 받는다. angular_velocity 가 없는 빌드용이다.
- 실기 lowbw 에서 ω 가 필요하면 `sensor_combined`(100 Hz, 바이어스 미보정)를 선택지로 둔다. 기본은 끔이다.

### 1-3. 발행 (노드 → PX4)

| ctrl_mode | 토픽 (순서) | 타입 | 주기 | 채우는 값 |
|---|---|---|---|---|
| 모두 | `/fmu/in/offboard_control_mode` | OffboardControlMode | 명령과 같은 틱 | 플래그 하나만 true: px4 `position`, A `acceleration`, att `attitude`, C `thrust_and_torque`, D `direct_actuator` (참고 노드 + 배선 D) |
| px4 | `/fmu/in/trajectory_setpoint` | TrajectorySetpoint | 위치 주기 | position = p, TRACK 기준선이면 velocity·acceleration = v_r·a_r, 아니면 NaN. jerk·yawspeed NaN, yaw = ψ |
| A | `/fmu/in/trajectory_setpoint` | TrajectorySetpoint | 위치 주기 | position·velocity = NaN, **acceleration = ā (clip 뒤) [m/s², NED, 중력 제외]**, yaw |
| att | `/fmu/in/vehicle_attitude_setpoint` | VehicleAttitudeSetpoint | 위치 주기 | q_d = euler_to_quat(Θ_d), thrust_body = [0, 0, −thr] (`MSG/VehicleAttitudeSetpoint.msg`) |
| C | ① `/fmu/in/vehicle_thrust_setpoint` → ② `/fmu/in/vehicle_torque_setpoint` | VehicleThrustSetpoint / VehicleTorqueSetpoint | 100 Hz | ① xyz = [0, 0, −thr_n] ② xyz = τ_n ∈ [−1,1]. 둘 다 timestamp_sample = 근거 자세 샘플 (`MSG/VehicleThrustSetpoint.msg`, `VehicleTorqueSetpoint.msg`) |
| D | `/fmu/in/actuator_motors` | ActuatorMotors | 100 Hz | control[0:4] = u_i (PX4 상대추력, 모터 i = CA_ROTORi), control[4:12] = NaN, reversible_flags = 0 (`MSG/ActuatorMotors.msg`) |
| SITL 대역 | `/fmu/in/vehicle_command` | VehicleCommand | 이벤트 (1–2 s 재시도) | ARM 400 p1=1, DO_SET_MODE 176 p1=1·p2=6, NAV_TAKEOFF 22 p7 = ref_alt + 5 m, NAV_LAND 21 (`MSG/VehicleCommand.msg`). **field 모드에서는 금지** |
| 금지 | `/fmu/in/actuator_attack` | ActuatorAttack | - | 절대 발행하지 않는다 (SWORL 시뮬레이터의 할당기 공격 경로) |

- **배선 C 순서는 thrust → torque 다.**
  - 할당기는 torque 가 갱신될 때만 돌고, thrust 는 마지막 값을 쓴다(`PX4/src/modules/control_allocator/ControlAllocator.cpp`).
  - 참고 노드는 torque 를 먼저 보낸다. 그러면 thrust 가 한 틱 늦으므로 순서를 바꿨다.
  - DDS 는 토픽 사이 순서를 보장하지 않는다. 뒤집혀도 피해는 한 틱(10 ms)이다.
- **스트림 게이트** `stream_gate`:
  - `user_intention`(기본): OCM 은 항상 보내고, setpoint 는 nav_state 나 nav_state_user_intention 이 OFFBOARD 일 때만 보낸다(연구실 기존 현장 노드와 같은 방식). trajectory_setpoint 가 수동비행 FlightTask 와 같은 uORB 토픽이기 때문이다.
  - `always`: 참고 노드 방식. IDLE 에서도 현재 위치 setpoint 를 보낸다.
  - 오프보드 가능 판정은 OCM 이 COM_OF_LOSS_T 안에 들어왔는지와 모드별 추정 유효성만 본다(`PX4/src/modules/commander/HealthAndArmingChecks/checks/offboardCheck.cpp`). 그래서 `user_intention` 게이트로도 진입할 수 있다.
- **OCM 심박**은 제어기가 건강할 때만 보낸다. 건강 = 상태 신선, 유한값, 계산 성공. 아프면 안전장치(HOLD = OCM position + 마지막 유한 위치)로 간다. 유한한 hold 점이 없으면 OCM 도 끊어 PX4 offboard-loss 페일세이프에 맡긴다.
- **아무것도 보내지 않는 경우** (OCM 포함): ① 이 노드가 기체를 "시동 + OFFBOARD 아님" 상태로 본 적이 없을 때(노드 시작 때 이미 OFFBOARD 면 다른 제어기의 것이다. field 모드는 아예 실패로 끝낸다) ② IDLE 에서 샘플 주기 검사가 통과하지 않았을 때(`node.yaml: safety.rate_check`: attitude 주기 평균이 dt_att ±10 % 안, p99 ≤ 2·dt_att, position 샘플 주기 평균 ≤ 1.1·dt_pos, p99 ≤ 2·dt_pos. 20 Hz 저대역 펌웨어에서는 OCM 이 나가지 않으므로 PX4 가 OFFBOARD 진입을 거부한다) ③ 종료 신호를 받았는데 이 노드가 비행 중이 아니었을 때.
- **다른 퍼블리셔**: 자체 명령 토픽(OCM·trajectory·attitude·thrust·torque·motors·vehicle_command)에 다른 퍼블리셔가 있으면 시작 때 거부하고(`PX4Link.check_foreign_publishers`), IDLE 중에 나타나면 실패로 끝낸다. 비행 중에는 오류 로그를 낸다.

---

## 2. 내부 신호 (`common/types.py`)

모든 배열은 `np.ndarray float64` 다. 단위는 SI, 좌표는 NED(관성)·FRD(바디), 오일러는 ZYX [φ, θ, ψ] rad 다.

```python
@dataclass
class VehicleState:            # PX4Link 수신 상태 (참고 노드 VehicleState 이식 + 확장). numpy 는 plant.measure() 가 같은 꼴로 채움
    ok: bool                   # status 와 위치를 모두 받았는가
    p: (3,); v: (3,)           # m, m/s NED (local_position 또는 odometry)
    Th: (3,)                   # 오일러 rad (vehicle_attitude.q → quat_to_euler)
    q: (4,)                    # [w,x,y,z] FRD→NED
    omega: (3,)                # rad/s FRD
    nav_state: int; nav_state_user_intention: int; armed: bool; failsafe: bool
    xy_valid: bool; z_valid: bool; heading: float; ref_alt: float
    xy_reset_counter: int; z_reset_counter: int; delta_xy: (2,); delta_z: float
    t_att_us: int | None       # 마지막 vehicle_attitude timestamp_sample [µs], 자세 틱 시각
    t_pos_us: int | None       # 마지막 local_position timestamp_sample [µs]
    t_rx: float | None         # 위치 수신 시각 (monotonic), 끊김 판정
    ts / lag / rx / cnt: dict  # 키 'pos'|'att'|'rate', 샘플 진단
    def state(self) -> State

@dataclass
class State:                   # 제어기 입력 (numpy 와 ROS 공통)
    t: float                   # s (PX4 timestamp_sample/1e6 또는 sim 시간)
    p: (3,); v: (3,)           # m, m/s NED
    euler: (3,); omega: (3,); q: (4,)
    valid: bool

@dataclass
class Ref:                     # 기준 (reference/, 참고 노드 Ref 확장)
    t: float
    p: (3,); v: (3,); a: (3,); j: (3,)   # NED, m · m/s · m/s² · m/s³
    yaw: float; yaw_rate: float; yaw_acc: float

@dataclass
class AccelCmd:                # 위치 제어기 출력
    t: float
    a_cmd: (3,)                # m/s² NED, 중력 제외 = a_r + u_fb (+적분 몫)
    u_fb: (3,)                 # 피드백 몫 (L2·게임 검증용)
    info: dict                 # 오차 e, 적분 상태 등

@dataclass
class AttackSample:
    t: float; w: (3,); site: str; on: bool   # w m/s² NED, site 'accel_cmd'|'ext_force'

@dataclass
class GuidanceOut:             # 위치 틱: 공격 → clip → 역산
    t: float
    a_bar: (3,)                # ā = a_cmd + w (accel_cmd) / = a_cmd (ext_force)
    a_lim: (3,)                # clip_acc 뒤 (배선 A 로 나가는 값, 역산 입력)
    theta_d: (3,)              # [φ_d, θ_d, ψ_d] rad (기울기 클립 뒤)
    F: float                   # N, m‖n‖
    thr: float                 # [0.05, 0.90], u_h‖n‖/g (참고 노드 정규화 추력)
    flags: dict                # {'acc_clip', 'tilt_clip_roll', 'tilt_clip_pitch', 'thr_clip'}

@dataclass
class AttState:                # 자세 틱 입력
    t: float; euler: (3,); euler_dot: (3,)   # Θ̇ = T(Θ)⁻¹ ω
    omega: (3,); q: (4,)

@dataclass
class AttRef:                  # 자세 기준 (attitude_ref.py)
    t: float
    theta_d: (3,)              # z1_source='filtered' 면 z₁, 'raw' 면 붙잡힌 Θ_d
    dtheta_d: (3,)             # z₂ ≈ Θ̇_d rad/s
    ddtheta_d: (3,)            # ż₂ ≈ Θ̈_d rad/s²
    F: float; thr: float       # 위치 틱 값 ZOH
    theta_d_raw: (3,); z1: (3,)   # 로그용

@dataclass
class TorqueCmd:               # 액추에이션 사슬 출력 (자세 틱)
    t: float
    u_att: (3,); frame: str    # 제어기 원출력과 그 좌표 'euler'|'body'
    tau_body: (3,)             # N·m FRD, Wᵀ 뒤·클립 뒤
    tau_norm: (3,); thr_norm: float   # → PX4
    u_motor_pred: (4,)         # PX4 actuator_motors.control 예측 (M·c)
    x_pred: (4,); w_pred: (4,); f_pred: (4,)   # PWM [0,1] · 로터 rad/s · 로터 힘 N (isaac 모델)
    sat: dict                  # {'tau_clip': (3,) bool, 'thr_clip': bool, 'motor': (4,) bool, 'w2_neg': bool}
```

| 신호 | 생산 → 소비 | 주기 | 시각·ZOH 규칙 |
|---|---|---|---|
| VehicleState / State | PX4Link 또는 plant.measure → 두 루프 | 자세 ≤100 Hz, 위치 ≤100 Hz (실기 20 Hz) | 최신 하나만 쓴다. 위치 나이 > 0.3 s 이면 안전장치 (참고 노드 STALE_SEC) |
| Ref | `traj.ref(t_traj)` → 위치 제어기, 역산(ψ) | 위치 주기 | 상태와 같은 시각으로 샘플한다 |
| AccelCmd | 위치 제어기 → 공격 주입기 | 위치 주기 | 다음 위치 틱까지 유지. 제어기에 주는 dt 는 **명목 1/pos_hz**(이산 게인의 설계 dt), 잰 주기는 로그 `dt_pos_meas` 로만 |
| AttackSample | 주입기 → 로그 (ext_force 는 플랜트) | accel_cmd 위치 주기 / ext_force 1 kHz | accel_cmd 는 위치 틱에서 샘플·유지 |
| GuidanceOut | 역산 → AttitudeRefBuilder, 배선 A·att 발행 | 위치 주기 | **ZOH = 자세 틱 2번(50 Hz) / 1번(100 Hz), 틱 수로 센다**. Θ_d 와 F 는 같은 틱에서 함께 바뀐다. foh 보간은 시각 기준(CMD_FILTER §2) |
| AttState | VehicleState → frames | 100 Hz | 매 자세 틱 새로 계산 |
| AttRef | DerivGen → 자세 제어기 | 100 Hz | 생성기는 붙잡힌 Θ_d 를 dt(≈10 ms)로 갱신 (CMD_FILTER.md) |
| TorqueCmd | 사슬 → PX4Link, 로그 | 100 Hz | PX4 할당기가 다음 torque 까지 유지 |

**한 자세 틱 안의 순서** (vehicle_attitude 새 샘플 도착):
1. VehicleState 를 갱신하고 `fsm.update()` 를 부른다. 안전장치를 먼저 본다(끊김·NaN·경계).
2. 지난 위치 틱부터 자세 틱을 hold_ticks = att_hz/pos_hz (2 | 1) 번 셌으면 위치 틱을 돈다(`flight/scheduler.py`). 순서는 Ref, 위치 제어기, 공격, clip, 역산, `set_command` 다. 지난 위치 틱부터 1.5 위치 주기(`position.yaml: resync_gap_slots`) 넘게 지났으면(샘플 유실) 이 틱에서 바로 돌고 셈을 다시 시작한다.
3. 자세 틱: DerivGen, AttRef, 자세 제어기, ActuationChain 순서로 돌고, C 일 때 자세 오차 15° 를 검사한다.
4. `fsm.command()` 에 맞춰 OCM + setpoint 를 발행한다.
5. 조종사 대역(SITL)을 처리하고, 디버그 토픽과 CSV 를 쓴다.

- 제어 출력 발행(4)은 디버그·로그(5)보다 **항상 먼저** 한다.
- 끊김 뒤에도 위치 틱은 한 번만 돈다(밀린 걸음을 몰아 돌리지 않는다). 타임스탬프 칸으로 고르지 않으므로 칸 경계 근처 지터에도 붙잡기는 늘 2틱이다(칸 방식이면 1·2·3틱이 섞인다).
- 20 Hz 벽시계 감시 타이머: 위치 샘플이 0.3 s 넘게 안 오면(모든 배선), 자세 또는 각속도 샘플이 50 ms 넘게 안 오면(C·D 일 때만; att·A 는 PX4 자세 루프가 돈다) 안전장치를 건다.
- EKF 위치 리셋(`xy/z_reset_counter` 변화): 안전 검사 **전에** 출발점·hold 점·궤적 기준점을 `delta_xy`·`delta_z` 만큼 옮긴다(PX4 FlightTask 와 같은 처리). 오차 e = p − p_r 은 그대로라 기체가 리셋량만큼 움직이지 않는다. 위치 제어기 `on_ekf_reset` 은 절대 위치로 가진 내부 상태가 있을 때만 쓴다.
- 구현: 1–3 은 `flight/pipeline.py: ControlPipeline.tick`(numpy runner 와 공용), 1–5 전체는 `ros2_pegasus_isaac/node_core.py: NodeCore`(ROS 없음, 가짜 링크로 시험). `node.py` 는 rclpy 콜백·타이머만 연결한다.
- 발행 주기: OCM 은 매 자세 틱, px4/A/att setpoint 는 위치 틱에서, C/D 는 매 자세 틱.

---

## 3. 디버그 ROS 토픽 (`/uavctl/*`, 선택)

PlotJuggler·rqt 용이고 **제어 경로가 아니다.**
- 노드는 이 토픽을 구독하지 않는다.
- 켜기와 간축은 `node.yaml: debug.enable / debug.decimate` 로 한다. 실기 기본은 끔이다.
- QoS 는 BEST_EFFORT depth 10, `header.stamp` 는 PX4 timestamp_sample 에서 만든다.

| 토픽 | 타입 | 내용 | frame_id | 주기 |
|---|---|---|---|---|
| `/uavctl/ref/pos`·`/ref/vel`·`/ref/acc` | geometry_msgs/Vector3Stamped | p_r, v_r, a_r | `ned` | 위치 주기 |
| `/uavctl/accel_cmd` | Vector3Stamped | a_cmd (중력 제외) | `ned` | 위치 주기 |
| `/uavctl/attack_w` | Vector3Stamped | w | `ned` | 위치 주기 |
| `/uavctl/accel_bar` | Vector3Stamped | ā (clip 뒤) | `ned` | 위치 주기 |
| `/uavctl/att_ref/raw` | Vector3Stamped | Θ_d 계단 | `euler_zyx` | 위치 주기 |
| `/uavctl/att_ref/z1`·`/z2`·`/z2dot` | Vector3Stamped | 미분기 출력 | `euler_zyx` | 100 Hz |
| `/uavctl/att_state` | Vector3Stamped | Θ (Θ̇ 는 `/att_rate`) | `euler_zyx` | 100 Hz |
| `/uavctl/wrench_cmd` | geometry_msgs/WrenchStamped | force.z = −F (FRD), torque = τ_body | `frd` | 100 Hz |
| `/uavctl/torque_norm` | Vector3Stamped | τ_n | `frd` | 100 Hz |
| `/uavctl/thrust_norm` | Vector3Stamped | x = thr_n (y·z = 0) | `frd` | 100 Hz |
| `/uavctl/rotor_pred` | sensor_msgs/JointState | name f1..f4, effort = f_i [N], position = u_i, velocity = ω_i | - | 100 Hz |
| `/uavctl/status` | std_msgs/String | `{level, phase, ctrl_mode, msg}` JSON | - | 절차 이벤트마다(시작·전환·안전장치·거부) |

---

## 4. 두 루프를 한 프로세스에 두는 이유

**권고:** 위치·자세 루프를 `ControllerNode` 하나에 둔다.
- 자세 틱은 vehicle_attitude 콜백에서 돌고, 위치 틱은 같은 콜백에서 자세 틱 2번(50 Hz) 또는 매번(100 Hz) 먼저 돈다.
- 루프 사이에 토픽이 없다. 참고 노드도 한 프로세스에서 모든 블록을 `tick()` 하나로 돌린다.

| 이유 | 설명 |
|---|---|
| 지연 | 루프 사이에 DDS 홉이 하나 더 생기면 직렬화와 executor 깨우기 지연이 붙는다. rclpy 에는 프로세스 내 zero-copy 가 없다(크기는 미측정). 자세 주기가 10 ms 라 무시하기 어렵다. |
| 지터 | 자세 틱은 이미 PX4 상태 도착에 묶여 있다. 두 번째 비동기 소스가 생기면 Θ_d 가 자세 틱의 임의 위상(0–10 ms)에 들어온다. |
| ZOH 일관성 | Θ_d 와 F 는 같은 자세 틱에서 함께 바뀌어야 한다. 홉이 끼면 계단 간격이 1·2·3 틱으로 흔들리고, 미분기 출력에 가짜 성분이 생긴다. |
| DDS 100 Hz 상한 | PX4 → ROS 상태가 이미 상한이다(`dds_topics.h.em`). 이 상한은 PX4 클라이언트 쪽이라 ROS↔ROS 토픽에는 걸리지 않는다. 그래도 상태가 오면 바로 계산·발행해야 한다는 사정은 같다. |
| 재현성 | numpy sim 의 스케줄(위치 먼저 → 같은 틱 자세)을 그대로 재현해야 numpy 결과와 SITL · 실기 결과를 비교할 수 있다. |
| 배포 | Jetson 에서 프로세스 하나, `gc.freeze` 하나, 종료 핸들러 하나로 끝난다. |

**두 노드로 나누면 바뀌는 것** (원할 때):
- 위치 노드 → 자세 노드로 `AttCmd{stamp = 위치 틱 timestamp_sample, Θ_d, F, thr, ψ̇_d}` 를 **메시지 하나**로 보낸다. 필드를 나누면 안 된다.
  - 표준 타입이면 Float64MultiArray + stamp, 아니면 자체 msg(colcon 빌드 필요)다.
- QoS 는 RELIABLE, depth 1 로 둔다.
- 자세 노드는 고정 1틱 지연 규칙을 쓴다. 예: "stamp + 10 ms 이후 첫 자세 틱에 적용".
- AttCmd 나이 > 40 ms 이면 안전장치를 건다.
- 미분기 시험에 "불규칙 계단" 케이스를 넣고, numpy sim 에도 같은 1틱 지연을 넣는다.
- rclpy 에서는 MultiThreadedExecutor·콜백 그룹이 필요하다. GIL 때문에 병렬 이득은 거의 없다.

---

## 5. 액추에이션 사슬 (`guidance/actuation.py`, `guidance/mixer.py`)

```
u_att (3,) ─┬ frame='euler' ─► τ = W(Θ)ᵀ u_r = T(Θ)⁻ᵀ u_r     (일률 등가)
            └ frame='body'  ─► τ = u_att
τ ─► clip(±[0.1752, 0.1752, 0.0148] N·m)                         (참고 노드 TQ_LIMIT_XY / TQ_LIMIT_Z)
(τ, thr) ─► Normalizer
     isaac_phys : τ_r = (I_TOTAL/I_nom)⊙τ → F = 4·KF·(1000·thr_inv(thr)+100)² → ω² = A_phys⁻¹[τ_r; F]
                  → x = (ω − 100)/1000 → u = f·x² + (1−f)·x → c = M⁻¹u → (τ_n, thr_n) clip   (참고 노드 IsaacPlatform.normalize)
     real_G     : τ_n = clip((τ/I)/G), thr_n = thr                                            (참고 노드 RealPlatform.normalize)
     linear     : τ_n = τ/τ_max, thr_n = thr        (비교·예비용, Isaac 에서는 쓰지 않음)
(τ_n, thr_n) ─► 예측 u = M·[τ_n; thr_n] (+순차 탈포화) ─► u_motor_pred ⟷ actuator_motors.control[0:4]
u ─► x = thr_inv(u) ─► ω = 1000x + 100 ─► f = KF·ω² ─► f_pred, A_phys·ω² ≈ [τ_r; F] (왕복 검사)
```

- **M (PX4 정규화 믹서)** 은 참고 노드 `IsaacPlatform._build_mixer` 를 옮긴다. PX4 원본은 `PX4/src/lib/control_allocation/control_allocation/ControlAllocationPseudoInverse.cpp`(조사)다.
  - none_iris 기하에서: 롤 ±0.4954, 피치 ±0.7071, 요 [0.765, 1, −0.765, −1], 추력 1 (계산).
  - 실기 X(±0.11)에서: ±0.7071 / ±0.7071 / ±1 / 1 (계산).
- **A_phys** 의 행은 [τx; τy; τz; F] = [−y_i·KF, x_i·KF, s_i·KM, KF]·ω_i² 다. s_i 는 CA_ROTORi_KM 부호다.
  - 로터 위치는 **총 COM 기준**이다.
- **정규화가 대각이 아닌 이유** (계산, isaac5_q250 호버):
  - dτ_n/dτ 의 비대각 최댓값이 0.22 다. 요 τ_n 1 단위가 롤 1.28 N·m 을 만든다.
  - PX4 가 믿는 CA 기하(0.245/0.1875)와 실제 Pegasus 로터 위치(≈0.207/0.219)가 달라서 생긴다.
  - 그래서 Isaac 에서는 축별 τ/τ_max(`linear`)를 쓰지 않는다.
- **SITL 에서 예측 대조하기**:
  - (a) 노드 CSV 의 `u_motor_pred`(=M·c)를 ulog 의 `actuator_motors.control[0:4]` 와 timestamp_sample 로 맞춰 비교한다.
    - 할당기가 이 값을 발행한다(`ControlAllocator.cpp`).
    - THR_MDL_FAC 는 그 뒤 출력 모듈에서 적용된다(`PX4/src/lib/mixer_module/functions/FunctionMotors.hpp`).
    - L45 는 `/fmu/out/actuator_motors` 로 실시간 대조도 된다.
  - (b) 모터 순서·회전방향 확인: 짧은 요 τ_n 펄스(0.05, 50 ms)를 주고 ω_z 부호와 u_i 패턴(CA_ROTORi = Pegasus rotor i, rot_dir [−1,−1,1,1], 참고 launcher)을 본다.
  - (c) G 식별: 호버에서 롤·피치·요 τ_n 소펄스를 주고 ω̇(vehicle_angular_velocity.xyz_derivative 또는 미분)로 G 를 구한다. 계산값(isaac5 192.3/164.3/37.3)과 ±10 % 로 비교한다.
- **배선 D**: 자체 믹서의 u_i 를 직접 보낸다(`Normalizer.own_motor_command`).
  ```
  f = mix_physical(F, I_ratio·τ, E_phys) → ω = √(f/KF) → x = (ω − 100)/1000 → u = THR_MDL_FAC 정방향(x) = actuator_motors.control
  ```
  `mix_physical` 은 실제 로터 기하를 쓴다. 포화되면 추력과 롤·피치를 지키면서 요를 먼저 줄이고, 이어서 공통으로 옮기고, 그래도 안 되면 롤·피치를 줄인다.
  PX4 출력 모듈이 THR_MDL_FAC 를 되돌리고 Pegasus 가 x 를 ω 로 바꾸므로 f 가 그대로 재현된다(`tests/test_mixer_actuation.py`). F 는 배선 C 와 같은 thr 에서 F 로의 사상이다.
  - 로터 기하가 있는 `isaac_phys` 대상만 허용한다(main.py·ActuationChain 이 거부). u_motor_pred 도 non-finite 검사 대상이다.
  - PX4 탈포화와 모터 고장 처리가 빠진다.
  - 모터 순서가 틀리면 즉시 뒤집힌다.
  - 실기 ESC 추력곡선은 식별되지 않았다.
  - 그래서 기본은 끔이고 SITL 에서만 쓴다.

---

## 6. 비행 절차와 토픽 (참고 노드 FlightProcedure 이식)

| phase | 들어가는 조건 | 보내는 것 (`command()`) |
|---|---|---|
| IDLE | 시작 | 기체를 시동 + OFFBOARD 아님으로 보기 전, 그리고 샘플 주기 검사 통과 전에는 **아무것도 안 보냄**. 그 뒤 OCM position, 게이트가 열리면 마지막 유한 위치 setpoint |
| ALIGN | 시동된 기체가 OFFBOARD 가 아닌 모드에 있다가 **OFFBOARD 로 들어오는 순간** (노드 시작 때 이미 OFFBOARD 면 시작 안 함). 위치·방위가 유한하고 샘플 주기 검사가 통과해야 한다. 이때 잰 주기를 CSV 에 `# measured_rates …` 줄로 남긴다 | 진입점 위치 hold, `align_time` 2 s |
| TRACK | ALIGN 끝 | 목표 C·D: att 로 시작해 `tq_start_time` 5 s 뒤 C·D. 목표 A: A. 목표 px4: p·v·a 기준선 |
| HOLD | 궤적 완료(마지막 기준점) 또는 안전장치(현재 위치) | OCM position + hold 점 |
| DONE | OFFBOARD 해제 또는 시동 해제 | 발행 중지, 로그 닫기, 요약 출력 |

- **안전장치**는 `trip(reason, 마지막 유한 위치)` → HOLD(px4) 다. 참고 조건: 위치 끊김 > 0.3 s, C 일 때 자세 오차 > 15°.
- **추가 조건**: NaN 상태, 경계(반경·고도 편차·출발점 아래 하강 `max_descent_below_start`), 자세·각속도 샘플 나이 > 50 ms(C·D), 계산 예외. NaN 가속 명령은 역산이 FloatingPointError 를 내므로 계산 예외로 잡힌다(포화된 35°·thr 0.9 명령으로 바뀌지 않는다). 제어기 출력·공격 주입 뒤 ā 도 같은 검사를 받는다.
- **C 전환 초기화** (att 에서 C 로 바뀌는 순간):
  - 미분기를 현재 Θ·Θ̇ 로 리셋하고 자세 제어기 `reset(att, ref, trim_body)` 를 부른다.
  - trim_body = 직전 `handover.trim_window_s`(1 s) 의 `/fmu/out/vehicle_torque_setpoint` 평균 τ_n 을 `Normalizer.denormalize`(그때 thr 사용)로 바꾼 **바디 N·m**다. 토픽이 없으면 None. 창은 PX4 timestamp_sample 기준이다(timer 모드에서도).
- **조종사 대역 (SITL 전용, 참고 노드 이식)** 의 단계는 wait, arm, takeoff(5 m), climb, offboard, flying, hold, land 순서다.
  - 노드 시작 때(또는 자기가 시동하기 전에) 이미 시동된 기체에는 ARM·TAKEOFF·LAND 를 보내지 않고 실패한다(다른 프로세스가 띄운 기체일 수 있다. 예: 같은 ROS 도메인의 다른 SITL).
  - 단계마다 시간 제한이 있다: data 60, wait 60, arm 30, takeoff 15, climb 60, offboard 10, start 10, land 20 s(참고 노드 값).
  - 넘으면 착륙 명령을 보내고 실패로 끝난다(종료코드 3).

---

## 7. CSV 로그 (`common/logging.py`, 참고 노드 FlightLog 이식)

참고 노드의 열 이름을 되도록 유지한다. ADP 전용 열(W·xi·psi·Ucost·sig·dWstar·wb·phib·Ubcost·dWbstar)은 뺀다.

```
# uav_lqr_hinf log: mode=numpy profile=... controller=... wiring=C pos_hz=50 att_hz=100 ...   ← 1행 주석(메타)
t,state,ctrl_mode,nav,armed,x,y,z,ref_x,ref_y,ref_z,err,vx,vy,vz,ref_vx,ref_vy,ref_vz,
ax,ay,az,ufb_x,ufb_y,ufb_z,mode,thd1,thd2,thd3,th1,th2,th3,thr,ua1,ua2,ua3,tb1,tb2,tb3,
eth1,eth2,eth3,tqon,tn1,tn2,tn3,atk_x,atk_y,atk_z,t_traj,tick_ms,
n_pos,n_att,n_rate,age_pos,age_att,age_rate,ts_pos,ts_att,ts_rate,
dthd1,dthd2,dthd3,ddthd1,ddthd2,ddthd3,uff1,uff2,uff3,
# 추가
tick,pos_step,acmd_x,acmd_y,acmd_z,abar_x,abar_y,abar_z,F,thdraw1,thdraw2,thdraw3,z1_1,z1_2,z1_3,
frame,thr_n,um1,um2,um3,um4,f1,f2,f3,f4,sat_tau,sat_thr,sat_mot,acc_clip,tilt_clip,trip,atk_on,gt_x,gt_y,gt_z,
dt_att,dt_pos_meas,t_wall_us,jumps,vfb_x,vfb_y,vfb_z,dhat1,dhat2,dhat3
```
열 목록의 기준은 `common/logging.py` 의 `LOG_COLUMNS` 다.

- **자세 틱마다 한 행**이다. `pos_step` = 1 이면 그 틱에서 위치 단계가 돌았다(50 Hz 면 두 행에 한 번, 100 Hz 면 매 행). `tick` 은 자세 틱 번호다. `dt_att` 는 잰 자세 주기, `dt_pos_meas` 는 위치 단계 행에서 지난 위치 단계부터 잰 시간이다(제어기에는 명목 dt 를 준다).
- 노드 로그에는 IDLE 에서 주기를 처음 잰 뒤 `# measured_rates_idle …`, ALIGN 진입 때 `# measured_rates …` 주석 줄이 들어간다(키 att_p95_ms, pos_p95_ms, n_att, n_pos, att_mean_ms, att_p99_ms, pos_mean_ms, pos_p99_ms). 추적 중에는 `node.yaml: rate_monitor` 가 `# rates` 줄을 쓴다. 읽기 함수는 `#` 줄을 건너뛴다. 배선 D 이면 머리줄 `motor_pred=own_mixer`, 아니면 `px4_alloc`(um*·f* 의 뜻).
- 첫 줄 `#` 주석에 실효 `pos_hz`·`att_hz`·미분기·프레임 등을 쓴다. `numpy.genfromtxt(comments='#')`, `pandas.read_csv(comment='#')`, `common.logging.read_log` 로 읽는다.
- `ax..az` 는 참고 노드와 같이 공격·클립 뒤 명령이다(u_cmd). `acmd_*` 는 제어기 출력(공격 전), `abar_*` 는 clip 전 ā 다. 따라서 `abar − acmd = w` 다.
- `gt_*` 는 numpy 플랜트의 참값 위치(SITL 노드에서는 비어 있음). n_*/age_* 진단 열은 노드에서만 채운다(numpy 에서는 nan).
- `t_wall_us` 는 노드 시작 뒤 벽시계 시간(µs), `jumps` 는 지금까지 이은 PX4 타임스탬프 튐 수, `vfb_*` 는 `position.vel_blend` 가 켜졌을 때 위치 루프가 받은 속도, `dhat*` 는 자세 DOB 외란 추정값(rad/s², DOB 가 없으면 nan)이다.
- `_attack.csv` 의 열은 `t,ax,ay,az,on` 이다(위치 틱마다). 참고 노드의 W 열은 뺀다.
