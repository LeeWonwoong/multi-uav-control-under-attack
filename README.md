# Multi-UAV Control under Attack

Isaac Sim · Pegasus Simulator · PX4 기반 다중 쿼드로터 제어 프로젝트.
쿼드로터 3 대가 virtual leader 를 기준으로 대형(containment)을 유지하며 비행하고, 위치 제어기 출력에 들어오는 공격(false data injection) 아래에서 제어기별 성능을 비교한다.
같은 제어 코드가 numpy 시뮬레이션, Isaac Sim SITL, Jetson companion 컴퓨터(실기)에서 그대로 돈다.

<p align="center">
  <img src="docs/figures/isaac_sitl_three_uavs.jpg" width="820"><br>
  <sub>[SITL] Isaac Sim 에서 3 대가 대형을 유지하며 비행하는 화면(왼쪽)과 지상국 터미널(오른쪽: 기체별 OFFBOARD 상태, sine attack 대상).</sub>
</p>

## 주요 내용

- **위치 제어기**: LQR, LQI, H∞ zero-sum game(γ), game MPC(OSQP), SMC + DOB. 비교 기준은 PX4 기본 position controller(PID) 와 ADP.
- **자세 제어기**: LQR, LQI(hover 선형화), SDRE, SMC + DOB. 또는 PX4 attitude/rate controller.
- **공격 모델**: 위치 제어기 출력 가속도에 더해지는 신호 `ā = a_cmd + w`. sine, step, ramp, OU noise, game 이론 기반 worst-case 공격(γ = 2, 1.6). 제어기는 w 를 모른다.
- **다중 기체**: 기체마다 독립 ROS 2 노드. 이웃 상태는 공용 ROS domain 으로 주고받고, 지상국이 GO 와 공격 on/off 를 보낸다.
- **Isaac Sim 다중 기체 launcher**: Pegasus 기반, 실기 Q250 에 맞춘 digital twin(관성, 추력-토크 결합, motor lag), 실기 수준 센서 잡음, Jetson–FC link delay 재현, 실기 trim torque 기록 재생.
- **실기 도구**: Jetson 노드 실행, 지상국(GO · 공격 키 · 실시간 3D), 비행 기록 수집, FC 파라미터 확인.
- **시험**: pytest 500 여 개(제어기 인터페이스, 타이밍, 안전 규칙, 노드 로직, 현장 스크립트).

## 시스템 구조

<p align="center">
  <img src="docs/figures/control_loops.png" width="900">
</p>

- **Position loop (50 Hz)**: 기체 i 의 기준 r_i 는 virtual leader 와 이웃 기체의 평균이다(containment). 위치 제어기가 feedback u_fb 를 내고, feedforward u_ff 와 더한 가속도 명령에 공격 w_i 가 더해진다.
- **Inversion**: 공격이 섞인 가속도 명령 ū_i 에서 추력 f_i 와 목표 자세 Θ_d 를 구하고, tracking differentiator 로 Θ_d 의 1 · 2 차 미분을 만든다.
- **Attitude loop (100 Hz)**: 자세 제어기가 토크 τ_i 를 내고, 추력과 함께 PX4 control allocator 로 보낸다(wiring C). PX4 attitude 를 쓰는 구성(wiring A, att)에서는 이 단계를 PX4 가 맡는다.

PX4 와의 연결 방식(`--wiring`)은 다섯 가지다.

| wiring | companion(Jetson) 이 계산하는 것 | PX4 로 보내는 것 |
|---|---|---|
| `px4` | 없음 (비교 기준) | position setpoint, PX4 position controller 가 비행 |
| `A` | 위치 제어 | `TrajectorySetpoint.acceleration`, 나머지는 PX4 |
| `att` | 위치 제어 + inversion | `VehicleAttitudeSetpoint`, PX4 attitude/rate loop |
| `C` | 위치 제어 + inversion + 자세 제어 | `VehicleThrustSetpoint` + `VehicleTorqueSetpoint` → PX4 control allocator |
| `D` | C + 모터 분배 | `ActuatorMotors` (선택) |

### 다중 기체 구성

<p align="center">
  <img src="docs/figures/system_architecture.png" width="900">
</p>

- 기체마다 Jetson Orin 에서 노드 하나(`swarm_main --uav n`)가 돈다. 한 프로세스 안에 DDS participant 가 둘이다: PX4 쪽 ROS domain `10+n`(MicroXRCEAgent, serial), 기체 사이 공용 domain `20`.
- 기체 사이에는 `/swarm/uav<n>/state`(위치, 속도, feedforward 가속도, 비행 단계 등)만 오가고, 지상국은 `/swarm/cmd` 로 GO · hold · 공격 on/off 를 보낸다.
- 이륙 · hover · 착륙은 기체마다 조종사(RC)가 하고, 세 기체가 OFFBOARD 에 들어가면 지상국 GO 로 동시에 출발한다.

## 결과

근거 표기: **[실기]** 실제 비행 로그, **[SITL]** Isaac Sim SITL(조건마다 1 회 비행), **[모의]** 선형 모델 계산.

### 위치 제어기 비교 [SITL]

<p align="center">
  <img src="docs/figures/sitl_helix_four_controllers.png" width="900"><br>
  <sub>[SITL] 3 대 상승 나선 + 세 기체 모두 sine attack(16–36 s). 왼쪽: game MPC 3D 궤적(빨간 상자 = 공격 구간). 오른쪽: 위치 제어기 4 종(LQI, H∞, game MPC, SMC + DOB)의 기체별 추적 오차.</sub>
</p>

**ㄷ자 경로, 실기 수준 센서 잡음**: 3 대 세로 대형, ㄷ자 경로(앞 9 m → 오른쪽 6 m → 뒤 9 m, 임무 26 s). 센서 잡음은 실기 수준 프로필 × 0.75(실기 1 대 비행의 수평 오차 평균 0.23 m 와 SITL 0.21 m 가 같은 자릿수가 되는 값), GNSS 5 Hz, 이륙 뒤 compass off.
공격은 세 기체 모두에 sine(|w| ≤ 1.0 m/s², 임무 11.3–21.0 s).

| 위치 제어기 (자세: PX4) | 공격 없음: 평균 / 최대 [m] | sine attack: 평균 / 최대 [m] |
|---|---|---|
| PX4 PID (기본 이득, 가속도 feedforward 없음) | 0.52 / 1.27 | 0.56 / 1.36 |
| LQI | 0.13 / 0.32 | 0.19 / 0.59 |
| game MPC | 0.23 / 0.55 | 0.25 / 0.79 |
| SMC + DOB | 0.10 / 0.27 | 0.15 / 0.42 |

오차 = 각 기체가 대형에서 설 자리까지의 수평 거리. 모든 비행이 정지 · 충돌 없이 끝났고, 공격 중에도 가장 가까운 두 기체 간격은 1.0 m 이상이었다. PX4 PID 는 position/velocity setpoint 만 받는 조건이라 경로 추종 지연이 오차의 대부분이다.

<p align="center">
  <img src="docs/figures/sitl_error_summary.png" width="850"><br>
  <sub>[SITL] 막대 = 평균, 수염 = 95 %, 점 = 최대. C 는 자세까지 companion 의 SMC + DOB(link delay 포함, trim torque 재생 전 조건).</sub>
</p>

### Companion 자세 제어(SMC + DOB)의 한계 분석

1. **[실기]** Jetson 에서 계산한 자세 SMC + DOB 로 hover 를 4 번 시도했고 모두 실패했다(자세 오차 15° 에서 안전 정지). 같은 기체에 위치 game MPC + PX4 attitude 는 hover 65 s + 사각형 78 s 를 완주했다(수평 오차 평균 0.23 m).
2. **[실기] 원인 분석**: 비행 로그에서 토크 명령 → 자세 응답까지의 loop delay 가 58–67 ms(모터 응답 30–40 ms + Jetson 왕복 약 20 ms)였다. hover trim torque 가 4 s 안에 최대 12–14 rad/s² 변하는데 DOB 출력 한계는 2 rad/s² 였고, 그 지연에서 위상 여유는 약 15° 였다.
3. **[SITL]** 측정한 지연(64 ms)과 실기 trim torque 기록을 SITL 에 넣자, 실기에서 쓴 값은 5.1 s 만에 15° 안전 정지로 멈췄다(실기 3.6–11.7 s). 한계를 trim 변화에 맞추고 이득을 지연에 맞게 다시 고르면 1 대 · 3 대 ㄷ자 + sine attack 을 완주하지만, 자세 오차가 1.4–2.2° rms 로 남았다. 오차의 90 % 이상은 지연 때문에 누르지 못한 trim torque 변화였다.
4. 결론: 이 지연에서 이득 조정은 자세 오차와 위상 여유를 맞바꿀 뿐이고, 같은 조건에서 설계값 자세 LQI 는 오차가 더 컸다(3.2 / 5.1° rms). 남는 오차를 줄이려면 지연 자체를 줄여야 하므로, 실기 비교 비행은 PX4 attitude 위에서 진행하고 자세 제어기를 FC 안(PX4 C++ module)에서 돌리는 것을 다음 단계로 둔다.

<p align="center">
  <img src="docs/figures/sitl_attitude_smc_real_delay.png" width="900"><br>
  <sub>[SITL] 위치 LQI + 자세 SMC + DOB, 실측 loop delay 64 ms + 실기 trim torque 기록 재생 + sine attack.</sub>
</p>

## 코드 구조

<p align="center">
  <img src="docs/figures/software_structure.png" width="900">
</p>

모든 제어기는 `PositionController` / `AttitudeController` 인터페이스(`compute(state, ref, dt)`)를 따른다. 선형 상태 feedback 계열(LQR, LQI, H∞, game MPC)은 `LinearFeedback`, 자세 쪽은 `AttitudeFeedback` 을 공유하고, 어떤 제어기를 쓸지는 설정의 이름으로 고른다(`make_controllers()`). 이득 · 한계 · 주기는 모두 `config/*.yaml` 에 있다.

### 폴더

```
main.py                 단일 실행 진입점 (--mode numpy | sitl | field)
controllers/            위치 · 자세 제어기, DOB, containment 그래프, 이득 설계
attack/                 공격 신호와 주입기
reference/              기준 궤적 (hover, circle, figure8, waypoint, 실험용 경로)
guidance/               inversion(가속도 → 추력 · 자세), 명령 필터(Han TD), mixer, actuation
plant/                  numpy 6-DOF 쿼드로터, rotor 모델, PX4 allocator · inner loop 모사, 바람
sim/                    다중 주기 시뮬레이터(plant 1 kHz, 자세 100 Hz, 위치 50/100 Hz)
flight/                 제어 tick pipeline, 비행 절차, 안전 감시 (ROS 없음, sim 과 노드가 공유)
common/                 좌표계 변환, 파라미터 로더, 로깅, 시각 동기
ros2_pegasus_isaac/     ROS 2 노드(PX4 uXRCE-DDS 입출력), 다중 기체 노드 · 지상국, Isaac Sim 다중 기체 launcher
config/                 모든 값(이득, 한계, 주기, 기체 상수). 기체 상수는 값마다 {value, unit, src}
scripts/                이득 설계, 비교 실험, Isaac 실행기, 그림
scripts/u_flight/       3 대 ㄷ자 SITL 실험: 실행기, 분석, 그림
scripts/field/          실기 비행 도구 (Jetson 노드 실행, 지상국, 기록 수집, FC 파라미터)
scripts/matlab/         논문용 그림 (MATLAB)
tests/                  pytest
docs/                   토픽 지도, 명령 필터 설계, 현장 준비 절차, 그림
third_party/px4_msgs/   PX4 메시지 정의 (BSD-3-Clause)
```

`controllers/ attack/ reference/ guidance/ plant/ sim/ flight/ common/` 은 numpy 와 pyyaml 만 쓴다. rclpy 와 px4_msgs 는 `ros2_pegasus_isaac/` 안에서만 import 한다.

## 실행

### numpy 시뮬레이션 (ROS 불필요)

```bash
pip install -r requirements.txt
python3 -m pytest -q                                   # 전체 시험 (약 10 분)

# 단일 기체: 위치 LQI + 자세 SMC + DOB, 원 궤적, step 공격
python3 main.py --mode numpy --profile config/profiles/numpy_default.yaml \
    --controller lqi --att-controller smc --traj circle --attack step --duration 40

# 다중 기체 containment (기체 4 대 + virtual leader 4 개)
python3 scripts/check_containment.py                   # 그래프, 가중치, 극점
python3 scripts/run_containment.py                     # 공격 없음 / worst-case 공격 비교 그림
```

값은 YAML(`config/`)에서 바꾸거나 실행할 때 `--set key=value` 로 덮어쓴다. 실제로 쓰인 설정은 매 실행 `config_resolved.yaml` 로 남는다.

### Isaac Sim SITL

필요: Ubuntu 22.04, ROS 2 Humble, Isaac Sim 4.5 + Pegasus Simulator v4.5.1, PX4-Autopilot v1.16.2 SITL, Micro XRCE-DDS Agent, `px4_msgs`(`scripts/field/setup_px4_msgs.sh`).

```bash
python3 scripts/u_flight/run_u.py --list               # 실험 이름 목록
python3 scripts/u_flight/run_u.py B-P2 --scale 0.75 --dry   # 3 대, game MPC, sine attack: 실행할 명령만 출력
python3 scripts/u_flight/run_u.py B-P2 --scale 0.75         # 실행 → results/u_flight/<이름>/
python3 scripts/u_flight/analyze_run.py results/u_flight/<이름>
```

다른 조합은 `scripts/run_isaac_swarm.py --help`(기체 수, 위치 · 자세 제어기, 공격, 센서 잡음, link delay 등).

### 실기

Jetson(기체마다) 과 지상 노트북 준비는 [`docs/FIELD_SETUP.md`](docs/FIELD_SETUP.md). 기체 주소는 `config/field_hosts.yaml` 에 채운다.

```bash
# 기체 n 의 Jetson 에서 (조종사가 OFFBOARD 로 넘기면 노드가 제어 시작)
scripts/field/uav_up.sh <n> <비행 이름> -pos <lqi|mpc|smc> [-att <smc|lqi>]
# 지상 노트북: g = GO, a / s = 공격 on / off
scripts/field/ground.sh <비행 이름> -pos <lqi|mpc|smc> -k sine -a all
scripts/field/fetch.sh  <비행 이름> -pos <lqi|mpc|smc>      # 비행 기록 수집
```

실기 안전 한계(토크, 기울기, abort 조건)는 `config/field_caps.yaml` 에 있고, field 모드는 `--set` 으로도 이 한계를 넘을 수 없다.

## 한계와 다음 단계

- SITL 결과는 조건마다 1 회 비행이다. 같은 조건을 두 번 비행한 경우 평균 오차 차이는 약 0.02 m 였다.
- 실기 비행은 1 대(위치 game MPC + PX4 attitude)까지 했다. 3 대 실기 비행은 PX4 attitude + 위치 제어기별로 진행 예정이다.
- 자세 SMC + DOB 의 PX4 내부(C++ module) 구현은 아직 하지 않았다.

## 출처

- `third_party/px4_msgs`: PX4 메시지 정의 (PX4 Autopilot, BSD-3-Clause).
- [Pegasus Simulator](https://github.com/PegasusSimulator/PegasusSimulator): Isaac Sim 위의 다중 rotor 시뮬레이터 확장.
- 단일 기체 SITL launcher(`ros2_pegasus_isaac/isaac_launch.sh`)는 연구실의 RHUKF Isaac 시뮬레이터를 실행하고, digital twin 상수 일부는 그 보정값을 따른다.
- `docs/reference/`: 연구실 동료의 원본 코드(ADP offboard 제어기, Q250 Pegasus launcher). 허락을 받아 참고용으로 포함했고, 비교군 `controllers/adp_reference.py` 는 이 코드의 제어 법칙을 이 프로젝트의 인터페이스로 옮긴 것이다.
