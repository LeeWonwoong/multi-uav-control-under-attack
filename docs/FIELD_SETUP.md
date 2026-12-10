# 현장 준비 절차

실기 3 대 비행 전에 지상 노트북, 기체별 Jetson, FC 를 준비하는 순서다. 비행 자체의 명령(GO, 공격 키)은
`scripts/field/uav_up.sh` 와 `scripts/field/ground.sh` 머리말에 있다.

## 구성

- 쿼드로터 3 대(containment, 세로 대형)를 각 기체의 Jetson 에서 도는 노드(`ros2_pegasus_isaac/swarm_main.py`)로 날린다.
  지상 노트북은 지상 도구(`scripts/field/ground.sh`: GO `g`, 공격 `a`/`s`, 실시간 3D 창)만 돌린다.
- 기체 번호는 UAV 1 · 2 · 3. 각 Jetson 의 ssh 주소는 `config/field_hosts.yaml` 의 `uav1` · `uav2` · `uav3` 에 적는다.
  핫스팟이 주소를 바꾸면 `scripts/field/find_jetsons.py` 로 다시 찾는다(1 절).
- ROS 도메인: 기체 n 의 PX4 ↔ Jetson = `10 + n`(11 · 12 · 13), 세 Jetson ↔ 지상 노트북 = `20`.
- 제어기 옵션: `-pos` = 위치 제어기, `-att` = 자세 제어기(기본 `smc` = SMC + DOB, `-att lqi` 는 자세 LQI). PX4 자세 제어기(`-att px4`)는 지금 Isaac SITL 에서만 받는다.
  기체 · 지상 · fetch 명령에 같은 값을 준다. 기록 폴더 이름이 이 값으로 정해진다.
- 명령은 저장소가 모든 기계에서 `~/projects/uav_lqr_hinf` 에 있다고 가정한다(`check_setup.py` 기본값,
  `config/field_hosts.yaml` 의 `repo`). 다른 경로를 쓰면 `repo` 를 바꾼다.

## 안전 규칙

- 시동 · OFFBOARD 시험은 프로펠러를 뺀 상태에서만, 사람이 확인한 뒤에 한다.
- `sudo` 가 필요한 줄(apt, make install, usermod)은 각 기계의 터미널에서 직접 친다.
- 프로세스는 PID 로만 끈다. 꼬이면 노트북에서 `scripts/field/reset.sh`, Jetson 에서 `scripts/field/reset.sh -n`.
- PX4 펌웨어는 PX4 v1.16.2 트리가 있는 워크스테이션에서 빌드한다(`scripts/build_field_firmware.sh`).
  노트북 · Jetson 에서는 PX4 를 빌드하지 않는다. 묶음에 `.px4` 가 없으면 워크스테이션에서 빌드한 뒤 묶음을 다시 만든다.
- 기체 사이 메시지에는 형식 번호(`swarm_core.VER`)가 있다. 세 Jetson 과 노트북이 같은 묶음이어야 서로 메시지를 받는다.

## 0. 지상 노트북

```
git clone https://github.com/LeeWonwoong/multi-uav-control-under-attack.git ~/projects/uav_lqr_hinf   # 또는 묶음 zip 을 푼다
cd ~/projects/uav_lqr_hinf
python3 scripts/field/check_setup.py laptop
scripts/field/setup_px4_msgs.sh        # px4_msgs v1.16.2 를 전용 workspace ~/uav_lqr_ws 에 빌드(묶음 안 소스, 기존 ~/colcon_ws 는 그대로)
```
`MISSING` 줄의 `fix:` 를 따른다. 묶음은 워크스테이션에서 `scripts/field/make_bundle.sh` 로 만든다.

## 1. 네트워크와 ssh

- 노트북과 세 Jetson 이 같은 핫스팟에 붙는다. Jetson 주소를 알아내 `config/field_hosts.yaml` 에 `"<사용자>@<주소>"` 로 적는다.
- Jetson 은 Ubuntu 22.04(JetPack 6)여야 한다. ROS 2 Humble apt 패키지가 22.04 용이다. `check_setup.py jetson N` 의 첫 줄로 확인한다.
- ssh 키 등록: `ssh-keygen -t ed25519`(한 번) → 기체마다 `ssh-copy-id <사용자>@<주소>`.
- 주소가 바뀌어도 ssh 가 되도록 노트북 `~/.ssh/config` 에 핫스팟 대역 블록을 둔다(`Host <대역>.*`, `User <사용자>`,
  `StrictHostKeyChecking no`, `UserKnownHostsFile /dev/null`, `LogLevel ERROR`).
  주소가 맞을 때 한 번 `python3 scripts/field/find_jetsons.py --learn`, 이후 주소가 바뀌면
  `python3 scripts/field/find_jetsons.py --update`(일련번호로 찾아 `field_hosts.yaml` 을 고친다).
- ROS 2 가 기계 사이에서 보이는지: Jetson 하나에서 `ROS_DOMAIN_ID=20 ros2 topic pub /chk std_msgs/String "data: hi"`,
  노트북에서 `ROS_DOMAIN_ID=20 ros2 topic echo /chk`. 안 보이면 핫스팟이 멀티캐스트를 막는 것이다.

## 2. Jetson 마다 묶음 복사 (노트북에서)

```
H=<사용자>@<JetsonN 주소>
ssh $H 'mkdir -p ~/projects'
rsync -a --delete --exclude results ~/projects/uav_lqr_hinf/ $H:~/projects/uav_lqr_hinf/
```
묶음을 고칠 때마다 세 Jetson 에 같은 명령으로 다시 맞춘다.

## 3. Jetson 마다 점검과 설치

```
ssh -t $H 'cd ~/projects/uav_lqr_hinf && python3 scripts/field/check_setup.py jetson N'
```
필요한 것: ROS 2 Humble, `~/uav_lqr_ws` 의 px4_msgs v1.16.2(`ssh -t $H 'cd ~/projects/uav_lqr_hinf && scripts/field/setup_px4_msgs.sh'`),
MicroXRCEAgent, tmux, `pip install --user osqp`, FC 직렬선(기본 `/dev/ttyUSB0`, 921600. 다르면 `export UAV_SERIAL=…` · `UAV_BAUD=…`),
`dialout` 권한. `MISSING` 의 `fix:` 를 순서대로 따르고, 모두 되면 `READY` 가 나온다.
MPC 계산 시간: `python3 scripts/bench_mpc.py --profile config/profiles/field_swarm1.yaml` → 최악 스텝 < 3 ms.

## 4. FC (기체마다)

순서는 백업, 펌웨어, 파라미터, 센서 보정, 모터 시험, GPS 확인이다.

- 백업 먼저(펌웨어를 바꾸기 전): `python3 scripts/field/fc_params.py N --port /dev/ttyACM0 --save before_uavN.params`.
- 펌웨어: 묶음의 `config/px4_firmware/out/px4_fmu-v6c_v1.16.2_lqr_field.px4` 를 올린다(세 대 같은 파일, QGC 펌웨어 탭,
  md5 는 같은 폴더의 `.md5`).
- 파라미터는 USB 로 스크립트가 넣는다(`scripts/field/fc_params.py`, 값과 출처는 `config/fc_params.yaml`:
  공통 값, 기체별 `MAV_SYS_ID n` · `UXRCE_DDS_DOM_ID 10+n`, 조종기 `RC_MAP_*`).
  FC 의 USB 를 노트북(또는 그 기체의 Jetson)에 꽂고 QGC 는 닫은 채로 순서대로 친다:
  ```
  python3 scripts/field/fc_params.py N --port /dev/ttyACM0 --save after_fw_uavN.params  # 펌웨어 올린 뒤 상태
  python3 scripts/field/fc_params.py N --port /dev/ttyACM0 --diff                      # 읽기만: 무엇이 바뀌나
  python3 scripts/field/fc_params.py N --port /dev/ttyACM0 --apply --reboot            # 넣고, 다시 읽어 확인, 재부팅
  ```
  `--diff` 결과를 확인한 뒤에 `--apply` 한다. 읽은 값이 예상과 다르면 멈춘다. 조종기 매핑을 그대로 두려면 `--no-rc`.
  QGC 로 넣으려면 `--qgc uavN.params` 로 파일을 만들어 Parameters 화면의 Tools 메뉴에서 Load from file 을 고른다.
- 설정이 전혀 없는 새 기체: 같은 구성(프레임, 모터, FC)으로 조립했는지 확인한 뒤 위 `--diff` · `--apply` 줄에 `--baseline` 을 붙인다.
  같은 구성의 연구실 Q250 설정(`config/fc_baseline/sworl_q250_v6c.params`, PX4 v1.16.2 기본값과 다른 항목만, 보정값 제외)을 먼저 넣고
  `config/fc_params.yaml` 값을 그 위에 넣는다.
- QGC 에서 손으로 할 것: 센서(가속도 · 지자기) 보정이 안 돼 있으면 보정, 수평 보정, 조종기 보정과 스위치 확인.
- 모터 시험(프로펠러 없이): QGC Actuators 탭 슬라이더로 모터마다 자리 · 방향을 확인한다(새 기체는 필수). DShot 이라 ESC 보정은 없다.
- GPS 를 새로 단 기체: 화살표가 앞을 보게 달고, 지자기 보정을 다시 하고, 실외에서 위성 ≥ 10 · 3D fix 를 확인한다.
- 호버 추력: 같은 프레임이면 첫 Position 호버에서 `MPC_THR_HOVER` 만 한 번 확인한다(연구실 Q250 은 0.33).

## 5. 벤치 시험 (프로펠러 없이)

1. 기체 하나씩: 노트북에서 `ssh -t $H '~/projects/uav_lqr_hinf/scripts/field/uav_up.sh N VS -pos lqi -att smc -s 4 -l 2'`
   → Jetson tmux: 창 0 에이전트가 붙고, 창 1 노드가 PX4 토픽을 찾은 뒤 IDLE 에 머문다.
   노드의 `# rates` 줄에서 자세 · 각속도 100 Hz 이상, 지터 p99 ≤ 10 ms 이면 그 Jetson 에서 `touch ~/.uav_field_c_ok`
   (wiring C 실행 허가 표시, `scripts/field/node_cmd.py` 가 확인한다).
2. 세 대를 띄운 채 노트북에서 `scripts/field/ground.sh VS -pos lqi -att smc -s 4 -l 2 -k sine -a all` → 표에 세 대가 모두 보이는지 본다.
3. 조종기: SWA 시동 · SWB OFFBOARD 전환이 노드 로그에 찍히는지, failsafe, 지상 `a` / `s` 가 노드에 찍히는지 본다.
   GO(`g`)는 실외에서 GPS 가 잡힐 때만, 아주 짧게 한다(땅 위에서는 제어기가 올라가려고 모터를 크게 돌린다).
4. 끝: SWB, SWA 순서로 스위치를 위로 올리고(시동 끔) 노트북에서 `scripts/field/reset.sh`, Jetson 에서 `scripts/field/reset.sh -n`.

## 6. 실내 = GPS 없음

- 실기 profile 은 `multi.swarm.frame: gps` 로 세 기체의 공통 좌표를 GPS 기준점에 맞춘다. GPS 가 없으면 EKF2 에
  수평 위치가 없어 노드의 위치가 `valid = 0` 이 되고 `ready` 에 이르지 못한다. PX4 도 Position · OFFBOARD 위치 제어를 막는다.
- 그래서 실내 벤치로 확인되는 것: 설치, 에이전트 · 토픽, 노드 시작과 100 Hz, 세 Jetson ↔ 노트북 통신, 스위치.
- GO 까지 한 번에(모이기, 임무, 공격 키) 확인하는 시험은 GPS 가 3D 로 잡히는 실외에서, 프로펠러 없이 한다.

## 7. 문제가 생겼을 때 모을 기록

그 기체의 `results/field/<실행 이름>/uavN/node.log`, 노트북의 `…/ground/ground.log`, `check_setup.py` 출력을 모은다.
