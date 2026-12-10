# config/gains

위치 · 자세 제어기의 이산 이득 파일. `scripts/design_gains.py` 가 `position_{lqr,lqi,hinf}_<hz>hz.npz` (`--kind`) 와
`attitude_{lqr,lqi}_<hz>hz.npz` (`--att-kind`) 를 이 폴더에 쓰고, 파일마다 `.yaml` 요약을 함께 남긴다.

- `config/position.yaml` · `config/attitude.yaml` 의 `gains_file` 템플릿에 있는 `{hz}` 는 루프 주기다. 그래서 50 Hz 와
  100 Hz 위치 설계가 나란히 있고, `--pos-hz` 로 다시 설계하지 않고 바꾼다. 경로는 `controllers/models.gains_file(template, dt)` 로 정한다.
- 파일마다 설계한 루프 주기 `dt` 를 기록한다. `controllers/models.load_gains(path, dt_expected=...)` 는 dt 가 실행 중인
  루프와 다르면 ValueError, 파일이 없으면 FileNotFoundError 를 낸다. `main.py` 는 둘 다 설계 명령을 알려 주는 거부 (exit 2) 로 바꾼다.
- 이름 끝의 `_local45` 는 RHUKF 시뮬레이터 기체 (`config/vehicle_isaac45_local.yaml`), `_real` 은 실기 Q250
  (`config/vehicle_real_q250.yaml`) 의 관성으로 설계한 자세 이득이다. 그 기체의 profile 이 `gains_file` 을 이 이름으로 바꾸므로
  `scripts/design_gains.py --profile <그 profile>` 로 다시 만든다.
