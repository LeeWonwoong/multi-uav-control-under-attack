# 참고 구현 (읽기 전용)

연구실 동료가 쓴 원본 파일 두 개다. 이 저장소에서는 실행하거나 import 하지 않고, 구조와 정합값을 참고한다.

- `isaac_pegasus_q250.py`: Isaac Sim 5.1 + Pegasus v5.1 + PX4 v1.16.2(호스트 빌드) launcher.
  Q250 등가 기체(몸체 1.222 kg + 프로펠러 = 1.340 kg, kf 8.3058e-6, km 3.24e-7, 항력 [0.35, 0.40, 0], 모터 지연 14 ms),
  Iris 형상, 실시간으로 물리 한 걸음씩 반복, 질량중심 진단. 실행 순서는 XRCE agent, launcher, PX4, node.
  `config/vehicle_isaac5_q250.yaml` 의 "reference launcher" 출처가 이 파일이다.
- `singleUAV_offboard_adp.py`: 같은 기체의 offboard node(HJI/HJB critic + IIR/MH-LA 학습).
  블록 구조, PX4Link, 비행 절차 상태 기계, Isaac/실기 정규화 사슬, 조종사 대역, 궤적, FDI 공격, 선형 3차 미분기를 참고했다.
  config 의 "reference node" 출처가 이 파일이다. ADP 는 비교군으로 `controllers/adp_reference.py` 에 옮겼다(식과 수치는 원본과 같다).
