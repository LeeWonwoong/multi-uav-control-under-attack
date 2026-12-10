# 목표각 미분기 (CMD_FILTER)

위치 루프는 Θ_d 를 **위치 주기 계단**으로 낸다. 50 Hz 면 자세 틱 2번마다, 100 Hz 면 매 틱 바뀐다(계단 없음, `position.yaml: rate_hz`).
자세 루프는 **100 Hz** 로 돌며 Θ_d, Θ̇_d, Θ̈_d 를 모두 쓴다. 이 문서는 둘 사이를 잇는 생성기를 정한다.

- 출처 표기: 참고 노드 = `docs/reference/singleUAV_offboard_adp.py`, 참고 launcher = `docs/reference/isaac_pegasus_q250.py`, (계산) = 이 저장소 코드로 계산, (조사) = 소스를 읽어 확인.
- 수치는 `scripts/compare_cmd_filters.py signal --pos-hz 50|100` 으로 계산했다(단일 스레드 numpy).
- 시험 신호: Θ_d = 0.15 sin(2t) rad 를 위치 주기로 붙잡고, 생성기는 100 Hz 로 갱신했다.

---

## 0. 요약

- **기본 = Han 추적 미분기(TD, 이산 fhan)**.
  - 축마다 따로 돌고, 요는 감기(wrap)에 안전하다.
  - (r, h₀) 는 `config/cmd_filter.yaml` 에 둔다.
- **입력 조건화는 위치 주기에 따라 자동(`cmd_filter.yaml: rate_presets`)**:
  - 50 Hz 면 `input_hold: foh`: 계단을 위치 틱 하나(20 ms) 늦춰 직선 보간한 뒤 넣는다. 같은 총지연에서 ż₂ 잡음이 크게 준다(§5).
  - 100 Hz 면 `input_hold: zoh`: 계단이 없으므로 foh 는 10 ms 지연만 더한다(§5).
  - 프리셋은 **기본값**이다. `input_hold`·`td.h0` 를 cmd_filter 최상위에 쓰면(YAML 또는 `--set cmd_filter.td.h0=[…]`) 두 주기 모두에서 그 값이 이긴다. main.py 가 시작 때 어느 키가 프리셋에서 왔는지 출력한다(`common.params.effective_cmd_filter`).
- **r (TD 가속 한계) 은 실제로 적용되는 바디 토크 클립에서 정한다**: J(0)·r ≤ 0.5·τ_clip 에서 r = [3.9, 3.8, 0.2] rad/s² 다(§4 규칙 3).
- **대안 1 = 참고 노드의 선형 3차 미분기 `lin3`**(`AttitudeDiff`, DIFF_FN 6 Hz).
  - 계단 입력 그대로도 매끄럽다(ż₂ RMS 0.086). 대신 지연이 80 ms 로 더 길다.
  - 참고 노드와 맞춰 비교할 기준선이다.
- **대안 2 = 2차 명령필터 `cf`**(Farrell 형). 크기·속도·가속 포화를 고를 수 있다.
- **해석적 `analytic`** 은 stub 이다. 위치 제어기의 u̇_fb 가 필요하고, 공격 하에서는 ẇ 를 모른다(§3-4).
- **유한차분 `fd`** 는 비교 전용이다.
- **배선 A·att 에서는 필요 없다.** PX4 자세·각속도 루프가 Θ_d 를 처리한다. 배선 C·D 에서만 쓴다(§8).

---

## 1. 어디에 쓰이나

- 자세 오차: ē = [wrap(Θ − Θ_ref); Θ̇ − z₂].
  - Θ_ref 는 `z1_source` 로 고른다.
  - 참고 노드는 **붙잡힌 Θ_d 를 그대로** 쓰고, 미분만 미분기에서 가져온다(`AttitudeHJB` 의 `e_Th = Th − Th_d`).
- 피드포워드: u_r,ff = 𝒥(Θ)ż₂ + 𝒞(Θ,Θ̇)z₂(참고 노드 `AttitudeHJB` 와 같은 꼴).
  - `output_frame='body'` 이면 ω_d = T(z₁)z₂, ω̇_d = T ż₂ + Ṫ z₂ 다(`frames.euler_rates_to_body`).
- 계단을 그냥 미분하면 z₂ 가 0 과 2Θ̇ 사이를 오가고, ż₂ 가 ±2Θ̇/h 로 튄다(§3-5).

---

## 2. 인터페이스 (`guidance/cmd_filter.py`)

```python
class DerivGen(ABC):
    def reset(self, theta0: np.ndarray, dtheta0: np.ndarray | None = None) -> None   # (3,) rad, (3,) rad/s
    def update(self, theta_d_k: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]
        # 입력: 붙잡힌(또는 foh 보간한) Θ_d (3,) rad, dt s (명목 0.01, 실제 timestamp_sample 차를 dt_clip 으로 자름)
        # 출력: z1 ≈ Θ_d [rad], z2 ≈ Θ̇_d [rad/s], z2dot ≈ Θ̈_d [rad/s²], 각 (3,)
class TrackingDifferentiator(DerivGen)   # 'td'   기본
class CommandFilter2(DerivGen)           # 'cf'
class Linear3(DerivGen)                  # 'lin3' 참고 노드 AttitudeDiff 이식
class AnalyticDeriv(DerivGen)            # 'analytic' stub → NotImplementedError
class FiniteDiff(DerivGen)               # 'fd'   비교 전용
make_deriv_gen(cfg_cmd_filter: dict, tilt_max_deg: float | None = None) -> DerivGen   # cmd_filter.yaml
# guidance/attitude_ref.py
class AttitudeRefBuilder:
    def __init__(self, deriv: DerivGen, cfg: dict)            # input_hold 'zoh'|'foh', z1_source 'filtered'|'raw'
    def reset(self, theta0, dtheta0, F0, thr0) -> None
    def set_command(self, go: GuidanceOut) -> None            # 위치 틱: Θ_d·F·thr 를 붙잡는다
    def step(self, t: float, dt: float) -> AttRef             # 자세 틱
```

- **축별 파라미터**: 모두 (3,) 배열이고 순서는 [φ, θ, ψ] 다.
- **요 감기** `wrap: [false, false, true]`:
  - 내부 오차는 wrap_pi(x₁ − v) 로 계산하고, 갱신 뒤 x₁ 을 (−π, π] 로 다시 감는다.
  - `lin3`·`cf` 는 선형이라 감은 오차를 쓰려면 입력을 연속화(unwrap)해서 넣는다.
  - 계산 결과: 0.4 rad/s 회전이 ±π 를 넘어도 max|z₂| = 0.400 이었다.
- **`foh`**: 위치 틱 k 의 Θ_d,k 와 직전 Θ_d,k−1 사이를 **명목 위치 주기 1/pos_hz 동안 시간 기준으로** 직선 보간한다: frac = clip((t − t_set)/dt_pos, 0, 1), t_set = 그 위치 틱의 시각. 자세 샘플이 지터해도 직선이 유지되고, 끊김으로 붙잡기가 길어지면 새 값에서 멈춘다(틱 수 기준 보간은 지터에 약하다). 지연은 +1/pos_hz 다. 요는 wrap_pi 차분으로 보간한다. hold_ticks = 1(100 Hz)이면 순수 1틱 지연이다.
- **시간 전진(구현)**: TD·CF 는 매 틱 지난 틱부터 흐른 dt 로 상태를 전진하고, 새 입력으로 ż₂ 를 평가한 뒤, (z₁, z₂, ż₂) 를 낸다. 출력 시점은 §3-1 에 정확히 적었다. 샘플 지터에서도 TD 는 경사를 정확히 따른다(§6). lin3 은 참고 노드 의미 그대로다(입력을 다음 구간에 유지).
- **리셋**: C 전환(att 에서 C 로)이나 안전장치 복귀 때 z₁ = 현재 Θ, z₂ = 현재 Θ̇, ż₂ = 0 으로 둔다. 무충격 전환이 목적이다.
- `lin3` 은 참고 노드처럼 첫 입력에서 x = Θ_d, x′ = x″ = 0 으로 시작한다.

---

## 3. 생성기별 수식과 이산화

### 3-1. Han 추적 미분기 `td` (기본)
```
fhan(x1, x2, r, h0):   d = r·h0,  d0 = h0·d,  y = x1 + h0·x2,  a0 = sqrt(d² + 8r|y|)
  a = x2 + (a0 − d)/2·sign(y)   if |y| > d0      else  a = x2 + y/h0
  fhan = −r·sign(a)             if |a| > d       else  −r·a/d
교과서 재귀 (h = dt):  fh_k = fhan(x1_k − v_k, x2_k, r, h0)   (요: wrap_pi(x1_k − v_k))
                       x1_{k+1} = x1_k + h·x2_k,   x2_{k+1} = x2_k + h·fh_k
구현 (guidance/cmd_filter.py TrackingDifferentiator), 틱 k 에서:
   ① 전진   x1_k = x1_{k−1} + h_k·x2_{k−1},  x2_k = x2_{k−1} + h_k·fh_{k−1}    (h_k = 지난 틱부터 흐른 시간)
   ② 평가   fh_k = fhan(x1_k − v_k, x2_k, r, h0)
   ③ 출력   z1 = x1_k,  z2 = x2_k,  z2dot = fh_k
```
- **출력 시점 (정확히):** 상태 열 x1_k, x2_k 는 교과서 재귀와 같다(dt 일정 시 같은 값). 하지만 출력은 갱신 **전** 값 (x1_k, x2_k, fh_k) 이다. 교과서처럼 갱신 **뒤** (x1_{k+1}, x2_{k+1}) 를 내는 구현과 비교하면 z₁·z₂ 가 **한 틱(10 ms) 이른 값**, 즉 그만큼 더 늦은 기준이다. 세 값이 같은 시각 k 의 일관된 묶음(ż₂ = x2 의 그 시각 기울기)이라 이렇게 둔다.
- §5 의 지연은 모두 이 구현으로 잰 값이다(`scripts/compare_cmd_filters.py signal`). 교과서 출력이면 TD 지연이 10 ms 짧게 나온다.
- **성질** (계산):
  - |ż₂| ≤ r 이 항상 성립한다. 0.2 rad 계단에서 최대 ż₂ = 40.0 = r 이었다(r 40 으로 잰 시험값).
  - 계단 응답에 오버슈트가 없다.
  - 선형 영역(|y| ≤ r·h₀², |a| ≤ r·h₀)에서는 fhan = −(x₁−v)/h₀² − 2x₂/h₀ 이다. 즉 ω = 1/h₀, ζ = 1 인 2차 필터다. 큰 신호에서는 가속 ±r 로 시간최적 추종을 한다.
  - 경사 입력(기울기 s)에서 z₂ = s 가 정확하다(오차 1e-14). z₁ 지연은 2h₀·s 다.
- **역할 분담**: h₀ 는 작은 신호의 대역폭과 계단 평활을 정한다. r 은 큰 신호의 가속 한계이자 **피드포워드 토크 상한** 𝒥·r 을 정한다.

### 3-2. 참고 노드 선형 3차 `lin3` (`AttitudeDiff`)
```
축마다  x''' = ωn³(v − x) − 3ωn²·x' − 3ωn·x'',   ωn = 2π·fn,   전달함수 ωn³/(s+ωn)³
이산화: 증강행렬 [[A, b],[0, 0]]·h 의 지수 (스케일링·제곱 + Taylor 16항) → Ad, Bd
        z_{k+1} = Ad·z_k + Bd·v_k                     (입력 ZOH, 정확)
출력 (구간 평균):  z2 = (x_{k+1} − x_k)/h,   z2dot = (x'_{k+1} − x'_k)/h
```
- 끝 순간 값이 아니라 구간 평균을 낸다. 계단 입력 때문에 생기는 x″ 치우침이 없어지고, 반 샘플 지연과 상쇄되어 시각 t_k 에 맞는다(참고 노드 주석).
- 참고 노드에는 z₁ 출력이 없고 Θ_d 원값을 쓴다. 여기서는 z1 = x_{k+1} 도 낸다.
- dt 가 명목값과 다르면 Ad, Bd 를 다시 계산한다. 명목값은 캐시한다.

### 3-3. 2차 명령필터 `cf` (대안)
```
ż1 = z2
ż2 = 2ζωn·[ S_R((ωn/2ζ)·(S_M(v) − z1)) − z2 ],   선택 |ż2| ≤ acc_lim
```
- S_M 은 크기 포화(tilt_max), S_R 은 속도 포화다. 포화가 없으면 ωn²/(s² + 2ζωn s + ωn²) 다.
- 포화는 `cf.saturate: true` 일 때만 건다(기본 false). 한계값(`rate_lim`, `acc_lim`, `mag_lim_deg`)은 설정에 늘 있다.
- 이산화:
  - `exact`(포화 꺼짐): 3×3 증강행렬 지수(입력 ZOH). numpy 만 쓴다.
  - `semi_implicit`(포화 켜짐이면 자동): `substeps` 하위 스텝(ωn·h_sub ≤ 0.2 권장).
- 문헌: Farrell 등, "Command Filtered Backstepping", IEEE TAC 2009(서지 세부 미확인).

### 3-4. 해석적 `analytic` (stub)
```
Θ_d(1:2) = g(n, ψ_d),   n = g·e₃ − ā
Θ̇_d(1:2) = (∂g/∂n)·ṅ + (∂g/∂ψ)·ψ̇_d,    ṅ = −(ȧ_cmd + ẇ),   ȧ_cmd = j_r + u̇_fb
Θ̈_d     = ∂²g[ṅ, ṅ] + (∂g/∂n)·n̈ + …       (스냅 s_r, ü_fb 필요)
```
- **막히는 점**:
  1. u̇_fb 는 위치 제어기 구조에 달려 있다. 그래서 base 클래스에 `d_accel_cmd()` 훅이 필요하다.
  2. 실현 가속 측정은 시끄럽다.
  3. site = accel_cmd 공격에서는 ẇ 를 모른다. 그래서 공격 성분을 빠뜨린다. TD 는 실제 ā 로 만든 Θ_d 를 보므로 빠뜨리지 않는다.
  4. 클립(가속·기울기)이 걸리면 미분 불가다.
- 저장소에는 `guidance/inversion.py` 의 `inversion_jacobian(n, ψ)`(유한차분 검증 포함)와 이 개요만 있다. `update()` 는 `NotImplementedError` 다.

### 3-5. 유한차분 `fd` (비교 전용)
- z₁ = v_k, z₂ = wrap(v_k − v_{k−1})/h, ż₂ = (z₂,k − z₂,k−1)/h.
- 계산 결과: z₂ RMS 오차 0.21(참 최대 0.30), **최대 |ż₂| 60 rad/s²**(참 최대 0.6).
- isaac5 롤 관성 0.0219 로 바꾸면 매 틱 ≈1.3 N·m 다. 토크 클립 0.1752 N·m(참고 노드 TQ_LIMIT_XY)를 바로 넘는다.

---

## 4. 파라미터 가이드 (루프 대역 기준)

| 대역 | 값 | 출처 |
|---|---|---|
| 위치 폐루프 ω_pos | ≈0.9 rad/s (참고 노드 W0 에서 k_p 0.81, k_v 1.40) / ≈1.3 (PX4 기본 등가) | 참고 노드 W_INIT_VEC, kp = W3/(2r), kv = W2/r (계산) / 조사 |
| 자세 폐루프 ω_att | ≈4 rad/s (참고 노드 Q̄·R̄ 등가) / ≈13.7 (PX4 롤 등가) | 참고 노드 QBAR_ATT, QBAR_OM, RBAR (계산) / 조사 |
| 모터 지연 대역 | 1/0.014 ≈ 71 rad/s (sim), 1/0.023 ≈ 43 rad/s (실기) | 참고 launcher Q250_MOTOR_TAU, 조사 |
| 계단 Θ_d | 위치 50 Hz (h_step = 20 ms) 또는 100 Hz (계단 없음) | `position.yaml: rate_hz` |
| 생성기 갱신 | 100 Hz (자세 틱, DDS 상한 100 Hz) | `PX4/src/modules/uxrce_dds_client/dds_topics.h.em` |

**규칙**
1. **h₀ (TD) / ωn (CF) / fn (lin3) 은 자세 폐루프보다 빠르게, 계단보다는 느리게 잡는다.**
   - 1/h₀ ≥ 2–3·ω_att 이어야 z₁ 이 자세 루프의 병목이 되지 않는다. ω_att 13.7 이면 h₀ ≤ 0.024–0.036 s 다.
   - 자세 제어기 대역을 정하면 여기서 다시 맞춘다.
   - `zoh` 입력이면 h₀ ≥ h_step(20 ms)여야 매 계단을 쫓지 않는다. `foh` 입력이면 h₀ ≥ h(10 ms)도 된다.
   - lin3 의 저주파 지연은 3/ωn 이다(6 Hz 이면 80 ms).
2. **생성기 지연은 위치 루프 쪽으로 간다.** z₁ 은 자세 피드백 루프 밖, 위치에서 자세로 가는 경로에 있다.
   - 위치 교차에서의 위상 손실은 ω_pos × (총지연)이다. 60–80 ms 면 1.3 × 0.08 = 0.10 rad ≈ 6° 다.
   - 이것을 자세 지연 τ_a 와 더해서 본다.
3. **r (TD) / acc_lim (CF) = 피드포워드 토크 예산.** 𝒥(0)·r ≤ α·τ_clip, τ_clip = **사슬이 실제로 거는** 바디 토크 클립 `attitude.limits.tau_body_max` = [0.1752, 0.1752, 0.0148] N·m 다. 즉 r_i ≤ α·τ_clip,i / I_ii 다.
   - τ_max 를 PX4 권한 I·G = [4.21, 3.71, 1.38] N·m 로 잡으면 r = [40, 30, 8] 이 나온다. 그러나 클립은 그 4.2 / 4.7 / 1.1 % 뿐이라, 피드포워드만으로 클립의 5 / 3.9 / 20 배를 요구할 수 있다(되먹임 몫 0). 그래서 PX4 권한이 아니라 클립을 기준으로 한다.
   - 클립이 허용하는 각가속도 자체가 τ_clip/I = 8.0 / 7.8 / 0.40 rad/s² 다(isaac5). 이보다 큰 Θ̈_d 는 어차피 낼 수 없다.
   - **α = 0.5** 로 둔다(`cmd_filter.yaml: td.ff_budget_frac`). 피드포워드가 클립의 절반까지, 나머지 절반은 되먹임 몫이다.
     isaac5 에서 r ≤ 4.0 / 3.88 / 0.20 이므로 **r = [3.9, 3.8, 0.2] rad/s²** (세 기체 YAML 모두 만족, `tests/test_params.py::test_td_feedforward_budget_every_profile`). `cf.acc_lim` 도 같은 값이다.
   - α 와 지연의 맞바꿈 (계산, §5 정현파, 50 Hz foh / 100 Hz zoh, h₀ 0.02): α 0.2(r 1.5) 130 / 110 ms · **α 0.5(r 3.9) 80 / 60 ms** · α 1(r 8) 70 / 50 ms · r 40 60 / 40 ms. α 0.2 는 지연이 두 배라 택하지 않았다.
   - 롤·피치 클립을 바꾸면 r 도 같은 비율로 바꾼다. main.py 는 예산을 넘으면 시작 때 경고한다(`common.params.td_ff_budget`).
4. **CF 포화**: rate_lim = MC_ROLLRATE_MAX 220°/s ≈ 3.84 rad/s(조사), mag_lim = 기울기 35°(참고 노드 TILT_MAX_DEG), acc_lim = r.
5. **numpy 와 SITL 같은 값**: 자세 100 Hz, 계단 2틱(50 Hz)·1틱(100 Hz) 조건이 같다. 실기에서 상태가 100 Hz 아래면 h, h₀ 를 다시 정한다(실기 lowbw 펌웨어는 20 Hz).
6. **위치 주기별 권장값** (계산, §5): 50 Hz 는 foh + h₀ [0.02, 0.02, 0.03], 100 Hz 는 zoh + h₀ [0.02, 0.02, 0.03]. r 은 두 경우 같다(토크 예산은 주기와 무관). zoh 를 50 Hz 에 쓰려면 h₀ ≥ 0.03–0.04.
7. **지터·끊김**: 위치 틱은 자세 틱 수로 센다(항상 2틱 또는 1틱). foh 는 시간 기준이라 ±0.3 ms 지터에서도 입력 증분이 0.0026–0.0035 rad(이상 0.0030)로 고르고, r 3.9 의 ż₂ RMS 는 0.07 rad/s² 다(계산. 칸 방식이면 위상에 따라 4.8).

**`config/cmd_filter.yaml` (구현된 기본값)**: `rate_presets[<pos_hz>]` 가 `input_hold`·`td.h0` 의 **기본값**을 주고, 최상위에 쓴 키가 그 위에 이긴다(`common.params.effective_cmd_filter`, 시작 때 출처 출력). `use_rate_preset: false` 면 프리셋을 쓰지 않으므로 두 키를 최상위에 써야 한다(없으면 설정 오류).
```yaml
generator: td                 # td | lin3 | cf | analytic | fd
z1_source: filtered           # filtered | raw (참고 노드 = raw)
wrap: [false, false, true]
dt_nominal: 0.01
dt_clip: [0.005, 0.03]
td:  {r: [3.9, 3.8, 0.2], ff_budget_frac: 0.5}           # rad/s² : J(0)·r ≤ 0.5·tau_body_max (규칙 3)
lin3: {fn_hz: 6.0}                                       # 참고 노드 DIFF_FN
cf:  {omega_n: [30.0, 30.0, 15.0], zeta: [0.8, 0.8, 0.9], method: exact, saturate: false,
      mag_lim_deg: null, rate_lim: [3.84, 3.84, 3.49], acc_lim: [3.9, 3.8, 0.2], substeps: 4}
use_rate_preset: true
rate_presets:                 # 기본값. 최상위 input_hold / td.h0 가 있으면 그쪽이 이긴다
  50:  {input_hold: foh, td: {h0: [0.02, 0.02, 0.03]}}
  100: {input_hold: zoh, td: {h0: [0.02, 0.02, 0.03]}}
```

---

## 5. 지연 vs 잡음 (계산)

**현재 기본값 (r = [3.9, 3.8, 0.2], h₀ 0.02, 롤 축)** 과 r 만 바꾼 결과(`scripts/compare_cmd_filters.py signal`):

| 위치 주기 · 입력 | r (롤) | 총지연 | z₂ RMS | ż₂ RMS | 최대 \|ż₂\| |
|---|---|---|---|---|---|
| 50 Hz · foh | 1.5 (α 0.2) | 130 ms | 0.057 | 0.186 | 1.46 |
| **50 Hz · foh** | **3.9 (α 0.5, 기본)** | **80 ms** | **0.034** | **0.089** | 0.91 |
| 50 Hz · foh | 8.0 (α 1) | 70 ms | 0.027 | 0.069 | 0.73 |
| 50 Hz · foh | 40 (PX4 권한 기준, 예산 위반) | 60 ms | 0.024 | 0.064 | 0.67 |
| 100 Hz · zoh | 1.5 | 110 ms | 0.049 | 0.177 | 1.39 |
| **100 Hz · zoh** | **3.9 (기본)** | **60 ms** | **0.026** | **0.072** | 0.84 |
| 100 Hz · zoh | 40 (PX4 권한 기준) | 40 ms | 0.015 | 0.025 | 0.60 |

아래 두 표는 **r = [40, 30, 8]**(PX4 권한 기준) 로 잰 생성기 간 비교다(생성기 순위를 보려는 것, r 이 작아지면 td·cf 의 지연이 위 표만큼 는다).

| 생성기 | 총지연 (z₁ vs 연속 Θ_d) | z₂ RMS 오차 [rad/s] | ż₂ RMS 오차 [rad/s²] | 최대 \|ż₂\| |
|---|---|---|---|---|
| fd | ≈5–10 ms (추정) | 0.208 | - | **60.0** |
| td zoh, h₀ 0.02 | 40 ms | 0.029 | 4.61 | 6.73 |
| td zoh, h₀ 0.03 | 60 ms | 0.027 | 1.66 | 2.53 |
| td zoh, h₀ 0.06 | 120 ms | 0.051 | 0.36 | 0.85 |
| cf zoh, ωn 30, ζ 0.8 | 60 ms | 0.028 | 1.57 | 3.25 |
| **lin3 zoh, 6 Hz (참고 노드)** | **80 ms** | 0.037 | 0.086 | 0.62 |
| lin3 zoh, 4 Hz | 120 ms | 0.053 | 0.103 | 0.60 |
| lin3 foh, 6 Hz | 90 ms | 0.043 | 0.082 | 0.60 |
| **td foh, h₀ 0.02 (기본 제안)** | **60 ms** | **0.024** | **0.064** | 0.67 |
| td foh, h₀ 0.03 | 80 ms | 0.032 | 0.061 | 0.62 |

참값 최대는 Θ̇_d 0.30 rad/s, Θ̈_d 0.60 rad/s² 다.

**위치 100 Hz (계단 없음, 1틱 갱신)** (계산, r 40, `scripts/compare_cmd_filters.py signal --pos-hz 100`):

| 생성기 | 총지연 | z₂ RMS | ż₂ RMS | 최대 \|ż₂\| |
|---|---|---|---|---|
| fd (깨끗한 신호에서만 좋음) | 0 ms | 0.002 | 0.008 | 0.60 |
| **td zoh, h₀ 0.02 (100 Hz 기본)** | **40 ms** | **0.015** | **0.025** | 0.60 |
| td foh, h₀ 0.02 | 50 ms | 0.020 | 0.033 | 0.60 |
| td zoh, h₀ 0.03 | 60 ms | 0.024 | 0.042 | 0.60 |
| lin3 zoh, 6 Hz | 70 ms | 0.034 | 0.066 | 0.60 |
| cf exact, ωn 30 | 60 ms | 0.025 | 1.06 | 1.64 |

- 100 Hz 에서는 계단 잡음이 사라져 td 가 zoh 로도 매끈하다. 남는 잡음원은 센서 잡음이 위치 루프를 지나 Θ_d 에 실리는 것뿐이다(§7 S6).
- cf 는 입력이 매 틱 바뀌면 ż₂ = ωn²(v − z₁) − … 에 입력 계단이 그대로 들어가 여전히 시끄럽다.

**0.2 rad 계단** (계산): 최대 ż₂ 는 td(r 40, h₀ 0.03) 40.0, lin3 6 Hz 64.1, cf(ωn 30) 180 이었다. 오버슈트는 td·lin3 0, cf 0.003 rad 이었다.

- **zoh 입력**: 2차 생성기(td·cf)는 20 ms 계단이 그대로 ż₂ 잡음이 된다. 선형 영역에서 계단 크기/h₀² 만큼 순간 가속이 생긴다.
- **lin3** 은 3차라 계단을 한 번 더 적분해서 매끄럽다. 대가는 지연(80 ms)이다.
- **foh** 는 계단을 미리 펴서 이 원인을 없앤다. r 40 에서는 td 가 lin3 보다 20 ms 빠르다. 기본 r 3.9 에서는 50 Hz 지연이 lin3 과 같은 80 ms 이고, 대신 |ż₂| ≤ r 로 피드포워드 토크가 클립 안에 머문다.
- **큰 신호**에서만 차이가 난다. td 는 |ż₂| ≤ r 이 보장된다. cf 는 acc_lim 없이 180 까지 간다.
- 이 표는 깨끗한 정현파 기준이다. 센서 잡음이 위치 루프를 지나 Θ_d 에 실리면 순위가 바뀔 수 있다. 그래서 §7 로 확정한다.

---

## 6. 단위 테스트 (`tests/test_cmd_filter.py`)

| 테스트 | 조건 | 통과 기준 |
|---|---|---|
| 계단 응답 | 0.2 rad, td(r 40, h₀ 0.03) / lin3 6 Hz / cf | td·lin3 오버슈트 ≤ 1e-3 rad, td 최대 \|ż₂\| ≤ r(1+1e-9), 1 % 정착 ≤ 0.3 s (td) |
| 경사 미분 정확도 | v = 0.5t | 과도 뒤 \|z₂ − 0.5\| < 1e-6 (td, lin3), z₁ 지연 td 2h₀·s ± 5 %, lin3 (3/ωn − h/2)·s ± 5 % (z₁ = 구간 끝값) |
| 계단 평활도 | 0.15 sin 2t, 위치 50·100 Hz, 100 Hz 갱신 | 기본 preset td: ż₂ RMS < 0.2, 최대 \|ż₂\| < 2, z₂ RMS < 0.04 (r 3.9: 0.034 / 0.026); 50 Hz 에서 모든 생성기 z₂ RMS < fd 의 1/4 (100 Hz 는 < 0.05); 50 Hz td zoh 잡음 > 10 × foh |
| 지터·끊김 (`tests/test_scheduler.py`) | 10 ms ± 0.3 ms 샘플을 20 ms 칸 경계에 둠, 12 ms 간격, 70 ms 끊김 | 붙잡기 항상 2틱, 끊김 뒤 첫 틱에 재동기; 시간 기준 foh 입력 증분 0.003 ± 0.0012, TD ż₂ RMS < 0.3 |
| 피드포워드 예산 (`tests/test_params.py`) | 모든 프로파일 × 50·100 Hz × td·cf | J(0)·r ≤ ff_budget_frac·tau_body_max; r 40 은 위반으로 잡힘 |
| 참고 일치 | lin3 vs 참고 노드 `AttitudeDiff.step` 사본 (같은 입력 열) | 출력 차 < 1e-12 |
| 요 감기 | ψ 가 +π 를 넘는 0.4 rad/s 회전 (td·lin3·cf) | \|z₂ − 0.4\| < 0.01 (과도 뒤), z₁ ∈ (−π, π], 2π 점프 없음 |
| 불규칙 dt | dt ∈ {0.008, 0.01, 0.012} 무작위 | 발산 없음; td 경사 z₂ 최대 오차 < 1 %; lin3 RMS < 1 %, cf RMS < 1.5 % (입력 ZOH 계단, 계산 0.47 %/1.15 %) |
| 리셋 | reset(θ0, dθ0) 직후 | z₁ = θ0, z₂ = dθ0, 첫 ż₂ 유한 |
| 붙잡기 | AttitudeRefBuilder, hold 2틱(50 Hz)·1틱(100 Hz) | Θ_d 원값은 위치 틱에서만 바뀜, foh 는 한 주기 늦은 직선(시간 기준) |
| 해석적 stub | AnalyticDeriv.update | NotImplementedError (구현되면 skip 해제) |

---

## 7. 닫힌 루프 비교 프로토콜 (`scripts/compare_cmd_filters.py`)

- **고정**: baseline_pd(또는 설계한 자세 제어기), 배선 C, numpy 플랜트(isaac5_q250 모델), 같은 seed.
- **시나리오**:
  - S1 원(R 5, 주기 45 s, 참고 노드 CIRCLE_RADIUS · CIRCLE_PERIOD)
  - S2 ㄹ자(참고 노드 BOUS_*)
  - S3 매끈한 1 m 계단
  - S4 공격 sine(참고 노드 기본 0.8 m/s², 0.2/0.5·0.3/0.7 Hz, ATK_AMP · ATK_FREQ)
  - S5 공격 계단 1 m/s²
  - S6 = S1 + 실기 수준 자이로 잡음(σ 0.066 rad/s, 조사)
  - S7 = S1 + 상태 지연 20 ms
- **변형**: fd · td(zoh, h₀ 0.03) · td(foh, h₀ 0.02) · lin3(6 Hz) · cf(exact, ωn 30) · cf(포화) · (S1–S3 만) analytic. 각각 `z1_source` filtered/raw.
- **참 Θ_d**(numpy 안에서만):
  - (a) 기준 몫 invert(a_r(t)) 를 1 kHz 해석적으로 구한다.
  - (b) 같은 제어기를 1 kHz 로 돌린 그림자 계산을 쓴다(로그 전용).
- **지표**:
  - z₁ 위상 지연, 최대 \|z₂\|·\|ż₂\|
  - 최대 \|τ_n\|, 클립 비율, 토크 총변동 Σ\|Δτ_n\|
  - 자세 RMS, 위치 RMS
  - 공격 시나리오의 최대 위치 오차·회복 시간
  - update 1회 계산 시간
- **판정 (제안)**: 공칭(S1–S3)에서 최대 \|τ_n\| ≤ 0.3 이고 클립이 0 인 것 중 위치 RMS 가 가장 낮은 것을 고른다. 동률이면 토크 총변동이 낮은 쪽이다. S4–S7 에서 발산하면 탈락이다.
- **산출물**: `results/cmd_filter_cmp/<ts>/` 에 표(csv), 그림, config_resolved.yaml.
- **실행**: `python3 scripts/compare_cmd_filters.py signal --pos-hz 50|100` (§5 표), `... closed [--quick] --pos-hz 50|100` (S1–S7, rate preset 끄고 변형별 비교). analytic 은 stub 이라 빠져 있다.

---

## 8. 배선별 필요성

| 배선 | Θ̇_d, Θ̈_d | 비고 |
|---|---|---|
| A (acceleration) | 아니오 | PX4 가 가속→자세·자세 P·각속도 PID 를 맡는다 |
| att (attitude setpoint) | 아니오 | Θ_d 원값을 q_d 로 보낸다. 이때도 미분기·자세 제어기는 그림자로 돌아 C 전환을 준비한다(참고 노드와 같음) |
| **C (thrust_and_torque)** | **예** | 기본 경로, td 기본 |
| D (direct_actuator) | 예 | C 와 같다 |
| body_rate (쓰지 않음) | Θ̇_d 만 | ω_cmd = T(Θ)(z₂ + v) 꼴, 보류 |
