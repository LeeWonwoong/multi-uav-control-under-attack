"""attitude loop 설계: config block, registry, design contract (LQR 대 oracle, LQI), SDRE (같은 Q, R 로 매 tick Riccati 를
다시 풀어 hover 에서는 hover 설계, 기울면 frozen-model 설계와 같다), 정적 W^T 검사, wiring C 폐루프를 확인한다.
attitude 코드(design.attitude_gains, controllers/attitude_*.py)가 아직 구현되지 않았으면 해당 시험은 skip 한다."""
import inspect

import numpy as np
import pytest

from common.frames import T_euler, W_of, compute_C_exact, compute_J, euler_rates_to_body
from common.params import load_profile, vehicle_params
from common.types import AttRef, AttState
from controllers import design
from controllers.base import attitude_controller_name, make_attitude_controller
from controllers.models import c2d_zoh, gains_file, load_gains, oracle_att_lqr
from tests.conftest import profile

CFG = load_profile(profile("numpy_default"))
VEH = vehicle_params(CFG["vehicle"])
DT = 0.01
INERTIA = np.asarray(VEH.inertia, dtype=float)
SDRE = ["sdre", "sdre_lqi"]
ALL = ["lqr", "lqi"] + SDRE
BLOCK = {"lqr": "lqr", "lqi": "lqi", "sdre": "lqr", "sdre_lqi": "lqi"}      # 각 제어기가 쓰는 yaml block (Q, R, gains file)
Q0, R0, QI0 = [400.0, 400.0, 400.0, 40.0, 40.0, 40.0], [3257.9] * 3, [100.0, 100.0, 10.0]   # attitude.yaml 의 시작값


def start_values(kind):
    """yaml block 이 아직 시작값이면 True. 아래 고정 수치는 그때만 맞으므로, config/attitude.yaml (Q, R, Qi) 을
    다시 튜닝해도 시험이 깨지지 않게 한다."""
    c = CFG["attitude"][kind]
    return list(c["Q_diag"]) == Q0 and list(c["R_diag"]) == R0 and (kind != "lqi" or list(c["Qi_diag"]) == QI0)


def gains(kind):
    """block 의 design.attitude_gains 결과. 구현 전(또는 kind 인자가 없으면)에는 skip 한다."""
    has_kind = "kind" in inspect.signature(design.attitude_gains).parameters
    if not has_kind and kind != "lqr":
        pytest.skip("attitude_gains(cfg_attitude, veh, dt, kind) has no kind parameter yet")
    try:
        return (design.attitude_gains(CFG["attitude"], VEH, DT, kind) if has_kind
                else design.attitude_gains(CFG["attitude"], VEH, DT))
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")


def controller(name):
    """gain 을 실은 attitude controller. class 가 구현 전이거나 gain 이 설계되지 않았으면 skip 한다."""
    try:
        c = make_attitude_controller(name, CFG["attitude"], VEH, DT)
    except (NotImplementedError, FileNotFoundError) as e:
        pytest.skip(f"attitude {name}: {e}")
    except ValueError as e:
        if "designed for" not in str(e):                     # 다른 vehicle profile / loop rate 의 gains file
            raise
        pytest.skip(f"attitude {name}: {e}")
    if not hasattr(c, "K"):
        pytest.skip(f"attitude {name} is still the stub")
    return c


# ------------------------------------------------------------------ 배선 검사 (항상 실행)
def test_config_blocks():
    a = CFG["attitude"]
    assert a["lqi"]["integral"] is True and len(a["lqi"]["Qi_diag"]) == 3 and min(a["lqi"]["Qi_diag"]) > 0
    assert a["lqi"]["integral_max"] > 0
    assert "hinf" not in a and "sdre" not in a               # attitude H∞ 는 없다. SDRE 는 lqr / lqi block 으로 난다
    for k in ("lqr", "lqi"):
        assert "{hz}" in a[k]["gains_file"] and f"attitude_{k}_" in a[k]["gains_file"]


def test_attitude_name_explicit_or_default():
    assert attitude_controller_name({"controller": "baseline_pd"}) == "baseline_pd"
    for pos in ("lqr", "lqi", "hinf"):                       # position controller 가 attitude LQI / SDRE 를 정하지 않는다
        assert attitude_controller_name({"controller": pos}) == "lqr"
    for att in ("px4", "baseline_pd", "lqr", "lqi", "sdre", "sdre_lqi"):
        assert attitude_controller_name({"controller": "lqr", "att_controller": att}) == att
    for gone in ("nope", "hinf"):                            # attitude H∞ 는 등록되어 있지 않다
        with pytest.raises(ValueError):
            make_attitude_controller(gone, CFG["attitude"], VEH, DT)


# ------------------------------------------------------------------ design
def test_lqr_gains_match_oracle_and_reference_values():
    out = gains("lqr")
    K = np.asarray(out["K"])
    assert K.shape == (3, 6) and np.all(np.abs(np.asarray(out["eig_cl"])) < 1.0)
    if start_values("lqr"):
        assert np.diag(K[:, :3]) == pytest.approx([0.3374, 0.3376, 0.3412], abs=3e-4)      # 100 Hz DARE, isaac5 inertia
        assert np.diag(K[:, 3:]) == pytest.approx([0.1617, 0.1633, 0.1919], abs=3e-4)
        for ax in range(3):                                  # 연속 oracle 과 5 % 안에서 같은 설계
            ko = oracle_att_lqr(400.0, 40.0, 3257.9, INERTIA[ax])["K"][0]
            assert K[ax, [ax, 3 + ax]] == pytest.approx(ko, rel=0.05)
    assert out["meta"]["dt"] == DT and np.allclose(out["meta"]["inertia"], INERTIA)


def test_lqi_gains_shape_and_stable():
    out = gains("lqi")
    K = np.asarray(out["K"])
    assert K.shape == (3, 9) and np.all(np.abs(np.asarray(out["eig_cl"])) < 1.0)
    for blk in (K[:, 0:3], K[:, 3:6], K[:, 6:9]):           # [K_i | K_theta | K_omega], 축마다 gain 하나
        assert np.all(np.diag(blk) > 0) and np.allclose(blk, np.diag(np.diag(blk)), atol=1e-9)
    if start_values("lqi"):
        assert np.diag(K[:, 0:3]) == pytest.approx([0.1683, 0.1684, 0.0539], abs=3e-4)
    assert out["meta"]["integral"] is True


# ------------------------------------------------------------------ controllers
@pytest.mark.parametrize("name", ALL)
def test_static_check_wt_applied_once(name):
    """기울어진 attitude, 오차 0 에서 chain 의 torque W^T u_r 이 body dynamics I w_dot + w x I w 와 같은지 확인한다.
    compute() 안에서 W^T 를 한 번 더 곱하면 여기서 잡힌다 (hover 에서는 W = I 라 못 잡는다)."""
    c = controller(name)
    Th0, z2, z2d = np.array([0.3, -0.25, 0.4]), np.array([0.4, -0.3, 0.2]), np.array([1.0, -0.5, 0.1])
    att = AttState(euler=Th0, euler_dot=z2, omega=T_euler(Th0) @ z2)
    ref = AttRef(theta_d=Th0, dtheta_d=z2, ddtheta_d=z2d)
    u = c.compute(att, ref, DT)
    om_d, omd_d = euler_rates_to_body(Th0, z2, z2d)
    assert np.allclose(W_of(Th0).T @ u, INERTIA * omd_d + np.cross(om_d, INERTIA * om_d), atol=1e-10)


@pytest.mark.parametrize("name", ALL)
def test_feedback_sign_and_size(name):
    """정지 상태에서 roll 이 reference 보다 0.1 rad 앞서면 feedback torque 가 K_theta * 0.1 로 되미는지 확인한다.
    class 가 자기 block 의 gain 을 쓰는지도 본다 (gains_key 가 틀려도 다른 시험은 모두 통과한다)."""
    c = controller(name)
    g = load_gains(gains_file(CFG["attitude"][BLOCK[name]]["gains_file"], DT), DT)
    assert c.name == name and np.array_equal(c.K, g["K"])    # class 가 자기 gains file 을 읽는다 (SDRE: 시작값)
    att = AttState(euler=np.array([0.1, 0.0, 0.0]))
    u = c.compute(att, AttRef(), DT)
    j = 3 if c.K.shape[1] == 9 else 0                        # roll 각 오차의 열
    assert u[0] == pytest.approx(-0.1 * c.K[0, j], rel=1e-9) and abs(u[1]) < 1e-12 and abs(u[2]) < 1e-12


def frozen_model(Th, dTh, integral):
    """(Theta, Theta_dot) 에서 고정한 오차 동역학 (35) 의 (A, B). class 가 아니라 frames 로 만든다."""
    Ji = np.linalg.inv(compute_J(Th, INERTIA))
    C = compute_C_exact(Th, dTh, INERTIA)
    I3, Z = np.eye(3), np.zeros((3, 3))
    if integral:
        return np.block([[Z, I3, Z], [Z, Z, I3], [Z, Z, -Ji @ C]]), np.vstack([Z, Z, Ji])
    return np.block([[Z, I3], [Z, -Ji @ C]]), np.vstack([Z, Ji])


@pytest.mark.parametrize("name", SDRE)
def test_sdre_equals_hover_design_at_hover(name):
    """Theta = 0, Theta_dot = 0 이면 frozen model 이 hover model 이므로 그 tick 의 gain 이 gains file 과 같은지 확인한다."""
    c = controller(name)
    K0 = c.K.copy()
    c.compute(AttState(), AttRef(), DT)
    assert np.allclose(c.K, K0, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("name", SDRE)
def test_sdre_tilted_gain_is_the_frozen_model_design(name):
    """기울고 회전 중일 때 그 tick 의 gain 이 현재 상태에서 고정한 (35) 의 DARE gain (block 의 Q, R) 인지 확인한다.
    hover gain 과 달라야 한다 (다시 풀지 않는 class 는 여기서 실패한다)."""
    c = controller(name)
    K0 = c.K.copy()
    Th, dTh = np.array([0.3, -0.25, 0.4]), np.array([0.4, -0.3, 0.2])
    att = AttState(euler=Th, euler_dot=dTh, omega=T_euler(Th) @ dTh)
    c.compute(att, AttRef(theta_d=Th, dtheta_d=dTh), DT)
    blk = CFG["attitude"][BLOCK[name]]
    integral = c.K.shape[1] == 9
    q = (list(blk["Qi_diag"]) if integral else []) + list(blk["Q_diag"])
    Ad, Bd = c2d_zoh(*frozen_model(Th, dTh, integral), DT)
    K = design.lqr(Ad, Bd, np.diag(q), np.diag(blk["R_diag"]), True).K
    assert np.allclose(c.K, K, rtol=1e-6, atol=1e-9)
    assert np.all(np.abs(np.linalg.eigvals(Ad - Bd @ c.K)) < 1.0)
    assert np.abs(c.K - K0).max() > 1e-3 * np.abs(K0).max()


@pytest.mark.parametrize("name", ALL)
def test_closed_loop_wiring_c(tmp_path, name):
    """harness position controller 와 attitude controller 를 full numpy plant 에서 돌린다 (자체 torque 로 비행)."""
    controller(name)                                         # 구현 전 / gain 없음이면 skip
    from sim.runner import run
    cfg = load_profile(profile("numpy_default"), ["trajectory.pattern=circle", "wiring=C"])
    cfg["att_controller"] = name
    r = run(cfg, out_dir=str(tmp_path / name), duration=12.0)
    m = r.metrics
    assert not m["diverged"] and not m["nan_found"] and m["att_controller"] == name
    assert m["rms_att_deg"] <= 1.0                           # 통과 기준
