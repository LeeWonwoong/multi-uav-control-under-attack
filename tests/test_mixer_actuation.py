import numpy as np
import pytest

from common.frames import W_of
from common.params import load_profile, vehicle_params
from guidance.actuation import (ActuationChain, IsaacPhysNormalizer, LinearNormalizer, RealGNormalizer,
                                euler_to_body_torque, make_normalizer)
from guidance.mixer import (force_allocation, mix_physical, px4_allocate, px4_normalized_mixer, thr_fwd, thr_inv)
from plant.px4_alloc import Px4AllocEmu
from plant.rotor import PegasusRotorModel
from tests._refsrc import load_ref
from tests.conftest import profile

CFG5 = load_profile(profile("numpy_default"))
V5 = vehicle_params(CFG5["vehicle"])
CFG45 = load_profile(profile("sitl_C_local45"))
V45 = vehicle_params(CFG45["vehicle"])
CFGR = load_profile(profile("numpy_real"))
VR = vehicle_params(CFGR["vehicle"])

M_EXPECTED = np.array([[-0.49538, 0.70711, 0.76531, 1], [0.49538, -0.70711, 1, 1],
                       [0.49538, 0.70711, -0.76531, 1], [-0.49538, -0.70711, -1, 1]])


def test_px4_mixer_matrix_isaac():
    p = V5.norm["isaac_phys"]
    M = px4_normalized_mixer(p["rotor_xy_ca"], p["rotor_km"], p["ct"])
    assert np.allclose(M, M_EXPECTED, atol=1e-4)


def test_px4_mixer_matrix_real_x():
    g = VR.norm["real_G"]
    M = px4_normalized_mixer(g["rotor_xy_ca"], g["rotor_km"], g["ct"])
    s = 1 / np.sqrt(2)
    assert np.allclose(np.abs(M[:, :2]), s, atol=1e-6) and np.allclose(np.abs(M[:, 2:]), 1.0, atol=1e-9)


def test_isaac_phys_parity_with_reference():
    ref = load_ref(["IsaacPlatform", "VehicleParams"])
    rv = ref["VehicleParams"]("isaac", V5.mass, tuple(V5.inertia), V5.hover_thrust)
    rp = ref["IsaacPlatform"](rv)
    mine = IsaacPhysNormalizer(V5)
    rng = np.random.default_rng(2)
    for _ in range(100):
        tb = rng.uniform(-0.15, 0.15, 3) * np.array([1, 1, 0.1])
        thr = rng.uniform(0.2, 0.6)
        a_n, a_t = rp.normalize(tb, thr)
        b_n, b_t, _ = mine.normalize(tb, thr)
        assert np.allclose(a_n, b_n, atol=1e-14) and a_t == pytest.approx(b_t, abs=1e-14)


def _forward_wrench(veh, tau_n, thr_n):
    """normalize -> PX4 allocator (포화 없음) -> Pegasus rotor model (lag 없음) -> COM 기준 body wrench."""
    alloc = Px4AllocEmu(veh)
    u = alloc(tau_n, thr_n)
    assert not alloc.last_info["saturated"]
    rot = PegasusRotorModel({**veh.plant, "motor_tau": 0.0})
    f, q = rot.step(u, 0.001)
    xy = np.asarray(veh.plant["rotor_xy_phys"], float)
    tau = np.array([np.sum(-xy[:, 1] * f), np.sum(xy[:, 0] * f), np.sum(q)])
    return tau, f.sum(), u


@pytest.mark.parametrize("tb", [[0, 0, 0], [0.05, -0.03, 0.01], [0.1, 0.12, -0.012]])
def test_roundtrip_isaac5(tb):
    n = IsaacPhysNormalizer(V5)
    tb = np.asarray(tb, float)
    tau_n, thr_n, info = n.normalize(tb, 0.335)
    tau, F, u = _forward_wrench(V5, tau_n, thr_n)
    assert np.allclose(tau, n.iratio * tb, atol=1e-9)
    assert F == pytest.approx(info["F"], abs=1e-9)


def test_roundtrip_isaac45():
    n = IsaacPhysNormalizer(V45)
    tb = np.array([0.04, -0.02, 0.005])
    tau_n, thr_n, info = n.normalize(tb, V45.hover_thrust)
    tau, F, _ = _forward_wrench(V45, tau_n, thr_n)
    assert np.allclose(tau, n.iratio * tb, atol=1e-9) and F == pytest.approx(info["F"], abs=1e-9)


def _jac(norm, thr, eps=1e-4):
    J = np.zeros((3, 3))
    for k in range(3):
        d = np.zeros(3); d[k] = eps
        J[:, k] = (norm.normalize(d, thr)[0] - norm.normalize(-d, thr)[0]) / (2 * eps)
    return J


def test_small_signal_authority_isaac5():
    """hover 에서 tau_n 단위당 N m: 1/diag(dtau_n/dtau_b) = [4.212, 3.714, 1.377] -> G 192.3/164.3/37.31."""
    n = IsaacPhysNormalizer(V5)
    per_unit = 1.0 / np.diag(_jac(n, 0.335))
    assert np.allclose(per_unit, [4.212, 3.714, 1.377], rtol=5e-3)
    assert np.allclose(per_unit / V5.inertia, V5.G, rtol=5e-3)


def test_small_signal_authority_isaac45_provisional():
    """diag(inv(dtau_n/dtau_b)) = [4.33, 3.82, 3.06] N m per unit (계산값, G 식별 전 잠정값)."""
    n = IsaacPhysNormalizer(V45)
    per_unit = np.diag(np.linalg.inv(_jac(n, V45.hover_thrust)))
    assert np.allclose(per_unit, [4.33, 3.82, 3.06], rtol=5e-3)


def test_zero_torque_trim_and_hover_motor():
    n = IsaacPhysNormalizer(V5)
    tau_n, thr_n, info = n.normalize(np.zeros(3), 0.335)
    assert np.allclose(tau_n, [0.00483, -0.02134, 0.0], atol=1e-4)
    assert np.allclose(n.predict(np.zeros(3), thr_n)["u"], 0.335, atol=1e-4)   # 순수 thrust: u_i = thr_n
    pred = n.predict(tau_n, thr_n)                                              # COM trim 포함
    assert pred["f"].sum() == pytest.approx(info["F"], abs=1e-9)
    assert info["F"] == pytest.approx(V5.mass * 9.80665, rel=2e-3)              # thr 0.335 -> m * 9.8196 (g 9.81 에서 hover 는 0.33468)


def test_real_G_normalizer():
    n = RealGNormalizer(VR)
    tb = np.array([0.1, -0.05, 0.01])
    tau_n, thr_n, _ = n.normalize(tb, 0.4)
    assert np.allclose(tau_n, (tb / VR.inertia) / VR.G)
    assert thr_n == 0.4
    big, _, info = n.normalize(np.array([10.0, 0, 0]), 0.4)
    assert big[0] == 1.0 and info["c_clip"]
    assert make_normalizer(VR).mode == "real_G"


def test_linear_normalizer():
    n = LinearNormalizer(VR, [0.1752, 0.1752, 0.0148])
    tau_n, _, _ = n.normalize(np.array([0.0876, 0.0, 0.0148]), 0.3)
    assert np.allclose(tau_n, [0.5, 0.0, 1.0])


def test_chain_frames():
    chain = ActuationChain(V5, CFG5["attitude"])
    e = np.array([0.3, -0.25, 1.0])
    u = np.array([0.02, -0.01, 0.003])
    te = chain(0.0, u, "euler", e, 0.335)
    tb = chain(0.0, u, "body", e, 0.335)
    assert np.allclose(te.tau_body, W_of(e).T @ u) and np.allclose(te.tau_body, euler_to_body_torque(u, e))
    assert np.allclose(tb.tau_body, u)
    assert not np.allclose(te.tau_body, tb.tau_body)
    h = chain(0.0, u, "euler", np.zeros(3), 0.335)
    assert np.allclose(h.tau_body, u)                                    # hover: W = I
    with pytest.raises(ValueError):
        chain(0.0, u, "world", e, 0.335)


def test_chain_clip_and_prediction_consistency():
    chain = ActuationChain(V5, CFG5["attitude"])
    tq = chain(0.0, np.array([1.0, 0.0, 0.0]), "body", np.zeros(3), 0.335)
    assert tq.tau_body[0] == pytest.approx(0.1752) and tq.sat["tau_clip"][0]
    alloc = Px4AllocEmu(V5)
    assert np.allclose(alloc(tq.tau_norm, tq.thr_norm), tq.u_motor_pred)


def test_px4_allocate_desaturation_bounds():
    M = px4_normalized_mixer(V5.norm["isaac_phys"]["rotor_xy_ca"], V5.norm["isaac_phys"]["rotor_km"])
    rng = np.random.default_rng(9)
    for _ in range(200):
        c = np.r_[rng.uniform(-1, 1, 3), rng.uniform(0, 1)]
        u, info = px4_allocate(c, M)
        assert np.all(u >= 0) and np.all(u <= 1)
    u, info = px4_allocate(np.array([0.01, 0.0, 0.0, 0.4]), M)          # 포화 없음 -> 정확한 선형 mix
    assert np.allclose(u, M @ np.array([0.01, 0.0, 0.0, 0.4])) and not info["saturated"]
    u, info = px4_allocate(np.array([0.0, 0.0, 0.9, 0.5]), M)           # 큰 yaw: yaw 를 줄이고 thrust 는 유지
    assert info["saturated"] and np.all(u <= 1) and np.mean(u) == pytest.approx(0.5, abs=0.05)


def test_thr_model_inverse():
    for f in (0.0, 0.5, 0.78):
        x = np.linspace(0, 1, 11)
        assert np.allclose(thr_inv(thr_fwd(x, f), f), x)


def test_mix_physical_priority():
    xy = np.asarray(V5.plant["rotor_xy_phys"], float)
    E = force_allocation(xy, V5.plant["km"] / V5.plant["kf"], [1, 1, -1, -1])
    F = V5.mass * 9.81
    f, info = mix_physical(F, np.array([0.05, -0.02, 0.005]), E, 0.0, 10.05)
    assert np.allclose(E @ f, [0.05, -0.02, 0.005, F], atol=1e-9) and info["yaw_scale"] == 1.0
    f, info = mix_physical(F, np.array([0.0, 0.0, 0.5]), E, 0.0, 10.05)     # 불가능한 yaw -> 먼저 자른다
    assert info["yaw_scale"] < 1.0 and np.sum(f) == pytest.approx(F) and np.all(f >= 0) and np.all(f <= 10.05)


# ---------------------------------------------------------------- wiring D = 자체 mixer, normalize 역변환
@pytest.mark.parametrize("cfg,veh", [(CFG5, V5), (CFG45, V45)], ids=["isaac5", "isaac45"])
def test_own_mixer_forces_reproduce_wrench_through_pegasus(cfg, veh):
    """wiring D: f = mix_physical(F, I_ratio tau, E_phys) -> u = THR_MDL_FAC fwd((sqrt(f/kf) - w0)/ws) 를 PX4 output
    module 이 THR_MDL_FAC 로 되돌리고 Pegasus 가 x -> omega 로 바꾸면 요청한 force / wrench 가 나오는지 확인한다."""
    n = IsaacPhysNormalizer(veh)
    rot = PegasusRotorModel(veh.plant)
    rot.tau = 0.0                                                   # 정상 상태
    rng = np.random.default_rng(4)
    for _ in range(50):
        tau = rng.uniform(-1, 1, 3) * np.array([0.08, 0.08, 0.006])
        thr = rng.uniform(0.25, 0.5)
        own = n.own_motor_command(tau, thr)
        assert not np.any(own["sat"])
        f_plant, q_plant = rot.step(own["u"], 0.001)
        assert np.allclose(f_plant, own["f"], rtol=1e-9, atol=1e-9)
        w_h = n.ws * thr_inv(thr, n.fac) + n.wz
        assert np.allclose(own["E"] @ own["f"], np.r_[n.iratio * tau, 4 * n.kf * w_h ** 2], atol=1e-9)
        # 같은 thr 에서 총 thrust 는 wiring C 와 같고, 자체 u 는 보통 PX4 allocation 을 흉내 낸 값과 다르다
        pred_c = n.predict(*n.normalize(tau, thr)[:2])
        assert np.sum(own["f"]) == pytest.approx(np.sum(pred_c["f"]), rel=1e-6)


def test_chain_D_sends_own_mixer_and_refuses_without_geometry():
    ch = ActuationChain(V5, CFG5["attitude"], own_mixer=True)
    tq = ch(0.0, np.array([0.02, -0.01, 0.002]), "body", np.zeros(3), 0.335)
    own = ch.norm.own_motor_command(tq.tau_body, 0.335)
    assert np.allclose(tq.u_motor_pred, own["u"]) and np.allclose(tq.f_pred, own["f"])
    with pytest.raises(ValueError, match="rotor geometry"):
        ActuationChain(VR, CFGR["attitude"], own_mixer=True)


@pytest.mark.parametrize("which", ["isaac5", "isaac45", "real_G", "linear"])
def test_denormalize_inverts_normalize(which):
    rng = np.random.default_rng(5)
    if which == "isaac5":
        n = IsaacPhysNormalizer(V5)
    elif which == "isaac45":
        n = IsaacPhysNormalizer(V45)
    elif which == "real_G":
        n = RealGNormalizer(VR)
    else:
        n = LinearNormalizer(VR, [0.1752, 0.1752, 0.0148])
    for _ in range(30):
        tau = rng.uniform(-1, 1, 3) * np.array([0.05, 0.05, 0.004])
        thr = rng.uniform(0.28, 0.45)
        tau_n, thr_n, info = n.normalize(tau, thr)
        assert not info["c_clip"]
        assert np.allclose(n.denormalize(tau_n, thr_n), tau, atol=1e-9)
