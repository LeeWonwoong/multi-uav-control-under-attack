"""다중 UAV containment 을 확인한다. graph 는 논문의 ring 을 4 대로 늘린 것이고 번호는 leader 사각형의 둘레 순서다:
UAV i 는 자기 leader 와 UAV i+1 을 듣는다. controllers/containment.py 가 구현 전이면 해당 시험은 skip 한다."""
import os
import sys

import numpy as np
import pytest

from tests.conftest import ROOT, profile

sys.path.insert(0, os.path.join(ROOT, "scripts"))

from common.params import load_profile  # noqa: E402
from common.types import Ref  # noqa: E402
from sim import multi_runner as mr  # noqa: E402

RING = [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]]        # 프로젝트 graph (config/multi.yaml):
#   논문 규칙을 4 대로 (row = 듣는 쪽: UAV 1 은 UAV 2, 2 는 3, 3 은 4, 4 는 1 을 듣는다). 화살표로는 leader 사각형의 변을 따라
#   2 -> 1, 3 -> 2, 4 -> 3, 1 -> 4 (leader 번호도 사각형 둘레 순서)
PAPER = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]                              # 논문 Fig. 2: ring 1 -> 3 -> 2 -> 1
#   (UAV 1 은 UAV 2, UAV 2 는 UAV 3, UAV 3 은 UAV 1 을 듣는다)
SQUARE = [[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 1], [1, 0, 0, 0]]      # 비교용: 계층 graph "사각형 네 변"
#   (cycle 없음, c = 1, 2, 3, 2: UAV 2 와 4 는 UAV 1 을, UAV 3 은 UAV 2 와 4 를 듣는다)
W_RING = np.array([[8, 4, 2, 1], [1, 8, 4, 2], [2, 1, 8, 4], [4, 2, 1, 8]]) / 15.0     # circ(8, 4, 2, 1)/15 (논문: circ(4, 2, 1)/7)
SPOTS = [[-0.4, -1.2, 0.0], [1.2, -0.4, 0.0], [0.4, 1.2, 0.0], [-1.2, 0.4, 0.0]]       # W_RING @ offsets [m NED]


def user(fn, *a, **k):
    try:
        return fn(*a, **k)
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")


def containment():
    import controllers.containment as c
    return c


def hinf_k1():
    g = np.load(os.path.join(ROOT, "config", "gains", "position_hinf_50hz.npz"))
    return np.array([[g["K"][0, 0], g["K"][0, 3]]])


# ------------------------------------------------------------------ graph 행렬
def test_config_graph_is_the_paper_ring():
    cfg = load_profile(profile("numpy_multi"))
    A, G, off, p0, home, yaw = mr.multi_config(cfg)
    assert A.tolist() == RING and G.tolist() == np.eye(4).tolist()
    assert off.shape == (4, 3) and p0.shape == (4, 3)
    assert np.allclose(W_RING @ off, SPOTS)


def test_graph_matrices_ring():
    m = user(containment().graph_matrices, RING, np.eye(4))
    assert np.allclose(m["c"], [2, 2, 2, 2])
    assert np.allclose(m["LG"], [[2, -1, 0, 0], [0, 2, -1, 0], [0, 0, 2, -1], [-1, 0, 0, 2]])
    assert np.allclose(m["W"], W_RING)
    assert np.allclose(m["W"].sum(axis=1), 1.0) and np.all(m["W"] >= -1e-12)
    assert np.allclose(m["Hn"], np.eye(4) - 0.5 * np.array(RING))
    assert np.allclose(sorted(np.abs(np.linalg.eigvals(m["Hn"]))), [0.5, np.sqrt(1.25), np.sqrt(1.25), 1.5])


def test_graph_matrices_square():
    """비교용 계층 graph: UAV 1 은 자기 leader 만 듣고 그 위에 선다."""
    m = user(containment().graph_matrices, SQUARE, np.eye(4))
    assert np.allclose(m["c"], [1, 2, 3, 2])
    assert np.allclose(m["LG"], [[1, 0, 0, 0], [-1, 2, 0, 0], [0, -1, 3, -1], [-1, 0, 0, 2]])
    assert np.allclose(m["W"], [[1, 0, 0, 0], [0.5, 0.5, 0, 0], [1 / 3, 1 / 6, 1 / 3, 1 / 6], [0.5, 0, 0, 0.5]])
    assert np.allclose(m["W"].sum(axis=1), 1.0) and np.all(m["W"] >= -1e-12)
    assert np.allclose(m["Hn"], [[1, 0, 0, 0], [-0.5, 1, 0, 0], [0, -1 / 3, 1, -1 / 3], [-0.5, 0, 0, 1]])


def test_graph_matrices_paper_fig2():
    m = user(containment().graph_matrices, PAPER, np.eye(3))
    assert np.allclose(m["c"], [2, 2, 2])
    assert np.allclose(m["W"], np.array([[4, 2, 1], [1, 4, 2], [2, 1, 4]]) / 7.0)
    # 논문 leader 는 y offset 3, 7, 3 m 에 있고, 논문 Fig. 3(b) 에서 UAV 는 약 4.1, 5.3, 3.6 m 에 자리 잡는다
    assert np.allclose(m["W"] @ [3.0, 7.0, 3.0], [29 / 7, 37 / 7, 25 / 7])


def test_graph_matrices_fewer_leaders_than_uavs():
    """UAV 1 만 듣는 leader 하나: 모든 weight 행이 [1] 이다 (모든 UAV 가 같은 점으로 간다)."""
    m = user(containment().graph_matrices, [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1], [0], [0]])
    assert np.allclose(m["W"], [[1], [1], [1]])


@pytest.mark.parametrize("A, G", [
    ([[1, 0], [1, 0]], np.eye(2)),                       # a_ii != 0
    ([[0, 0], [0, 0]], [[1, 0], [0, 0]]),                # UAV 2 는 아무도 듣지 않는다
    ([[0, 0, 0], [0, 0, 1], [0, 1, 0]], [[1], [0], [0]]),  # UAV 2 와 3 은 서로만 듣는다: 어느 leader 도 닿지 않는다
])
def test_graph_matrices_refuse_bad_graphs(A, G):
    f = containment().graph_matrices
    user(f, SQUARE, np.eye(4))                           # 구현 전이면 skip
    with pytest.raises(ValueError):
        f(A, G)


# ------------------------------------------------------------------ 이웃 평균 reference
def _random(n=4, f=4, seed=3):
    r = np.random.default_rng(seed)
    return [r.normal(size=(k, 3)) for k in (n, n, n, f, f, f)]


def test_reference_is_the_neighbour_average():
    cr = user(containment().ContainmentReference, RING, np.eye(4))
    assert (cr.N, cr.F) == (4, 4)
    p, v, a, lp, lv, la = _random()
    r0 = cr.ref(0, 1.5, p, v, a, lp, lv, la, yaw=0.3)
    assert isinstance(r0, Ref) and r0.t == 1.5 and r0.yaw == 0.3
    assert np.allclose(r0.p, (p[1] + lp[0]) / 2)                       # UAV 1: 자기 leader L1 과 UAV 2
    assert np.allclose(r0.v, (v[1] + lv[0]) / 2) and np.allclose(r0.a, (a[1] + la[0]) / 2)
    r2 = cr.ref(2, 0.0, p, v, a, lp, lv, la)
    assert np.allclose(r2.p, (p[3] + lp[2]) / 2)                       # UAV 3: L3 와 UAV 4
    sq = containment().ContainmentReference(SQUARE, np.eye(4))         # 다른 weight: source 하나와 셋
    assert np.allclose(sq.ref(0, 0.0, p, v, a, lp, lv, la).p, lp[0])
    r3 = sq.ref(2, 0.0, p, v, a, lp, lv, la)                           # UAV 3: L3, UAV 2, UAV 4
    assert np.allclose(r3.p, (p[1] + p[3] + lp[2]) / 3) and np.allclose(r3.a, (a[1] + a[3] + la[2]) / 3)


def test_error_is_c_times_the_distance_to_the_average_and_zero_at_the_spots():
    p, v, a, lp, lv, la = _random(seed=5)
    for graph in (RING, SQUARE):
        cr = user(containment().ContainmentReference, graph, np.eye(4))
        for i in range(4):
            r = cr.ref(i, 0.0, p, v, a, lp, lv, la)
            e = cr.error(i, p, v, lp, lv)
            assert np.allclose(e, cr.c[i] * np.r_[p[i] - r.p, v[i] - r.v])
            paper = sum(graph[i][j] * np.r_[p[i] - p[j], v[i] - v[j]] for j in range(4)) + np.r_[p[i] - lp[i], v[i] - lv[i]]
            assert np.allclose(e, paper)                               # 논문 식 (9) 를 항별로
        ps, vs = cr.steady_state(lp), cr.steady_state(lv)              # x = (W (x) I) x0
        for i in range(4):
            assert np.allclose(cr.error(i, ps, vs, lp, lv), 0.0, atol=1e-12)


# ------------------------------------------------------------------ 묶인 loop
def _single(c, K1):
    from check_containment import sup_gain
    Acl1, Bw1, C1 = user(c.network_model, np.eye(1), K1, 0.02)
    return Acl1, Bw1, C1, np.abs(np.linalg.eigvals(Acl1)).max(), sup_gain(Acl1, Bw1, C1)


def test_network_model_ring_moves_the_poles_and_stays_stable():
    from check_containment import sup_gain
    c = containment()
    K1 = hinf_k1()
    Acl1, Bw1, C1, pole1, l2_1 = _single(c, K1)
    A1, B1 = np.array([[1, 0.02], [0, 1.0]]), np.array([[0.0002], [0.02]])
    assert np.allclose(Acl1, A1 - B1 @ K1) and np.allclose(Bw1, B1) and np.allclose(C1, np.vstack([np.eye(2), -K1]))
    assert abs(pole1 - 0.9791) < 5e-4 and abs(l2_1 - 1.398) < 2e-3
    Hn = user(c.graph_matrices, RING, np.eye(4))["Hn"]
    Acl, Bw, C = c.network_model(Hn, K1, 0.02)                          # 기본: reference feed-forward
    assert Acl.shape == (8, 8) and Bw.shape == (8, 4) and C.shape == (12, 8)
    assert np.allclose(Acl, np.kron(np.eye(4), A1) - np.kron(Hn, B1 @ K1)) and np.allclose(Bw, np.kron(Hn, B1))
    pole = np.abs(np.linalg.eigvals(Acl)).max()
    assert abs(pole - 0.9896) < 5e-4 and pole1 < pole < 1.0             # cycle 이 있으면 극이 움직이지만 loop 는 안정하다
    assert abs(sup_gain(Acl, Bw, C) - 1.664) < 3e-3                     # 설계 gamma 2 아래
    to_spot = np.kron(np.linalg.inv(Hn), np.eye(2))                     # delta = (H~^-1 (x) I) eps
    assert abs(sup_gain(Acl, Bw, to_spot) - 1.850) < 3e-3
    uav4 = np.eye(8)[6:8]                                               # UAV 1 공격 -> UAV 4 (UAV 1 을 듣는다)
    assert abs(sup_gain(Acl, Bw[:, :1], uav4 @ to_spot) - 0.507) < 2e-3
    Af, Bf, Cf = c.network_model(Hn, K1, 0.02, command_ff=True)
    assert np.allclose(Af, np.kron(np.eye(4), A1 - B1 @ K1)) and np.allclose(Bf, Bw)
    smax = np.linalg.svd(Hn, compute_uv=False)[0]
    assert abs(smax - 1.5) < 1e-9 and abs(sup_gain(Af, Bf, Cf) - smax * l2_1) < 3e-3   # 분리됨: sigma_max(H~) x 단일 기체
    assert sup_gain(Af, Bf, Cf) > 2.0                                  # 설계 gamma 위: 그래서 기본값이 아니다
    assert abs(sup_gain(Af, Bf, to_spot) - 0.880) < 2e-3               # ... 그래도 각 UAV 는 단일 기체처럼 자기 자리를 지킨다


def test_network_model_hierarchy_keeps_the_single_uav_poles():
    from check_containment import sup_gain
    c = containment()
    K1 = hinf_k1()
    pole1 = _single(c, K1)[3]
    Hn = user(c.graph_matrices, SQUARE, np.eye(4))["Hn"]
    Acl, Bw, C = c.network_model(Hn, K1, 0.02)
    # cycle 없음: UAV 를 듣는 순서 (1, 2, 4, 3) 로 놓으면 block 삼각 행렬이라 극은 단일 기체 극이 네 번 반복된다.
    # non-normal 행렬의 중복 극은 약 1e-6 까지만 계산되므로 허용 오차는 1e-5
    assert abs(np.abs(np.linalg.eigvals(Acl)).max() - pole1) < 1e-5
    assert abs(sup_gain(Acl, Bw, C) - 1.675) < 3e-3


# ------------------------------------------------------------------ 이웃 가중치 beta (neighbour trust)
@pytest.mark.parametrize("A", [RING, PAPER, SQUARE])
def test_trust_weights_keep_c_and_the_spots(A):
    c = containment()
    n = len(A)
    m = user(c.graph_matrices, A, np.eye(n))
    A1, G1 = user(c.trust_weights, A, np.eye(n), 1.0)
    assert np.allclose(A1, m["A"]) and np.allclose(G1, m["G"])           # beta = 1: 논문 weight
    for beta in (0.5, 0.25, 0.0):
        Ab, Gb = c.trust_weights(A, np.eye(n), beta)
        assert np.allclose(Ab, beta * m["A"]) and np.all(np.asarray(Gb) >= 0.0)
        mb = c.graph_matrices(Ab, Gb)
        assert np.allclose(mb["c"], m["c"]) and np.allclose(mb["W"], m["W"])            # c 와 자리가 같다
        assert np.allclose(mb["Hn"], (1 - beta) * np.eye(n) + beta * m["Hn"])
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            c.trust_weights(A, np.eye(n), bad)


def test_trust_in_the_ring_cuts_the_spread_and_moves_the_poles_back():
    from check_containment import sup_gain
    c = containment()
    K1 = hinf_k1()
    m = user(c.graph_matrices, RING, np.eye(4))
    Ab, Gb = user(c.trust_weights, RING, np.eye(4), 0.5)
    assert np.allclose(Gb, np.eye(4) + 0.5 * np.array(RING) @ W_RING)   # 예: UAV 1 은 L1 + UAV 2 자리의 절반
    assert np.allclose(Gb[0], [31 / 30, 8 / 30, 4 / 30, 2 / 30])
    Hn, Hb = m["Hn"], c.graph_matrices(Ab, Gb)["Hn"]
    assert np.allclose(sorted(np.abs(np.linalg.eigvals(Hb))), [0.75, np.sqrt(1.0625), np.sqrt(1.0625), 1.25])
    Acl0, Bw0, _ = user(c.network_model, Hn, K1, 0.02)
    Acl, Bw, C = c.network_model(Hb, K1, 0.02)
    pole0, pole = np.abs(np.linalg.eigvals(Acl0)).max(), np.abs(np.linalg.eigvals(Acl)).max()
    assert abs(pole - 0.9850) < 5e-4 and 0.9791 < pole < pole0          # 단일 기체와 beta 1 ring 사이
    to_spot = lambda H: np.kron(np.linalg.inv(H), np.eye(2))            # noqa: E731  delta = (H~^-1 (x) I) eps
    assert abs(sup_gain(Acl, Bw, C) - 1.498) < 3e-3                     # w -> [eps; u_fb]   (beta 1: 1.664)
    assert abs(sup_gain(Acl, Bw, to_spot(Hb)) - 1.173) < 3e-3           # w -> 자리까지 거리 (beta 1: 1.850)
    uav4 = np.eye(8)[6:8]                                               # UAV 1 공격 -> UAV 4 의 자리까지 거리
    full = sup_gain(Acl0, Bw0[:, :1], uav4 @ to_spot(Hn))
    half = sup_gain(Acl, Bw[:, :1], uav4 @ to_spot(Hb))
    assert abs(full - 0.507) < 2e-3 and abs(half - 0.232) < 2e-3        # 절반보다 작다: ring 을 도는 경로도 약해진다


def test_trust_in_a_hierarchy_halves_the_spread_and_keeps_the_poles():
    from check_containment import sup_gain
    c = containment()
    K1 = hinf_k1()
    Ab, Gb = user(c.trust_weights, SQUARE, np.eye(4), 0.5)
    assert np.allclose(Gb, [[1, 0, 0, 0], [0.5, 1, 0, 0], [0.5, 0.25, 1, 0.25], [0.5, 0, 0, 1]])
    Hn = user(c.graph_matrices, SQUARE, np.eye(4))["Hn"]
    Hb = c.graph_matrices(Ab, Gb)["Hn"]
    Acl, Bw, C = user(c.network_model, Hb, K1, 0.02)
    Acl1 = c.network_model(np.eye(1), K1, 0.02)[0]
    assert abs(np.abs(np.linalg.eigvals(Acl)).max() - np.abs(np.linalg.eigvals(Acl1)).max()) < 1e-5   # 여전히 cycle 없음
    to_spot = lambda H: np.kron(np.linalg.inv(H), np.eye(2))            # noqa: E731  delta = (H~^-1 (x) I) eps
    assert abs(sup_gain(Acl, Bw, C) - 1.499) < 3e-3                     # w -> [eps; u_fb]   (beta 1: 1.675)
    assert abs(sup_gain(Acl, Bw, to_spot(Hb)) - 1.098) < 3e-3           # w -> 자리까지 거리 (beta 1: 1.401)
    Acl0, Bw0, _ = c.network_model(Hn, K1, 0.02)
    uav2 = np.eye(8)[2:4]                                               # UAV 1 공격 -> UAV 2 의 자리까지 거리
    full = sup_gain(Acl0, Bw0[:, :1], uav2 @ to_spot(Hn))
    half = sup_gain(Acl, Bw[:, :1], uav2 @ to_spot(Hb))
    assert abs(full - 0.462) < 2e-3 and abs(half - 0.5 * full) < 2e-3


def test_trusted_graph_applies_trust_weights():
    cfg = load_profile(profile("numpy_multi"), ["multi.neighbor_trust=0.5"])
    A, G, beta = user(mr.trusted_graph, cfg)
    assert beta == 0.5 and np.allclose(A, 0.5 * np.array(RING))
    assert np.allclose(G, np.eye(4) + 0.5 * np.array(RING) @ W_RING)    # UAV i: 자기 leader + 이웃 자리의 절반
    assert mr.multi_config(cfg)[0].tolist() == RING                     # multi_config 는 graph 를 적힌 그대로 둔다


# ------------------------------------------------------------------ runner 부품
def test_neighbor_trust_config_checks():
    cfg = load_profile(profile("numpy_multi"))
    assert mr.neighbor_trust(cfg) == 1.0 and mr.neighbor_trust({}) == 1.0
    A, G, beta = mr.trusted_graph(cfg)                                  # beta = 1: trust_weights 를 부르지 않는다
    assert A.tolist() == RING and G.tolist() == np.eye(4).tolist() and beta == 1.0
    for bad in ("1.5", "-0.1", "abc", "true"):
        with pytest.raises(ValueError, match="neighbor_trust"):
            mr.multi_config(load_profile(profile("numpy_multi"), [f"multi.neighbor_trust={bad}"]))


def test_hears_writes_the_weights():
    from check_containment import hears
    A, G = np.array(RING, dtype=float), np.eye(4)
    assert hears(A, G, 0) == "L1, UAV 2" and hears(A, G, 3) == "L4, UAV 1"
    assert hears(np.array(SQUARE, dtype=float), G, 2) == "L3, UAV 2, UAV 4"
    assert hears(A, G, 0, 0.5) == "L1, 0.5 UAV 2, 0.5 spot 2"           # neighbour trust: 지금 있는 곳 / 있어야 할 곳
    assert hears(A, G, 2, 0.25) == "L3, 0.25 UAV 4, 0.75 spot 4"
    assert hears(A, G, 0, 0.0) == "L1, spot 2"
    assert hears(0.5 * A, G, 0) == "L1, 0.5 UAV 2"                      # weight 가 붙은 graph 는 적힌 그대로


def test_hull_distance():
    sq = np.array([[-2, -2, -5.0], [2, -2, -5], [-2, 2, -5], [2, 2, -5]])
    pts = np.array([[0, 0, -5.0], [1.9, -1.9, -5], [3, 0, -5], [3, 3, -5], [0, 0, -6.5], [5, 6, -9.0], [-2, 0, -5]])
    want = [0.0, 0.0, 1.0, np.sqrt(2.0), 1.5, np.sqrt(9 + 16 + 16), 0.0]
    got = mr.hull_distance(pts, np.tile(sq, (len(pts), 1, 1)))
    assert np.allclose(got, want, atol=1e-9)
    tet = np.array([[0, 0, 0.0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])     # 한 평면 위에 있지 않은 leader
    got = mr.hull_distance(np.array([[0.1, 0.1, 0.1], [1, 1, 1.0], [-1, 0.2, 0.2]]), np.tile(tet, (3, 1, 1)))
    assert np.allclose(got, [0.0, 2.0 / np.sqrt(3.0), 1.0], atol=1e-9)


def test_attacked_set_and_config_checks():
    assert mr.attacked_set("all", 4) == [0, 1, 2, 3] and mr.attacked_set(None, 3) == [0, 1, 2]
    assert mr.attacked_set([4, 1], 4) == [0, 3] and mr.attacked_set("none", 4) == []
    for bad in ([0], [5], "two"):
        with pytest.raises(ValueError):
            mr.attacked_set(bad, 4)
    cfg = load_profile(profile("numpy_multi"), ["multi.start_p=[[0,0,-5]]"])
    with pytest.raises(ValueError, match="start_p"):
        mr.multi_config(cfg)
    with pytest.raises(ValueError, match="multi"):
        mr.multi_config({})


def test_is_hierarchical():
    from check_containment import is_hierarchical
    assert not is_hierarchical(np.array(RING)) and not is_hierarchical(np.array(PAPER))    # 논문 graph 는 ring
    assert is_hierarchical(np.array(SQUARE)) and is_hierarchical(np.zeros((4, 4)))


def test_run_containment_overrides():
    import run_containment as rc
    a = rc.argparse.Namespace(set=[], pos_hz=None, sensor_noise=None, sensor_noise_scale=None, neighbor_ff=None,
                              attack_uavs="1,4", attack_profile="own", gamma=2.0, window=[0.0, 45.0])
    s = rc.overrides(a, "atk")
    for want in ("attack.enabled=true", "attack.profile=opt", "attack.gain=1.0", "attack.opt.source=own",
                 "attack.opt.gamma=2", "attack.window.t0=0", "attack.window.t1=45", "multi.attack_uavs=[1,4]"):
        assert want in s
    assert "attack.enabled=false" in rc.overrides(a, "none")
    a.attack_profile = "sine"
    s = rc.overrides(a, "atk")
    assert "attack.profile=sine" in s and "attack.gain=1.0" not in s
    assert not any(x.startswith("multi.neighbor_trust") for x in s)    # 주지 않으면 config/multi.yaml 이 정한다
    a.neighbor_trust = 0.5
    assert "multi.neighbor_trust=0.5" in rc.overrides(a, "atk") and "multi.neighbor_trust=0.5" in rc.overrides(a, "none")
    assert rc.hull_order([[-2, -2, 0], [2, -2, 0], [-2, 2, 0], [2, 2, 0]]) in ([0, 2, 3, 1], [0, 1, 3, 2])   # Z 자 순서의 모서리
    assert rc.hull_order([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]]) in ([0, 1, 2, 3], [0, 3, 2, 1])   # 사각형 둘레 순서


# ------------------------------------------------------------------ 폐루프
def _run(tmp_path, sets, duration, att="lqr"):
    cfg = load_profile(profile("numpy_multi"), sets)
    cfg["att_controller"] = att                                        # hover LQR: tick 마다 Riccati 를 풀지 않아 빠르다
    return user(mr.run_multi, cfg, out_dir=str(tmp_path), duration=duration)


def test_run_multi_converges_into_the_hull(tmp_path):
    res = _run(tmp_path, ["sim.settle_s=9.0"], 11.0)
    m = res.metrics
    assert not m["diverged"], m["diverge_reason"]
    assert m["n_uav"] == 4 and m["attack"] == "off" and m["neighbor_ff"] == "reference"
    assert max(m["eps_rms_m"]) < 0.03 and max(m["place_rms_m"]) < 0.06      # 9 s 뒤 모든 UAV 가 자기 자리에
    assert max(m["hull_max_m"]) < 0.06 and m["min_spacing_m"] > 1.5
    z = np.load(res.npz_path)
    spots = np.einsum("nf,fk->nk", z["W"], z["lead"][-1])
    assert np.allclose(z["p"][-1], spots, atol=0.06)
    assert np.allclose(z["W"], W_RING) and np.allclose(z["W"] @ z["offsets"], SPOTS, atol=1e-9)
    for i in range(4):
        assert os.path.exists(os.path.join(res.out_dir, f"uav{i + 1}", "run.csv"))


def test_run_multi_attacks_only_the_listed_uavs(tmp_path):
    sets = ["attack.enabled=true", "attack.profile=sine", "attack.window.t0=0.5", "attack.window.t1=3.0",
            "multi.attack_uavs=[1]"]
    res = _run(tmp_path, sets, 2.0)
    z = np.load(res.npz_path)
    w = np.abs(z["w"]).max(axis=(0, 2))
    assert w[0] > 0.1 and np.all(w[1:] == 0.0)
    assert res.metrics["attacked_uavs"] == [1]


def test_run_multi_neighbor_trust_halves_the_spread(tmp_path):
    """UAV 1 에만 sine 공격, 모든 UAV 가 자기 자리에서 출발한다. UAV 4 는 UAV 1, UAV 3 은 UAV 4 를 들으므로 beta = 0.5 에서
    UAV 4 는 약 절반, UAV 3 은 약 1/4 만큼만 자리를 벗어나는지 확인한다."""
    sets = ["attack.enabled=true", "attack.profile=sine", "attack.window.t0=1.0", "attack.window.t1=7.0",
            "multi.attack_uavs=[1]", "sim.settle_s=1.0",
            "multi.start_p=[[-0.4,-1.2,-5],[1.2,-0.4,-5],[0.4,1.2,-5],[-1.2,0.4,-5]]"]
    full = _run(tmp_path / "b1", sets, 7.0).metrics
    half = _run(tmp_path / "b05", sets + ["multi.neighbor_trust=0.5"], 7.0).metrics
    assert full["neighbor_trust"] == 1.0 and half["neighbor_trust"] == 0.5
    assert abs(half["place_rms_m"][0] - full["place_rms_m"][0]) < 0.1 * full["place_rms_m"][0]     # UAV 1 자신: 같다
    assert full["place_rms_m"][3] > 0.02
    assert 0.4 < half["place_rms_m"][3] / full["place_rms_m"][3] < 0.65                           # UAV 4 (한 단계): beta
    assert half["place_rms_m"][2] < 0.5 * full["place_rms_m"][2]                                  # UAV 3 (두 단계): beta^2
