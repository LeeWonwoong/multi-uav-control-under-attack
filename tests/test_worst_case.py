"""own worst attack (attack/worst_case.py, attack.opt.source 'own'): model, saddle point, L2-gain 한계, LQI, option 검사,
scipy 없는 runtime, pipeline 배선을 확인한다. gain 은 시험 안에서 계산한다 (scipy / 독립 game iteration).
CLI 시험 둘은 LQR gains file 을 읽고 그 L2 gain 을 기준으로 gamma 를 고른다."""
import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.linalg as sla

from attack.worst_case import OwnWorstAttacker, UnboundedWorstCase, game_rules, l2_gain, own_source, own_worst_gain, \
    zoh_model
from common.logging import read_log
from controllers.models import c2d_zoh, double_integrator, load_gains
from tests.conftest import ROOT, profile

DT = 0.02


def _dlqr(integral: bool, qi=(0.3, 0.3, 0.5)):
    A, B = zoh_model(9 if integral else 6, DT)
    Q = np.diag((list(qi) if integral else []) + [1.0] * 6)
    P = sla.solve_discrete_are(A, B, Q, np.eye(3))
    return np.linalg.solve(np.eye(3) + B.T @ P @ B, B.T @ P @ A)


def _dgame(gamma: float, iters: int = 400000):
    """독립 이산 zero-sum game (value iteration): u = -K e, w = L e, G = [B B], Rb = diag(R, -gamma^2 T)."""
    A, B = zoh_model(6, DT)
    G = np.hstack([B, B])
    Rb = sla.block_diag(np.eye(3), -gamma ** 2 * np.eye(3))
    P = np.zeros((6, 6))
    for _ in range(iters):
        F = np.linalg.solve(Rb + G.T @ P @ G, G.T @ P @ A)
        Pn = np.eye(6) + A.T @ P @ A - A.T @ P @ G @ F
        if np.max(np.abs(Pn - P)) < 1e-13 * np.max(np.abs(Pn)):
            P = Pn
            break
        P = Pn
    F = np.linalg.solve(Rb + G.T @ P @ G, G.T @ P @ A)
    return F[:3], -F[3:]


@pytest.mark.parametrize("integral", (False, True))
@pytest.mark.parametrize("dt", (0.02, 0.01))
def test_closed_form_zoh_equals_models_c2d(integral, dt):
    A, B = c2d_zoh(*double_integrator(3, integral), dt)
    Az, Bz = zoh_model(9 if integral else 6, dt)
    assert np.allclose(A, Az, atol=1e-12) and np.allclose(B, Bz, atol=1e-12)


def test_saddle_point_best_response_is_the_game_L():
    K, L = _dgame(2.0)
    assert K[0, 0] == pytest.approx(1.1367, abs=1e-4) and K[0, 3] == pytest.approx(2.0792, abs=1e-4)
    assert L[0, 0] == pytest.approx(0.2842, abs=1e-4) and L[0, 3] == pytest.approx(0.5198, abs=1e-4)
    assert np.allclose(own_worst_gain(K, DT, 2.0), L, atol=1e-6)
    assert L[0, [0, 3]] / K[0, [0, 3]] == pytest.approx([0.25, 0.25], abs=2e-3)       # matched: L = K / gamma^2


def test_lqr_l2_gain_bounds_the_attack_price():
    K = _dlqr(False)
    assert K[0, 0] == pytest.approx(0.9828, abs=1e-4)
    assert l2_gain(K, DT) == pytest.approx(1.533, abs=2e-3)
    L = own_worst_gain(K, DT, 2.0)
    assert L[0, 0] == pytest.approx(0.2902, abs=1e-3) and L[0, 3] == pytest.approx(0.5425, abs=1e-3)
    own_worst_gain(K, DT, 1.6)                                     # L2 gain 바로 위: 유한
    with pytest.raises(UnboundedWorstCase):
        own_worst_gain(K, DT, 1.5)                                 # 아래: 공격자가 cost 를 끝없이 키울 수 있다


def test_lqi_worst_attack_uses_xi_but_does_not_weight_it():
    K = _dlqr(True)
    assert K.shape == (3, 9)
    assert l2_gain(K, DT) == pytest.approx(1.586, abs=3e-3)
    L = own_worst_gain(K, DT, 2.0)
    assert L.shape == (3, 9)
    assert L[0, [0, 3, 6]] == pytest.approx([0.0689, 0.4251, 0.6138], abs=1e-3)


def test_runs_without_scipy():
    """pipeline 경로가 numpy 만 쓰는지 확인한다 (companion computer 에는 scipy 가 없다)."""
    code = ("import sys; sys.modules['scipy'] = None\n"
            "import numpy as np\n"
            "from attack.worst_case import own_worst_gain\n"
            "K = np.kron(np.array([[0.98283, 1.71219]]), np.eye(3))\n"
            "print(round(float(own_worst_gain(K, 0.02, 2.0)[0, 0]), 3))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "0.29"


class _Ctrl:
    def __init__(self, K):
        self.K, self._e = K, np.zeros(K.shape[1])


def _cfg(**opt):
    a = {"enabled": True, "profile": "opt", "site": "accel_cmd", "gain": 1.0, "opt": {"scale": 1.0, "source": "own"}}
    a["opt"].update({k: v for k, v in opt.items() if k in ("source", "gamma", "scale")})
    a.update({k: v for k, v in opt.items() if k in ("gain", "site")})
    return {"attack": a, "position": {"hinf": {"gamma": 2.0, "Q_diag": [1.0] * 6, "R_diag": [1.0] * 3,
                                               "T_diag": [1.0] * 3}}}


def test_option_validation():
    K = _dlqr(False)
    assert own_source(_cfg()) is True
    assert own_source({"attack": {"enabled": True, "profile": "sine", "opt": {"source": "Own"}}}) is False  # opt 가 아님
    with pytest.raises(ValueError, match="source"):
        own_source(_cfg(source="Own"))                             # 오타가 'controller' 로 넘어가면 안 된다
    with pytest.raises(ValueError, match="gamma"):
        game_rules(_cfg(gamma=None))
    with pytest.raises(ValueError, match="attack.gain"):
        OwnWorstAttacker(_Ctrl(K), _cfg(gain=1.5), DT)             # gamma 에서 1.5 L_K e 는 최악 공격이 아니다
    with pytest.raises(ValueError, match="accel_cmd"):
        OwnWorstAttacker(_Ctrl(K), _cfg(site="ext_force"), DT)    # ext_force 는 w_opt 를 plant 에 넣지 않는다
    with pytest.raises(ValueError, match="linear-feedback"):
        OwnWorstAttacker(object(), _cfg(), DT)
    assert np.allclose(OwnWorstAttacker(_Ctrl(K), _cfg(), DT).L, own_worst_gain(K, DT, 2.0))


def _lqr_l2():
    p = os.path.join(ROOT, "config", "gains", "position_lqr_50hz.npz")
    if not os.path.exists(p):
        return None
    return l2_gain(np.asarray(load_gains(p, DT)["K"], float), DT)


def _main(tmp_path, gamma, extra=()):
    import main as entry
    return entry.main(["--mode", "numpy", "--profile", profile("numpy_default"), "--controller", "lqr", "--wiring", "att",
                       "--att-controller", "px4", "--traj", "figure8", "--duration", "6", "--attack", "opt",
                       "--set", "attack.opt.source=own", "--set", f"attack.opt.gamma={gamma:.4f}",
                       "--set", "attack.window.t0=1", "--set", "attack.window.t1=6", *extra, "--out", str(tmp_path / "o")])


def test_pipeline_injects_own_worst_attack(tmp_path):
    g = _lqr_l2()
    if g is None:
        pytest.skip("LQR gains not designed in this checkout")
    import main as entry
    assert _main(tmp_path, max(2.0, 1.3 * g), ("--set", "attack.gain=1.0")) == entry.EXIT_OK
    L = read_log(str(tmp_path / "o" / "run.csv"))
    w = np.c_[L["atk_x"], L["atk_y"], L["atk_z"]].astype(float)
    assert np.max(np.linalg.norm(w, axis=1)) > 1e-3                # 0 이 아닌 실제 공격 (source 'controller' 면 0)


def test_main_refuses_unbounded_gamma_and_wrong_gain(tmp_path, capsys):
    g = _lqr_l2()
    if g is None:
        pytest.skip("LQR gains not designed in this checkout")
    import main as entry
    assert _main(tmp_path, 0.9 * g, ("--set", "attack.gain=1.0")) == entry.EXIT_REFUSED
    assert "L2 gain" in capsys.readouterr().err
    assert _main(tmp_path, max(2.0, 1.3 * g)) == entry.EXIT_REFUSED           # yaml 의 gain 1.5 가 그대로 남아 있다
    assert "attack.gain" in capsys.readouterr().err


def test_game_source_is_the_games_own_attacker_gain_for_any_controller():
    """attack.opt.source 'game': saddle point 의 공격자 쪽 gain 으로, 어떤 제어기가 날든 같은 gain 인지 확인한다."""
    from types import SimpleNamespace as NS

    from attack.worst_case import GameAttacker, game_gains, make_attacker
    K, L = game_gains(DT, 2.0)
    Kg, Lg = _dgame(2.0)                                         # 독립 value iteration
    assert np.allclose(K, Kg, atol=1e-7) and np.allclose(L, Lg, atol=1e-7)
    assert np.allclose(own_worst_gain(K, DT, 2.0), L, atol=1e-8)                 # game 의 K 에 대한 best response
    assert np.all(np.abs(game_gains(DT, 1.6)[1][0, [0, 3]]) > np.abs(L[0, [0, 3]]))   # 공격 비용이 싸면 gain 이 크다
    with pytest.raises(UnboundedWorstCase):
        game_gains(DT, 0.5)
    cfg = {"attack": {"enabled": True, "profile": "opt", "site": "accel_cmd", "gain": 1.0,
                      "opt": {"scale": 1.0, "source": "game", "gamma": 2.0}}, "position": {"hinf": {}}}
    atk = make_attacker(object(), cfg, DT)                       # K 도 _e 도 없음: 어떤 제어기든
    assert isinstance(atk, GameAttacker)
    st, ref = NS(p=np.array([1.0, 0.0, -2.0]), v=np.array([0.0, 0.5, 0.0])), NS(p=np.zeros(3), v=np.zeros(3))
    assert np.allclose(atk.w(None, st, ref), L @ np.r_[st.p, st.v])
    off = dict(cfg, attack=dict(cfg["attack"], enabled=False))
    ctl = dict(cfg, attack=dict(cfg["attack"], opt={"scale": 1.0, "source": "controller"}))
    assert make_attacker(object(), off, DT) is None and make_attacker(object(), ctl, DT) is None
    for bad in (dict(cfg["attack"], gain=1.5), dict(cfg["attack"], site="ext_force"),
                dict(cfg["attack"], opt={"scale": 1.0, "source": "bogus"})):
        with pytest.raises(ValueError):
            make_attacker(object(), dict(cfg, attack=bad), DT)


def test_game_attack_reaches_a_nonlinear_controller_in_the_pipeline(tmp_path):
    """K 가 없는 SMC + DOB 에서도 source 'game' 이면 main.py 가 run 을 받고 창 안에서만 w = L e 를 넣는지 확인한다."""
    import main as entry
    try:
        from controllers.position_smc import PositionSMC  # noqa: F401
    except (ImportError, NotImplementedError):
        pytest.skip("controllers/position_smc.py is a stub")
    out = str(tmp_path / "o")
    rc = entry.main(["--mode", "numpy", "--profile", profile("numpy_default"), "--controller", "smc", "--duration", "6",
                     "--out", out, "--set", "attack.enabled=true", "--set", "attack.profile=opt", "--set", "attack.gain=1.0",
                     "--set", "attack.opt.source=game", "--set", "attack.opt.gamma=1.6", "--set", "attack.window.t0=2.0",
                     "--set", "attack.window.t1=4.0"])
    if rc == entry.EXIT_NOT_IMPLEMENTED:
        pytest.skip("a controller of this run is a stub")
    assert rc == entry.EXIT_OK
    L = read_log(os.path.join(out, "run.csv"))
    t = np.asarray(L["t"], float)
    w = np.linalg.norm(np.c_[L["atk_x"], L["atk_y"], L["atk_z"]].astype(float), axis=1)
    assert w[t < 1.9].max() == 0.0 and w[t > 4.2].max() == 0.0 and w[(t > 2.6) & (t < 3.9)].max() > 1e-6
