import os

import numpy as np

import pytest

import main as entry
from tests.conftest import profile


def test_numpy_mode_runs(tmp_path):
    rc = entry.main(["--mode", "numpy", "--profile", profile("numpy_default"), "--duration", "3",
                     "--out", str(tmp_path / "run"), "--traj", "hover"])
    assert rc == 0
    for f in ("run.csv", "run_attack.csv", "run.npz", "metrics.json", "config_resolved.yaml", "command.txt"):
        assert os.path.exists(tmp_path / "run" / f), f


def test_pos_hz_flag(tmp_path):
    rc = entry.main(["--mode", "numpy", "--profile", profile("numpy_default"), "--duration", "1", "--pos-hz", "100",
                     "--out", str(tmp_path / "r100"), "--traj", "hover"])
    assert rc == 0
    with open(tmp_path / "r100" / "run.csv") as f:
        assert "pos_hz=100" in f.readline()
    with pytest.raises(SystemExit):
        entry.main(["--mode", "numpy", "--profile", profile("numpy_default"), "--pos-hz", "75"])
    assert entry.main(["--mode", "numpy", "--profile", profile("numpy_default"), "--set", "position.rate_hz=75",
                       "--out", str(tmp_path / "bad")]) == entry.EXIT_REFUSED


def test_field_with_pilot_surrogate_refused(tmp_path):
    rc = entry.main(["--mode", "field", "--profile", profile("field_A"), "--set", "node.pilot_surrogate.enable=true",
                     "--out", str(tmp_path / "f")])
    assert rc == entry.EXIT_REFUSED


def test_field_C_refused_without_gate(tmp_path):
    rc = entry.main(["--mode", "field", "--profile", profile("field_C"), "--out", str(tmp_path / "fc")])
    assert rc == entry.EXIT_REFUSED


def test_user_stub_reported_cleanly(tmp_path, monkeypatch, capsys):
    """NotImplementedError 를 내는 stub 은 traceback 없이 EXIT_NOT_IMPLEMENTED 로 끝나는지 가짜 stub 으로 확인한다.
    실제 controller 파일의 상태(비었음, 구현됨, gains file 유무)와 무관하다."""
    import controllers.attitude_lqr as att_mod
    import controllers.position_lqr as pos_mod
    from controllers.base import AttitudeController, PositionController

    class PosStub(PositionController):
        name = "lqr"

        def compute(self, st, ref, dt):
            raise NotImplementedError("PositionLQR.compute (test stub)")

    class AttStub(AttitudeController):
        name = "lqr"

        def compute(self, att, ref, dt):
            raise NotImplementedError("AttitudeLQR.compute (test stub)")

    monkeypatch.setattr(pos_mod, "PositionLQR", PosStub)            # factory 가 호출마다 class 를 이름으로 import 한다
    monkeypatch.setattr(att_mod, "AttitudeLQR", AttStub)
    base = ["--mode", "numpy", "--profile", profile("numpy_default"), "--duration", "1"]
    rc = entry.main(base + ["--controller", "lqr", "--att-controller", "baseline_pd", "--out", str(tmp_path / "p")])
    assert rc == entry.EXIT_NOT_IMPLEMENTED
    assert "PositionLQR.compute (test stub)" in capsys.readouterr().err
    rc = entry.main(base + ["--att-controller", "lqr", "--out", str(tmp_path / "a")])    # position = baseline_pd
    assert rc == entry.EXIT_NOT_IMPLEMENTED
    err = capsys.readouterr().err
    assert "AttitudeLQR.compute (test stub)" in err and "--wiring att --att-controller px4" in err   # position loop 만 시험하라는 안내


# ---------------------------------------------------------------- SITL ROS domain / 같은 PC 의 RHUKF simulator (연구실 Isaac 시뮬레이터) queue
from ros2_pegasus_isaac import host_guard  # noqa: E402
from common.params import load_profile  # noqa: E402

RHUKF = os.path.expanduser("~/projects/Issacsim-rhukf")


def _p(pid, comm, cmd, cwd="/home/user", domain=0, ppid=1, launch=None):
    return host_guard.Proc(pid=pid, ppid=ppid, comm=comm, cmdline=cmd, cwd=cwd, domain=domain, launch_id=launch)


QUEUE = [_p(10, "bash", "bash results/queue/x/isaac_plan_w150.sh", cwd=RHUKF),
         _p(11, "python3", "python3 -u train.py --config c.yaml", cwd=RHUKF, ppid=10),
         _p(12, "MicroXRCEAgent", "MicroXRCEAgent udp4 -p 8888", cwd=RHUKF, ppid=11),
         _p(13, "px4", "/home/user/PX4-Autopilot/build/px4_sitl_default/bin/px4 -i 0", cwd="/tmp/tmpab", ppid=11)]


def test_sitl_refused_without_or_with_wrong_domain(tmp_path, monkeypatch):
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    args = ["--mode", "sitl", "--profile", profile("sitl_C_local45"), "--out", str(tmp_path / "s")]
    assert entry.main(args) == entry.EXIT_REFUSED                            # 설정 안 됨 = domain 0
    monkeypatch.setenv("ROS_DOMAIN_ID", "5")
    assert entry.main(args) == entry.EXIT_REFUSED                            # != profile ros.domain_id 37
    monkeypatch.setenv("ROS_DOMAIN_ID", "0")
    assert entry.main(["--mode", "sitl", "--profile", profile("sitl_C"), "--out", str(tmp_path / "c")]) \
        == entry.EXIT_REFUSED                                                # sitl_C: ros.domain_id 를 정하기 전에는 null
    cfg = load_profile(profile("sitl_C_local45"))
    assert "not set" in entry.sitl_refuse_reason(cfg, env={}, procs=[])
    assert "differs" in entry.sitl_refuse_reason(cfg, env={"ROS_DOMAIN_ID": "36"}, procs=[])
    assert entry.sitl_refuse_reason(cfg, env={"ROS_DOMAIN_ID": "37"}, procs=[]) is None
    cfg_c = load_profile(profile("sitl_C"))
    assert "null" in entry.sitl_refuse_reason(cfg_c, env={"ROS_DOMAIN_ID": "0"}, procs=[])


def test_sitl_refused_when_queue_shares_the_domain():
    cfg0 = load_profile(profile("sitl_C"), ["ros.domain_id=0"])
    why = entry.sitl_refuse_reason(cfg0, env={"ROS_DOMAIN_ID": "0"}, procs=QUEUE)
    assert why and "pid 11" in why                                           # queue 의 domain 0 -> 거부
    cfg37 = load_profile(profile("sitl_C_local45"))
    assert entry.sitl_refuse_reason(cfg37, env={"ROS_DOMAIN_ID": "37"}, procs=QUEUE) is None   # 다른 domain: 허용
    q37 = QUEUE + [_p(20, "python3", "python3 online_rl_main.py", cwd=RHUKF, domain=37)]
    assert "pid 20" in entry.sitl_refuse_reason(cfg37, env={"ROS_DOMAIN_ID": "37"}, procs=q37)
    # domain 37 에 있는 자체 launcher session (UAVCTL_LAUNCH_ID) 은 marker 가 아니다
    ours = QUEUE + [_p(30, "python3", f"/home/user/isaacsim/kit/python/bin/python3 run_sim.py", cwd=RHUKF,
                       domain=37, launch="20261111_120000")]
    assert entry.sitl_refuse_reason(cfg37, env={"ROS_DOMAIN_ID": "37"}, procs=ours) is None


def test_host_guard_markers():
    rhukf, pat = host_guard.load_guard_cfg(entry.SITL_ENV_YAML)
    me = 999
    procs = QUEUE + [
        _p(40, "tail", "tail -F results/queue/x/sim.log", cwd=RHUKF),       # log viewer: runner 가 아니다
        _p(41, "bash", "bash", cwd=RHUKF),                                              # interactive shell
        _p(42, "vim", "vim run_sim.py", cwd=RHUKF),
        _p(43, "python3", "/opt/isaacsim/kit/python/bin/python3 isaac_pegasus_q250.py", cwd="/home/user/ref"),
        _p(44, "px4", "px4 -i 0", cwd="/home/user/px4_run_q250", ppid=43),             # reference stack: RHUKF 가 아니다
        _p(me, "python3", "python3 -m ros2_pegasus_isaac.host_guard", cwd=RHUKF, ppid=45),
        _p(45, "bash", "bash ros2_pegasus_isaac/isaac_launch.sh --check", cwd=RHUKF),   # 자기 상위 process
        _p(50, "bash", f"bash {RHUKF}/results/queue/w/run_cl.sh"),
    ]
    m = {p.pid for p in host_guard.queue_markers(procs, rhukf, pat, self_pid=me)}
    assert m == {10, 11, 12, 13, 50}
    assert host_guard.domain_clash(host_guard.queue_markers(procs, rhukf, pat, self_pid=me), 37) == []
    unknown = [_p(60, "python3", "python3 train.py", cwd=RHUKF, domain=None)]
    assert host_guard.domain_clash(host_guard.queue_markers(unknown, rhukf, pat, self_pid=me), 37)   # 모르면 거부 (fail closed)


def test_host_guard_ignore_needs_pid_and_start_time():
    """guard.ignore (확인된 잔여 helper process) 는 pid 와 start time 이 모두 맞을 때만 건너뛰는지 확인한다."""
    import dataclasses
    rhukf, pat = host_guard.load_guard_cfg(entry.SITL_ENV_YAML)
    helper = dataclasses.replace(_p(70, "bash", "bash push29_1121/wp_rearm.sh", cwd=RHUKF + "/results/queue"), start=555)
    child = dataclasses.replace(_p(71, "sleep", "sleep 60", cwd=RHUKF, ppid=70), start=900)
    started = dataclasses.replace(_p(72, "bash", "bash push28_1119/wp_guard.sh", cwd=RHUKF, ppid=70), start=901)
    mk = lambda procs, ig: {p.pid for p in host_guard.queue_markers(procs, rhukf, pat, self_pid=999, ignore=ig)}
    assert mk([helper, child], ()) == {70, 71}
    assert mk([helper, child], [(70, 555)]) == set()                  # helper 와 그 sleep
    assert mk([helper, child], [(70, 556)]) == {70, 71}               # pid 가 같아도 start time 이 다르면 다른 process
    assert mk([helper, child, started], [(70, 555)]) == {72}          # helper 가 띄운 것은 다시 marker
    assert mk(QUEUE, [(70, 555)]) == mk(QUEUE, ())                    # 실제 queue 는 그대로
    for x in host_guard.load_ignore(entry.SITL_ENV_YAML):             # yaml 항목 형식 검사
        assert isinstance(x, str) or (x[0] > 1 and x[1] > 0)
    # 멈춰 둔 queue driver (park 목록) 는 그 아래가 모두 sleep 일 때만 건너뛴다
    drv = _p(80, "bash", "bash results/queue/push28_1119/push28_local_v5.sh", cwd=RHUKF)
    nap = _p(81, "sleep", "sleep 60", cwd=RHUKF, ppid=80)
    run = _p(82, "bash", "bash scripts/isaac_run.sh cell", cwd=RHUKF, ppid=80)
    park = ["push28_1119/push28_local_v5.sh"]
    assert mk([drv, nap], ()) == {80, 81}
    assert mk([drv, nap], park) == set()
    assert mk([drv, nap, run], park) == {80, 81, 82}                   # run 을 시작하면 다시 queue
    assert mk([_p(83, "bash", "bash other_queue.sh", cwd=RHUKF)], park) == {83}


# ---------------------------------------------------------------- field hard cap
def test_field_caps():
    from common.params import load_yaml
    caps = load_yaml(entry.FIELD_CAPS_YAML)
    ok = load_profile(profile("field_A"))
    assert entry.field_cap_violations(ok, caps) == []
    for sets, needle in ((["node.safety.max_radius=20"], "max_radius"), (["position.limits.tilt_max_deg=45"], "tilt"),
                         (["position.limits.acc_max=8"], "acc_max"), (["node.safety.max_alt_dev=15"], "max_alt_dev"),
                         (["node.safety.max_descent_below_start=null"], "max_descent"),
                         (["attack.enabled=true", "attack.w_max=3.0"], "attack.w_max"),
                         (["attitude.limits.tau_body_max=[0.35,0.35,0.0148]"], "tau_body_max")):
        bad = entry.field_cap_violations(load_profile(profile("field_A"), sets), caps)
        assert bad and needle in " ".join(bad), (sets, bad)
    assert entry.field_cap_violations(load_profile(profile("field_A"), ["attack.enabled=true"]), caps) == []


def test_field_over_cap_refused_before_ros(tmp_path):
    rc = entry.main(["--mode", "field", "--profile", profile("field_A"), "--set", "node.safety.max_radius=20",
                     "--out", str(tmp_path / "f")])
    assert rc == entry.EXIT_REFUSED


# ---------------------------------------------------------------- 명확한 거부
def test_gains_errors_are_clean_refusals(tmp_path, monkeypatch):
    import controllers.base as cb

    def boom(cfg, veh=None):
        raise ValueError("gains were designed for dt=0.02 but the loop runs at dt=0.01")

    monkeypatch.setattr(cb, "make_controllers", boom)
    assert entry.main(["--mode", "numpy", "--profile", profile("numpy_default"), "--pos-hz", "100",
                       "--out", str(tmp_path / "g")]) == entry.EXIT_REFUSED


def test_gains_file_template_per_rate(tmp_path):
    from controllers.models import gains_file, load_gains, save_gains
    tpl = load_profile(profile("numpy_default"))["position"]["lqr"]["gains_file"]
    p50, p100 = gains_file(tpl, 0.02), gains_file(tpl, 0.01)
    assert p50 != p100 and p50.endswith("position_lqr_50hz.npz") and os.path.isabs(p50)
    q = gains_file(str(tmp_path / "pos_{hz}hz.npz"), 0.01)
    save_gains(q, {"dt": 0.01}, K=np.ones((3, 6)))
    assert load_gains(q, dt_expected=0.01)["K"].shape == (3, 6)
    with pytest.raises(FileNotFoundError):
        load_gains(gains_file(str(tmp_path / "pos_{hz}hz.npz"), 0.02), dt_expected=0.02)


def test_wiring_D_needs_rotor_geometry(tmp_path):
    assert entry.main(["--mode", "numpy", "--profile", profile("numpy_real"), "--wiring", "D", "--duration", "1",
                       "--out", str(tmp_path / "d")]) == entry.EXIT_REFUSED


def test_no_ros_in_tests(tmp_path, monkeypatch):
    """완전히 유효한 SITL 명령이라도 pytest 아래에서는 rclpy import 에 닿지 않는지 확인한다 (UAVCTL_NO_ROS)."""
    monkeypatch.setenv("ROS_DOMAIN_ID", "37")
    monkeypatch.setattr(entry, "sitl_refuse_reason", lambda cfg, env=None, procs=None: None)
    assert entry.main(["--mode", "sitl", "--profile", profile("sitl_C_local45"), "--out", str(tmp_path / "n")]) \
        == entry.EXIT_REFUSED
    import sys
    assert "rclpy" not in sys.modules
