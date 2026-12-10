#!/usr/bin/env python3
"""실기에 쓸 기계의 준비 상태를 확인한다. 기체 N 의 Jetson 위에서, 또는 지상 노트북에서 돌린다.

    python3 scripts/field/check_setup.py jetson 1        # Jetson 1 (UAV 1), 2 (UAV 2), 3 (UAV 3)
    python3 scripts/field/check_setup.py laptop          # 지상 노트북 (ground station)

읽기만 한다. 아무것도 설치하지 않고 파일도 바꾸지 않는다. 줄마다 OK / MISSING / WARN 을 내고, MISSING 줄에는 고치는
명령을 같이 출력한다 (전체 절차는 docs/FIELD_SETUP.md). 종료 코드 0 = 준비 완료.
"""
import importlib
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROS_SETUP = "source /opt/ros/humble/setup.bash; if [ -f ~/uav_lqr_ws/install/setup.bash ]; then source ~/uav_lqr_ws/install/setup.bash; elif [ -f ~/colcon_ws/install/setup.bash ]; then source ~/colcon_ws/install/setup.bash; fi"
bad = []


def line(ok, what, fix=None, warn=False):
    tag = "OK     " if ok else ("WARN   " if warn else "MISSING")
    print(f"  [{tag}] {what}")
    if not ok and fix:
        for f in fix.splitlines():
            print(f"            fix: {f}")
    if not ok and not warn:
        bad.append(what)


def sh(cmd, timeout=60):
    try:
        r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return 1, str(e)


def common():
    print("python / repository")
    line(sys.version_info >= (3, 8), f"python {sys.version.split()[0]}")
    want = os.path.expanduser("~/projects/uav_lqr_hinf")
    line(os.path.realpath(ROOT) == os.path.realpath(want), f"repository at {ROOT}",
         f"the commands assume {want}: move it there (or change 'repo' in config/field_hosts.yaml)", warn=True)
    for mod, pip in (("numpy", "numpy"), ("scipy", "scipy"), ("yaml", "pyyaml")):
        try:
            importlib.import_module(mod)
            line(True, f"python module {mod}")
        except Exception:  # noqa: BLE001
            line(False, f"python module {mod}", f"pip install --user {pip}")
    sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "field")]
    try:
        from node_cmd import resolve, run_name
        n = run_name("VS", resolve("VS", "lqi", None, None, 4.0, 2))
        line(True, f"flight list readable (VS lqi -> {n})")
    except Exception as e:  # noqa: BLE001
        line(False, f"flight list / node_cmd ({e})", "the bundle is incomplete: unzip it again")
    print("ROS 2")
    line(os.path.isfile("/opt/ros/humble/setup.bash"), "ROS 2 Humble (/opt/ros/humble)",
         "sudo apt install ros-humble-ros-base   (Ubuntu 22.04; see docs/FIELD_SETUP.md)")
    code, out = sh(f"{ROS_SETUP}; ros2 --help >/dev/null && echo yes")
    line(code == 0 and "yes" in out, "ros2 command works after sourcing", "sudo apt install ros-humble-ros2cli")
    lo = os.environ.get("ROS_LOCALHOST_ONLY", "0")
    line(lo != "1", f"ROS_LOCALHOST_ONLY={lo} (must not be 1: the vehicles and the laptop talk over the network)",
         "remove 'export ROS_LOCALHOST_ONLY=1' from ~/.bashrc")


def px4_msgs():
    code, out = sh(f"{ROS_SETUP}; ros2 interface show px4_msgs/msg/VehicleStatus 2>&1 | grep MESSAGE_VERSION")
    line(code == 0 and "MESSAGE_VERSION = 1" in out, "px4_msgs = PX4 v1.16.2 definitions (~/uav_lqr_ws)",
         "scripts/field/setup_px4_msgs.sh   (bundled v1.16.2 source into ~/uav_lqr_ws; ~/colcon_ws is not touched)")


def jetson(n):
    print(f"Jetson of vehicle {n}  (PX4 ROS_DOMAIN_ID {10 + n}, swarm ROS_DOMAIN_ID 20)")
    osr = {}
    if os.path.isfile("/etc/os-release"):
        for ln in open("/etc/os-release", encoding="utf-8"):
            k, _, v = ln.strip().partition("=")
            osr[k] = v.strip('"')
    l4t = open("/etc/nv_tegra_release", encoding="utf-8").readline().strip()[:40] if os.path.isfile("/etc/nv_tegra_release") else "-"
    line(osr.get("VERSION_ID") == "22.04", f"Ubuntu {osr.get('VERSION_ID', '?')} (L4T {l4t})",
         "ROS 2 Humble apt packages need Ubuntu 22.04 (JetPack 6). Upgrade to JetPack 6 "
         "(or use a Humble docker image)")
    px4_msgs()
    line(shutil.which("MicroXRCEAgent") is not None, "MicroXRCEAgent",
         "git clone -b v2.4.3 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git && cd Micro-XRCE-DDS-Agent && "
         "mkdir build && cd build && cmake .. && make -j4 && sudo make install && sudo ldconfig /usr/local/lib/")
    line(shutil.which("tmux") is not None, "tmux", "sudo apt install tmux")
    try:
        import osqp  # noqa: F401
        line(True, "osqp (game MPC)")
    except Exception:  # noqa: BLE001
        line(False, "osqp (game MPC)", "pip install --user osqp")
    dev = os.environ.get("UAV_SERIAL", "/dev/ttyUSB0")
    line(os.path.exists(dev), f"serial line to the FC {dev} (uav_up.sh: UAV_SERIAL, UAV_BAUD 921600)",
         "plug the FC's TELEM cable; another device: export UAV_SERIAL=/dev/ttyTHS1 (for example) before uav_up.sh")
    if os.path.exists(dev):
        line(os.access(dev, os.R_OK | os.W_OK), f"permission on {dev}", f"sudo usermod -aG dialout $USER   (log out / in)")
    flag = os.path.expanduser("~/.uav_field_c_ok")
    line(os.path.exists(flag), "bench flag ~/.uav_field_c_ok (attitude / rate loop >= 100 Hz on this Jetson)",
         "after the props-off bench (docs/FIELD_SETUP.md step 5): touch ~/.uav_field_c_ok", warn=True)


def laptop():
    print("laptop (ground station)")
    px4_msgs()                                    # 지상 노트북도 같은 v1.16.2 메시지 정의를 쓴다
    for mod in ("matplotlib", "pymavlink"):       # pymavlink: scripts/field/fc_params.py (USB 로 FC 파라미터 설정)
        try:
            importlib.import_module(mod)
            line(True, f"python module {mod}")
        except Exception:  # noqa: BLE001
            line(False, f"python module {mod}", f"pip install --user {mod}")
    qgc = shutil.which("QGroundControl") or shutil.which("QGroundControl.AppImage") or \
        next((p for p in (os.path.expanduser("~/QGroundControl.AppImage"),
                          os.path.expanduser("~/Downloads/QGroundControl.AppImage")) if os.path.exists(p)), None)
    line(qgc is not None, f"QGroundControl ({qgc or 'not found'}: firmware flashing, calibrations)",
         "download QGroundControl.AppImage (docs.qgroundcontrol.com), chmod +x, run it as your user", warn=True)
    import yaml
    hosts = yaml.safe_load(open(os.path.join(ROOT, "config", "field_hosts.yaml"), encoding="utf-8"))
    for k in ("uav1", "uav2", "uav3"):
        h = str(hosts.get(k, ""))
        filled = "<" not in h and "@" in h
        line(filled, f"config/field_hosts.yaml {k}: {h}", f"write '{k}: \"<user>@<address>\"' (the Jetson on the hotspot)")
        if filled:
            code, _ = sh(f"ssh -o BatchMode=yes -o ConnectTimeout=4 {h} true", timeout=15)
            line(code == 0, f"ssh {h} without a password",
                 f"ssh-keygen -t ed25519 (once, empty passphrase)\nssh-copy-id {h}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("jetson", "laptop") or (sys.argv[1] == "jetson" and len(sys.argv) < 3):
        print(__doc__)
        return 2
    common()
    if sys.argv[1] == "jetson":
        jetson(int(sys.argv[2]))
    else:
        laptop()
    print("READY" if not bad else f"NOT READY: {len(bad)} missing -> fix the lines above, run this again")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
