"""core package 는 numpy/pyyaml 만 쓰고, ROS 코드는 rclpy/px4_msgs 를 지연 import 하는지 새 interpreter 에서 확인한다."""
import os
import subprocess
import sys

from tests.conftest import ROOT

CODE = r"""
import sys
import common.frames, common.params, common.types, common.logging
import reference, guidance.inversion, guidance.cmd_filter, guidance.attitude_ref, guidance.mixer, guidance.actuation
import attack, controllers, controllers.base, controllers.baseline_pd, controllers.models, controllers.design
import controllers.position_lqr, controllers.position_lqi, controllers.position_hinf, controllers.attitude_lqr
import controllers.attitude_lqi, controllers.attitude_sdre, controllers.containment, sim.multi_runner
import plant, sim.runner, sim.metrics, flight.pipeline, flight.procedure, flight.pilot, flight.safety
import ros2_pegasus_isaac.frames_ros, ros2_pegasus_isaac.px4_io, ros2_pegasus_isaac.node_core, ros2_pegasus_isaac.node
import ros2_pegasus_isaac.gt_monitor
import main
bad = [m for m in ("rclpy", "px4_msgs", "scipy", "matplotlib", "torch", "geometry_msgs") if m in sys.modules]
print("BAD" if bad else "OK", bad)
"""


def test_no_ros_or_scipy_at_import():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("OK"), r.stdout
