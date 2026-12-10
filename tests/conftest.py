import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PROFILE_DIR = os.path.join(ROOT, "config", "profiles")
# 시험이 ROS node 를 띄우지 않게 한다. 이 값이 있으면 main.py 는 rclpy import 직전에 sitl/field 를 거부한다
os.environ["UAVCTL_NO_ROS"] = "1"


def pytest_configure(config):
    """시험 산출물(tmp_path)을 프로젝트 안 임시 폴더에 두고 실행마다 비운다."""
    if not config.option.basetemp:
        os.makedirs(os.path.join(ROOT, ".work"), exist_ok=True)
        config.option.basetemp = os.path.join(ROOT, ".work", "pytest_tmp")


@pytest.fixture
def root():
    return ROOT


def profile(name: str) -> str:
    return os.path.join(PROFILE_DIR, f"{name}.yaml")
