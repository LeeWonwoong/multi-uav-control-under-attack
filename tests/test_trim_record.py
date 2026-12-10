"""ros2_pegasus_isaac/trim_record.py: 실기 trim 기록을 시뮬레이션 기체의 외란으로 재생하는 부분을 확인한다."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ros2_pegasus_isaac"))
import trim_record  # noqa: E402


def _write(path, ours=None):
    t = np.arange(0.0, 20.0, 0.02)
    roll, pitch = 3.0 + 2.0 * np.sin(0.5 * t), -6.0 + 1.0 * np.cos(0.3 * t)
    ours = np.zeros(len(t)) if ours is None else ours(t)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# wiring A\n# t_fc_s,t_rel_log_s,ours,roll_trim_norm,roll_trim_rads2,pitch_trim_norm,pitch_trim_rads2\n")
        for k in range(len(t)):
            fh.write(f"{100.0 + t[k]:.6f},{t[k]:.6f},{ours[k]:.6f},{roll[k] / 540.0:.6f},{roll[k]:.6f},{pitch[k] / 412.0:.6f},{pitch[k]:.6f}\n")
    return t, roll, pitch


def test_disturbance_is_minus_trim_in_flu_and_mean_is_removed(tmp_path):
    p = str(tmp_path / "trim.csv")
    t, roll, pitch = _write(p)
    r = trim_record.load(p)
    assert r["t"][0] == 0.0 and abs(r["t"][-1] - t[-1]) < 1e-6
    np.testing.assert_allclose(r["mean_trim"], [roll.mean(), pitch.mean()], atol=1e-5)
    np.testing.assert_allclose(r["acc"].mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(r["acc"][:, 0], -(roll - roll.mean()), atol=2e-6)       # roll: d = -trim
    np.testing.assert_allclose(r["acc"][:, 1], pitch - pitch.mean(), atol=2e-6)        # pitch: FRD -> FLU 변환에서 부호가 다시 뒤집힌다
    assert np.all(r["acc"][:, 2] == 0.0)
    k = trim_record.load(p, mean="keep")
    np.testing.assert_allclose(k["acc"][:, 0], -roll, atol=2e-6)
    with pytest.raises(ValueError):
        trim_record.load(p, mean="half")


def test_only_the_longest_px4_stretch_is_played_and_it_wraps(tmp_path):
    p = str(tmp_path / "trim.csv")
    _write(p, ours=lambda t: ((t > 5.0) & (t < 8.0)).astype(float))      # PX4 0-5 s, 자체 제어기 5-8 s, PX4 8-20 s
    r = trim_record.load(p)
    assert abs(r["t"][-1] - 11.98) < 0.05                                 # 자체 제어기 구간 뒤의 12 s 구간
    a = trim_record.sample(r, 3.0)
    np.testing.assert_allclose(trim_record.sample(r, 3.0 + r["t"][-1]), a, atol=1e-9)
    np.testing.assert_allclose(trim_record.sample(r, 3.0, scale=0.5), 0.5 * a, atol=1e-12)
    s = trim_record.stats(r, 0.0, 11.9)
    assert s["win_max"][0] <= 4.0 + 1e-6 and s["win_median"][0] > 0.5


def test_a_record_without_px4_rows_is_refused(tmp_path):
    p = str(tmp_path / "trim.csv")
    _write(p, ours=lambda t: np.ones(len(t)))
    with pytest.raises(ValueError):
        trim_record.load(p)
