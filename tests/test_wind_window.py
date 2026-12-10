"""plant/wind.py: t0 / t1 창을 주면 t0 <= t < t1 에서만 wind force 가 켜지는지 확인한다."""
import numpy as np

from plant.wind import OUWind


def test_wind_window_on_off():
    w = OUWind({"enable": True, "mean_ned": [0.0, 5.0, 0.0], "sigma": [0.0, 0.0, 0.0], "tau": 2.0, "c_drag": 0.0314,
                "t0": 25.0, "t1": 35.0})
    f = {t: w.force_ned(t, 0.001, np.zeros(3)) for t in (0.0, 24.999, 25.0, 30.0, 34.999, 35.0, 50.0)}
    for t in (0.0, 24.999, 35.0, 50.0):
        assert np.allclose(f[t], 0.0)
    for t in (25.0, 30.0, 34.999):
        assert np.allclose(f[t], [0.0, 0.0314 * 25.0, 0.0])            # c |W| W = 0.785 N, east 방향


def test_wind_without_window_is_always_on():
    w = OUWind({"enable": True, "mean_ned": [5.0, 0.0, 0.0], "c_drag": 0.0314})
    assert np.allclose(w.force_ned(0.0, 0.001, np.zeros(3)), [0.785, 0.0, 0.0])
    assert np.allclose(w.force_ned(1e4, 0.001, np.zeros(3)), [0.785, 0.0, 0.0])
