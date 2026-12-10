"""Isaac SITL launcher 용 Pegasus raw 센서. config/sensor_noise.yaml 의 noise profile 을 입힌다.

SITL 에서 제어기는 PX4 EKF2 출력(/fmu/out)을 읽는다. EKF2 가 융합하는 Pegasus 센서는 기본값이 거의 ground truth 다
(Pegasus v4.5.1 측정값: GPS position 오차 ~3 mm, GPS velocity 오차 0, gyro sd 0.0054 rad/s).
이 모듈은 그 센서를 잡음을 고를 수 있는 센서로 바꿔서, EKF2 가 실기 Q250 과 비슷한 GPS / IMU 를 융합하게 한다.
Isaac launcher 에서 Multirotor(...) 전에:

    import sys; sys.path.insert(0, "/path/to/repo")
    from ros2_pegasus_isaac.pegasus_sensors import make_sensors
    config.sensors = make_sensors("real")   # 기본은 측정값 x0.5 (Isaac 에는 range / flow 센서가 없다).
                                            # scale=1.0 이면 측정 수준. off | pegasus | real

  off     : 잡음 없는 raw 센서 (Pegasus 주기 유지)               -> EKF2 출력 ~ ground truth
  pegasus : Pegasus 기본 센서 그대로                              -> 기본 SITL
  real    : 실기 Q250 (config/sensor_noise.yaml 'real.sitl'; GNSS 8 Hz, IMU density, 느린 GNSS drift)

구성: 잡음 계산(GaussMarkov, GpsNoise)과 profile 읽기는 numpy 만 쓰므로 Isaac 없이 시험한다(tests/test_sensor_noise.py).
Pegasus subclass 는 make_sensors() 안에서 정의한다(lazy import). subclass 는 자체 잡음을 끈 기본 update() 를 부르고 그 위에
잡음을 더한다. barometer 만 예외로, 기본 1 Pa 잡음이 하드코딩되어 있어 여기서 식을 다시 계산한다.
Pegasus v4.5.1 기준으로 작성했고 5.1 은 확인하지 않았다. make_sensors() 가 센서 출력 key 를 확인해 다르면 예외를 낸다.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

R_EARTH = 6378137.0          # m, WGS-84 적도 반지름 (작은 offset 의 lat/lon 변환용)
GPS_KEYS = ("latitude", "longitude", "altitude", "velocity_north", "velocity_east", "velocity_down", "speed")
IMU_KEYS = ("angular_velocity", "linear_acceleration")


def sitl_profile(name: str, scale: float = 1.0, path: str | None = None) -> dict:
    """profile 의 'sitl' 부분 (scale 적용). common.params 는 늦게 import 해서 이 파일을 가볍게 둔다."""
    from common.params import sensor_noise_profile
    return sensor_noise_profile(name, "sitl", scale, path)


class GaussMarkov:
    """벡터 1차 Gauss-Markov 과정. 정확한 이산화이며 처음부터 정상(stationary) 분포에서 시작한다:
    n_{k+1} = phi n_k + sigma sqrt(1 - phi^2) w_k,  phi = exp(-dt / tau)."""

    def __init__(self, sigma, tau, rng):
        self.sigma = np.asarray(sigma, dtype=float)
        self.tau = np.asarray(tau, dtype=float)
        if self.sigma.shape != self.tau.shape or np.any(self.tau[self.sigma > 0.0] <= 0.0):
            raise ValueError("GaussMarkov: sigma and tau must have the same shape and tau > 0 where sigma > 0")
        self.tau = np.where(self.tau > 0.0, self.tau, 1.0)
        self.rng = rng
        self.n = self.sigma * rng.standard_normal(self.sigma.shape)

    def step(self, dt: float) -> np.ndarray:
        phi = np.exp(-max(float(dt), 0.0) / self.tau)
        self.n = phi * self.n + self.sigma * np.sqrt(1.0 - phi * phi) * self.rng.standard_normal(self.sigma.shape)
        return self.n


class GpsNoise:
    """NED GNSS 오차: position = white + 빠른 Gauss-Markov wander + 느린 drift, velocity = white + 느린 Gauss-Markov
    (느린 성분은 EKF2 의 평균에도 남는다)."""

    def __init__(self, p: dict, rng):
        self.rng = rng
        self.pos_white = np.asarray(p["pos_white_sigma"], dtype=float)
        self.vel_white = np.asarray(p["vel_white_sigma"], dtype=float)
        self.wander = GaussMarkov(p["pos_gm_sigma"], p["pos_gm_tau"], rng)
        self.drift = GaussMarkov(p["drift_sigma"], p["drift_tau"], rng)
        self.vel_gm = GaussMarkov(p.get("vel_gm_sigma", [0.0, 0.0, 0.0]), p.get("vel_gm_tau", [1.0, 1.0, 1.0]), rng)

    def step(self, dt: float):
        """앞 sample 뒤 dt 초에 오는 GNSS sample 하나의 (dpos_ned (3,) m, dvel_ned (3,) m/s)."""
        dp = self.pos_white * self.rng.standard_normal(3) + self.wander.step(dt) + self.drift.step(dt)
        dv = self.vel_white * self.rng.standard_normal(3) + self.vel_gm.step(dt)
        return dp, dv


def add_gps_error(out: dict, dpos_ned, dvel_ned) -> dict:
    """Pegasus GPS 출력 dict (latitude/longitude 는 degree, altitude 는 위쪽 +, velocity 는 NED) 에 NED 오차를 더한다."""
    o = dict(out)
    lat = float(o["latitude"])
    o["latitude"] = lat + math.degrees(dpos_ned[0] / R_EARTH)
    o["longitude"] = float(o["longitude"]) + math.degrees(dpos_ned[1] / (R_EARTH * math.cos(math.radians(lat))))
    o["altitude"] = float(o["altitude"]) - float(dpos_ned[2])
    o["velocity_north"] = float(o["velocity_north"]) + float(dvel_ned[0])
    o["velocity_east"] = float(o["velocity_east"]) + float(dvel_ned[1])
    o["velocity_down"] = float(o["velocity_down"]) + float(dvel_ned[2])
    o["speed"] = math.hypot(o["velocity_north"], o["velocity_east"])
    return o


def make_sensors(profile: str = "real", scale: float | None = None, path: str | None = None, seed: int | None = None):
    """MultirotorConfig.sensors 용 [Barometer, IMU, Magnetometer, GPS]. Isaac 안에서 실행한다 (pegasus.simulator 필요)."""
    from pegasus.simulator.logic.sensors import GPS, IMU, Barometer, Magnetometer, Sensor
    from pegasus.simulator.logic.sensors.geo_mag_utils import GRAVITY_VECTOR

    if profile == "pegasus":
        return [Barometer(), IMU(), Magnetometer(), GPS()]       # = MultirotorConfig 기본값
    if scale is None:                                          # profile 기본 배율 ('real' 은 0.5)
        from common.params import sensor_noise_default_scale
        scale = sensor_noise_default_scale(profile, path)
    p = sitl_profile(profile, scale, path)
    rng = np.random.default_rng(seed)
    pi, pg, pb, pm = p["imu"], p["gps"], p["baro"], p["mag"]

    class NoisyIMU(IMU):
        """기본 IMU 의 white noise 를 끄고(bias 는 profile 대로 유지) FRD 축별 white noise 를 더한다."""

        def __init__(self):
            super().__init__({"update_rate": float(pi["rate_hz"]),
                              "gyroscope": {"noise_density": 0.0, "random_walk": float(pi["gyro_random_walk"]),
                                            "turn_on_bias_sigma": float(pi["gyro_turn_on_bias_sigma"])},
                              "accelerometer": {"noise_density": 0.0, "random_walk": float(pi["accel_random_walk"]),
                                                "turn_on_bias_sigma": float(pi["accel_turn_on_bias_sigma"])}})
            self._gd = np.asarray(pi["gyro_density"], dtype=float)
            self._ad = np.asarray(pi["accel_density"], dtype=float)
            self._acc_t = 0.0

        def update(self, state, dt):
            self._acc_t += dt
            out = super().update(state, dt)          # 주기 처리는 기본 구현 (Sensor.update_at_rate)
            if out is None:
                return None
            h, self._acc_t = max(self._acc_t, 1e-6), 0.0
            o = dict(out)
            o["angular_velocity"] = np.asarray(o["angular_velocity"], float) + self._gd / math.sqrt(h) * rng.standard_normal(3)
            o["linear_acceleration"] = (np.asarray(o["linear_acceleration"], float)
                                        + self._ad / math.sqrt(h) * rng.standard_normal(3))
            self._state = o
            return o

    class NoisyGPS(GPS):
        """기본 GPS 의 잡음을 끄고 GpsNoise (white + wander + drift, velocity white) 를 더한다.
        지연 delay_s 는 선택이며, 쓰면 PX4 EKF2_GPS_DELAY 도 같게 맞춘다."""

        def __init__(self):
            super().__init__({"update_rate": float(pg["rate_hz"]), "gps_xy_random_walk": 0.0,
                              "gps_z_random_walk": 0.0, "gps_xy_noise_density": 0.0, "gps_z_noise_density": 0.0,
                              "gps_vxy_noise_density": 0.0, "gps_vz_noise_density": 0.0,
                              "eph": float(pg["eph"]), "epv": float(pg["epv"])})
            self._noise = GpsNoise(pg, rng)
            self._delay = float(pg["delay_s"])
            self._buf = deque()
            self._t = 0.0
            self._acc_t = 0.0

        def update(self, state, dt):
            self._acc_t += dt
            self._t += dt
            out = super().update(state, dt)
            if out is None:
                return None
            h, self._acc_t = self._acc_t, 0.0
            o = add_gps_error(out, *self._noise.step(h))
            if self._delay <= 0.0:
                self._state = o
                return o
            self._buf.append((self._t, o))
            ready = None
            while self._buf and self._buf[0][0] <= self._t - self._delay + 1e-9:
                ready = self._buf.popleft()[1]
            if ready is not None:
                self._state = ready
            return ready

    class NoisyBarometer(Barometer):
        """기본 barometer 물리식에 잡음 sd 만 설정값으로 바꾼 것 (기본은 ~1 Pa 하드코딩)."""

        def __init__(self):
            super().__init__({"update_rate": 250.0})
            self._noise_pa = float(pb["noise_pa"])

        @Sensor.update_at_rate
        def update(self, state, dt):
            if self._z_start is None:
                self._z_start = state.position[2]
            alt_amsl = self._origin_alt + (state.position[2] - self._z_start)
            temp = self._TEMPERATURE_MSL - self._LAPSE_RATE * alt_amsl
            pressure = self._PRESSURE_MSL / np.power(self._TEMPERATURE_MSL / temp, 5.2561)
            noise = self._noise_pa * rng.standard_normal()
            rho = self._AIR_DENSITY_MSL / np.power(self._TEMPERATURE_MSL / temp, 4.256)
            self._state = {"absolute_pressure": (pressure + noise) * 0.01,                    # hPa
                           "pressure_altitude": alt_amsl - noise / (np.linalg.norm(GRAVITY_VECTOR) * rho),
                           "temperature": temp + self._ABSOLUTE_ZERO_C}
            return self._state

    sensors = [NoisyBarometer(),
               NoisyIMU(),
               Magnetometer({"noise_density": float(pm["noise_density"]), "random_walk": float(pm["random_walk"]),
                             "bias_correlation_time": float(pm["bias_correlation_time"])}),
               NoisyGPS()]
    _check_keys(GPS(), IMU())
    return sensors


def _check_keys(gps, imu):
    """설치된 Pegasus 의 센서 dict 가 다르면(예: 다른 5.x) 바로 예외를 낸다."""
    miss = [k for k in GPS_KEYS if k not in gps.state] + [k for k in IMU_KEYS if k not in imu.state]
    if miss:
        raise RuntimeError(f"pegasus_sensors: this Pegasus version's sensor output lacks {miss}; "
                           "check ros2_pegasus_isaac/pegasus_sensors.py against its sensors/*.py")
