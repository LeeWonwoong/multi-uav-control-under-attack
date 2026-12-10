"""ENU/FLU (Isaac / Pegasus ground truth) <-> NED/FRD (PX4, 프로젝트 내부 좌표) 변환. numpy 만 쓰고 ROS 는 import 하지 않는다.

/gt/odometry (RHUKF simulator 의 run_sim.py 가 낸다): position, twist.linear 는 world ENU, orientation [x,y,z,w] 는
FLU body -> ENU world, twist.angular 는 FLU body. 변환식:
    R_NED_FRD = T_i R_ENU_FLU T_b^T,  T_i = [[0,1,0],[1,0,0],[0,0,-1]] (ENU->NED),  T_b = diag(1,-1,-1) (FLU->FRD)
"""
from __future__ import annotations

import numpy as np

from common.frames import R_to_quat, quat_to_euler, quat_to_R
from common.types import State

T_I = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
T_B = np.diag([1.0, -1.0, -1.0])


def enu_to_ned(v):
    return T_I @ np.asarray(v, dtype=float)


def ned_to_enu(v):
    return T_I.T @ np.asarray(v, dtype=float)


def flu_to_frd(v):
    return T_B @ np.asarray(v, dtype=float)


def frd_to_flu(v):
    return T_B.T @ np.asarray(v, dtype=float)


def q_xyzw_to_wxyz(q):
    return np.array([q[3], q[0], q[1], q[2]], dtype=float)


def R_enu_flu_to_ned_frd(R_enu_flu):
    return T_I @ np.asarray(R_enu_flu, float) @ T_B.T


def gt_to_state(pos_enu, q_xyzw_enu_flu, vel_enu, omega_flu, t) -> State:
    R = R_enu_flu_to_ned_frd(quat_to_R(q_xyzw_to_wxyz(q_xyzw_enu_flu)))
    q = R_to_quat(R)
    return State(t=float(t), p=enu_to_ned(pos_enu), v=enu_to_ned(vel_enu), euler=quat_to_euler(q),
                 omega=flu_to_frd(omega_flu), q=q, valid=True)


def state_to_gt(st: State):
    """역변환(시험용): State -> (pos_enu, q_xyzw_enu_flu, vel_enu, omega_flu)."""
    R_enu_flu = T_I.T @ quat_to_R(st.q) @ T_B
    q = R_to_quat(R_enu_flu)
    return ned_to_enu(st.p), np.array([q[1], q[2], q[3], q[0]]), ned_to_enu(st.v), frd_to_flu(st.omega)
