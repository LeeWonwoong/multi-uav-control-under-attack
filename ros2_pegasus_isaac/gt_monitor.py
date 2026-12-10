"""isaac45_local 스택용 ground truth 기록기(선택). /gt/odometry (nav_msgs/Odometry, ENU/FLU, sim time 50 Hz,
RHUKF simulator 의 run_sim.py 가 낸다) 를 NED/FRD npz 로 저장한다. 평가 전용이며 제어 경로에는 들어가지 않는다.
실제 스택에서는 아직 돌려 보지 않은 코드다.

    python3 -m ros2_pegasus_isaac.gt_monitor --out results/gt_<ts>.npz [--reliable]
run_sim 은 SIMCLOCK_UKF=1 이면 RELIABLE depth 50 으로 publish 한다. 여기 기본값은 BEST_EFFORT.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .frames_ros import gt_to_state


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--topic", default="/gt/odometry")
    ap.add_argument("--reliable", action="store_true")
    a = ap.parse_args(argv)
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy

    rows = []

    class GT(Node):
        def __init__(self):
            super().__init__("uav_lqr_hinf_gt_monitor")
            q = QoSProfile(depth=50, reliability=(QoSReliabilityPolicy.RELIABLE if a.reliable
                                                  else QoSReliabilityPolicy.BEST_EFFORT))
            self.create_subscription(Odometry, a.topic, self.cb, q)

        def cb(self, m):
            t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
            o, tw = m.pose.pose, m.twist.twist
            s = gt_to_state([o.position.x, o.position.y, o.position.z],
                            [o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w],
                            [tw.linear.x, tw.linear.y, tw.linear.z], [tw.angular.x, tw.angular.y, tw.angular.z], t)
            rows.append(np.r_[t, s.p, s.v, s.euler, s.omega, s.q])

    rclpy.init()
    n = GT()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        arr = np.array(rows) if rows else np.zeros((0, 17))
        np.savez_compressed(a.out, data=arr, columns=np.array(
            "t,x,y,z,vx,vy,vz,roll,pitch,yaw,p,q,r,qw,qx,qy,qz".split(",")))
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
