#!/usr/bin/env bash
# px4_msgs 를 v1.16.2 로 전용 workspace ~/uav_lqr_ws 에 (다시) 빌드한다. 지상 노트북과 모든 Jetson 에서 돌린다.
# 실기 firmware (PX4 v1.16.2)와 메시지 정의를 맞추기 위해서다. 동봉한 source third_party/px4_msgs 를 쓰므로 인터넷이
# 필요 없다. workspace 를 따로 두므로 기계에 원래 있던 ~/colcon_ws / ~/ros2_ws 는 건드리지 않는다.
# 되돌리기: rm -rf ~/uav_lqr_ws. 다른 폴더를 쓰려면 COLCON_WS=... 를 준다.
#   scripts/field/setup_px4_msgs.sh            # 필요하면 복사 + colcon build + MESSAGE_VERSION 확인
#   scripts/field/setup_px4_msgs.sh --no-build # source 만 제자리에 둔다 (tests)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WS="${COLCON_WS:-$HOME/uav_lqr_ws}"
SRC="$ROOT/third_party/px4_msgs"
BUILD=1; [ "${1:-}" = "--no-build" ] && BUILD=0
say() { echo "[setup_px4_msgs] $*"; }
[ -f "$SRC/package.xml" ] || { say "bundled source missing: $SRC (unzip the bundle again)"; exit 2; }
mkdir -p "$WS/src"
DST="$WS/src/px4_msgs"
if [ -e "$DST" ]; then
  if [ -f "$DST/VERSION_BUNDLED" ] && cmp -s "$DST/VERSION_BUNDLED" "$SRC/VERSION_BUNDLED"; then
    say "$DST is already the bundled v1.16.2"
  elif [ -d "$DST/.git" ] && [ "$(cd "$DST" && git describe --tags 2>/dev/null)" = "v1.16.2" ]; then
    say "$DST is a git checkout of v1.16.2 (kept)"
  else
    OLD="$WS/px4_msgs_old_$(date +%m%d%H%M%S)"          # OUTSIDE src/: colcon must not see two px4_msgs
    mv "$DST" "$OLD"
    say "kept the old one as $OLD"
  fi
fi
if [ ! -e "$DST" ]; then
  cp -r "$SRC" "$DST"
  say "copied the bundled v1.16.2 to $DST"
fi
[ "$BUILD" = 1 ] || exit 0
set +u
source /opt/ros/humble/setup.bash
set -u
cd "$WS"
colcon build --packages-select px4_msgs
set +u
source "$WS/install/setup.bash"
set -u
if ros2 interface show px4_msgs/msg/VehicleStatus | grep -q "MESSAGE_VERSION = 1"; then
  say "OK: px4_msgs = PX4 v1.16 definitions (source $WS/install/setup.bash in new shells)"
else
  say "CHECK FAILED: VehicleStatus has no MESSAGE_VERSION = 1"; exit 1
fi
