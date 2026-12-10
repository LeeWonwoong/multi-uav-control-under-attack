#!/usr/bin/env bash
# 실기용 제어기 펌웨어: ~/PX4-v1162 의 PX4 v1.16.2(upstream v1.16.2 + vehicle_thrust/torque_setpoint 를 publish 하는
# 2 줄 DDS 수정)에 자체 uXRCE-DDS topic 목록 config/px4_firmware/dds_topics_lqr_field.yaml 을 넣어 빌드한다.
# FC 가 Jetson 으로 보내는 topic 목록만 바뀐다. 비행 코드, EKF2, mixer, 파라미터, airframe 은 upstream v1.16.2 그대로다.
# 공격 실험용 allocator 패치(ATK_*)와 rate_limit 패치는 넣지 않는다.
#
#   scripts/build_field_firmware.sh --check     읽기만: 큐, toolchain, tree, topic 목록 (빌드 · 파일 변경 없음)
#   scripts/build_field_firmware.sh [--jobs N]  빌드 (5-10 분). 같은 PC 의 Isaac 실험 큐가 돌면 거부한다.
#
# 단계
#   1. Isaac 실험 큐가 돌면 거부한다(ros2_pegasus_isaac/host_guard.py). 큐가 도는 동안 PX4 빌드를 하지 않는다
#   2. tree: tag 가 정확히 v1.16.2 이고, 추적 파일 변경은 dds_topics.yaml(2 줄 DDS 수정)뿐이어야 한다
#   3. 자체 목록: subscriptions 는 tree 와 같고(publications 만 다르다), 노드가 쓰는 topic 이 모두 있어야 한다
#   4. tree 의 dds_topics.yaml 을 config/px4_firmware/out/ 에 백업하고 자체 목록을 넣는다. 어떻게 끝나든 되돌린다
#   5. 별도 폴더 build/px4_fmu-v6c_lqrfield 에 빌드한다(build/px4_fmu-v6c_default 는 건드리지 않는다)
#   6. 생성된 dds_topics.h 확인: publications 12 개, manual_control_setpoint 있음, sensor_combined 없음
#   7. .px4 를 config/px4_firmware/out/px4_fmu-v6c_v1.16.2_lqr_field.px4 로 복사하고 md5 와 출처 메모를 남긴다
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4="${PX4_TREE:-$HOME/PX4-v1162}"
LIST="$ROOT/config/px4_firmware/dds_topics_lqr_field.yaml"
OUT="$ROOT/config/px4_firmware/out"
REL=src/modules/uxrce_dds_client/dds_topics.yaml
BUILD=build/px4_fmu-v6c_lqrfield
NAME=px4_fmu-v6c_v1.16.2_lqr_field
NPUB=12
CHECK=0
JOBS="$(nproc)"
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK=1 ;;
    --jobs) JOBS="$2"; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown option $1 (--check | --jobs N)"; exit 2 ;;
  esac
  shift
done
say() { echo "[build_field_firmware] $*"; }
die() { echo "[build_field_firmware] REFUSED: $*" >&2; exit 2; }

# 1. Isaac 실험 큐 확인
GUARD=0
G="$(cd "$ROOT" && python3 -m ros2_pegasus_isaac.host_guard 2>&1)" || GUARD=$?
if [ "$GUARD" != 0 ]; then
  echo "$G" | head -8
  [ "$CHECK" = 1 ] && say "queue running: a build would be refused now (check continues)" \
                   || die "RHUKF simulator jobs are running (no PX4 builds then). Run again when it is idle."
else
  say "queue: idle"
fi

# 2. toolchain 과 tree
for t in arm-none-eabi-gcc cmake ninja; do command -v "$t" >/dev/null || die "$t not found"; done
say "toolchain: $(arm-none-eabi-gcc --version | head -1)"
[ "$(git -C "$PX4" --no-optional-locks rev-parse --show-toplevel 2>/dev/null)" = "$PX4" ] \
  || die "no PX4 git checkout at $PX4 (set PX4_TREE=...)"   # ~/PX4-v1162 is a git worktree of ~/PX4-Autopilot
TAG="$(git -C "$PX4" --no-optional-locks describe --tags --exact-match HEAD 2>/dev/null || echo none)"
[ "$TAG" = v1.16.2 ] || die "$PX4 is at '$TAG', not exactly v1.16.2"
CHG="$(git -C "$PX4" --no-optional-locks status --porcelain --untracked-files=no)"
if [ -n "$CHG" ] && [ "$CHG" != " M $REL" ]; then
  die "unexpected tracked changes in $PX4 (only $REL may differ):
$CHG"
fi
cmp -s "$LIST" "$PX4/$REL" && die "$PX4/$REL already IS our list: an earlier run did not restore it.
  Restore the newest $OUT/dds_topics.yaml.tree_backup_* first (it should hold the 2-line DDS edit)."
say "tree: $PX4 at $TAG ($(git -C "$PX4" --no-optional-locks rev-parse --short HEAD)), changes: ${CHG:-none}"

# 3. 자체 topic 목록
python3 - "$LIST" "$PX4/$REL" "$NPUB" <<'EOF'
import sys
import yaml
ours, tree = (yaml.safe_load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
for k in ("subscriptions", "subscriptions_multi"):
    if ours.get(k) != tree.get(k):
        sys.exit(f"[build_field_firmware] REFUSED: '{k}' of our list differ from the tree's (copy them from the tree)")
pubs = [t["topic"] for t in ours["publications"]]
need = ["/fmu/out/" + n for n in ("vehicle_status", "vehicle_local_position", "vehicle_attitude",
                                  "vehicle_angular_velocity", "vehicle_torque_setpoint", "manual_control_setpoint",
                                  "timesync_status")]
miss = [n for n in need if n not in pubs]
if miss or len(pubs) != int(sys.argv[3]) or len(set(pubs)) != len(pubs):
    sys.exit(f"[build_field_firmware] REFUSED: publications {len(pubs)} (want {sys.argv[3]}, unique), missing {miss}")
print(f"[build_field_firmware] our list: {len(pubs)} publications, subscriptions = the tree's")
EOF

if [ "$CHECK" = 1 ]; then
  say "check only: nothing built, nothing changed"
  exit 0
fi

# 4. topic 목록을 바꿔 넣고, 어떻게 끝나든 tree 의 원본을 되돌린다
mkdir -p "$OUT"
BAK="$OUT/dds_topics.yaml.tree_backup_$(date +%m%d_%H%M%S)"
cp "$PX4/$REL" "$BAK"
restore() { cp "$BAK" "$PX4/$REL" && say "restored $PX4/$REL from $BAK"; }
trap restore EXIT
trap 'exit 130' INT TERM
cp "$LIST" "$PX4/$REL"
say "topic list swapped in (backup $BAK)"

# 5. 빌드 (별도 폴더)
cd "$PX4"
nice -n 10 cmake -S . -B "$BUILD" -G Ninja -DCONFIG=px4_fmu-v6c_default
nice -n 10 cmake --build "$BUILD" -j "$JOBS"

# 6. 생성된 header 가 자체 목록인지 확인한다
H="$BUILD/src/modules/uxrce_dds_client/dds_topics.h"
[ -f "$H" ] || die "no $H"
grep -q "send_subscriptions\[$NPUB\]" "$H" || die "$H does not hold $NPUB publications"
grep -q '"/fmu/out/manual_control_setpoint"' "$H" || die "manual_control_setpoint missing in $H"
grep -q '"/fmu/out/sensor_combined"' "$H" && die "sensor_combined is in $H: the stock list was built, not ours"
say "dds_topics.h publications:"
grep -o '"/fmu/out/[a-z_]*"' "$H" | sed 's/^/    /'

# 7. 출력
PX4F="$BUILD/px4_fmu-v6c_default.px4"
[ -f "$PX4F" ] || die "no $PX4F"
cp "$PX4F" "$OUT/$NAME.px4"
(cd "$OUT" && md5sum "$NAME.px4" | tee "$NAME.px4.md5")
{
  echo "built $(date '+%F %T') by scripts/build_field_firmware.sh"
  echo "tree $PX4 $TAG $(git -C "$PX4" --no-optional-locks rev-parse HEAD)"
  echo "topic list $(md5sum "$LIST")"
  echo "size $(stat -c %s "$OUT/$NAME.px4") B"
} > "$OUT/$NAME.txt"
say "done: $OUT/$NAME.px4 (+ .md5, .txt)"
say "flash: QGC > Vehicle Setup > Firmware > Advanced settings > Custom firmware file (plug the FC in AFTER opening the tab)"
say "after flashing: MAVLink console 'ver all' (1.16.2), 'uxrce_dds_client status'; Jetson: ros2 topic hz on"
say "  /fmu/out/vehicle_attitude (~100), /fmu/out/vehicle_local_position (~100), /fmu/out/manual_control_setpoint (> 0)"
