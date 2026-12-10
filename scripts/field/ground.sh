#!/usr/bin/env bash
# 비행 FLIGHT(config/field_flights.yaml)의 지상 도구를 띄운다. 실기와 Isaac rehearsal 공통.
#
#   scripts/field/ground.sh FLIGHT               # 실기: 지상 노트북에서 (ROS 2 만 있으면 된다, px4_msgs 불필요)
#   scripts/field/ground.sh FLIGHT --sitl OUT    # 이 PC 의 rehearsal (OUT = run_isaac_swarm --nodes manual --out)
#   -pos / -att / -r / -s / -len / -l 은 uav_up.sh 에 준 값과 같게 준다. 기록 폴더 이름이 이 값으로 정해진다:
#   MMDD_FLIGHT_POS[_rR][_sL][_LM][_lN][_attATT]. GO 메시지에 경로의 hover 중심이 실린다.
#   공격은 여기서 고른다: -k sine|gamma2|gamma16 (신호), -a 1|all|2,3 (기체).
#
# 키: g = GO (모든 기체가 같이 출발), a = 공격 켬, s = 공격 끔 (추적 중에만), h = 모두 위치 유지, q = 종료.
# ROS_DOMAIN_ID 20 에 스스로 들어간다. GO 때 실시간 3D 창이 열린다 (live3d.py, UAV_LIVE3D=0 이면 끔).
# UAV_ROS_SETUP 으로 ROS setup 을 바꾼다 (기본: 처음 찾은 /opt/ros/*/setup.bash).
set -u
[ $# -ge 1 ] || { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
FLIGHT=$(echo "$1" | tr '[:lower:]' '[:upper:]'); shift
SITL=""; CTRL=""; ATT=""; ATK=""; RAD=""; SIDE=""; LAPS=""; KIND=""; LEN=""
while [ $# -gt 0 ]; do
  case "$1" in
    --sitl) SITL=$(realpath -m "${2:?--sitl needs the run folder}"); shift 2 ;;
    -pos|--pos|-c|--ctrl) CTRL=$2; shift 2 ;;
    -att|--att) ATT=$2; shift 2 ;;
    -a|--atk) ATK=$2; shift 2 ;;
    -r|--radius) RAD=$2; shift 2 ;;
    -s|--side) SIDE=$2; shift 2 ;;
    -L|-len|--len|--length) LEN=$2; shift 2 ;;
    -l|--laps) LAPS=$2; shift 2 ;;
-k|--kind) KIND=$2; shift 2 ;;
    *) echo "모르는 옵션 $1"; exit 2 ;;
  esac
done
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
cd "$ROOT"
OPT="${CTRL:+--pos $CTRL} ${ATT:+--att $ATT} ${ATK:+-a $ATK} ${RAD:+-r $RAD} ${SIDE:+-s $SIDE} ${LAPS:+-l $LAPS} ${KIND:+-k $KIND} ${LEN:+-L $LEN}"
UAVS=$(python3 -c "import yaml,sys; f=yaml.safe_load(open('config/field_flights.yaml')); print(f['$FLIGHT']['uavs'])" 2>/dev/null) \
  || { echo "모르는 비행 $FLIGHT (config/field_flights.yaml)"; exit 2; }
if [ -n "$SITL" ]; then
  PROF=config/profiles/sitl_swarm${UAVS}_local45.yaml; OUT=$SITL/ground
else
  PROF=config/profiles/field_swarm${UAVS}.yaml
  OUT=results/field/$(python3 scripts/field/node_cmd.py 1 "$FLIGHT" $OPT --run-name)/ground
fi
# 비행 설정을 지상 도구에도 준다 (multi.swarm.centre=hover 면 GO 메시지가 hover 중심을 싣는다)
mapfile -t FSETS < <(python3 scripts/field/node_cmd.py 1 "$FLIGHT" $OPT ${SITL:+--sitl "$SITL"} --sets) || { echo "비행 설정을 못 읽었다"; exit 2; }
GSET=(); for x in "${FSETS[@]}"; do GSET+=(--set "$x"); done
set +u                                           # ROS setup.bash 가 정의되지 않은 변수를 읽는다 (AMENT_TRACE_SETUP_FILES 등)
if [ -n "${UAV_ROS_SETUP:-}" ]; then eval "$UAV_ROS_SETUP"; else
  for f in /opt/ros/humble/setup.bash /opt/ros/*/setup.bash; do [ -f "$f" ] && { source "$f"; break; }; done
fi
set -u
echo "== 지상 도구: 비행 $FLIGHT ($UAVS 대), $PROF, 기록 $OUT"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then   # 같은 비행을 다시 하면 앞 기록은 _prev<시각> 으로 옮긴다
  PREV="${OUT%/}_prev$(date +%H%M%S)"; mv "$OUT" "$PREV" && echo "== 앞 기록을 옮겼다: $PREV"
fi
mkdir -p "$OUT"
if [ "${UAV_LIVE3D:-1}" != "0" ]; then         # the live 3D window opens at GO (scripts/field/live3d.py); UAV_LIVE3D=0: off
  python3 scripts/field/live3d.py "$OUT" --flight "$FLIGHT" ${SITL:+--sitl} $OPT --parent $$ > "$OUT/live3d.log" 2>&1 &   # $$ = the ground tool after exec
fi
echo "== 공격 키: a = 켬 (${KIND:-sine} -> 기체 ${ATK:-1}),  s = 끔"
exec python3 -m ros2_pegasus_isaac.swarm_ground --profile "$PROF" --out "$OUT" "${GSET[@]}" \
  --attack-kind "${KIND:-sine}" --attack-uavs "${ATK:-1}"
