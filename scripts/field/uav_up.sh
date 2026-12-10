#!/usr/bin/env bash
# 기체 하나의 노드를 띄운다. 실기(기체의 Jetson)와 Isaac rehearsal(이 PC)에서 같은 절차를 쓴다.
#
#   scripts/field/uav_up.sh N FLIGHT                  # 기체 N 의 Jetson 에서. 지상 노트북에서는 한 줄로
#                                                      #   ssh -t <user>@<address> '<repo>/scripts/field/uav_up.sh N FLIGHT'
#   scripts/field/uav_up.sh N FLIGHT --sitl OUT       # 이 PC 의 Isaac rehearsal (OUT = run_isaac_swarm --nodes manual --out)
#   옵션: -pos lqi|hinf|mpc|smc (position 제어기), -att smc|lqi (attitude 제어기, 기본 smc = SMC + DOB),
#         -a 1|all|2,3 (공격받는 기체), -r R (원 반지름 m: S HC VC), -s L (사각형 한 변 m: HS VS),
#         -l N (GO 한 번의 바퀴 수, 기본 3), -len M 또는 -L M (직선 비행 VL 의 길이 m, 기본 8, 앞쪽 = GO 때 기체들의
#         평균 heading), -k sine|gamma2|gamma16 (공격 신호, 기본 sine. 켜고 끄는 것은 지상의 a 키).
#   경로 중심은 GO 때 기체들이 hover 하던 자리다. -r / -s / -l 은 모든 기체와 ground.sh 에 같은 값을 준다.
#   예: scripts/field/uav_up.sh 2 VS -pos mpc -att smc -s 4 -l 2
#
# rehearsal(--sitl)은 tmux 없이 이 터미널에서 노드를 돌린다. Ctrl-C 나 터미널을 닫으면 끝나고, 같은 명령으로 다시 띄운다.
# --tmux 를 주면 rehearsal 에서도 실기와 같은 tmux 배치를 쓴다.
# 실기(기본, --fg 면 일반 터미널)는 tmux 세션 "uavN" 을 만들고 붙는다. Wi-Fi · ssh 가 끊겨도 Jetson 의 노드는 살아 있어야
# 하기 때문이다. 다음 비행은 그 tmux 의 node 창에서 uav_up.sh 를 새 비행으로 치면 그 창에서 돈다(again = 같은 비행 한 번 더).
# agent 창은 그대로 둔다. 창 구성:
#   0 agent  serial 선의 MicroXRCEAgent (실기). rehearsal 의 agent 는 Isaac 실행기가 UDP 로 띄운다.
#   1 node   ROS_DOMAIN_ID = 10 + N (= QGC 의 UXRCE_DDS_DOM_ID). PX4 토픽이 보일 때까지 기다린 뒤 swarm_main 을 띄운다
#   2 check  ROS_DOMAIN_ID = 10 + N. ros2 topic hz / echo /fmu/... 용 (PX4 토픽은 지상 노트북이 아니라 여기서 본다)
# tmux 키: Ctrl-b 0 / 1 / 2 = 창 이동, Ctrl-b d = 돌린 채로 나오기, `tmux attach -t uavN` = 다시 붙기,
#          `tmux kill-session -t uavN` = 모두 닫기 (착륙 뒤).
# 환경 변수: UAV_ROS_SETUP (기본 ROS 2 Humble + ~/uav_lqr_ws, 없으면 ~/colcon_ws), UAV_SERIAL (/dev/ttyUSB0),
#           UAV_BAUD (921600), UAV_WAIT_TRIES (PX4 토픽을 기다리는 횟수, 1 s 간격, 기본 120).
set -u
usage() { sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 2 ] || usage
N=$1; FLIGHT=$(echo "$2" | tr '[:lower:]' '[:upper:]'); shift 2
SITL=""; CTRL=""; ATT=""; ATK=""; RAD=""; SIDE=""; LAPS=""; KIND=""; LEN=""; MODE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --sitl) SITL=$(realpath -m "${2:?--sitl needs the run folder}"); shift 2 ;;
    -pos|--pos|-c|--ctrl) CTRL=${2:?-pos needs a position controller}; shift 2 ;;
    -att|--att) ATT=${2:?-att needs an attitude controller smc | lqi}; shift 2 ;;
    -a|--atk) ATK=${2:?-a needs 1 | all | 2,3}; shift 2 ;;
    -r|--radius) RAD=${2:?-r needs a radius in m}; shift 2 ;;
    -s|--side) SIDE=${2:?-s needs a side in m}; shift 2 ;;
    -L|-len|--len|--length) LEN=${2:?-len needs a length in m}; shift 2 ;;
    -l|--laps) LAPS=${2:?-l needs a number of laps}; shift 2 ;;
-k|--kind) KIND=${2:?-k needs sine | gamma2 | gamma16}; shift 2 ;;
    --tmux) MODE=tmux; shift ;;
    --fg) MODE=fg; shift ;;
    *) usage ;;
  esac
done
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
DOM=$((10 + N))
S="uav$N"
SETUP=${UAV_ROS_SETUP:-"source /opt/ros/humble/setup.bash; if [ -f ~/uav_lqr_ws/install/setup.bash ]; then source ~/uav_lqr_ws/install/setup.bash; elif [ -f ~/colcon_ws/install/setup.bash ]; then source ~/colcon_ws/install/setup.bash; fi"}
INSIDE=""                                     # 이 기체의 tmux window 안에서 실행하면 (Jetson 에서 다음 비행)
if [ -n "${TMUX:-}" ]; then                   # 그 자리에서 노드를 돌린다. agent window 는 그대로 둔다
  INSIDE=$(tmux display-message -p '#S' 2>/dev/null || true)
fi
if [ -z "$MODE" ]; then
  if [ "$INSIDE" = "$S" ] || [ -n "$SITL" ]; then MODE=fg; else MODE=tmux; fi
fi
[ "$MODE" = fg ] || command -v tmux >/dev/null || { echo "tmux 가 없다: sudo apt install tmux (또는 --fg)"; exit 2; }
RUNNING=$(pgrep -f "ros2_pegasus_isaac.swarm_main --uav $N " | tr '\n' ' ')
if [ "$MODE" = fg ] || ! tmux has-session -t "$S" 2>/dev/null; then
  if [ -n "$RUNNING" ]; then
    echo "!! 기체 $N 의 노드가 이미 돌고 있다 (PID $RUNNING). 한 기체에 노드 둘은 안 된다: 그 터미널에서 Ctrl-C, 또는 scripts/field/reset.sh"
    exit 2
  fi
  if [ "$MODE" = fg ] && [ "$INSIDE" != "$S" ] && command -v tmux >/dev/null && tmux has-session -t "$S" 2>/dev/null; then
    echo "!! 예전 tmux 세션 '$S' 가 남아 있다: scripts/field/reset.sh (또는 tmux kill-session -t $S) 뒤에 다시"
    exit 2
  fi
fi
if [ "$MODE" = tmux ] && tmux has-session -t "$S" 2>/dev/null; then
  echo "tmux '$S' 가 이미 있다 -> 붙는다 (새로 시작하려면 먼저: tmux kill-session -t $S)"
  [ -t 1 ] && exec tmux attach -t "$S"; exit 0
fi
keep_old() {   # 같은 비행을 다시 날려도(배터리 교체) 앞 기록을 덮어쓰지 않게 옮겨 둔다
  if [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null)" ]; then
    local d; d="${1%/}_prev$(date +%H%M%S)"; mv "$1" "$d" && echo "== 앞 기록을 옮겼다: $d"
  fi
}
OPT="${CTRL:+--pos $CTRL} ${ATT:+--att $ATT} ${ATK:+-a $ATK} ${RAD:+-r $RAD} ${SIDE:+-s $SIDE} ${LAPS:+-l $LAPS} ${KIND:+-k $KIND} ${LEN:+-L $LEN}"
NODE=$(cd "$ROOT" && python3 scripts/field/node_cmd.py "$N" "$FLIGHT" ${SITL:+--sitl "$SITL"} $OPT) || exit 2
LOGDIR=$(cd "$ROOT" && python3 scripts/field/node_cmd.py "$N" "$FLIGHT" ${SITL:+--sitl "$SITL"} $OPT --out-dir)
# 여러 창을 같은 초에 띄우면 ros2 daemon 을 거친 'ros2 topic list' 가 PX4 토픽이 있는데도 60 s 넘게 못 볼 수 있다.
# 그래서 daemon 없이(--no-daemon, 2 s discovery)도 묻고, 최대 UAV_WAIT_TRIES 번 기다린다.
HAS="{ ros2 topic list 2>/dev/null | grep -q fmu/out/vehicle_status || ros2 topic list --no-daemon --spin-time 2 2>/dev/null | grep -q fmu/out/vehicle_status; }"
WAIT="for i in \$(seq 1 ${UAV_WAIT_TRIES:-120}); do $HAS && break; echo \"PX4 토픽 기다리는 중 \$i (ROS_DOMAIN_ID=$DOM)\"; sleep 1; done; \
$HAS || { echo '!! PX4 토픽이 없다: 에이전트(Isaac 리허설은 Isaac 실행기, 실기는 tmux 창 0 / 직렬선), QGC 의 UXRCE_DDS_DOM_ID=$DOM 확인. 고친 뒤 다시'; false; }"

if [ "$MODE" = fg ]; then                      # this terminal: Ctrl-C (or closing it) ends the node
  set +u; eval "$SETUP"; set -u
  export ROS_DOMAIN_ID=$DOM; cd "$ROOT"
  echo "== 기체 $N, 비행 $FLIGHT 위치 ${CTRL:-기본} 자세 ${ATT:-smc} ${ATK:+공격 $ATK}, ROS_DOMAIN_ID=$DOM, 기록 $LOGDIR  (끝: Ctrl-C)"
  eval "$WAIT" || exit 2
  keep_old "$LOGDIR"; mkdir -p "$LOGDIR"
  eval "$NODE" 2>&1 | tee -ia "$LOGDIR/node.log"   # tee -i: Ctrl-C stops the node, the log keeps its last lines
  echo "== 기체 $N 노드가 끝났다. 다시 띄우려면 같은 명령 (↑ 다음 Enter), 그다음 조종기로 OFFBOARD"
  exit 0
fi

tmux new-session -d -s "$S" -n agent || { echo "tmux 세션을 못 만들었다 (위 오류)"; exit 2; }
if [ -z "$SITL" ]; then
  tmux send-keys -t "$S:agent" "MicroXRCEAgent serial --dev ${UAV_SERIAL:-/dev/ttyUSB0} -b ${UAV_BAUD:-921600}" C-m
else
  tmux send-keys -t "$S:agent" "echo 'Isaac 리허설: 에이전트는 Isaac 실행기가 이미 띄웠다 (UDP 8888). 이 창은 비워 둔다'" C-m
fi
tmux new-window -t "$S" -n node
tmux send-keys -t "$S:node" "$SETUP; export ROS_DOMAIN_ID=$DOM; cd $ROOT" C-m
# again = 같은 노드를 한 번 더 띄운다. 노드는 조종사가 OFFBOARD 를 끄거나 비행이 끝나면 끝난다.
# 셸 history 에는 예전 실행도 섞여 있으므로 history 를 되짚는 것보다 이름 붙인 명령이 안전하다.
tmux send-keys -t "$S:node" "again() { echo '== 기체 $N, 비행 $FLIGHT 위치 ${CTRL:-기본} 자세 ${ATT:-smc} ${ATK:+공격 $ATK}, ROS_DOMAIN_ID=$DOM, 기록 $LOGDIR'; $WAIT && { [ -n \"\$(ls -A $LOGDIR 2>/dev/null)\" ] && mv $LOGDIR ${LOGDIR}_prev\$(date +%H%M%S) && echo '== 앞 기록을 옮겼다'; mkdir -p $LOGDIR; } && $NODE 2>&1 | tee -ia $LOGDIR/node.log; echo '== 노드가 끝났다. 다시 띄우려면: again  (그다음 조종기로 OFFBOARD)'; }" C-m
tmux send-keys -t "$S:node" "clear; again" C-m
tmux new-window -t "$S" -n check
tmux send-keys -t "$S:check" "$SETUP; export ROS_DOMAIN_ID=$DOM; cd $ROOT; echo '확인: ros2 topic hz /fmu/out/vehicle_attitude  (약 100)'" C-m
tmux select-window -t "$S:node"
if [ -t 1 ]; then exec tmux attach -t "$S"; fi
echo "tmux '$S' 시작. 보기: tmux attach -t $S"
