#!/usr/bin/env bash
# 이 기계에서 rehearsal / 실기 비행에 쓴 것을 모두 끈다. 착륙한 뒤에 쓴다.
#
#   scripts/field/reset.sh        # 끌 것을 보여 주고 끈다
#   scripts/field/reset.sh -n     # 보여 주기만 한다
#   scripts/field/reset.sh --all  # 지상 노트북: 이 기계, 그다음 config/field_hosts.yaml 의 모든 Jetson 에 ssh 로
#
# 아래 순서로 끄고, 이름 패턴이 아니라 각자의 PID 로 신호를 보낸다:
#   1 기체 노드 (swarm_main)          SIGINT = 노드 자체의 Ctrl-C: position hold setpoint 한 번, 기록 저장
#   2 조종기 bridge (rc_bridge)        SIGINT (SITL 기체에는 조종기를 끈 것과 같은 RC loss)
#   3 지상 도구, 실시간 3D             SIGINT / SIGTERM
#   4 rehearsal 의 Isaac 실행기        SIGINT = 실행기의 Ctrl-C: Isaac + PX4 를 끄고 기록을 합친다
#   5 tmux 세션 uav1 .. uav4           tmux kill-session (다른 tmux 세션은 건드리지 않는다)
#   6 30 s 뒤에도 남은 것              SIGTERM. 그다음 domain 11, 12, 13, 14, 20 의 ros2 daemon 을 멈춘다
# Jetson(실기)에서는 같은 명령이 그 기체의 노드, agent 창, tmux 세션을 끈다.
set -u
DRY=0; ALL=0
for x in "$@"; do
  case "$x" in -n) DRY=1 ;; --all) ALL=1 ;; *) echo "모르는 옵션 $x (-n | --all)"; exit 2 ;; esac
done
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)

remote_all() {   # --all: 모든 Jetson 에서 같은 reset (field_hosts.yaml). 주소가 아직 placeholder 면 건너뛴다
  local n host repo
  for n in 1 2 3 4; do
    host=$(python3 -c "import yaml; print(yaml.safe_load(open('$ROOT/config/field_hosts.yaml')).get('uav$n') or '')" 2>/dev/null)
    [ -z "$host" ] && continue
    case "$host" in *"<"*) echo "== 젯슨 $n: config/field_hosts.yaml 의 주소가 아직 비어 있다 -> 건너뜀"; continue ;; esac
    repo=$(python3 -c "import yaml; print(yaml.safe_load(open('$ROOT/config/field_hosts.yaml')).get('repo', '~/projects/uav_lqr_hinf'))")
    echo "== 젯슨 $n ($host)"
    ssh -o ConnectTimeout=5 -t "$host" "$repo/scripts/field/reset.sh $([ "$DRY" = 1 ] && echo -n)" \
      || echo "!! 젯슨 $n 에 닿지 않았다 (꺼졌거나 재부팅 중이면 남은 것도 없다)"
  done
}

find() {   # command line 이 regex $1 에 맞는 프로세스의 PID (python 과 agent 프로세스만 찾는다)
  pgrep -f -- "$1" | while read -r p; do [ "$p" != "$$" ] && echo "$p"; done
}
show() { for p in $2; do echo "  $1  $(ps -o pid=,etime=,args= -p "$p" 2>/dev/null | cut -c1-150)"; done; }

NODES=$(find "^python[0-9.]* .*ros2_pegasus_isaac\.swarm_main")
BRIDGE=$(find "^python[0-9.]* .*ros2_pegasus_isaac\.rc_bridge")
GROUND=$(find "^python[0-9.]* .*ros2_pegasus_isaac\.swarm_ground")
LIVE=$(find "^python[0-9.]* .*scripts/field/live3d\.py")
RUNNER=$(find "^python[0-9.]* .*scripts/run_isaac_swarm\.py")
AGENT=$(find "^MicroXRCEAgent serial")
SESS=$(tmux ls -F '#S' 2>/dev/null | grep -E '^uav[0-9]+$' || true)

if [ -z "$NODES$BRIDGE$GROUND$LIVE$RUNNER$AGENT$SESS" ]; then
  echo "$(hostname): 정리할 것이 없다 (노드 · 조종기 브리지 · 지상 도구 · 3D · Isaac 리허설 · 에이전트 · tmux uavN 모두 없음)"
  [ "$ALL" = 1 ] && remote_all
  exit 0
fi
echo "== 끌 것"
show "노드     " "$NODES"; show "조종기   " "$BRIDGE"; show "지상     " "$GROUND"; show "3D       " "$LIVE"
show "Isaac    " "$RUNNER"; show "에이전트 " "$AGENT"
for s in $SESS; do echo "  tmux      $s"; done
if [ "$DRY" = 1 ]; then [ "$ALL" = 1 ] && remote_all; exit 0; fi

wait_gone() {   # $1 = PID 목록, $2 = 기다릴 시간 [s]
  local t=0
  while [ $t -lt "$2" ]; do
    local alive=""
    for p in $1; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
    [ -z "$alive" ] && return 0
    sleep 1; t=$((t + 1))
  done
  return 1
}
for p in $NODES; do kill -INT "$p" 2>/dev/null; done
[ -n "$NODES" ] && { wait_gone "$NODES" 8 || echo "  (노드가 8 s 안에 안 끝남: 아래에서 SIGTERM)"; }
for p in $BRIDGE $GROUND; do kill -INT "$p" 2>/dev/null; done
for p in $LIVE; do kill -TERM "$p" 2>/dev/null; done
for p in $RUNNER; do kill -INT "$p" 2>/dev/null; done
[ -n "$RUNNER" ] && echo "  Isaac 을 끄는 중 (기록을 합친다, 최대 30 s)"
wait_gone "$NODES $BRIDGE $GROUND $LIVE $RUNNER" 30
for s in $SESS; do tmux kill-session -t "$s" 2>/dev/null && echo "  tmux $s 닫음"; done
LEFT=""
for p in $NODES $BRIDGE $GROUND $LIVE $RUNNER $AGENT; do kill -0 "$p" 2>/dev/null && LEFT="$LEFT $p"; done
for p in $LEFT; do kill -TERM "$p" 2>/dev/null; done
[ -n "$LEFT" ] && echo "  남은 PID$LEFT 에 SIGTERM"
if command -v ros2 >/dev/null 2>&1 || [ -f /opt/ros/humble/setup.bash ]; then
  ( set +u; source /opt/ros/humble/setup.bash 2>/dev/null
    for d in 11 12 13 14 20; do ROS_DOMAIN_ID=$d timeout 10 ros2 daemon stop >/dev/null 2>&1; done ) || true
fi
echo "== $(hostname): 정리 끝"
[ "$ALL" = 1 ] && remote_all
exit 0
