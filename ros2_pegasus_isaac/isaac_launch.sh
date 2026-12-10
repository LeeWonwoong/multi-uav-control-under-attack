#!/usr/bin/env bash
# =====================================================================================================================
#  isaac45_local SITL 스택(이 머신, RHUKF simulator 의 run_sim.py)을 guard 검사 뒤에 띄우는 launcher.
#
#  같은 머신의 RHUKF RL 작업 큐가 돌고 있으면 실행하지 않는다. 다음 중 하나라도 보이면 거부한다(exit 3):
#  큐 / Isaac / PX4 / agent 프로세스, RHUKF 저장소에서 띄운 프로세스(host_guard.py: cwd 가 rhukf_dir 아래이거나
#  command line 에 rhukf_dir 또는 결과 폴더 표식. 실행 사이에 sleep 하는 큐 구동 script 도 잡힌다), SITL port 사용 중,
#  GPU compute app, /tmp 여유 공간 부족. 실행하려면 --queue-finished 를 명시해야 한다.
#  전역 pkill/kill pattern 은 쓰지 않는다. 모든 것을 새 session 하나(setsid)에서 띄우고 끝날 때 그 session 의 PID 만 끈다.
#  띄운 프로세스는 모두 UAVCTL_LAUNCH_ID 를 가진다(main.py 의 guard 가 이 프로세스들은 건너뛴다).
#
#  isaac5_q250 (원격 서버의 참고 스택)은 이 script 를 쓰지 않는다. 참고 스택의 절차대로 agent, ./start_isaac.sh q250,
#  ./start_px4.sh q250, python3 main.py --mode sitl --profile .../sitl_C.yaml 순서로 띄운다.
#
#  usage:  ros2_pegasus_isaac/isaac_launch.sh --check                          guard 검사만 (0 = 통과, 3 = 거부)
#          ros2_pegasus_isaac/isaac_launch.sh --queue-finished [--domain N] [--gui]
#  그다음 다른 shell 에서:
#          ROS_DOMAIN_ID=37 python3 main.py --mode sitl --profile config/profiles/sitl_C_local45.yaml
# =====================================================================================================================
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
CFG="$ROOT/config/sitl_env.yaml"
CHECK_ONLY=0
QUEUE_FINISHED=0
HEADLESS_FLAG=""
DOMAIN_OVERRIDE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK_ONLY=1 ;;
    --queue-finished) QUEUE_FINISHED=1 ;;
    --domain) shift; DOMAIN_OVERRIDE="$1" ;;
    --gui) HEADLESS_FLAG="--no-headless" ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done

# ---- config/sitl_env.yaml 을 pyyaml 로 읽어 shell 변수로 둔다
eval "$(python3 - "$CFG" <<'EOF'
import os, shlex, sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
g = c["guard"]
print(f"RHUKF_DIR={shlex.quote(os.path.expanduser(c['rhukf_dir']))}")
print(f"SPEED={shlex.quote(str(c['speed']))}")
print(f"HEADLESS={1 if c['headless'] else 0}")
print(f"DOMAIN={int(c['ros_domain_id'])}")
print(f"PORTS={shlex.quote(' '.join(str(p) for p in g['ports']))}")
print(f"PROCS_F={shlex.quote(g['procs_f'])}")
print(f"PROCS_X={shlex.quote(g['procs_x'])}")
print(f"TMP_MIN_GB={int(g['tmp_free_gb_min'])}")
print(f"READY_TIMEOUT={int(g['ready_timeout_s'])}")
env = dict(c.get("env") or {})
env.update({k: v for k, v in (c.get("optional_env") or {}).items() if v is not None})
print("ENV_EXPORTS=" + shlex.quote(" ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())))
EOF
)" || { echo "cannot read $CFG"; exit 2; }
[ -n "$DOMAIN_OVERRIDE" ] && DOMAIN="$DOMAIN_OVERRIDE"
[ "$DOMAIN" = "0" ] && { echo "[isaac_launch] REFUSED: domain 0 is used by the RHUKF simulator"; exit 3; }
[ -z "$HEADLESS_FLAG" ] && { [ "$HEADLESS" = "1" ] && HEADLESS_FLAG="--headless" || HEADLESS_FLAG="--no-headless"; }

# ---- guard: 큐나 다른 sim 의 흔적이 하나라도 있으면 거부
refuse() { echo "[isaac_launch] REFUSED: $*"; exit 3; }
guard() {
  local hit
  hit="$(pgrep -af -- "$PROCS_F" | grep -v -e "isaac_launch.sh" -e "pgrep" || true)"
  [ -n "$hit" ] && refuse "processes match '$PROCS_F':"$'\n'"$hit"
  hit="$(pgrep -ax -- "$PROCS_X" || true)"
  [ -n "$hit" ] && refuse "processes named '$PROCS_X' exist:"$'\n'"$hit"
  # 일반 검사: RHUKF 저장소에서 띄운 모든 것 (실행 사이에 sleep 하는 큐 구동 script, watchdog, capture slot)
  hit="$(cd "$ROOT" && PYTHONDONTWRITEBYTECODE=1 python3 -m ros2_pegasus_isaac.host_guard --config "$CFG")" \
    || refuse "$hit"
  for p in $PORTS; do
    if ss -H -lun "sport = :$p" 2>/dev/null | grep -q . || ss -H -ltn "sport = :$p" 2>/dev/null | grep -q .; then
      refuse "port $p is bound"
    fi
  done
  if command -v nvidia-smi >/dev/null 2>&1; then
    hit="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)"
    [ -n "$hit" ] && refuse "GPU compute apps running:"$'\n'"$hit"
  fi
  local free_gb
  free_gb=$(( $(df -Pk /tmp | awk 'NR==2{print $4}') / 1048576 ))
  [ "$free_gb" -lt "$TMP_MIN_GB" ] && refuse "/tmp free ${free_gb} GB < ${TMP_MIN_GB} GB (Pegasus makes a PX4 rootfs per launch)"
  command -v ros2 >/dev/null 2>&1 || refuse "'ros2' not on PATH: source /opt/ros/<distro>/setup.bash and the px4_msgs workspace first"
  echo "[isaac_launch] guard clear"
}
guard
[ "$CHECK_ONLY" = "1" ] && exit 0
[ "$QUEUE_FINISHED" = "1" ] || refuse "pass --queue-finished to confirm the RHUKF simulator jobs have ended (the guard alone cannot see a queue that is between runs and not yet started)"

# ---- 실행 폴더와 출처 기록 (읽기 전용 git: --no-optional-locks 는 RHUKF index 를 건드리지 않는다)
TS="$(date +%Y%m%d_%H%M%S)"
RUN="$ROOT/.work/run_$TS"
mkdir -p "$RUN"
md5sum "$RHUKF_DIR/run_sim.py" > "$RUN/run_sim.md5"
git --no-optional-locks -C "$RHUKF_DIR" rev-parse HEAD > "$RUN/rhukf_git_head" 2>/dev/null || true
git --no-optional-locks -C "$RHUKF_DIR" status --porcelain > "$RUN/rhukf_git_status" 2>/dev/null || true
echo "domain=$DOMAIN speed=$SPEED headless=$HEADLESS_FLAG env=$ENV_EXPORTS" > "$RUN/launch.txt"

# ---- 환경 변수. RHUKF simulator 자체의 ATK_* attack 은 끈다 (TQ_MAX = TH_MAX = 0, SW_THR = 1.0)
export ROS_DOMAIN_ID="$DOMAIN"
export UAVCTL_LAUNCH_ID="$TS"          # marks our session's processes for host_guard / main.py
eval "export $ENV_EXPORTS"
export ROTOR_LOG="$RUN/rotor_log.npz"
unset SIMCLOCK_UKF

# ---- cleanup 은 아무것도 띄우기 전에 건다 (아래에서 실패해도 이미 띄운 것은 끈다)
SID=""
session_pids() { [ -n "$SID" ] && ps -eo pid=,sid= | awk -v s="$SID" '$2==s{print $1}'; }
record_px4_rootfs() {
  local pid
  for pid in $(session_pids); do
    if [ "$(cat /proc/"$pid"/comm 2>/dev/null)" = "px4" ]; then
      readlink -f /proc/"$pid"/cwd > "$RUN/px4_rootfs" 2>/dev/null && return 0
    fi
  done
  return 1
}
cleanup() {
  trap - EXIT INT TERM
  [ -z "$SID" ] && [ -s "$RUN/sid" ] && SID="$(cat "$RUN/sid" 2>/dev/null || true)"
  if [ -z "$SID" ]; then echo "[isaac_launch] nothing started"; return; fi
  echo "[isaac_launch] stopping session $SID only"
  local pids
  pids="$(session_pids)"
  [ -n "$pids" ] && kill -TERM $pids 2>/dev/null
  for _ in $(seq 1 50); do [ -z "$(session_pids)" ] && break; sleep 0.1; done
  pids="$(session_pids)"
  [ -n "$pids" ] && kill -KILL $pids 2>/dev/null
  if [ -s "$RUN/px4_rootfs" ]; then
    local rootfs; rootfs="$(cat "$RUN/px4_rootfs")"
    case "$rootfs" in
      /tmp/tmp*) mkdir -p "$RUN/ulog"; cp -r "$rootfs/log" "$RUN/ulog/" 2>/dev/null || true
                 rm -rf --one-file-system "$rootfs" ;;
      *) echo "[isaac_launch] px4 rootfs '$rootfs' not under /tmp/tmp*: left untouched" ;;
    esac
  fi
  echo "[isaac_launch] done. logs in $RUN"
}
trap cleanup EXIT INT TERM

# ---- agent 와 engine 을 새 session 하나에서 띄우고 SID 를 기록한다
setsid bash -c "echo \$\$ > '$RUN/sid'; MicroXRCEAgent udp4 -p 8888 > '$RUN/agent.log' 2>&1 &
  cd '$RHUKF_DIR' && exec \"\$HOME/isaacsim/python.sh\" run_sim.py $HEADLESS_FLAG --speed $SPEED" \
  > "$RUN/engine.log" 2>&1 < /dev/null &
for _ in $(seq 1 50); do [ -s "$RUN/sid" ] && break; sleep 0.1; done
SID="$(cat "$RUN/sid" 2>/dev/null || true)"
[ -z "$SID" ] && { echo "[isaac_launch] could not record the session id"; exit 2; }
echo "[isaac_launch] session $SID, run dir $RUN"

# ---- 준비 확인: 이 domain 에서 /fmu/out/vehicle_attitude 가 보일 때까지 기다린다
echo "[isaac_launch] waiting up to ${READY_TIMEOUT}s for /fmu/out/vehicle_attitude (domain $DOMAIN)"
t0=$(date +%s)
while :; do
  if timeout 10 ros2 topic list 2>/dev/null | grep -q '^/fmu/out/vehicle_attitude$'; then break; fi
  [ $(( $(date +%s) - t0 )) -ge "$READY_TIMEOUT" ] && { echo "[isaac_launch] not ready"; exit 4; }
  [ -z "$(session_pids)" ] && { echo "[isaac_launch] engine exited, see $RUN/engine.log"; exit 4; }
  sleep 2
done
record_px4_rootfs || echo "[isaac_launch] warning: PX4 rootfs not found (ulogs will not be copied)"
echo "[isaac_launch] READY.  Verify in the PX4 shell: param show ATK_*  (expect ATK_TQ_MAX 0, ATK_TH_MAX 0, ATK_SW_THR 1)"
echo "[isaac_launch] node:  ROS_DOMAIN_ID=$DOMAIN python3 main.py --mode sitl --profile config/profiles/sitl_C_local45.yaml"
echo "[isaac_launch] Ctrl-C here stops this session only."
while [ -n "$(session_pids)" ]; do sleep 2; done
