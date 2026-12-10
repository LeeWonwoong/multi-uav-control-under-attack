#!/usr/bin/env bash
# 실기 비행 뒤 지상 노트북에서: 기체마다 Jetson 의 기록을 복사해 합치고 그림을 그린다.
#
#   scripts/field/fetch.sh FLIGHT [-pos POS] [-att ATT] [-a ATK] [-r R] [-s L] [-len M] [-l N] [MMDD]
#   예: scripts/field/fetch.sh VS -pos mpc -att smc -s 4 -l 2
#   옵션은 uav_up.sh / ground.sh 와 같게 준다 (기록 폴더 이름이 정해진다). MMDD 기본값은 오늘.
#
# config/field_hosts.yaml (uav1: <user>@<address> ...) 이 채워져 있어야 한다. 각 Jetson 의 <repo>/results/field/<run>/uav<n>/
# 을 이 기계의 같은 폴더로 복사한 뒤 scripts/merge_swarm_runs.py 로 합친다 (multi.npz, metrics.json, flight3d.png).
# 복사 없이 바로 보는 그림: scripts/field/plot_ground.py results/field/<run>/ground --flight FLIGHT
set -u
[ $# -ge 1 ] || { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
FLIGHT=$(echo "$1" | tr '[:lower:]' '[:upper:]'); shift
CTRL=""; ATT=""; ATK=""; RAD=""; SIDE=""; LAPS=""; KIND=""; LEN=""; DATE=$(date +%m%d)
while [ $# -gt 0 ]; do
  case "$1" in
    -pos|--pos|-c|--ctrl) CTRL=$2; shift 2 ;;
    -att|--att) ATT=$2; shift 2 ;;
    -a|--atk) ATK=$2; shift 2 ;;
    -r|--radius) RAD=$2; shift 2 ;;
    -s|--side) SIDE=$2; shift 2 ;;
    -L|-len|--len|--length) LEN=$2; shift 2 ;;
    -l|--laps) LAPS=$2; shift 2 ;;
-k|--kind) KIND=$2; shift 2 ;;
    *) DATE=$1; shift ;;
  esac
done
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd); cd "$ROOT"
OPT="${CTRL:+--pos $CTRL} ${ATT:+--att $ATT} ${ATK:+-a $ATK} ${RAD:+-r $RAD} ${SIDE:+-s $SIDE} ${LAPS:+-l $LAPS} ${KIND:+-k $KIND} ${LEN:+-L $LEN}"
DIR=results/field/$(python3 scripts/field/node_cmd.py 1 "$FLIGHT" $OPT --date "$DATE" --run-name) || exit 2
read -r UAVS ATKSET < <(python3 -c "
import sys; sys.path.insert(0, 'scripts/field'); from node_cmd import resolve
f = resolve('$FLIGHT', '${CTRL}' or None, '${ATK}' or None, '${RAD}' or None, '${SIDE}' or None, '${LAPS}' or None, '${KIND}' or None, '${LEN}' or None, '${ATT}' or None); a = f.get('attack', [1])
print(f['uavs'], 'all' if a == 'all' else '[' + ','.join(map(str, a)) + ']')")
mkdir -p "$DIR"
for n in $(seq 1 "$UAVS"); do
  HOST=$(python3 -c "import yaml; print(yaml.safe_load(open('config/field_hosts.yaml'))['uav$n'])")
  REPO=$(python3 -c "import yaml; print(yaml.safe_load(open('config/field_hosts.yaml')).get('repo','~/projects/uav_lqr_hinf'))")
  case "$HOST" in *"<"*) echo "config/field_hosts.yaml 의 uav$n 주소를 먼저 채운다"; exit 2 ;; esac
  echo "== 기체 $n: $HOST"
  scp -r "$HOST:$REPO/$DIR/uav$n" "$DIR/" || echo "!! 기체 $n 기록을 못 가져왔다"
done
SETS=$(python3 -c "
import sys, shlex; sys.path.insert(0, 'scripts/field'); from node_cmd import resolve, flight_sets
f = resolve('$FLIGHT', '${CTRL}' or None, '${ATK}' or None, '${RAD}' or None, '${SIDE}' or None, '${LAPS}' or None, '${KIND}' or None, '${LEN}' or None, '${ATT}' or None)
print(' '.join('--set ' + shlex.quote(s) for s in flight_sets(f, False)))")
eval python3 scripts/merge_swarm_runs.py "$DIR" --profile "config/profiles/field_swarm${UAVS}.yaml" $SETS --set "'multi.attack_uavs=$ATKSET'"
echo "그림: $DIR/flight3d.png"
