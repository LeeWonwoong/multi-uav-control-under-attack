#!/usr/bin/env bash
# 지상 노트북과 세 Jetson 에 옮길 저장소 zip 하나를 만든다: code, config, gains, tests, docs.
# 빼는 것: results/, dist/, 작업용 폴더, cache. 실기 firmware (config/px4_firmware/out/*.px4)는 빌드돼 있으면 들어간다.
#   scripts/field/make_bundle.sh            -> dist/uav_lqr_hinf_field_MMDD.zip  (풀면 저장소 폴더 하나)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NAME="uav_lqr_hinf_field_$(date +%m%d)"
mkdir -p "$ROOT/dist"
OUT="$ROOT/dist/$NAME.zip"
[ -e "$OUT" ] && mv "$OUT" "$ROOT/dist/${NAME}_prev$(date +%H%M%S).zip"
cd "$(dirname "$ROOT")"
B="$(basename "$ROOT")"
zip -qr "$OUT" "$B" -x "$B/results/*" "$B/.work/*" "$B/dist/*" "$B/docs/portfolio/*" "*/__pycache__/*" "*.pyc" "$B/.pytest_cache/*"
echo "[make_bundle] $OUT ($(du -h "$OUT" | cut -f1), $(unzip -l "$OUT" | tail -1 | awk '{print $2}') files)"
if unzip -l "$OUT" | grep -c "px4_fmu-v6c_v1.16.2_lqr_field.px4" >/dev/null; then   # not grep -q: under pipefail its early exit fails unzip
  echo "[make_bundle] field firmware included"
else
  echo "[make_bundle] NO field firmware yet: build it on the lab PC (scripts/build_field_firmware.sh), bundle again"
fi
