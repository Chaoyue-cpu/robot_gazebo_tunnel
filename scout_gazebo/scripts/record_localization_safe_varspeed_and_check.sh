#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
用法:
  record_localization_safe_varspeed_and_check.sh [--out-dir DIR] [--duration SEC] [--prefix NAME] [--gui true|false] [--z-threshold M]

默认:
  --out-dir    /media/scy/新加卷/数据集/仿真/定位/定位1
  --duration   260
  --prefix     tunnel3seg_localization_safe_varspeed_YYYYmmdd_HHMMSS
  --gui        false
  --z-threshold 0.02
USAGE
}

OUT_DIR="/media/scy/新加卷/数据集/仿真/定位/定位1"
DURATION_SEC=260
GAZEBO_GUI=false
Z_THRESHOLD=0.02
PREFIX="tunnel3seg_localization_safe_varspeed_$(date +%Y%m%d_%H%M%S)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --duration)
      DURATION_SEC="$2"
      shift 2
      ;;
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    --gui)
      GAZEBO_GUI="$2"
      shift 2
      ;;
    --z-threshold)
      Z_THRESHOLD="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

if [[ -f /opt/ros/noetic/setup.bash ]]; then
  # shellcheck disable=SC1091
  set +u
  source /opt/ros/noetic/setup.bash
  set -u
fi
if [[ -f "${WS_ROOT}/devel/setup.bash" ]]; then
  # shellcheck disable=SC1090
  set +u
  source "${WS_ROOT}/devel/setup.bash"
  set -u
fi

mkdir -p "${OUT_DIR}"
LOG_DIR="${OUT_DIR}/${PREFIX}_logs"
mkdir -p "${LOG_DIR}"

BAG_PATH="${OUT_DIR}/${PREFIX}.bag"
GT_TUM_PATH="${OUT_DIR}/${PREFIX}_gt_base.tum"
Z_REPORT_PATH="${OUT_DIR}/${PREFIX}_z_check.txt"

WORLD_LOG="${LOG_DIR}/world.log"
FOLLOWER_LOG="${LOG_DIR}/follower.log"
ROSBAG_LOG="${LOG_DIR}/rosbag.log"
GT_EXPORT_LOG="${LOG_DIR}/gt_export.log"

WORLD_PID=""
FOLLOWER_PID=""
ROSBAG_PID=""

cleanup() {
  set +e
  if [[ -n "${ROSBAG_PID}" ]] && kill -0 "${ROSBAG_PID}" 2>/dev/null; then
    kill -INT "${ROSBAG_PID}" >/dev/null 2>&1
    wait "${ROSBAG_PID}" >/dev/null 2>&1
  fi
  if [[ -n "${FOLLOWER_PID}" ]] && kill -0 "${FOLLOWER_PID}" 2>/dev/null; then
    kill -INT "${FOLLOWER_PID}" >/dev/null 2>&1
    wait "${FOLLOWER_PID}" >/dev/null 2>&1
  fi
  if [[ -n "${WORLD_PID}" ]] && kill -0 "${WORLD_PID}" 2>/dev/null; then
    kill -INT "${WORLD_PID}" >/dev/null 2>&1
    wait "${WORLD_PID}" >/dev/null 2>&1
  fi
}
trap cleanup EXIT INT TERM

wait_for_topic() {
  local topic="$1"
  local timeout_sec="$2"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if rostopic info "${topic}" >/dev/null 2>&1; then
      return 0
    fi
    if (( $(date +%s) - start_ts > timeout_sec )); then
      echo "等待话题超时: ${topic}" >&2
      return 1
    fi
    sleep 1
  done
}

wait_for_master() {
  local timeout_sec="$1"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if rostopic list >/dev/null 2>&1; then
      return 0
    fi
    if (( $(date +%s) - start_ts > timeout_sec )); then
      echo "等待 ROS Master 超时" >&2
      return 1
    fi
    sleep 1
  done
}

echo "[1/6] 启动仿真世界 tunnel_3seg_localization.world ..."
roslaunch scout_gazebo scout_gazebo.launch \
  world:=tunnel_3seg_localization.world \
  gazebo_gui:=${GAZEBO_GUI} \
  joint_state_gui:=false \
  enable_skid_steer:=true \
  enable_planar_move:=false \
  >"${WORLD_LOG}" 2>&1 &
WORLD_PID=$!

wait_for_master 120
wait_for_topic /clock 120
wait_for_topic /gazebo/model_states 120
wait_for_topic /velodyne_points 120

echo "[2/6] 启动避障+变速路径跟随(安全运动学版) ..."
roslaunch scout_gazebo drive_tunnel_safe_kinematic_varspeed_localization_to_last_junction.launch \
  >"${FOLLOWER_LOG}" 2>&1 &
FOLLOWER_PID=$!

wait_for_topic /cmd_vel 120

echo "[3/6] 开始录包（不含图像话题）..."
rosbag record --lz4 -O "${BAG_PATH}" \
  /velodyne_points /tf /tf_static /clock /gazebo/model_states /cmd_vel /odom /imu/data \
  >"${ROSBAG_LOG}" 2>&1 &
ROSBAG_PID=$!

for ((sec=1; sec<=DURATION_SEC; sec++)); do
  if [[ -n "${WORLD_PID}" ]] && ! kill -0 "${WORLD_PID}" 2>/dev/null; then
    echo "world 进程提前退出，请检查 ${WORLD_LOG}" >&2
    exit 2
  fi
  if [[ -n "${FOLLOWER_PID}" ]] && ! kill -0 "${FOLLOWER_PID}" 2>/dev/null; then
    echo "follower 进程提前退出，请检查 ${FOLLOWER_LOG}" >&2
    exit 3
  fi
  if (( sec % 20 == 0 )); then
    echo "  已录制 ${sec}/${DURATION_SEC} 秒"
  fi
  sleep 1
done

if kill -0 "${ROSBAG_PID}" 2>/dev/null; then
  kill -INT "${ROSBAG_PID}" >/dev/null 2>&1
  wait "${ROSBAG_PID}" >/dev/null 2>&1 || true
fi

echo "[4/6] 导出真值位姿(T_world_base_link) ..."
python3 "${WS_ROOT}/src/robot_gazebo/scout_gazebo/scripts/model_states_to_topic_tum.py" \
  "${BAG_PATH}" \
  -o "${GT_TUM_PATH}" \
  -m scout \
  --model-topic /gazebo/model_states \
  --sample-topic /velodyne_points \
  --sample-stamp-source header \
  --match-mode interpolate \
  --dedup-samples \
  >"${GT_EXPORT_LOG}" 2>&1

echo "[5/6] 核查 z 波动（排除起始10秒）..."
python3 - "${GT_TUM_PATH}" "${Z_THRESHOLD}" "${Z_REPORT_PATH}" <<'PY'
import math
import statistics
import sys
from pathlib import Path

tum_path = Path(sys.argv[1])
z_threshold = float(sys.argv[2])
report_path = Path(sys.argv[3])

times = []
zs = []
with tum_path.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if (not line) or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            t = float(parts[0])
            z = float(parts[3])
        except ValueError:
            continue
        times.append(t)
        zs.append(z)

if len(times) < 2:
    msg = f"真值数据不足，无法判断: {tum_path}"
    report_path.write_text(msg + "\n", encoding="utf-8")
    print(msg)
    sys.exit(4)

t0 = times[0]
keep = [(t - t0) >= 10.0 for t in times]
zs_kept = [z for z, m in zip(zs, keep) if m]

if len(zs_kept) < 2:
    msg = "排除前10秒后数据不足，无法判断 z 波动"
    report_path.write_text(msg + "\n", encoding="utf-8")
    print(msg)
    sys.exit(5)

z_min = min(zs_kept)
z_max = max(zs_kept)
z_range = z_max - z_min
z_med = statistics.median(zs_kept)
z_mean = statistics.fmean(zs_kept)
z_std = statistics.pstdev(zs_kept)

max_jump = 0.0
for i in range(1, len(zs_kept)):
    jump = abs(zs_kept[i] - zs_kept[i - 1])
    if jump > max_jump:
        max_jump = jump

has_wave = z_range > z_threshold
conclusion = (
    "检测到明显 z 波动，可能存在空气墙或碰撞异常"
    if has_wave
    else "未检测到明显 z 波动"
)

lines = [
    f"gt_tum: {tum_path}",
    f"samples_total: {len(zs)}",
    f"samples_after_10s: {len(zs_kept)}",
    f"z_threshold_m: {z_threshold:.6f}",
    f"z_mean_m: {z_mean:.6f}",
    f"z_median_m: {z_med:.6f}",
    f"z_std_m: {z_std:.6f}",
    f"z_min_m: {z_min:.6f}",
    f"z_max_m: {z_max:.6f}",
    f"z_range_m: {z_range:.6f}",
    f"max_step_jump_m: {max_jump:.6f}",
    f"z_wave_detected: {str(has_wave).lower()}",
    f"conclusion: {conclusion}",
]
report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PY

echo "[6/6] 完成"
echo "bag: ${BAG_PATH}"
echo "gt : ${GT_TUM_PATH}"
echo "z检查报告: ${Z_REPORT_PATH}"
echo "日志目录: ${LOG_DIR}"
