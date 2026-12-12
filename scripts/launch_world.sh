#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <01_warehouse|02_hospital|03_office|04_workshop_lab|05_cafe_lounge> [--with-robots]"
  exit 1
fi

ENV_NAME="$1"
WITH_ROBOTS="${2:-}"
WORLD_SDF="$REPO_DIR/worlds/${ENV_NAME}.sdf"

if [[ ! -f "$WORLD_SDF" ]]; then
  echo "World file not found: $WORLD_SDF"
  exit 1
fi

export GZ_IP="${GZ_IP:-127.0.0.1}"
if [[ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" && -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
fi
TB3_MODELS="${TB3_MODELS_PATH:-/opt/ros/jazzy/share/turtlebot3_gazebo/models}"
RES_PATHS="$REPO_DIR/models:$TB3_MODELS"
if [[ -n "${CRAZYFLIE_MODELS_PATH:-}" ]]; then
  RES_PATHS="$RES_PATHS:$CRAZYFLIE_MODELS_PATH"
fi
export GZ_SIM_RESOURCE_PATH="$RES_PATHS${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export SDF_PATH="$RES_PATHS${SDF_PATH:+:$SDF_PATH}"

if [[ "$WITH_ROBOTS" == "--with-robots" ]]; then
  TMP_SDF="/tmp/gz_launch_${ENV_NAME}.sdf"
  python3 - "$WORLD_SDF" "$REPO_DIR/worlds/spawn_points.json" "$ENV_NAME" "$TMP_SDF" <<'PY'
import json, sys
from pathlib import Path

world_sdf, spawns_json, env_name, out_sdf = sys.argv[1:]
spawns = json.loads(Path(spawns_json).read_text(encoding="utf-8"))
cfg = spawns[env_name]
tb3 = cfg["tb3_spawn"]
cf = cfg["cf_spawn"]

robots_xml = "\n".join([
    "    <include>",
    "      <uri>model://turtlebot3_burger</uri>",
    "      <name>turtlebot3_burger</name>",
    f"      <pose>{tb3[0]:.3f} {tb3[1]:.3f} 0.015 0 0 {tb3[2]:.4f}</pose>",
    "    </include>",
    "    <include>",
    "      <uri>model://crazyflie_cf21bl</uri>",
    "      <name>crazyflie</name>",
    f"      <pose>{cf[0]:.3f} {cf[1]:.3f} 0.020 0 0 0</pose>",
    "    </include>",
])
raw = Path(world_sdf).read_text(encoding="utf-8")
Path(out_sdf).write_text(raw.replace("  </world>", robots_xml + "\n  </world>"), encoding="utf-8")
PY
  exec gz sim -r "$TMP_SDF"
else
  exec gz sim -r "$WORLD_SDF"
fi
