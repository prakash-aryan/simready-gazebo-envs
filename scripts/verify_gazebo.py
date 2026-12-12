#!/usr/bin/env python3
"""Verify all 5 Gazebo Harmonic worlds with TurtleBot3 Burger, Crazyflie 2.1, and Ogre2 cameras."""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import gz.transport13 as gzt
import numpy as np
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.image_pb2 import Image as GzImage
from gz.msgs10.pose_v_pb2 import Pose_V
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
WORLDS_DIR = BASE_DIR / "worlds"
RENDERS_DIR = BASE_DIR / "renders"
SPAWNS_JSON = WORLDS_DIR / "spawn_points.json"

TB3_MODELS = Path(os.environ.get("TB3_MODELS_PATH", "/opt/ros/jazzy/share/turtlebot3_gazebo/models"))
CF_MODELS = Path(os.environ["CRAZYFLIE_MODELS_PATH"]) if os.environ.get("CRAZYFLIE_MODELS_PATH") else None

CRITICAL_ERR_RE = re.compile(
    r"\[Err\].*(Unable to find|Unable to load|Unable to import|Failed to load|does not exist|invalid|mesh|glb|gltf|model://|Error Code)",
    re.IGNORECASE,
)


def look_at_rpy(cam_xyz: list[float], target_xyz: list[float]) -> tuple[float, float, float]:
    dx = target_xyz[0] - cam_xyz[0]
    dy = target_xyz[1] - cam_xyz[1]
    dz = target_xyz[2] - cam_xyz[2]
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))
    return (0.0, pitch, yaw)


def build_gz_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GZ_IP"] = "127.0.0.1"
    env["DISPLAY"] = env.get("DISPLAY") or ":1"
    nv_egl = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if "__EGL_VENDOR_LIBRARY_FILENAMES" not in env and nv_egl.exists():
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(nv_egl)
    base_paths = [str(MODELS_DIR), str(TB3_MODELS)]
    if CF_MODELS is not None and CF_MODELS.exists():
        base_paths.append(str(CF_MODELS))
    res_paths = list(base_paths)
    if env.get("GZ_SIM_RESOURCE_PATH"):
        res_paths.append(env["GZ_SIM_RESOURCE_PATH"])
    env["GZ_SIM_RESOURCE_PATH"] = ":".join(res_paths)
    env["SDF_PATH"] = ":".join(base_paths)
    return env


def make_camera_sdf(model_name: str, topic: str, cam_xyz: list[float], target_xyz: list[float], fov: float = 1.22) -> str:
    r, p, y = look_at_rpy(cam_xyz, target_xyz)
    return (
        f'    <model name="{model_name}">\n'
        "      <static>true</static>\n"
        f"      <pose>{cam_xyz[0]:.3f} {cam_xyz[1]:.3f} {cam_xyz[2]:.3f} {r:.4f} {p:.4f} {y:.4f}</pose>\n"
        '      <link name="cam_link">\n'
        f'        <sensor name="{model_name}_sensor" type="camera">\n'
        "          <always_on>1</always_on>\n"
        "          <update_rate>5</update_rate>\n"
        f"          <topic>{topic}</topic>\n"
        "          <camera>\n"
        f"            <horizontal_fov>{fov:.3f}</horizontal_fov>\n"
        "            <image><width>960</width><height>540</height><format>R8G8B8</format></image>\n"
        "            <clip><near>0.05</near><far>60.0</far></clip>\n"
        "          </camera>\n"
        "        </sensor>\n"
        "      </link>\n"
        "    </model>"
    )


def verify_single_world(world_name: str, cfg: dict, env: dict[str, str]) -> dict:
    sdf_path = WORLDS_DIR / f"{world_name}.sdf"
    if not sdf_path.exists():
        raise FileNotFoundError(f"Missing world SDF {sdf_path}")

    # 1. Schema validation
    chk = subprocess.run(["gz", "sdf", "-k", str(sdf_path)], env=env, capture_output=True, text=True, timeout=30)
    sdf_ok = (chk.returncode == 0) and ("Error" not in chk.stderr)

    # 2. Build verification wrapper SDF
    tb3 = cfg["tb3_spawn"]
    cf = cfg["cf_spawn"]
    ov_cam = cfg["cam_overview"]
    eye_cam = cfg["cam_eye"]

    extra_xml = "\n".join([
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
        make_camera_sdf("verify_cam_overview", f"/verify/{world_name}/overview", ov_cam["pos"], ov_cam["target"], fov=ov_cam.get("fov", 1.25)),
        make_camera_sdf("verify_cam_eye", f"/verify/{world_name}/eye", eye_cam["pos"], eye_cam["target"], fov=eye_cam.get("fov", 1.20)),
    ])

    raw_sdf = sdf_path.read_text(encoding="utf-8")
    wrapped_sdf = raw_sdf.replace("  </world>", extra_xml + "\n  </world>")
    tmp_sdf = Path(f"/tmp/gz_verify_{world_name}.sdf")
    tmp_sdf.write_text(wrapped_sdf, encoding="utf-8")

    # 3. Subscribe via gz.transport13
    lock = threading.Lock()
    state = {
        "sim_t": 0.0,
        "ov_frames": [],
        "eye_frames": [],
        "tb3_poses": [],
        "cf_poses": [],
    }

    def on_clock(msg: Clock) -> None:
        t = msg.sim.sec + msg.sim.nsec * 1e-9
        with lock:
            state["sim_t"] = max(state["sim_t"], t)

    def on_img(key: str):
        def _cb(msg: GzImage) -> None:
            if msg.width <= 0 or msg.height <= 0 or len(msg.data) != msg.width * msg.height * 3:
                return
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3)).copy()
            with lock:
                if len(state[key]) < 4:
                    state[key].append(arr)
        return _cb

    def on_pose(msg: Pose_V) -> None:
        with lock:
            t = state["sim_t"]
            for p in msg.pose:
                if p.name == "turtlebot3_burger":
                    state["tb3_poses"].append((t, p.position.x, p.position.y, p.position.z))
                elif p.name == "crazyflie":
                    state["cf_poses"].append((t, p.position.x, p.position.y, p.position.z))

    node = gzt.Node()
    node.subscribe(Clock, "/clock", on_clock)
    node.subscribe(GzImage, f"/verify/{world_name}/overview", on_img("ov_frames"))
    node.subscribe(GzImage, f"/verify/{world_name}/eye", on_img("eye_frames"))
    node.subscribe(Pose_V, f"/world/{world_name}/dynamic_pose/info", on_pose)

    t0 = time.monotonic()
    proc = subprocess.Popen(
        ["gz", "sim", "-s", "-r", "--headless-rendering", str(tmp_sdf)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            with lock:
                done = (
                    state["sim_t"] >= 1.6
                    and len(state["ov_frames"]) >= 2
                    and len(state["eye_frames"]) >= 2
                    and len(state["tb3_poses"]) >= 2
                    and len(state["cf_poses"]) >= 2
                )
            if done or proc.poll() is not None:
                break
            time.sleep(0.1)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                out, err = proc.communicate(timeout=6)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = proc.communicate(timeout=4)
        else:
            out, err = proc.communicate(timeout=4)
        wall_s = time.monotonic() - t0
        if tmp_sdf.exists():
            tmp_sdf.unlink()

    logs = out + "\n" + err
    crit_errs = [line.strip() for line in logs.splitlines() if CRITICAL_ERR_RE.search(line)]

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    ov_path = RENDERS_DIR / f"{world_name}_overview.png"
    eye_path = RENDERS_DIR / f"{world_name}_eye.png"

    ov_stats = {"ok": False, "mean": 0.0, "std": 0.0, "shape": None}
    eye_stats = {"ok": False, "mean": 0.0, "std": 0.0, "shape": None}

    if state["ov_frames"]:
        arr = state["ov_frames"][-1]
        Image.fromarray(arr).save(ov_path)
        m, s = float(arr.mean()), float(arr.std())
        ov_stats = {"ok": (30.0 <= m <= 235.0 and s > 20.0), "mean": round(m, 2), "std": round(s, 2), "shape": list(arr.shape)}

    if state["eye_frames"]:
        arr = state["eye_frames"][-1]
        Image.fromarray(arr).save(eye_path)
        m, s = float(arr.mean()), float(arr.std())
        eye_stats = {"ok": (30.0 <= m <= 235.0 and s > 20.0), "mean": round(m, 2), "std": round(s, 2), "shape": list(arr.shape)}

    def eval_robot(poses: list[tuple[float, float, float, float]], spawn_xy: list[float]) -> dict:
        if not poses:
            return {"ok": False, "reason": "no_pose_received"}
        _, fx, fy, fz = poses[-1]
        if any(math.isnan(v) or math.isinf(v) for v in (fx, fy, fz)):
            return {"ok": False, "reason": "nan_pose", "final": [fx, fy, fz]}
        drift = math.hypot(fx - spawn_xy[0], fy - spawn_xy[1])
        ok = (-0.02 <= fz <= 0.08) and (drift < 0.10)
        return {
            "ok": ok,
            "samples": len(poses),
            "final_xyz": [round(fx, 4), round(fy, 4), round(fz, 4)],
            "drift_m": round(drift, 4),
        }

    tb3_res = eval_robot(state["tb3_poses"], tb3[:2])
    cf_res = eval_robot(state["cf_poses"], cf[:2])

    passed = (
        sdf_ok
        and len(crit_errs) == 0
        and ov_stats["ok"]
        and eye_stats["ok"]
        and tb3_res["ok"]
        and cf_res["ok"]
    )

    return {
        "world": world_name,
        "passed": passed,
        "sdf_valid": sdf_ok,
        "sdf_check_stderr": chk.stderr.strip(),
        "critical_gz_errors": crit_errs,
        "sim_time_s": round(state["sim_t"], 3),
        "wall_time_s": round(wall_s, 2),
        "tb3_burger": tb3_res,
        "crazyflie": cf_res,
        "overview_img": str(ov_path),
        "overview_stats": ov_stats,
        "eye_img": str(eye_path),
        "eye_stats": eye_stats,
    }


def make_contact_sheet(reports: list[dict]) -> Path:
    tile_w, tile_h = 640, 360
    pad_x, pad_y = 14, 34
    cols, rows = 2, len(reports)
    canvas_w = cols * tile_w + (cols + 1) * pad_x
    canvas_h = rows * (tile_h + pad_y) + 20
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for r_idx, rep in enumerate(reports):
        y0 = 12 + r_idx * (tile_h + pad_y)
        status = "PASS" if rep["passed"] else "FAIL"
        tb3_z = rep["tb3_burger"].get("final_xyz", [0, 0, -9])[2]
        cf_z = rep["crazyflie"].get("final_xyz", [0, 0, -9])[2]
        header = (
            f"{rep['world']}  [{status}]  sim_t={rep['sim_time_s']}s  "
            f"TB3_z={tb3_z:.3f}m  CF_z={cf_z:.3f}m  "
            f"ov_mean={rep['overview_stats']['mean']} eye_mean={rep['eye_stats']['mean']}"
        )
        color = (120, 235, 140) if rep["passed"] else (255, 110, 110)
        draw.text((pad_x, y0 + 6), header, fill=color, font=font)

        for c_idx, key in enumerate(("overview_img", "eye_img")):
            x0 = pad_x + c_idx * (tile_w + pad_x)
            p = Path(rep[key])
            if p.exists():
                im = Image.open(p).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + 24))

    out_path = RENDERS_DIR / "all_5_worlds_contact_sheet.png"
    canvas.save(out_path, optimize=True)
    return out_path


def main() -> int:
    if not SPAWNS_JSON.exists():
        print(f"Missing {SPAWNS_JSON}", file=sys.stderr)
        return 1
    spawns = json.loads(SPAWNS_JSON.read_text(encoding="utf-8"))
    env = build_gz_env()
    reports = []
    all_ok = True

    for world_name, cfg in sorted(spawns.items()):
        rep = verify_single_world(world_name, cfg, env)
        reports.append(rep)
        all_ok = all_ok and rep["passed"]
        print(
            f"[{'PASS' if rep['passed'] else 'FAIL'}] {world_name:18s} "
            f"sdf={rep['sdf_valid']} errs={len(rep['critical_gz_errors'])} "
            f"tb3_z={rep['tb3_burger'].get('final_xyz', [0,0,0])[2]:.3f} "
            f"cf_z={rep['crazyflie'].get('final_xyz', [0,0,0])[2]:.3f} "
            f"ov=({rep['overview_stats']['mean']},{rep['overview_stats']['std']}) "
            f"eye=({rep['eye_stats']['mean']},{rep['eye_stats']['std']})"
        )
        if rep["critical_gz_errors"]:
            for e in rep["critical_gz_errors"][:5]:
                print("   GZ ERR:", e)

    sheet = make_contact_sheet(reports)
    rep_path = RENDERS_DIR / "verification_report.json"
    rep_path.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(f"\nContact sheet -> {sheet}")
    print(f"Report        -> {rep_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
