#!/usr/bin/env python3
"""Unified ROS 2 Jazzy Nav2 + Crazyflie 2.1 controller and telemetry runner."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateThroughPoses
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

BASE_DIR = Path(__file__).resolve().parent.parent
MISSIONS_JSON = BASE_DIR / "config" / "missions.json"


def yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    h = 0.5 * yaw
    return (0.0, 0.0, math.sin(h), math.cos(h))


def quat_to_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def eval_cf_pattern_and_vel(pat: dict, t: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    w = 2.0 * math.pi / pat["period"]
    phi = w * t + pat.get("phase", 0.0)
    cx, cy, cz = pat["center"]
    rx, ry, rz = pat["rx"], pat["ry"], pat["rz"]
    ptype = pat["type"]
    if ptype == "figure8":
        px = cx + rx * math.sin(phi)
        py = cy + ry * math.sin(2.0 * phi)
        pz = cz + rz * math.sin(2.0 * phi)
        vx = rx * w * math.cos(phi)
        vy = 2.0 * ry * w * math.cos(2.0 * phi)
        vz = 2.0 * rz * w * math.cos(2.0 * phi)
    elif ptype == "oval":
        px = cx + rx * math.cos(phi)
        py = cy + ry * math.sin(phi)
        pz = cz + rz * math.sin(2.0 * phi)
        vx = -rx * w * math.sin(phi)
        vy = ry * w * math.cos(phi)
        vz = 2.0 * rz * w * math.cos(2.0 * phi)
    elif ptype == "helix":
        px = cx + rx * math.cos(2.0 * phi)
        py = cy + ry * math.sin(2.0 * phi)
        pz = cz + rz * math.sin(phi)
        vx = -2.0 * rx * w * math.sin(2.0 * phi)
        vy = 2.0 * ry * w * math.cos(2.0 * phi)
        vz = rz * w * math.cos(phi)
    else:
        raise ValueError(f"Unknown pattern: {ptype}")
    return (px, py, pz), (vx, vy, vz)


class MissionRunner(Node):
    def __init__(self, world_name: str, mission: dict, ready_file: Path | None, start_signal_file: Path | None):
        super().__init__(
            "gazebo_envs_mission_runner",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.world_name = world_name
        self.mission = mission
        self.ready_file = ready_file
        self.start_signal_file = start_signal_file

        self.tb3_spawn = mission["tb3_spawn"]
        self.cf_spawn = mission["cf_spawn"]
        self.cf_pattern = mission["cf_pattern"]
        self.waypoints = mission["tb3_waypoints"]

        self.tb3_odom: tuple[float, float, float, float] | None = None
        self.cf_odom: tuple[float, float, float, float, float] | None = None
        self.last_scan: LaserScan | None = None
        self.has_map = False
        self.latest_plan_xy: list[list[float]] = []

        self.active = False
        self.t_start_wall: float | None = None
        self.cf_phase = "CLIMB"
        self.cf_climb_sim_t0: float | None = None
        self.cf_glide_sim_t0: float | None = None
        self.cf_glide_dur: float = 2.6
        self.cf_pat_sim_t0: float | None = None
        self.cf_prev_cmd: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.cf_tilt_deg: float = 0.0

        map_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            depth=1,
        )
        self.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos)
        self.create_subscription(Odometry, "/odom", self._on_tb3_odom, 20)
        self.create_subscription(Odometry, "/crazyflie/odom", self._on_cf_odom, 30)
        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.create_subscription(NavPath, "/plan", self._on_plan, 10)

        self.cf_cmd_pub = self.create_publisher(Twist, "/crazyflie/cmd_vel", 20)
        self.tf_static_pub = self.create_publisher(TFMessage, "/tf_static", map_qos)
        self.nav_client = ActionClient(self, NavigateThroughPoses, "navigate_through_poses")

        self.goal_handle = None
        self.goal_status = "IDLE"
        self.goal_done = False
        self.nav_loops = 0

    def _on_map(self, _msg: OccupancyGrid) -> None:
        self.has_map = True

    def _on_tb3_odom(self, msg: Odometry) -> None:
        ox = msg.pose.pose.position.x
        oy = msg.pose.pose.position.y
        oyaw = quat_to_yaw(msg.pose.pose.orientation)
        sx, sy, syaw = self.tb3_spawn
        c0, s0 = math.cos(syaw), math.sin(syaw)
        mx = sx + c0 * ox - s0 * oy
        my = sy + s0 * ox + c0 * oy
        myaw = wrap_pi(syaw + oyaw)
        vx = msg.twist.twist.linear.x
        self.tb3_odom = (mx, my, myaw, vx)

    def _on_cf_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(clamp(2.0 * (q.w * q.y - q.z * q.x), -1.0, 1.0))
        self.cf_tilt_deg = max(abs(math.degrees(roll)), abs(math.degrees(pitch)))
        yaw = quat_to_yaw(q)
        v = msg.twist.twist.linear
        speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
        self.cf_odom = (p.x, p.y, p.z, yaw, speed)

    def _on_scan(self, msg: LaserScan) -> None:
        self.last_scan = msg

    def _on_plan(self, msg: NavPath) -> None:
        pts: list[list[float]] = []
        last = None
        for ps in msg.poses:
            x = round(ps.pose.position.x, 3)
            y = round(ps.pose.position.y, 3)
            if last is None or math.hypot(x - last[0], y - last[1]) >= 0.08:
                pts.append([x, y])
                last = (x, y)
        if len(pts) > 120:
            step = max(1, len(pts) // 120)
            pts = pts[::step]
        self.latest_plan_xy = pts

    def scan_hits_map(self, max_pts: int = 72) -> list[list[float]]:
        if self.last_scan is None or self.tb3_odom is None:
            return []
        mx, my, myaw, _ = self.tb3_odom
        sc = self.last_scan
        # base_scan sits -0.032m along TB3 base_footprint +X
        sx = mx - 0.032 * math.cos(myaw)
        sy = my - 0.032 * math.sin(myaw)
        n = len(sc.ranges)
        if n == 0:
            return []
        step = max(1, n // max_pts)
        hits: list[list[float]] = []
        for i in range(0, n, step):
            r = sc.ranges[i]
            if not math.isfinite(r) or r < sc.range_min or r > sc.range_max - 0.05:
                continue
            ang = myaw + sc.angle_min + i * sc.angle_increment
            hx = sx + r * math.cos(ang)
            hy = sy + r * math.sin(ang)
            hits.append([round(hx, 3), round(hy, 3)])
        return hits

    def _publish_map_odom_tf(self) -> None:
        sx, sy, syaw = self.tb3_spawn
        qx, qy, qz, qw = yaw_to_quat(float(syaw))
        tf_msg = TFMessage()
        ts = TransformStamped()
        ts.header.stamp = self.get_clock().now().to_msg()
        ts.header.frame_id = "map"
        ts.child_frame_id = "odom"
        ts.transform.translation.x = float(sx)
        ts.transform.translation.y = float(sy)
        ts.transform.translation.z = 0.0
        ts.transform.rotation.x = qx
        ts.transform.rotation.y = qy
        ts.transform.rotation.z = qz
        ts.transform.rotation.w = qw
        tf_msg.transforms.append(ts)
        self.tf_static_pub.publish(tf_msg)

    def wait_for_stack(self, timeout_s: float = 45.0) -> None:
        deadline = time.monotonic() + timeout_s
        required_nodes = ["map_server", "planner_server", "controller_server", "bt_navigator"]
        clients = {n: self.create_client(GetState, f"/{n}/get_state") for n in required_nodes}

        while time.monotonic() < deadline:
            self._publish_map_odom_tf()
            rclpy.spin_once(self, timeout_sec=0.1)
            all_active = True
            for n, cli in clients.items():
                if not cli.service_is_ready():
                    all_active = False
                    break
                req = GetState.Request()
                fut = cli.call_async(req)
                t_wait = time.monotonic() + 0.6
                while not fut.done() and time.monotonic() < t_wait:
                    rclpy.spin_once(self, timeout_sec=0.05)
                if not fut.done() or fut.result().current_state.id != 3:
                    all_active = False
                    break
            sensors_ok = self.has_map and self.tb3_odom is not None and self.cf_odom is not None and self.last_scan is not None
            action_ok = self.nav_client.wait_for_server(timeout_sec=0.1)
            if all_active and sensors_ok and action_ok:
                for cli in clients.values():
                    self.destroy_client(cli)
                print(
                    f"[mission] Stack ready: map={self.has_map} tb3={self.tb3_odom[:2]} cf={self.cf_odom[:3]}",
                    flush=True,
                )
                return
            time.sleep(0.2)

        for cli in clients.values():
            self.destroy_client(cli)
        raise RuntimeError(
            f"Timed out waiting for Nav2/sensors (has_map={self.has_map}, tb3={self.tb3_odom is not None}, "
            f"cf={self.cf_odom is not None}, scan={self.last_scan is not None})"
        )

    def send_nav2_goal(self) -> None:
        poses: list[PoseStamped] = []
        stamp = self.get_clock().now().to_msg()
        for wx, wy, wyaw in self.waypoints:
            ps = PoseStamped()
            ps.header.frame_id = "map"
            ps.header.stamp = stamp
            ps.pose.position.x = float(wx)
            ps.pose.position.y = float(wy)
            ps.pose.position.z = 0.0
            qx, qy, qz, qw = yaw_to_quat(float(wyaw))
            ps.pose.orientation.x = qx
            ps.pose.orientation.y = qy
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw
            poses.append(ps)

        goal = NavigateThroughPoses.Goal()
        goal.poses = poses
        self.goal_done = False
        self.goal_status = "NAV2 RUNNING"
        send_fut = self.nav_client.send_goal_async(goal)
        t_end = time.monotonic() + 3.0
        while not send_fut.done() and time.monotonic() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not send_fut.done():
            self.goal_status = "GOAL SEND TIMEOUT"
            return
        gh = send_fut.result()
        if not gh.accepted:
            self.goal_status = "GOAL REJECTED"
            return
        self.goal_handle = gh
        res_fut = gh.get_result_async()

        def _done_cb(f):
            st = f.result().status
            self.goal_done = True
            if st == GoalStatus.STATUS_SUCCEEDED:
                self.nav_loops += 1
                self.goal_status = f"NAV2 REACHED ({self.nav_loops})"
            else:
                self.goal_status = f"NAV2 ST={st}"

        res_fut.add_done_callback(_done_cb)

    def compute_cf_cmd(self, sim_t: float) -> Twist:
        tw = Twist()
        if self.cf_odom is None:
            return tw
        cx, cy, cz, cyaw, _ = self.cf_odom
        p0, v0 = eval_cf_pattern_and_vel(self.cf_pattern, 0.0)
        sx, sy, _ = self.cf_spawn
        t_climb = 2.6

        if self.cf_phase == "CLIMB":
            if self.cf_climb_sim_t0 is None:
                self.cf_climb_sim_t0 = sim_t
            dt = max(0.0, sim_t - self.cf_climb_sim_t0)
            u = clamp(dt / t_climb, 0.0, 1.0)
            s = 0.5 - 0.5 * math.cos(math.pi * u)
            ds = (0.5 * math.pi * math.sin(math.pi * u)) / t_climb
            rx, ry, rz = sx, sy, 0.03 + s * (p0[2] - 0.03)
            vx_ff = 0.0
            vy_ff = 0.0
            vz_ff = ds * (p0[2] - 0.03)
            if dt >= t_climb and cz >= p0[2] - 0.15:
                self.cf_phase = "GLIDE"
                self.cf_glide_sim_t0 = sim_t
                self.cf_glide_dur = max(2.2, math.hypot(p0[0] - sx, p0[1] - sy) / 0.50)

        if self.cf_phase == "GLIDE":
            t_glide = self.cf_glide_dur
            dt = max(0.0, sim_t - (self.cf_glide_sim_t0 or sim_t))
            if dt >= t_glide:
                self.cf_phase = "PATROL"
                self.cf_pat_sim_t0 = sim_t
            else:
                u = clamp(dt / t_glide, 0.0, 1.0)
                h00 = 2.0 * u ** 3 - 3.0 * u ** 2 + 1.0
                dh00 = (6.0 * u ** 2 - 6.0 * u) / t_glide
                h01 = -2.0 * u ** 3 + 3.0 * u ** 2
                dh01 = (-6.0 * u ** 2 + 6.0 * u) / t_glide
                h11 = u ** 3 - u ** 2
                dh11 = (3.0 * u ** 2 - 2.0 * u) / t_glide
                p_start = (sx, sy, p0[2])
                rx = h00 * p_start[0] + h01 * p0[0] + h11 * t_glide * v0[0]
                ry = h00 * p_start[1] + h01 * p0[1] + h11 * t_glide * v0[1]
                rz = h00 * p_start[2] + h01 * p0[2] + h11 * t_glide * v0[2]
                vx_ff = dh00 * p_start[0] + dh01 * p0[0] + dh11 * t_glide * v0[0]
                vy_ff = dh00 * p_start[1] + dh01 * p0[1] + dh11 * t_glide * v0[1]
                vz_ff = dh00 * p_start[2] + dh01 * p0[2] + dh11 * t_glide * v0[2]

        if self.cf_phase == "PATROL":
            pat_t = max(0.0, sim_t - (self.cf_pat_sim_t0 or sim_t))
            (rx, ry, rz), (vx_ff, vy_ff, vz_ff) = eval_cf_pattern_and_vel(self.cf_pattern, pat_t)

        vx_w = vx_ff + 1.1 * (rx - cx)
        vy_w = vy_ff + 1.1 * (ry - cy)
        vz_w = vz_ff + 1.2 * (rz - cz)

        v_xy = math.hypot(vx_w, vy_w)
        if v_xy > 0.85:
            scale = 0.85 / v_xy
            vx_w *= scale
            vy_w *= scale
        vz_w = clamp(vz_w, -0.45, 0.65)

        c_y, s_y = math.cos(cyaw), math.sin(cyaw)
        bx = float(c_y * vx_w + s_y * vy_w)
        by = float(-s_y * vx_w + c_y * vy_w)
        wz = 0.0
        if v_xy > 0.15:
            des_yaw = math.atan2(vy_w, vx_w)
            wz = float(clamp(0.6 * wrap_pi(des_yaw - cyaw), -0.45, 0.45))

        tgt = [bx, by, float(vz_w), wz]
        lims = [0.035, 0.035, 0.030, 0.025]
        for idx in range(4):
            self.cf_prev_cmd[idx] += clamp(tgt[idx] - self.cf_prev_cmd[idx], -lims[idx], lims[idx])

        tw.linear.x, tw.linear.y, tw.linear.z, tw.angular.z = self.cf_prev_cmd
        return tw


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ROS 2 Nav2 + Crazyflie flight pattern with live telemetry")
    parser.add_argument("--world", required=True)
    parser.add_argument("--duration", type=float, default=19.0)
    parser.add_argument("--ready-file", type=Path, default=None)
    parser.add_argument("--start-signal-file", type=Path, default=None)
    parser.add_argument("--telemetry-out", type=Path, required=True)
    args = parser.parse_args()

    missions = json.loads(MISSIONS_JSON.read_text(encoding="utf-8"))
    if args.world not in missions:
        print(f"Unknown world {args.world}", file=sys.stderr)
        return 1
    mission = missions[args.world]

    rclpy.init()
    node = MissionRunner(args.world, mission, args.ready_file, args.start_signal_file)

    try:
        node.wait_for_stack(timeout_s=50.0)
        if args.ready_file is not None:
            args.ready_file.parent.mkdir(parents=True, exist_ok=True)
            args.ready_file.write_text("ready\n", encoding="utf-8")

        if args.start_signal_file is not None:
            t_wait = time.monotonic() + 25.0
            while not args.start_signal_file.exists() and time.monotonic() < t_wait:
                rclpy.spin_once(node, timeout_sec=0.05)

        clk_wait = time.monotonic() + 5.0
        while node.get_clock().now().nanoseconds == 0 and time.monotonic() < clk_wait:
            rclpy.spin_once(node, timeout_sec=0.05)

        t0_wall = time.monotonic()
        sim_t0 = node.get_clock().now().nanoseconds * 1e-9
        node.send_nav2_goal()

        args.telemetry_out.parent.mkdir(parents=True, exist_ok=True)
        tel_f = open(args.telemetry_out, "w", encoding="utf-8")

        next_ctrl = t0_wall
        next_log = t0_wall
        max_plan_pts = 0
        tb3_travel = 0.0
        cf_travel_3d = 0.0
        cf_max_z = 0.0
        cf_max_tilt_deg = 0.0
        prev_tb3 = node.tb3_odom[:2] if node.tb3_odom else None
        prev_cf = node.cf_odom[:3] if node.cf_odom else None
        wall_cap = max(90.0, args.duration * 4.0)

        while True:
            rclpy.spin_once(node, timeout_sec=0.015)
            now = time.monotonic()
            sim_t = node.get_clock().now().nanoseconds * 1e-9
            t_rel = max(0.0, sim_t - sim_t0)
            if t_rel >= args.duration or (now - t0_wall) >= wall_cap:
                break

            if node.goal_done and args.duration - t_rel > 2.5:
                node.send_nav2_goal()

            if now >= next_ctrl:
                next_ctrl = now + 0.025
                node.cf_cmd_pub.publish(node.compute_cf_cmd(sim_t))

                if node.tb3_odom is not None:
                    cur_tb3 = node.tb3_odom[:2]
                    if prev_tb3 is not None:
                        tb3_travel += math.hypot(cur_tb3[0] - prev_tb3[0], cur_tb3[1] - prev_tb3[1])
                    prev_tb3 = cur_tb3
                if node.cf_odom is not None:
                    cur_cf = node.cf_odom[:3]
                    cf_max_z = max(cf_max_z, cur_cf[2])
                    if t_rel > 0.5:
                        cf_max_tilt_deg = max(cf_max_tilt_deg, node.cf_tilt_deg)
                    if prev_cf is not None:
                        cf_travel_3d += math.sqrt(
                            (cur_cf[0] - prev_cf[0]) ** 2 + (cur_cf[1] - prev_cf[1]) ** 2 + (cur_cf[2] - prev_cf[2]) ** 2
                        )
                    prev_cf = cur_cf

            if now >= next_log:
                next_log = now + 0.05
                max_plan_pts = max(max_plan_pts, len(node.latest_plan_xy))
                rec = {
                    "t": round(t_rel, 3),
                    "tb3": [round(x, 3) for x in node.tb3_odom] if node.tb3_odom else None,
                    "cf": [round(x, 3) for x in node.cf_odom] if node.cf_odom else None,
                    "nav2_status": node.goal_status,
                }
                tel_f.write(json.dumps(rec) + "\n")

        tel_f.close()
        node.cf_cmd_pub.publish(Twist())
        if node.goal_handle is not None and not node.goal_done:
            node.goal_handle.cancel_goal_async()
            rclpy.spin_once(node, timeout_sec=0.1)

        summary = {
            "world": args.world,
            "duration_s": round(args.duration, 2),
            "tb3_travel_m": round(tb3_travel, 3),
            "cf_max_z_m": round(cf_max_z, 3),
            "cf_travel_3d_m": round(cf_travel_3d, 3),
            "cf_max_tilt_deg": round(cf_max_tilt_deg, 1),
            "max_plan_pts": max_plan_pts,
            "final_nav2_status": node.goal_status,
        }
        print("SUMMARY " + json.dumps(summary), flush=True)
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
