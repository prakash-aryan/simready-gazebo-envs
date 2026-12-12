#!/usr/bin/env python3
"""Generate exact 2D Nav2 occupancy grids (PGM + YAML) and verified dual-robot missions."""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
ASSETS_META = BASE_DIR / "assets_meta.json"
USD_TEX_DIR = BASE_DIR / "usd" / "textures"
WORLDS_DIR = BASE_DIR / "worlds"
MAPS_DIR = BASE_DIR / "maps"
CONFIG_DIR = BASE_DIR / "config"

sys.path.insert(0, str(SCRIPTS_DIR))
import build_usd_worlds as buw  # noqa: E402

MAP_RES = 0.05
MAP_PAD = 0.50
TB3_MIN_CLEAR_M = 0.22
CF_MIN_CLEAR_M = 0.32

MISSIONS_DEF = {
    "01_warehouse": {
        "title": "01 Distribution Warehouse",
        "subtitle": "TB3 Nav2 Multi-Aisle + CF2.1BL Figure-8 Patrol",
        "tb3_waypoints": [
            [-3.45, -1.65, 0.0],
            [-0.90, -1.55, 0.0],
            [1.35, -1.55, 1.57],
            [1.35, 1.65, 3.14],
            [-1.30, 1.70, 3.14],
        ],
        "cf_pattern": {
            "name": "Figure-8 Dock Patrol",
            "type": "figure8",
            "center": [2.20, -0.15, 1.62],
            "rx": 0.95,
            "ry": 1.05,
            "rz": 0.16,
            "period": 18.0,
            "phase": 0.45,
        },
    },
    "02_hospital": {
        "title": "02 Clinical Ward & Nurse Hub",
        "subtitle": "TB3 Nav2 Corridor Loop + CF2.1BL Oval Ward Patrol",
        "tb3_waypoints": [
            [-3.15, 0.05, 0.0],
            [-1.20, 0.15, 0.0],
            [1.85, 0.10, 0.0],
            [3.25, -0.75, -1.57],
            [1.20, -2.55, 3.14],
        ],
        "cf_pattern": {
            "name": "Elevated Oval Ward Patrol",
            "type": "oval",
            "center": [0.15, -1.10, 1.75],
            "rx": 2.15,
            "ry": 0.85,
            "rz": 0.14,
            "period": 19.0,
            "phase": -0.55,
        },
    },
    "03_office": {
        "title": "03 Studio Office & Glass Room",
        "subtitle": "TB3 Nav2 Island-to-Suite + CF2.1BL Wave Figure-8",
        "tb3_waypoints": [
            [-0.85, -2.30, 0.0],
            [0.85, -2.10, 1.57],
            [0.65, 0.35, 1.57],
            [0.65, 2.25, 3.14],
            [-2.20, 2.35, 3.14],
        ],
        "cf_pattern": {
            "name": "Studio Wave Figure-8",
            "type": "figure8",
            "center": [-0.35, -1.35, 1.72],
            "rx": 1.75,
            "ry": 0.80,
            "rz": 0.15,
            "period": 19.0,
            "phase": 0.48,
        },
    },
    "04_workshop_lab": {
        "title": "04 Robotics MoCap Lab & Cell",
        "subtitle": "TB3 Nav2 Truss-to-Cell + CF2.1BL 3D Vertical Helix",
        "tb3_waypoints": [
            [0.10, -0.35, -1.57],
            [0.05, -2.00, 3.14],
            [-3.20, -1.95, 1.57],
            [-3.20, 1.35, 0.0],
            [-0.85, 1.75, 0.0],
        ],
        "cf_pattern": {
            "name": "MoCap 3D Vertical Helix",
            "type": "helix",
            "center": [-0.95, -0.15, 1.55],
            "rx": 0.95,
            "ry": 0.75,
            "rz": 0.32,
            "period": 19.0,
            "phase": 0.18,
        },
    },
    "05_cafe_lounge": {
        "title": "05 Boutique Cafe & Bistro",
        "subtitle": "TB3 Nav2 Bistro Floor + CF2.1BL Clerestory Figure-8",
        "tb3_waypoints": [
            [0.05, -0.65, 0.0],
            [1.60, -0.55, -0.30],
            [3.35, -0.25, 1.57],
            [3.20, 1.55, 3.14],
            [0.35, 1.70, 3.14],
        ],
        "cf_pattern": {
            "name": "Bistro Clerestory Figure-8",
            "type": "figure8",
            "center": [0.65, -0.65, 1.62],
            "rx": 1.80,
            "ry": 0.85,
            "rz": 0.15,
            "period": 19.0,
            "phase": 1.35,
        },
    },
}


def eval_cf_pattern(pat: dict, t: float) -> tuple[float, float, float]:
    phi = 2.0 * math.pi * t / pat["period"] + pat.get("phase", 0.0)
    cx, cy, cz = pat["center"]
    rx, ry, rz = pat["rx"], pat["ry"], pat["rz"]
    ptype = pat["type"]
    if ptype == "figure8":
        x = cx + rx * math.sin(phi)
        y = cy + ry * math.sin(2.0 * phi)
        z = cz + rz * math.sin(2.0 * phi)
    elif ptype == "oval":
        x = cx + rx * math.cos(phi)
        y = cy + ry * math.sin(phi)
        z = cz + rz * math.sin(2.0 * phi)
    elif ptype == "helix":
        x = cx + rx * math.cos(2.0 * phi)
        y = cy + ry * math.sin(2.0 * phi)
        z = cz + rz * math.sin(phi)
    else:
        raise ValueError(f"Unknown pattern type: {ptype}")
    return (x, y, z)


def rasterize_map(geo: dict, out_pgm: Path, out_yaml: Path) -> dict:
    W, D, _ = geo["size"]
    nx = int(round((W + 2.0 * MAP_PAD) / MAP_RES))
    ny = int(round((D + 2.0 * MAP_PAD) / MAP_RES))
    ox = -W * 0.5 - MAP_PAD
    oy = -D * 0.5 - MAP_PAD

    xs = ox + (np.arange(nx, dtype=np.float64) + 0.5) * MAP_RES
    ys = oy + (ny - 0.5 - np.arange(ny, dtype=np.float64)) * MAP_RES
    gx, gy = np.meshgrid(xs, ys)

    grid = np.zeros((ny, nx), dtype=np.uint8)
    interior = (np.abs(gx) <= W * 0.5 - 0.02) & (np.abs(gy) <= D * 0.5 - 0.02)
    grid[interior] = 254

    margin = 0.02
    for wx, wy, whx, why in geo["wall_boxes"]:
        occ = (np.abs(gx - wx) <= whx + margin) & (np.abs(gy - wy) <= why + margin)
        grid[occ] = 0

    for _, cx, cy, hx, hy, yaw_deg in geo["floor_obbs"]:
        r = math.radians(yaw_deg)
        c, s = math.cos(r), math.sin(r)
        dx = gx - cx
        dy = gy - cy
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        occ = (np.abs(lx) <= hx + margin) & (np.abs(ly) <= hy + margin)
        grid[occ] = 0

    with open(out_pgm, "wb") as f:
        f.write(f"P5\n{nx} {ny}\n255\n".encode("ascii"))
        f.write(grid.tobytes())

    yaml_text = "\n".join([
        f"image: {out_pgm.name}",
        "mode: trinary",
        f"resolution: {MAP_RES:.2f}",
        f"origin: [{ox:.4f}, {oy:.4f}, 0.0]",
        "negate: 0",
        "occupied_thresh: 0.65",
        "free_thresh: 0.25",
        "",
    ])
    out_yaml.write_text(yaml_text, encoding="utf-8")

    return {"grid": grid, "nx": nx, "ny": ny, "origin_x": ox, "origin_y": oy, "res": MAP_RES}


def world_to_rc(wx: float, wy: float, m: dict) -> tuple[int, int]:
    c = int(math.floor((wx - m["origin_x"]) / m["res"]))
    r = m["ny"] - 1 - int(math.floor((wy - m["origin_y"]) / m["res"]))
    return max(0, min(m["ny"] - 1, r)), max(0, min(m["nx"] - 1, c))


def rc_to_world(r: int, c: int, m: dict) -> tuple[float, float]:
    wx = m["origin_x"] + (c + 0.5) * m["res"]
    wy = m["origin_y"] + (m["ny"] - 0.5 - r) * m["res"]
    return wx, wy


def bfs_reachable(traversable: np.ndarray, start_rc: tuple[int, int], goal_rc: tuple[int, int]) -> bool:
    if not traversable[start_rc] or not traversable[goal_rc]:
        return False
    ny, nx = traversable.shape
    seen = np.zeros((ny, nx), dtype=bool)
    seen[start_rc] = True
    q = deque([start_rc])
    while q:
        r, c = q.popleft()
        if (r, c) == goal_rc:
            return True
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < ny and 0 <= nc < nx and not seen[nr, nc] and traversable[nr, nc]:
                seen[nr, nc] = True
                q.append((nr, nc))
    return False


def nudge_if_needed(wx: float, wy: float, edt_m: np.ndarray, traversable: np.ndarray, m: dict, anchor_rc: tuple[int, int]) -> tuple[float, float, float]:
    r0, c0 = world_to_rc(wx, wy, m)
    d0 = float(edt_m[r0, c0])
    if d0 >= TB3_MIN_CLEAR_M and bfs_reachable(traversable, anchor_rc, (r0, c0)):
        return wx, wy, d0

    best = None
    best_score = -1.0
    max_cells = int(round(0.55 / m["res"]))
    for dr in range(-max_cells, max_cells + 1):
        for dc in range(-max_cells, max_cells + 1):
            r, c = r0 + dr, c0 + dc
            if not (0 <= r < m["ny"] and 0 <= c < m["nx"]):
                continue
            d = float(edt_m[r, c])
            if d < TB3_MIN_CLEAR_M:
                continue
            if not bfs_reachable(traversable, anchor_rc, (r, c)):
                continue
            dist_pen = math.hypot(dr, dc) * m["res"]
            score = d - 0.35 * dist_pen
            if score > best_score:
                best_score = score
                best = (r, c, d)
    if best is None:
        raise RuntimeError(f"Could not find clear reachable waypoint near ({wx:.2f}, {wy:.2f}), edt={d0:.2f}m")
    nx_w, ny_w = rc_to_world(best[0], best[1], m)
    return round(nx_w, 3), round(ny_w, 3), best[2]


def point_obb_distance_3d(px: float, py: float, pz: float, obb: dict) -> float:
    dx = px - obb["cx"]
    dy = py - obb["cy"]
    r = math.radians(obb["yaw"])
    c, s = math.cos(r), math.sin(r)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    qx = max(-obb["hx"], min(obb["hx"], lx))
    qy = max(-obb["hy"], min(obb["hy"], ly))
    qz = max(obb["z_min"], min(obb["z_max"], pz))
    return math.sqrt((lx - qx) ** 2 + (ly - qy) ** 2 + (pz - qz) ** 2)


def verify_cf_3d(world_name: str, cf_spawn: list[float], pat: dict, geo: dict) -> float:
    W, D, H = geo["size"]
    obbs = geo["obbs_3d"]
    pts: list[tuple[float, float, float]] = []

    # Climb above spawn + linear glide to pattern t=0
    p0 = eval_cf_pattern(pat, 0.0)
    for alpha in np.linspace(0.15, 1.0, 12):
        pts.append((cf_spawn[0], cf_spawn[1], 0.25 + alpha * (p0[2] - 0.25)))
    for alpha in np.linspace(0.0, 1.0, 20):
        pts.append((
            cf_spawn[0] + alpha * (p0[0] - cf_spawn[0]),
            cf_spawn[1] + alpha * (p0[1] - cf_spawn[1]),
            p0[2],
        ))
    # Full periodic trajectory
    for t in np.linspace(0.0, pat["period"], 120):
        pts.append(eval_cf_pattern(pat, float(t)))

    min_clr = 999.0
    worst_lbl = "none"
    for px, py, pz in pts:
        wall_clr = min(W * 0.5 - abs(px), D * 0.5 - abs(py), H - pz)
        if wall_clr < min_clr:
            min_clr = wall_clr
            worst_lbl = "room_bounds"
        for obb in obbs:
            d = point_obb_distance_3d(px, py, pz, obb)
            if d < min_clr:
                min_clr = d
                worst_lbl = obb["label"]
    if min_clr < CF_MIN_CLEAR_M:
        raise RuntimeError(f"[{world_name}] CF 3D clearance too small: {min_clr:.3f}m near {worst_lbl}")
    return min_clr


def main() -> int:
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads(ASSETS_META.read_text(encoding="utf-8"))
    spawns = json.loads((WORLDS_DIR / "spawn_points.json").read_text(encoding="utf-8"))
    tex = {p.stem: p for p in USD_TEX_DIR.glob("*.png")}

    geo_by_world: dict = {}
    buw.build_all(meta, tex, in_memory=True, collect_geo=geo_by_world)

    missions_out: dict = {}
    for wname, cfg in MISSIONS_DEF.items():
        geo = geo_by_world[wname]
        sp = spawns[wname]
        pgm_path = MAPS_DIR / f"{wname}.pgm"
        yaml_path = MAPS_DIR / f"{wname}.yaml"
        m = rasterize_map(geo, pgm_path, yaml_path)

        edt_m = distance_transform_edt(m["grid"] == 254) * m["res"]
        traversable = edt_m >= 0.16

        tb3_sp = sp["tb3_spawn"]
        sr, sc = world_to_rc(tb3_sp[0], tb3_sp[1], m)
        sp_clr = float(edt_m[sr, sc])
        if sp_clr < TB3_MIN_CLEAR_M:
            raise RuntimeError(f"[{wname}] TB3 spawn clearance {sp_clr:.2f}m < {TB3_MIN_CLEAR_M}m")

        wps_checked = []
        min_wp_clr = sp_clr
        for wx, wy, wyaw in cfg["tb3_waypoints"]:
            nx_w, ny_w, clr = nudge_if_needed(wx, wy, edt_m, traversable, m, (sr, sc))
            min_wp_clr = min(min_wp_clr, clr)
            wps_checked.append([nx_w, ny_w, wyaw])

        cf_clr = verify_cf_3d(wname, sp["cf_spawn"], cfg["cf_pattern"], geo)

        missions_out[wname] = {
            "title": cfg["title"],
            "subtitle": cfg["subtitle"],
            "map_yaml": str(yaml_path.relative_to(BASE_DIR)),
            "map_pgm": str(pgm_path.relative_to(BASE_DIR)),
            "world_size": geo["size"],
            "tb3_spawn": tb3_sp,
            "cf_spawn": sp["cf_spawn"],
            "tb3_waypoints": wps_checked,
            "cf_pattern": cfg["cf_pattern"],
            "tb3_min_clearance_m": round(min_wp_clr, 3),
            "cf_min_clearance_m": round(cf_clr, 3),
        }
        print(
            f"PASS  {wname:16s}  map={m['nx']}x{m['ny']}  "
            f"tb3_clr={min_wp_clr:.2f}m ({len(wps_checked)} wps)  "
            f"cf_clr={cf_clr:.2f}m ({cfg['cf_pattern']['type']})"
        )

    out_json = CONFIG_DIR / "missions.json"
    out_json.write_text(json.dumps(missions_out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
