# SimReady Gazebo Environments

Five compact indoor Gazebo Harmonic (`gz-sim 8.15.0`, `sdformat 14.9.0`) environments built from NVIDIA SimReady OpenUSD assets (`nvidia/simready-assets`), packaged with a self-contained physics-tuned Crazyflie 2.1 Brushless (`crazyflie_cf21bl`) model, 2D Nav2 occupancy maps, ROS 2 Jazzy launch files, autonomous dual-robot mission scripts and an OpenUSD-to-Gazebo conversion pipeline.

![Combined 5-world ROS 2 Nav2 and Crazyflie highlights](gifs/all_5_worlds_nav2_cf_highlights.gif)

## Environment Summary

Each world uses realistic indoor architectural zoning with perimeter walls, procedural PBR flooring, lighting and collision-checked clearances for **TurtleBot3 Burger** (`tb3_spawn`) and **Crazyflie 2.1 Brushless** (`cf_spawn`).

| World | Size (m) | Props | TB3 Spawn `(x, y, yaw)` | CF2.1BL Spawn `(x, y, yaw)` | TB3 Nav2 Travel | CF 3D Flight (Max Tilt) |
|---|---|---:|---|---|---:|---:|
| [`01_warehouse`](worlds/01_warehouse.sdf) | `10.2 x 8.0 x 3.3` | 31 | `(-3.65, -0.45, -1.57)` | `(2.95, 0.00, 3.14)` | `4.999 m` | `10.325 m` (`8.8 deg`) |
| [`02_hospital`](worlds/02_hospital.sdf) | `10.0 x 7.8 x 3.0` | 20 | `(-3.05, -1.35, 0.00)` | `(3.15, -1.95, 3.14)` | `4.541 m` | `10.579 m` (`12.5 deg`) |
| [`03_office`](worlds/03_office.sdf) | `9.6 x 7.6 x 2.9` | 29 | `(-3.30, -2.25, 0.00)` | `(0.65, -2.55, 1.57)` | `6.143 m` | `10.928 m` (`8.4 deg`) |
| [`04_workshop_lab`](worlds/04_workshop_lab.sdf) | `9.8 x 7.8 x 3.1` | 22 | `(-1.75, -0.15, 0.00)` | `(0.05, 0.05, 0.00)` | `6.510 m` | `10.595 m` (`8.4 deg`) |
| [`05_cafe_lounge`](worlds/05_cafe_lounge.sdf) | `9.2 x 7.4 x 2.9` | 27 | `(-1.45, -0.55, 0.00)` | `(3.15, -0.35, 3.14)` | `6.492 m` | `11.136 m` (`9.2 deg`) |

---

## Live Nav2 + Crazyflie GIF Showcase

Every GIF below is recorded directly from Gazebo Harmonic Ogre2 headless rendering (`1600x900` supersampled to `1280x720` MP4 then downsampled to `640x360` at `20 fps`) while **TurtleBot3 Burger** navigates 5 verified waypoints via ROS 2 Jazzy Nav2 (`NavigateThroughPoses`) and **Crazyflie 2.1** executes simultaneous 3D trajectories.

### 1. Distribution Warehouse (`01_warehouse`)

- **Layout:** Central selective racking island, yellow floor safety lanes, loading dock pallets, drum storage, traffic cones and packing cell.
- **Missions:** TB3 runs a 5-waypoint multi-aisle Nav2 path (`0.38 m` minimum clearance, `4.999 m` traveled) while CF2.1BL flies a `Figure-8 Dock Patrol` up to `1.766 m` (`10.325 m` 3D travel, `8.8 deg` max tilt).
- **Files:** [worlds/01_warehouse.sdf](worlds/01_warehouse.sdf) | [usd/01_warehouse.usda](usd/01_warehouse.usda) | [maps/01_warehouse.yaml](maps/01_warehouse.yaml)

![01 Warehouse Nav2 and Crazyflie demo](gifs/01_warehouse_nav2_cf.gif)

### 2. Clinical Ward & Nurse Hub (`02_hospital`)

- **Layout:** Central nurse station island, perimeter looping corridors, two glass-partitioned patient bays with hospital beds, monitors, ultrasound cart and waiting lounge.
- **Missions:** TB3 patrols the main corridor loop (`4.541 m` traveled) while CF2.1BL runs an `Elevated Oval Ward Patrol` up to `1.875 m` (`10.579 m` 3D travel, `12.5 deg` max tilt).
- **Files:** [worlds/02_hospital.sdf](worlds/02_hospital.sdf) | [usd/02_hospital.usda](usd/02_hospital.usda) | [maps/02_hospital.yaml](maps/02_hospital.yaml)

![02 Hospital Nav2 and Crazyflie demo](gifs/02_hospital_nav2_cf.gif)

### 3. Studio Office & Glass Meeting Room (`03_office`)

- **Layout:** 4-seat central workstation island with dual monitors and keyboards, glass conference room, sofa lounge, filing cabinets and printer credenza.
- **Missions:** TB3 navigates from the desk island into the rear suite (`6.143 m` traveled) while CF2.1BL executes a `Studio Wave Figure-8` (`1.834 m` max height, `10.928 m` 3D travel, `8.4 deg` max tilt).
- **Files:** [worlds/03_office.sdf](worlds/03_office.sdf) | [usd/03_office.usda](usd/03_office.usda) | [maps/03_office.yaml](maps/03_office.yaml)

![03 Office Nav2 and Crazyflie demo](gifs/03_office_nav2_cf.gif)

### 4. Robotics MoCap Lab & Assembly Cell (`04_workshop_lab`)

- **Layout:** Central aluminum motion-capture truss arena, safety-fenced conveyor belt cell, heavy workbenches, tool carts, flammable cabinet and fire extinguisher.
- **Missions:** TB3 routes around the MoCap arena to the fabrication zone (`6.510 m` traveled) while CF2.1BL climbs a `MoCap 3D Vertical Helix` (`1.837 m` max height, `10.595 m` 3D travel, `8.4 deg` max tilt).
- **Files:** [worlds/04_workshop_lab.sdf](worlds/04_workshop_lab.sdf) | [usd/04_workshop_lab.usda](usd/04_workshop_lab.usda) | [maps/04_workshop_lab.yaml](maps/04_workshop_lab.yaml)

![04 Workshop Lab Nav2 and Crazyflie demo](gifs/04_workshop_lab_nav2_cf.gif)

### 5. Boutique Cafe & Lounge (`05_cafe_lounge`)

- **Layout:** Corner barista bar with pendant lamps, refrigerator and microwave, staggered bistro tables with cups and bowls, sofa corner and glass storefront.
- **Missions:** TB3 crosses the cafe floor around tables (`6.492 m` traveled) while CF2.1BL flies a `Bistro Clerestory Figure-8` (`1.720 m` max height, `11.136 m` 3D travel, `9.2 deg` max tilt).
- **Files:** [worlds/05_cafe_lounge.sdf](worlds/05_cafe_lounge.sdf) | [usd/05_cafe_lounge.usda](usd/05_cafe_lounge.usda) | [maps/05_cafe_lounge.yaml](maps/05_cafe_lounge.yaml)

![05 Cafe Lounge Nav2 and Crazyflie demo](gifs/05_cafe_lounge_nav2_cf.gif)

### Multi-World Overview Renders

![All 5 Gazebo Harmonic worlds overview and eye-level renders](renders/all_5_worlds_contact_sheet.png)

---

## How to Run These Environments in Gazebo Harmonic

### 1. Clone the Repository

```bash
git clone https://github.com/prakash-aryan/simready-gazebo-envs.git
cd simready-gazebo-envs
```

### 2. Prerequisites

Tested on **Ubuntu 24.04 LTS** with **Gazebo Harmonic (`gz-sim 8.15.0`)** and **ROS 2 Jazzy**:

```bash
sudo apt update && sudo apt install -y \
  gz-harmonic \
  ros-jazzy-desktop \
  ros-jazzy-ros-gz \
  ros-jazzy-turtlebot3-gazebo \
  ros-jazzy-navigation2 \
  ros-jazzy-nav2-bringup \
  ros-jazzy-rmw-cyclonedds-cpp
```

Python runtime dependencies for verification and map generation:

```bash
pip install numpy pillow scipy
```

If you also want to regenerate `.usda` scenes or convert custom `.usd` files into Gazebo models:

```bash
pip install usd-core trimesh huggingface_hub
```

### 3. Launch Any Environment in Gazebo Harmonic

Use [`scripts/launch_world.sh`](scripts/launch_world.sh) to configure `GZ_SIM_RESOURCE_PATH`, `SDF_PATH` and `GZ_IP=127.0.0.1` automatically.

Open an environment alone:

```bash
./scripts/launch_world.sh 01_warehouse
```

Open an environment with both **TurtleBot3 Burger** and **Crazyflie 2.1 Brushless** spawned at verified collision-free coordinates from [`worlds/spawn_points.json`](worlds/spawn_points.json):

```bash
./scripts/launch_world.sh 01_warehouse --with-robots
```

Valid world names are `01_warehouse`, `02_hospital`, `03_office`, `04_workshop_lab` and `05_cafe_lounge`.

To include these worlds or the 66 Gazebo models in your own Gazebo project directly without the helper script:

```bash
export GZ_IP=127.0.0.1
export GZ_SIM_RESOURCE_PATH="$(pwd)/models:/opt/ros/jazzy/share/turtlebot3_gazebo/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export SDF_PATH="$(pwd)/models:/opt/ros/jazzy/share/turtlebot3_gazebo/models${SDF_PATH:+:$SDF_PATH}"
gz sim -r worlds/01_warehouse.sdf
```

The bundled [`models/crazyflie_cf21bl`](models/crazyflie_cf21bl) model packs all Bitcraze `.dae` meshes under [`models/crazyflie_cf21bl/meshes`](models/crazyflie_cf21bl/meshes) and requires no external workspace install. If your system stores TurtleBot3 models in a custom folder, export `TB3_MODELS_PATH=/path/to/turtlebot3/models`.

### 4. Run ROS 2 Jazzy Nav2 + Crazyflie Autonomous Missions

Launch Gazebo with robots in Terminal 1:

```bash
./scripts/launch_world.sh 01_warehouse --with-robots
```

Start the `ros_gz_bridge` and Nav2 lifecycle stack over CycloneDDS in Terminal 2 (replace `tb3_x`, `tb3_y` and `tb3_yaw` using [`worlds/spawn_points.json`](worlds/spawn_points.json) if running another world):

```bash
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 launch launch/nav2_tb3_demo.launch.py \
  map:="$(pwd)/maps/01_warehouse.yaml" \
  tb3_x:=-3.65 tb3_y:=-0.45 tb3_yaw:=-1.57
```

Run the unified mission controller in Terminal 3 once Nav2 activates:

```bash
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
python3 scripts/mission_runner.py --world 01_warehouse --duration 25
```

> **Indoor Crazyflie Stability Note:** Standard upstream `crazyflie/model.sdf` uses `rotorDragCoefficient = 8.06428e-05` and `velocityGain = 1.25 1.25 0.2425`, which produces excessive pitch tilt during tight indoor flight. [`models/crazyflie_cf21bl/model.sdf`](models/crazyflie_cf21bl/model.sdf) tunes these to `rotorDragCoefficient = 6.0e-06` and `velocityGain = 0.18 0.18 0.2425` paired with a cosine climb, C1 cubic Hermite glide and acceleration-slew-limited controller in [`scripts/mission_runner.py`](scripts/mission_runner.py), keeping tilt within `8.4 to 12.5 deg`.

### 5. Regenerate Worlds From OpenUSD or Convert Custom USD Scenes

To reproduce the entire dataset download, OpenUSD scene assembly, SDF conversion and map generation from scratch (requires ~550 MB free for `assets_simready/`):

1. Download 58 NVIDIA SimReady asset packages from Hugging Face (with textures downscaled to `<= 512 px`):
   ```bash
   python3 scripts/fetch_simready.py
   ```
2. Probe OpenUSD bounds, units, variants and mesh stats into [`assets_meta.json`](assets_meta.json):
   ```bash
   python3 scripts/probe_simready.py
   ```
3. Procedurally generate PBR floor/wall textures and build all 5 `.usda` worlds:
   ```bash
   python3 scripts/build_usd_worlds.py
   ```
4. Convert all OpenUSD assets and worlds into Gazebo `.glb` models and `.sdf` worlds:
   ```bash
   python3 scripts/usd2gz.py --convert-assets --all
   ```
   To convert any external `.usd`, `.usda` or `.usdc` file into a standalone Gazebo Harmonic `.sdf` world:
   ```bash
   python3 scripts/usd2gz.py path/to/scene.usda worlds/custom_scene.sdf
   ```
5. Validate SDF schemas, physics stability and Ogre2 renders then regenerate 2D Nav2 occupancy grids and collision-checked mission waypoints:
   ```bash
   python3 scripts/verify_gazebo.py
   python3 scripts/generate_nav2_maps.py
   ```

---

## Repository Layout & Script Reference

```text
simready-gazebo-envs/
├── assets_meta.json              # Probed bounds, units and mesh stats for 58 SimReady packages
├── config/
│   ├── gz_ros_bridge.yaml        # ros_gz_bridge topic mappings (/clock, /scan, /odom, /cmd_vel, /crazyflie/*)
│   ├── missions.json             # Verified Nav2 waypoints and CF2.1BL 3D flight patterns
│   └── nav2_tb3_burger_params.yaml
├── gifs/                         # 6 smooth GIF demos shown in this README
├── launch/
│   └── nav2_tb3_demo.launch.py   # Self-contained ros_gz_bridge + robot_state_publisher + Nav2 stack
├── maps/                         # 0.05 m/px PGM + YAML occupancy grids for all 5 worlds
├── models/                       # 65 converted SimReady prop models (.glb) + crazyflie_cf21bl/
├── renders/                      # Overview contact sheet, eye-level PNGs and verification report
├── scripts/                      # OpenUSD conversion, verification and ROS 2 mission scripts
├── usd/                          # OpenUSD (.usda) world sources and procedural PNG PBR textures
└── worlds/                       # Gazebo Harmonic .sdf worlds and spawn_points.json
```

| Script | Purpose |
|---|---|
| [`scripts/launch_world.sh`](scripts/launch_world.sh) | Launches any world in `gz sim` with optional `--with-robots` TB3 + CF2.1BL spawn |
| [`scripts/mission_runner.py`](scripts/mission_runner.py) | Drives TB3 via Nav2 `NavigateThroughPoses` and flies CF2.1BL with slew-limited 3D control |
| [`scripts/fetch_simready.py`](scripts/fetch_simready.py) | Downloads selected `nvidia/simready-assets` packages from Hugging Face |
| [`scripts/probe_simready.py`](scripts/probe_simready.py) | Extracts USD stage scale, orientation, bounding boxes and triangle counts |
| [`scripts/build_usd_worlds.py`](scripts/build_usd_worlds.py) | Generates textures and multi-zone OpenUSD scenes with clearance enforcement |
| [`scripts/usd2gz.py`](scripts/usd2gz.py) | Converts Y-up OpenUSD stages, variants and PreviewSurface materials to Z-up GLB + SDF |
| [`scripts/verify_gazebo.py`](scripts/verify_gazebo.py) | Runs `gz sdf -k`, checks spawn stability and saves Ogre2 overview/eye PNGs |
| [`scripts/generate_nav2_maps.py`](scripts/generate_nav2_maps.py) | Rasterizes USD geometry into Nav2 `.pgm`/`.yaml` maps and clearance-checked waypoints |

---

## Troubleshooting

- **Nav2 lifecycle nodes hang on startup (`rmw_fastrtps_cpp` `/dev/shm` contention):** Set `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` before launching ROS 2 Nav2 or running missions and clean stale shared-memory files in `/dev/shm` if switching from FastDDS.
- **Gazebo Transport camera or `set_pose` RPC calls time out locally:** Set `export GZ_IP=127.0.0.1` before importing `gz.transport13` or launching `gz sim`.
- **Headless `--headless-rendering` falls back to CPU llvmpipe:** Ensure NVIDIA GLVND EGL is active: `export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json`.

---

## License & Attribution

- Repository scripts, configurations, launch files and world definitions are released under the **MIT License** ([LICENSE](LICENSE)).
- 3D environment prop assets originate from **NVIDIA SimReady Assets** ([`nvidia/simready-assets`](https://huggingface.co/datasets/nvidia/simready-assets)) under **CC BY 4.0**.
- The [`models/crazyflie_cf21bl`](models/crazyflie_cf21bl) airframe SDF and Collada meshes are adapted from **Bitcraze AB** under the **MIT License**.
