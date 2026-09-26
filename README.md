
# RTK-GPS-BASED-AUTONOMOUS-DRIVING

A research project on **outdoor autonomous vehicle navigation** using **RTK-GPS**, **AI-based
perception** (YOLO11 + Depth Anything V2 + SegFormer), a **lane-level HD map with A\* routing**,
**Frenet optimal trajectory planning** and **pure pursuit control**.

The platform is an **autonomous golf cart** tested on the HCMUTE campus. The software stack
(`rtkad`, in [`src/rtkad`](src/rtkad)) combines centimetre-level localization, deep-learning
perception, behaviour and motion planning, control of an STM32 steering/brake board, an explicit
system state machine with safety monitoring, and a closed-loop simulator for testing without
the vehicle.

<p align="center">
  <img src="assets/golfcart_hcmute.jpg" width="70%">
</p>

---

## Architecture

```mermaid
flowchart LR
    GNSS[GNSS driver<br/>RTK-GPS] --> LOC[Localization]
    CAM[Camera] --> PER[Perception<br/>YOLO11 · Depth · SegFormer]
    MAP[(HD map)] --> ROUTE[Routing A*]
    HMI[HMI<br/>keyboard · voice] --> SYS[System manager<br/>state machine + safety]
    LOC --> SYS
    ROUTE --> PLAN
    LOC --> PLAN[Planning<br/>behaviour + Frenet]
    PER --> PLAN
    SYS --> PLAN
    PLAN --> CTRL[Control<br/>pure pursuit + speed levels]
    CTRL --> STM[STM32 driver]
    LOC & PLAN & CTRL & SYS -.debug snapshots.-> VIZ[Viewer / recorder]
```

* Hardware I/O and neural networks run in their own **services** (threads); localization,
  system management, planning and control run in one **fixed-rate autonomy loop** (10 Hz).
  They exchange **immutable, timestamped messages** over a small message bus (latest-value
  topics and bounded queues), so nothing blocks the control loop and every input has an age.
* All frames and units are explicit (MAP = local ENU in metres, BASE_LINK = forward/left,
  angles in radians internally).
* Every tunable lives in [`configs/`](configs) (one YAML file per module, profiles for
  `sim`, `vehicle` and `replay`) and is validated against a typed schema at start-up.
* The HD map (lanes, topology, destinations, POIs) is generated reproducibly from recorded
  GNSS traces by [`tools/build_map.py`](tools/build_map.py) and validated before use.

Details: **[docs/architecture.md](docs/architecture.md)** · refactoring decisions, behaviour
changes and migration guide: **[docs/refactoring_report.md](docs/refactoring_report.md)** ·
review of the original prototype: [docs/legacy_architecture_review.md](docs/legacy_architecture_review.md)
· performance: [docs/benchmarks.md](docs/benchmarks.md).

---

## Quickstart

Requires Python ≥ 3.10.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,viz]"          # core + tests/linters + matplotlib viewer

# closed-loop simulation on the campus map with the debug viewer
rtkad --profile sim --destination khu_d

# headless, 60 s, recording debug snapshots, then plot the run
rtkad --profile sim --destination khu_d --headless --duration 60 --record recordings/run.jsonl
python tools/plot_run.py recordings/run.jsonl -o recordings/run.png

# override any configuration value from the command line
rtkad --profile sim --set planning.frenet.target_speed_mps=4.0 --set simulation.gnss_position_noise_m=0.05
```

On the vehicle (GNSS receiver, camera, STM32 board and a GPU):

```bash
pip install -e ".[hw,perception,audio]"
rtkad --profile vehicle            # keyboard HMI: goto khu_d | start | pause | resume | estop | reset
```

`--profile replay` drives the stack from a recorded GNSS log (`test.csv`) without any
hardware; the actuator is replaced by a dry-run sink.

### Development

```bash
pytest -q                 # unit, legacy-equivalence, closed-loop and replay tests
ruff check src tests tools && black --check src tests tools && python -m mypy
python tools/benchmark.py --markdown docs/benchmarks.md
python tools/build_map.py data/maps/hcmute_campus/build_spec.yaml
python tools/render_scenario.py --destination khu_d --obstacle pedestrian:T_A_BB:40:0 --at 15 --out /tmp/s.png
```

<p align="center">
  <img src="docs/images/viewer_obstacle_avoidance.png" width="48%">
  <img src="docs/images/viewer_rtk_loss.png" width="48%">
</p>

---

## Hardware Setup

<p align="center">
  <img src="assets/hardware_stack.png" width="90%">
</p>

- **Onboard PC**: Ubuntu, CUDA, PyTorch.
- **Camera**: IMX335 USB.
- **RTK-GPS**: Sino GNSS M900.
- **Controller Board**: STM32 for steering/brake actuation (7-character ASCII frame
  `AAASSSB`: steering angle, speed level 0–10, brake).
- **Actuators**: Steering servo (gearbox), brake motor.
- **Platform**: Golf Cart.

---

## Features

- **Localization**: RTK-GPS (±10 cm with RTK fix), dual-antenna heading, fix-quality and
  correction-age monitoring (OK / DEGRADED / LOST).
- **HD map & routing**: lane graph with topology, destinations, parking slots, stop lines
  and POIs; map query API (`get_nearest_lane`, `project_to_lane`, `get_successor_lanes`,
  `get_speed_limit`, `get_parking_slots`, …); direction-aware A\* router.
- **Perception**: YOLO11 (objects), Depth Anything V2 (monocular depth), SegFormer (road
  segmentation for the camera road-following fallback), behind model adapters with
  diagnostics.
- **Planning**: behaviour layer (cruise, goal approach, hazard slow-down, pedestrian yield,
  stop/hold) + Frenet optimal trajectory (quintic lateral × quartic longitudinal) with
  collision checking and trajectory validation.
- **Control**: pure pursuit, speed-level regulator, camera road-following PID fallback,
  input watchdogs.
- **System**: explicit state machine (IDLE → ROUTING → READY → TRACKING → COMPLETED, plus
  DEGRADED, SAFETY_STOP, REPLANNING, PAUSED, EMERGENCY_STOP, FAILED), safety monitor
  (RTK loss, stale inputs, module failures), command/event HMI layer.
- **Tooling**: simulator, debug viewer, JSONL recording, offline plots, benchmarks, 200+
  deterministic tests.

---

## Demo

**Full-stack demo (perception → planning → control):**

<p align="center">
  <img src="assets/demo_citylane_1.gif" width="48%">
  <img src="assets/demo_citylane_2.gif" width="48%">
</p>

**Perception Snapshots:**

<p align="center">
  <img src="assets/perception_examples.png" width="95%">
</p>

---

## Repository Structure

```
RTK-GPS-BASED-AUTONOMOUS-DRIVING/
├── src/rtkad/            # the autonomy stack (Python package)
│   ├── app/              #   composition root, CLI
│   ├── runtime/          #   message bus, modules/services, executors
│   ├── msgs/             #   typed immutable messages
│   ├── common/           #   geometry, frames, splines, clock, logging, metrics, errors
│   ├── config/           #   typed configuration schema + YAML loader
│   ├── drivers/          #   GNSS (NMEA), STM32, camera, serial helpers
│   ├── localization/     #   GNSS localizer
│   ├── mapping/          #   HD map model, builder, query API, validation
│   ├── routing/          #   lane-graph A* router
│   ├── perception/       #   model adapters, post-processing, pipeline, service
│   ├── planning/         #   behaviour planner, Frenet planner, collision, validation
│   ├── control/          #   pure pursuit, longitudinal, road following, actuation
│   ├── system/           #   state machine, safety monitor
│   ├── hmi/              #   keyboard/voice commands, audio, POI announcements
│   ├── simulation/       #   vehicle model, world, simulated sensors
│   └── visualization/    #   debug snapshots, viewer, recorder
├── configs/              # YAML configuration + profiles (sim, vehicle, replay)
├── data/maps/            # generated HD maps (+ build spec and validation report)
├── tests/                # unit, legacy characterization, integration, replay
├── tools/                # build_map, benchmark, plot_run, render_scenario
├── docs/                 # architecture, refactoring report, legacy review, benchmarks
└── (legacy prototype)    # main_seg.py, RTK_GPS/, OPTIMAL_TRAJECTORY/, OBSTACLES/, …
```

**Legacy prototype.** The original scripts (`main_seg.py`, `main.py`,
`main_seg_nghiemthu.py`, `RTK_GPS/`, `OPTIMAL_TRAJECTORY/`, `OBSTACLES/`, `VISUALIZATION/`,
`CONTROLLER/`, `HD_MAP/`, `Assistance_Astar/`, `autonomous_car/` for ROS 2, `run.sh`) are
kept unchanged for reference and comparison; their behaviour is pinned by
`tests/legacy/` and the new implementations are tested for equivalence against them. The
migration from the prototype to `rtkad` is described in
[docs/refactoring_report.md §9](docs/refactoring_report.md#9-migration-guide). API keys that
used to be hard-coded are now read from the `OPENAI_API_KEY` / `GEMINI_API_KEY` environment
variables.

---

## Results

Measured on the vehicle with the prototype:

- **Localization**: ±10 cm (RTK fix).
- **Obstacle depth error**: <0.2 m (longitudinal), <0.3 m (lateral).
- **Trajectory tracking**: ~0.20 m average.
- **Throughput**: ~20 FPS (RTX 3050 Ti).

Refactored stack (CPU, see [docs/benchmarks.md](docs/benchmarks.md)): the full autonomy cycle
(localization, system, planning, control) takes ~3.2 ms per 100 ms cycle; the Frenet planning
cycle is ~4.5× faster than the prototype with identical paths.

---

## Roadmap

- Sensor fusion (RTK-GPS + IMU / wheel odometry) for dead reckoning through RTK outages.
- Multi-object tracking and prediction instead of per-frame obstacles.
- Speed profile from curvature and map speed limits (continuous throttle instead of levels).
- Vehicle-in-the-loop validation of the refactored stack; LiDAR integration.

---

## Author

**Phan Văn Hoàng Anh**
Final-year student @ HCMUTE
Focus: AI Perception · Sensor Fusion · Autonomous Driving
