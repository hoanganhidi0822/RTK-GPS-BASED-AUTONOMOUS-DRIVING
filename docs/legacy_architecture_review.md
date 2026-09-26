# Legacy architecture review (phase 1)

This document maps the architecture of the original prototype (kept unchanged in the
repository root: `main_seg.py`, `RTK_GPS/`, `OPTIMAL_TRAJECTORY/`, `OBSTACLES/`, …) and lists
the problems found during the review. It is the baseline for the refactoring described in
[`refactoring_report.md`](refactoring_report.md). Behaviour that the new stack preserves or
deliberately changes is pinned by `tests/legacy/test_legacy_characterization.py`.

## 1. Inventory

| Area | Files | Notes |
|---|---|---|
| Entry points | `main_seg.py` (used by `run.sh`), `main_seg_nghiemthu.py` (acceptance-test variant), `main.py` (older, no segmentation fallback) | three diverging copies of the same 500–650 line loop |
| ROS 2 port (WIP) | `autonomous_car/*`, `launch/bringup.launch.py`, `setup.py`, `package.xml` | copies of the legacy modules wrapped in rclpy nodes; speed command hard-coded to 0 |
| Localization | `RTK_GPS/GPS_module.py` (NMEA `$GPYBM`, `$GPGGA`, `$GPVTG`), `RTK_GPS/imu.py` (unused BNO055), `RTK_GPS/config_gps.py` | parsing, serial I/O, reconnection and heading filtering in one blocking function |
| Map / routing | `HD_MAP/HDMAP.py` (lat/lon file → x/y), `Assistance_Astar/main_atar_gps.py` (A* on 15 named checkpoints + 4 dictionaries of trace files), `Assistance_Astar/MAP_NT/{THUAN,NGHICH}/*.txt` | route is written to `Assistance_Astar/merged_waypoints.txt` and re-read by the control loop |
| Planning | `OPTIMAL_TRAJECTORY/frenet_optimal_trajectory.py`, `OPTIMAL_TRAJECTORY/CUBIC_PLANNER/cubic_spline_planner.py` | Frenet sampling planner (PythonRobotics derived) + pure pursuit + frame helpers in one file |
| Control | pure pursuit inside the planner file, speed logic inline in `main_seg.py`, `CONTROLLER/utils/communication.py` (STM32 serial protocol), `CONTROLLER/controller.py` (unused PID) | |
| Perception | `OBSTACLES/obstacle_seg.py` (YOLO11 + DepthAnything V2 + SegFormer), `OBSTACLES/Segformer/road_segmentation.py` | models loaded at import time |
| HMI | `VISUALIZATION/visualization.py` (PyQt5 + matplotlib), `Assistance_Astar/islab_assistance_v2.py` (voice + LLM), `VOICE/voice.py` (area announcements), `FACE_DETECTION/` | |
| Shared state | `import config as cf` | module used as a global blackboard; **`config.py` is not in the repository** |

## 2. Runtime architecture as found

```mermaid
flowchart LR
    subgraph T0[main thread: main_seg.main loop]
        GPS[get_gps_data_for_dead_reckoning\nblocking serial read] --> ST[update_state\nlat/lon->xy, yaw mean]
        ST --> FOT[frenet_optimal_planning]
        FOT --> PP[pure_pursuit_control_frenet]
        PP --> SPD[speed / safety / seg-mode logic\n~250 lines inline]
        SPD --> STM[STM32 serial write]
    end
    subgraph T1[thread: process_depth]
        CAM[cv2.VideoCapture 2] --> YOLO[YOLO + DepthAnything\nevery 3rd frame] --> OBS[cf.obstacles / cf.persons]
        CAM --> SEG[SegFormer PID\nwhen cf.seg_mode] --> SS[cf.seg_steer / cf.is_intersection]
    end
    subgraph T2[thread: Qt GUI  (not the main thread)]
        UI[AutonomousCarUI\n100/200 ms timers] --> BTN[destination buttons]
        BTN --> RT[thread: run_task -> A* -> write merged_waypoints.txt -> cf.record = 0]
        UI --> FACE[face recognition on camera 0]
    end
    subgraph T3[thread: area_audio_thread_func]
        POI[poll cf.latitude every 2 s] --> AUD[play wav]
    end
    OBS -.cf.-> SPD
    SS -.cf.-> SPD
    ST -.cf.-> UI
    FOT -.cf.-> UI
    RT -.file + cf.record busy-wait.-> T0
    SPD -.cf.seg_mode.-> T1
```

### 2.1 Threads

| Thread | Created by | Loop | Blocking operations | Shared state written |
|---|---|---|---|---|
| main (control) | `main_seg.py` `while True: main()` | as fast as complete GNSS epochs arrive (~10 Hz) | serial read until a full fix is available; STM32 reconnect loop; `sleep(1)` on planner failure; audio `wait_done()` at goal | `cf.x/y/yaw/tx/ty/paths/optimal_path/ob/speed/rtk_status/seg_mode/seg_steer` |
| perception | `threading.Thread(depth_thread)` | camera rate (30–60 fps) | `cap.read()`, GPU inference | `cf.obstacles/persons/image/seg_steer/is_intersection/camera_error` |
| GUI | `threading.Thread(run_visualization)` | Qt event loop | face recognition inference in a timer, `play_micro.wait_done()` | `cf.record` |
| run_task / task1 / task2 | GUI callbacks | one shot | microphone recording, cloud STT/LLM, GNSS read, A* | `merged_waypoints.txt`, `cf.cf_destination`, `cf.record` |
| audio | `main()` | 2 s poll | none | – |
| sound one-shots | `threading.Thread(lambda: sound.play())` | one shot | – | – |

Synchronisation primitives: **none** (no locks, no queues, one `threading.Event` in the
voice task). All inter-thread communication is attribute assignment on the `config` module,
without timestamps or sequence numbers.

### 2.2 Control loop data flow (per iteration)

1. Block until `$GPYBM` + `$GPVTG` + `$GPGGA` (age < 1.3 s) are all parsed.
2. Heading = arithmetic mean of the last 5 headings (degrees); lat/lon → legacy x/y.
3. Read `cf.obstacles` / `cf.persons` (camera frame `(x_right, z_forward)`), transform with the
   *current* pose.
4. Frenet planning with `s0, c_d` from the previous cycle's projection and a constant
   `c_speed = 2.8 m/s`; up to 5 retries with braking, then brake, `sleep(1)`, `continue`.
5. Pure pursuit (Ld = 4.5 m, L = 1.8 m) → steering in degrees, positive = right.
6. Speed logic: GNSS speed bands (km/h) → "speed level" 0…10, pedestrian stop, hazard slow
   down, goal slow down, RTK-loss fallback to camera lane following (`seg_mode`).
7. Low-pass filters (α = 0.7 steering, α = 0.91 speed) → `int()` → STM32 frame `AAASSSB`.
8. Goal check (±2.5 m box around the last route point) → brake, play sound, return.

### 2.3 Coordinate frames (implicit)

| Quantity | Frame / unit actually used |
|---|---|
| map x, y | equirectangular around (10.8532570333, 106.7715131967) but **x = −East, y = −North** |
| yaw | `(270° − heading)`, i.e. ENU yaw rotated by 180°, radians |
| GNSS heading | degrees, clockwise from true north |
| GNSS speed | km/h (`$GPVTG` field 7) — displayed ×1.5 |
| obstacles | camera optical frame `(x right, z forward)`, no extrinsics; transformed with `(z, −x)` |
| steering command | degrees, positive = right, STM32 encodes left as `100 + |angle|` |
| speed command | dimensionless level 0…10 (open-loop throttle), not m/s |

The frame is self-consistent (a 180° rotation of ENU preserves handedness), but it is not
documented anywhere and every module re-implements parts of it.

## 3. Findings

Severity: **Critical** = can cause unsafe vehicle behaviour or data corruption at runtime;
**High** = wrong results / major architectural blocker; **Medium** = maintainability or
performance problem with runtime impact; **Low** = hygiene.

### Critical

| # | Finding | Evidence |
|---|---|---|
| C1 | **Global mutable blackboard** (`config` module) shared by ≥ 5 threads, no locks, no timestamps, no ownership; the module itself is missing from the repository (hidden dependency). Readers can pair inconsistent data (e.g. `cf.tx` and `cf.optimal_path` from different cycles) and cannot detect stale data. | `main_seg.py:44-96`, `obstacle_seg.py:16-23`, `visualization.py:33-58` |
| C2 | **Circular import that re-executes the entry script**: `main_seg` → `VISUALIZATION.visualization` → `Assistance_Astar.main_assistance` → `main_atar_gps` → `from main_seg import gps_ser`. Because the script runs as `__main__`, `main_seg.py` is imported a second time and opens the STM32 and GNSS serial ports again; `main()` opens the GNSS port a third time. Several readers on one tty steal NMEA lines from each other. | `main_atar_gps.py:12`, `main_seg.py:32-34,205-206` |
| C3 | **No fail-safe on sensor/actuator loss**: the control loop blocks inside the GNSS reader until a complete fix arrives and inside `STM32.connect()` until the port reappears. While blocked no command is sent and the STM32 keeps executing the last one. No watchdog exists. | `GPS_module.py:122-220`, `communication.py:48-65` |
| C4 | **Heading averaged in degrees**: `smoothed_yaw` is an arithmetic mean over 5 samples. Around north (359°, 1°, …) the mean jumps to ≈180°, flipping the vehicle yaw and saturating pure pursuit. The reverse-direction lanes of the campus loop head north. | `main_seg.py:24-28` |
| C5 | **Qt GUI in a worker thread** and widgets modified from other threads (`run_task` → `show_camera_view()`); undefined behaviour in Qt. The GUI shares the process with the controller, so a GUI crash stops the vehicle controller too. | `main_seg.py:641-643`, `visualization.py:726-732` |
| C6 | **Cyclists/motorcycles ignored**: YOLO is asked for classes `[0,1,2,3,4,7]` but only `2,5,7` become obstacles (5 is never requested, 4 is *airplane*). Bicycles and motorbikes are drawn but never reach the planner or the speed logic. | `obstacle_seg.py:143,165,210` |
| C7 | **Planner ignores obstacles close to the vehicle**: collision checking skips the first quarter of every candidate (≈ 4–5 m). | `frenet_optimal_trajectory.py:291-296` |
| C8 | **Secrets in source control**: OpenAI and Google API keys were hard-coded (now removed from the working tree; they remain in git history and must be rotated). | `Assistance_Astar/bin/test_openai.py`, `islab_assistance.py`, `test/assistance_v2.py` |

### High

| # | Finding | Evidence |
|---|---|---|
| H1 | **Dead safety/speed logic believed to be active**: `'prev_gps_speed' not in globals()` is always true (local variable) so the abnormal-deceleration and sudden-acceleration handling never runs; the curvature slow-down is overwritten a few lines later by the speed bands; the "send 0 to reset the board" branch would `return` from `main()` without sending anything. | `main_seg.py:379-472` |
| H2 | **Monolithic control loop**: localization, perception fusion, planning, behaviour, control, safety, HMI strings and visualization are mixed in one 470-line function with ~25 mutable locals; no interface can be tested in isolation. | `main_seg.py:163-638` |
| H3 | **No time model**: messages carry no timestamps; cached detections are re-published every frame; obstacles are transformed with the current pose instead of the capture-time pose; filter constants are per-iteration while the loop period is uncontrolled. | `obstacle_seg.py:161-224`, `main_seg.py:587-591` |
| H4 | **Frenet state estimation**: `cartesian_to_frenet` evaluates the spline at 0.1 m steps over the *whole* route every cycle and takes a global argmin (jumps on loops/close passes); the first cycle plans from `s = 0` regardless of the vehicle position; the returned `d_d` equals `d`. | `frenet_optimal_trajectory.py:422-478` |
| H5 | **Lateral sampling grid excludes d = 0** (`np.arange(-1, 4.02, 0.6)`), so the vehicle is always planned 0.2 m left of the recorded line on a free road. | `frenet_optimal_trajectory.py:161` |
| H6 | **Pure pursuit lookahead search** uses `y = a·x + b`, skips vertical segments (falls back to the path end), is ill-conditioned for near-vertical segments and does not check that the point is ahead. | `frenet_optimal_trajectory.py:554-593` |
| H7 | **Routing via the file system and hand-maintained tables**: the HMI thread writes `merged_waypoints.txt`, the control loop re-reads it; four dictionaries map edges to trace files; several edges map to an empty `space.txt`, `G→F` and `F→CC` map to the *same* trace (duplicated geometry), the projection node is always named `H1` (collisions). Goal location differs by up to ~70 m depending on travel direction. | `main_atar_gps.py:195-336,473-556` |
| H8 | **Units and types mixed**: `gps_speed` is km/h, then reused as a display string; speed commands are levels; steering is right-positive degrees; the displayed speed is multiplied by 1.5. | `main_seg.py:463-636` |
| H9 | **Actuator protocol**: 7 ASCII characters without delimiter or checksum; out-of-range values raise and the command is silently dropped (no saturation); the goal branch sends a float angle, producing a 10-character frame. | `communication.py:67-118`, `main_seg.py:608` |
| H10 | **Model lifecycle**: models are loaded at import time, `argparse` parses the application's `sys.argv` inside a library, `map_location='cuda'` and `autocast('cuda')` fail on CPU machines, no warm-up, intrinsics used for back-projection (`fx=fy=267, cx=320`) differ from the calibration file (`267.97/265.42/293.59/245.49`). | `obstacle_seg.py:29-86,110-114` |
| H11 | **Error handling**: bare `except:` / `except Exception: pass`, print-based logging, infinite retry loops without back-off, `sys.exit()` in the GUI thread. | many |

### Medium

| # | Finding |
|---|---|
| M1 | Duplicated code: three `main*.py`, two perception stacks, three visualizations, two GNSS modules, two spline copies, the ROS 2 port copies everything again. |
| M2 | Magic numbers everywhere (zones, speeds, gains, filter constants, thresholds, pixel rows). |
| M3 | Visualization re-creates every matplotlib artist every 100 ms, reads `cf` directly, cannot show planner/controller status, tracking error or targets. |
| M4 | A thread is spawned per sound; `wait_done()` blocks the Qt event loop. |
| M5 | Map traces are not validated (gaps up to 65 m, empty files, duplicated points); two slightly different lat/lon projections are used. |
| M6 | Two components open different cameras (`/dev/video2` for perception, index 0 for face recognition) without configuration. |
| M7 | Goal detection is a ±2.5 m axis-aligned box around the last route point only. |
| M8 | RTK quality is detected by string matching with inconsistent labels (`"RTK INS Fusion"` vs `"Fusion"`). |

### Low

| # | Finding |
|---|---|
| L1 | 157 compiled `__pycache__/*.pyc` files and a colcon `build/` directory are tracked; model weights are duplicated in two places (~1.3 GB repository). |
| L2 | Absolute developer paths (`/mnt/NewVolume/...`, `/home/minh_tan/...`). |
| L3 | No automated tests (only ament templates), no linters or type checking. |
| L4 | Mixed CRLF/LF line endings; mixed Vietnamese/English identifiers. |

## 4. Behaviour that must be preserved

* Frenet sampling planner (quintic lateral / quartic longitudinal, costs, limits, 2.2 m
  collision radius) and its feedback scheme (`s, d` from localization, `ḋ, d̈` from the
  previous plan, constant 2.8 m/s planning speed).
* Pure pursuit with Ld = 4.5 m, L = 1.8 m, ±30° saturation.
* Longitudinal "speed level" regulation around 8–10 km/h, hazard slow-down (≈ 6–7 km/h),
  goal slow-down, pedestrian stop with 1.5 s resume delay.
* RTK-loss fallback to camera road-following with 1 s / 6 s hand-over delays and 3 s RTK
  recovery hysteresis.
* STM32 frame format and sign conventions; existing model weights, camera calibration and
  recorded trace files.
