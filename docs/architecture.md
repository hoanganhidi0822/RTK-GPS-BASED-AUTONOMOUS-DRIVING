# Architecture

`rtkad` is the refactored software stack of the HCMUTE autonomous golf cart: RTK-GNSS
localization, a lane-level HD map with routing, a Frenet sampling planner with a behaviour
(decision) layer, pure-pursuit / speed-level control, camera perception (YOLO11, Depth
Anything V2, SegFormer), an explicit system state machine and engineering tooling
(simulation, replay, debug viewer, recording).

Design priorities, in this order: **correctness, safety, determinism, clear interfaces,
testability, debuggability, maintainability, performance, extensibility.**

The prototype is kept unchanged in the repository root for reference and A/B comparison;
its review is in [`legacy_architecture_review.md`](legacy_architecture_review.md) and the
changes are explained in [`refactoring_report.md`](refactoring_report.md).

---

## 1. Repository layout

```
src/rtkad/
  common/        frames, geometry, splines, clock, errors, logging, metrics
  msgs/          immutable typed messages (units + frames documented per field)
  config/        dataclass schema of every parameter + strict YAML loader
  runtime/       message bus, module lifecycle, executors, topic catalogue
  drivers/       GNSS (NMEA), STM32 protocol, camera, serial helpers
  localization/  GNSS localizer, localization module, pose history
  mapping/       HD map model, file format, queries, validation, map builder
  routing/       lane-graph A* router, legacy waypoint-file route
  perception/    model adapters, post-processing, road following, scheduler, service
  planning/      reference line, behaviour layer, Frenet planner, collision, validation
  control/       pure pursuit, filters, speed-level controller, road-following PID
  system/        safety monitor, system state machine, route providers
  hmi/           command grammar, keyboard, voice intent, audio announcer, POI monitor
  visualization/ debug snapshot, viewer, recorder
  simulation/    vehicle model, simulated sensors, scripted actors
  app/           composition root (profiles), CLI
configs/         one YAML file per module + profiles/{sim,vehicle,replay}.yaml
data/maps/       HD maps (build spec, generated lanes, validation report)
tests/           unit/, integration/ (closed loop, replay), legacy/ (characterization)
tools/           build_map, benchmark, plot_run, render_scenario
docs/            this document, refactoring report, legacy review, benchmarks
```

## 2. Layers and dependency rule

```mermaid
flowchart TB
    app["app — composition root, CLI, profiles"]
    ui["hmi · visualization"]
    sys["system — safety monitor · state machine"]
    fn["perception · localization · planning · control · routing · mapping"]
    drv["drivers — GNSS · STM32 · camera"]
    rt["runtime — bus · executors · module lifecycle"]
    base["msgs · config · common"]
    app --> ui --> sys --> fn --> base
    app --> drv --> base
    fn --> rt
    sys --> rt
    drv --> rt
    rt --> base
```

Dependencies point downwards only. Functional modules never import drivers, the HMI or the
visualization; the planner never reads a map file (it receives a route); the visualization
never reaches into modules (it reads topics). The composition root (`rtkad.app.stack`) is
the only place that knows concrete classes and wires them (dependency injection).

## 3. Runtime and data flow

### 3.1 Message passing

Modules exchange **immutable** messages (frozen dataclasses, read-only numpy arrays) through
an in-process bus (`rtkad.runtime.bus`). There is no shared mutable state between modules.

| channel | kind | producer → consumers | rate |
|---|---|---|---|
| `gnss/fix` | bounded queue (drop oldest, 64) | GNSS driver / sim / replay → localization | ~10 Hz |
| `localization/state` | latest-value topic | localization → system, planning, control, HMI | 10 Hz |
| `camera/frame` | latest-value topic | camera → perception | 30–60 Hz |
| `perception/result` | latest-value topic | perception → system, planning, control | ~10–30 Hz |
| `routing/route` | latest-value topic | system manager → planning, sim, UI | on demand |
| `planning/output` | latest-value topic | planning → control, system, UI | 10 Hz |
| `control/command` | latest-value topic | control → UI | 10 Hz |
| `actuator/command` | latest-value topic | control → STM32 driver / sim | 10 Hz |
| `actuator/status` | latest-value topic | STM32 driver / sim → safety monitor, UI | 20 Hz |
| `system/safety` | latest-value topic | safety monitor → perception, UI | 10 Hz |
| `system/status` | latest-value topic | system manager → planning, POI, UI | 10 Hz |
| `system/commands` | bounded queue (drop oldest, 32) | HMI adapters → system manager | events |
| `system/events` | broadcast (bounded per subscriber) | system, POI → audio, log, recorder | events |

* **Latest-value topics** carry state: consumers always see the newest message, never block,
  and detect staleness from the message stamp (monotonic time of the *measurement*, not of
  the publication). Each publication increments a sequence number.
* **Bounded queues** are used where every item matters and order matters (GNSS epochs are
  processed in order by the heading limiter; operator commands must not be lost silently —
  overflow drops the oldest and is counted).
* Critical sections are O(1) and no lock is ever held while calling user code, so the bus
  cannot deadlock.

### 3.2 The autonomy cycle

```mermaid
flowchart LR
    subgraph cycle["autonomy group — fixed 10 Hz, sequential, one thread"]
        direction LR
        S["[sim] vehicle model → GNSS → perception<br/>[replay] GNSS log"] --> L[localization]
        L --> SY["system<br/>safety monitor + state machine"]
        SY --> P["planning<br/>behaviour + Frenet"]
        P --> C["control<br/>pure pursuit / PID + speed level"]
        C --> X["[replay] dry-run actuator<br/>POI monitor · recorder · metrics"]
    end
    GNSS[(GNSS thread)] -. queue .-> L
    CAM[(camera thread)] -. frame .-> PER[(perception thread)]
    PER -. result .-> SY
    C -. command .-> STM[(STM32 thread)]
```

Running localization → system → planning → control sequentially in one fixed-rate loop gives
each cycle a deterministic data flow with minimal latency (control always uses the plan made
from the same localization estimate) and is exactly the order of the prototype loop, without
its blocking reads. The full cycle costs ~3.2 ms of the 100 ms budget
([benchmarks](benchmarks.md)); `runtime.planning_divider` can run planning every N cycles.

## 4. Threading model

| thread | kind | trigger | blocking operations | why it is a thread |
|---|---|---|---|---|
| main | GUI / wait | — | matplotlib event loop | GUI toolkits require the main thread (the prototype ran Qt in a worker) |
| `grp-autonomy` | periodic group | 10 Hz deadline | none | the control loop must never block on I/O |
| `gnss_serial` | service | serial `readline` (100 ms timeout) | serial read | blocking I/O isolated from the control loop |
| `stm32` | service | 20 Hz | serial write (50 ms timeout) | heartbeat + watchdog independent of the control loop |
| `camera` | service | frame capture | `VideoCapture.read` | blocking I/O; newest frame only |
| `perception` | service | new camera frame (event driven) | GPU inference | 30–80 ms of inference must not delay control; torch releases the GIL |
| `keyboard_hmi` | service | `select` on stdin (200 ms) | stdin | blocking input |
| `audio` | service | event queue | audio playback | playback must not block anything (the prototype spawned a thread per sound) |

Decisions:

* **No thread per module.** Localization, system, planning and control are cheap and
  strictly ordered; threads would only add synchronisation and non-determinism.
* **No multiprocessing.** The heavy work (inference) happens in C/CUDA with the GIL
  released; frames are shared zero-copy between threads. A process boundary would add
  serialisation of 640×480 images for no gain. If profiling ever shows GIL contention from
  Python post-processing, `PerceptionService` is the unit to move into a process.
* **Deterministic executor for tests.** `SequentialExecutor` runs the same modules on a
  simulated clock in one thread; simulation and replay runs are bit-for-bit reproducible
  (`tests/integration/test_closed_loop.py::test_simulation_is_deterministic`).
* **Lifecycle.** `start()` of every module runs before any thread starts (fail fast: model
  loading, port configuration); shutdown sets one stop event, joins every thread with a bound
  (`runtime.shutdown_timeout_s`), then stops modules and closes services in reverse order.
  Every blocking call uses a timeout ≤ 0.2 s so the stop event is observed promptly.
* **Error policy.** An exception in a module step is logged (throttled, with traceback),
  counted and the module is `DEGRADED`; after `runtime.max_consecutive_errors` or on a
  `FATAL` error it is `FAILED` and no longer stepped. A failed critical module moves the
  system to `FAILED` (braking). A crashing service thread is reported the same way.
* **Watchdogs.** Localization freshness (safety monitor), trajectory age (controller),
  perception/camera freshness (safety monitor and perception service), actuator connection
  (safety monitor) and command freshness (STM32 thread sends a braking stop when the control
  loop stops publishing).

## 5. Coordinate frames and units

| frame | definition | used by |
|---|---|---|
| `WGS84` | latitude/longitude in degrees | GNSS fixes, map files |
| `MAP` | local ENU tangent plane around the map origin (10.8532570333 N, 106.7715131967 E): x = East, y = North [m], yaw CCW from East [rad] | localization, map, routing, planning, control, viewer |
| `BASE_LINK` | vehicle reference point (pure-pursuit rear-axle point): x forward, y left [m] | perception objects, zones, steering |
| `GNSS_ANTENNA` | antenna phase centre, pose in `BASE_LINK` from `vehicle.gnss_antenna` | localization |
| `CAMERA` | OpenCV optical frame: x right, y down, z forward [m] | perception back-projection |
| `LEGACY_MAP` | prototype frame: x = −East, y = −North, yaw = yaw_MAP + π | comparisons with legacy logs only |

Rules:

* SI units everywhere (m, s, rad, m/s). Non-SI values appear only at hardware boundaries
  and carry a suffix (`heading_deg`, `speed_kmh`, `steer_deg`, `_px`).
* Every transform is an explicit function in `rtkad.common.frames`:
  `GeoReference.to_map/to_wgs84`, `heading_deg_to_yaw`, `camera_to_base_link`,
  `base_link_to_map`, `map_to_base_link`, `map_to_legacy`, and the `SE2` type
  (`T_parent_child`, `compose`, `inverse`, `apply`).
* Compass heading → MAP yaw happens exactly once, in the localizer:
  `yaw = wrap(90° − heading)`.
* Steering: internally the road-wheel angle in radians, **positive = left**. The STM32
  protocol uses integer degrees, **positive = right** (left encoded as `100 + |angle|`);
  the conversion lives only in `rtkad.control.actuation` / `rtkad.drivers.stm32`.
* Messages carry a `Header(stamp, frame_id, seq)`; the stamp is the *measurement* time
  (GNSS reception, image capture), which enables latency compensation: planner obstacles are
  transformed to `MAP` with the vehicle pose **at image capture time** (`PoseHistory`).

## 6. Localization

`GnssSerialService` (thread) → `NMEA parser + GnssEpochAssembler` (one `GnssFix` per
`$GPYBM`, speed from `$GPVTG` converted to m/s, HDOP from `$GPGGA`, checksum validated) →
`gnss/fix` queue → `LocalizationModule` → `GnssLocalizer`:

1. heading anti-jump limiter (80 °/s) using fix stamps;
2. **circular** mean of the last 5 headings (the prototype's arithmetic mean flipped the
   yaw by 180° around north);
3. WGS84 → `MAP`, antenna lever arm → `BASE_LINK`;
4. status: `OK` (RTK fixed / INS fusion with fresh corrections), `DEGRADED` (other fixes or
   old corrections), `LOST` (no fix quality, or no fix for `stale_timeout_s`).

`GnssReplayModule` replays the prototype's CSV logs; `SimGnssModule` samples the simulated
vehicle. All three produce the same `GnssFix` messages.

## 7. HD map and routing

```mermaid
flowchart LR
    T["recorded traces<br/>Assistance_Astar/MAP_NT/{THUAN,NGHICH}/*.txt"] --> B["map builder<br/>tools/build_map.py + build_spec.yaml"]
    B --> M["map.yaml + lanes/*.csv<br/>(lat,lon — legacy format)"]
    B --> R["validation_report.md"]
    M --> P["parser (mapping.io)"] --> H["HDMap storage<br/>nodes · lanes · topology · POIs · destinations"]
    H --> Q["MapQuery"]
    Q --> RT["LaneGraphRouter (A*)"] --> ROUTE["Route (lane segments + polyline)"]
    ROUTE --> PL["planning: ReferenceLine"]
```

* **Storage** (`mapping.model`): immutable directed lanes with recorded centrelines
  (arc length and headings precomputed), nodes, destinations, POIs (area announcements),
  parking slots, stop lines. Topology is **derived**: lane *b* succeeds lane *a* if they
  share the node, the heading change is below `junction_max_heading_change_deg` (no U-turn
  onto the opposite lane) and the gap is below `junction_max_gap_m` (no connection through
  unrecorded road); explicit `successor_overrides` are possible.
* **Query API** (`mapping.query.MapQuery`): `get_nearest_lane` (direction aware),
  `get_lanes_near`, `project_to_lane`, `get_successor_lanes`, `get_predecessor_lanes`,
  `get_lane_centerline`, `get_speed_limit`, `get_destination`, `lanes_ending_at`,
  `get_parking_slots`, `get_stop_lines`, `get_pois_at`.
* **Validation** (`mapping.validation`): point gaps, kinks, junction gaps, dead ends,
  lanes far from their nodes, unreachable destinations, stop lines/parking consistency.
  Errors abort startup; warnings are logged.
* **Map generation** (`mapping.builder`): a declarative spec splits multi-edge traces at
  nodes, trims overlapping recordings (the prototype's merged routes jumped 12.7 m
  backwards at two joins), removes standstill GNSS jitter (0.3 m decimation), blends joins
  between different recordings and writes a report. Rebuilding is reproducible (tested).
* **Routing** (`routing.router`): start lane = nearest lane within 10 m whose direction
  matches the vehicle heading; A* over lanes (cost = length, heuristic = straight-line
  distance to the goal lane end); if the goal node is unreachable, the reachable lane end
  closest to it within `goal_snap_radius_m` is used and the route is flagged approximate.
  `route.source: waypoint_file` keeps the prototype's merged-file mode.

The campus map has 24 lanes (THUAN and NGHICH loop directions and the spur to the front of
the central building); see `data/maps/hcmute_campus/validation_report.md` for the data
quality issues found in the recordings.

## 8. Planning

```mermaid
flowchart LR
    IN["PlannerInput<br/>vehicle state · route · perception · system status"] --> REF["ReferenceLine<br/>(natural cubic spline, rebuilt per route)"]
    REF --> FS["Frenet state<br/>windowed projection + previous plan"]
    IN --> OBJ["objects → MAP<br/>(pose at capture time)"]
    IN --> BEH["BehaviorPlanner<br/>(decision layer)"]
    FS --> FR["FrenetPlanner<br/>sampling · limits · collision · cost"]
    OBJ --> FR
    FR --> VAL["trajectory validation"]
    BEH --> OUT["PlannerOutput<br/>status · trajectory · decision · debug"]
    VAL --> OUT
```

* **Interfaces**: `PlannerInput`, `PlannerContext` (state owned by the planner between
  cycles), `PlannerOutput` (`PlannerStatus`, `Trajectory` of `TrajectoryPoint`s,
  `BehaviorDecision`, `PlannerDebugInfo`). Expected failures are statuses
  (`NO_ROUTE`, `LOCALIZATION_UNAVAILABLE`, `NO_FEASIBLE_CANDIDATE`, `INVALID_OUTPUT`).
* **Decision layer** (`planning.behavior`): maps the system state and the scene to a
  longitudinal mode (`DISENGAGED`, `CRUISE`, `GOAL_APPROACH`, `HAZARD_SLOW`, `YIELD_STOP`,
  `STOP`, `HOLD`, `EMERGENCY_STOP`) and a lateral source (`TRAJECTORY`, `ROAD_FOLLOWING`);
  debounced pedestrian yield with resume delay, hazard zone, goal approach, RTK-loss
  hand-over to camera road following.
* **Path + velocity sampling** (`planning.frenet.planner`): quintic lateral × quartic
  longitudinal polynomials for every (lateral target, horizon, target speed), converted along
  the reference line, checked for speed/acceleration/curvature limits and collisions
  (`planning.collision`), lowest cost selected. Vectorised with numpy broadcasting; selects
  exactly the same path as the prototype (golden test). As in the prototype, the Frenet
  `s(t)` only sets the geometry; the vehicle speed is governed by the decision layer and the
  speed-level controller.
* **Validation** (`planning.validation`): finite values, point spacing, no reversal, speed
  limit, start near the vehicle.

## 9. Control

* **Lateral** – `PurePursuit` (Ld = 4.5 m, L = 1.8 m, ±30°) with the first path/circle
  intersection computed parametrically; in camera fallback, `RoadFollowingPid` on the
  image-space error of the road segmentation.
* **Command shaping** – first-order low-pass on steering with the time constant of the
  current regime (normal / fallback / fallback at an intersection); optional slew-rate limit.
* **Longitudinal** – `SpeedLevelController`: the STM32 accepts an open-loop throttle *level*
  (0…10), not a speed. The prototype's bang-bang bands on the GNSS speed (cruise 8–10 km/h,
  hazard 6–7 km/h), goal cap, pedestrian stop, hand-over resets and low-pass filter are
  reproduced exactly (verified against a transcription of the legacy loop). Safety stops
  additionally apply the brake by default (`control.longitudinal.stop_brake`).
* **Watchdogs** – stale trajectory or localization while driving → `STOP`.
* **Actuation** – `ControlCommand` (physical units) → `ActuatorCommand` (protocol units,
  truncation/saturation) → `encode_frame` (validated 7-character frame) → STM32 thread
  (20 Hz heartbeat, braking stop if commands go stale, reconnect with back-off).

## 10. Perception

```mermaid
flowchart LR
    CAM["CameraService<br/>capture · undistort (once)"] -->|newest frame| SCH["InferenceScheduler<br/>detect every 3rd frame · segment when requested"]
    SCH --> ADP["model adapters<br/>YOLO · Depth Anything V2 · SegFormer"]
    ADP -->|RawModelOutput| PP["post-processing (numpy)<br/>depth → metric objects · road following"]
    PP --> RES["PerceptionResult<br/>objects (BASE_LINK, capture stamp) · road measurement · free space · diagnostics"]
```

* **Adapters** own the model lifecycle: lazy import of torch/ultralytics/transformers,
  explicit device (`auto|cuda|cpu`, correct `map_location`, autocast only on CUDA), optional
  `torch.compile`, warm-up before driving, timed inference and `ModelDiagnostics`
  (load/warm-up time, count, failures, mean/last latency, last error). A failing inference
  raises `ModelInferenceFailure`, is counted, and never kills the perception thread.
* **Raw outputs** (`Detections2D`, `DepthMap`, `SegmentationMask`) never leave the
  perception package. `postprocess.estimate_objects` converts them into `DetectedObject`s
  (class, confidence, position in `BASE_LINK`, camera depth, box) with the explicit
  `CAMERA → BASE_LINK` transform; `road_following.measure_road` produces the
  `RoadFollowingMeasurement` and `FreeSpace`.
* **Class mapping** is configuration: pedestrians, cyclists (bicycles, motorcycles) and
  vehicles (cars, buses, trucks).
* **Scheduling**: detection + depth on every 3rd frame (every 4th in fallback),
  segmentation on every frame only while the road-following fallback is requested by the
  safety monitor. Objects keep the stamp of the frame they were measured on.

## 11. System state machine and safety

```mermaid
stateDiagram-v2
    [*] --> INITIALIZING
    INITIALIZING --> IDLE: localization available
    IDLE --> ROUTING: SET_DESTINATION
    ROUTING --> READY: route found
    ROUTING --> IDLE: routing failed
    READY --> TRACKING: START / auto-engage
    TRACKING --> DEGRADED: RTK lost
    DEGRADED --> TRACKING: RTK OK for 3 s
    TRACKING --> SAFETY_STOP: sensor / actuator fault
    DEGRADED --> SAFETY_STOP: sensor / actuator fault
    SAFETY_STOP --> TRACKING: fault cleared
    TRACKING --> REPLANNING: no feasible trajectory
    REPLANNING --> TRACKING: trajectory found
    REPLANNING --> EMERGENCY_STOP: max_replanning_s
    TRACKING --> PAUSED: PAUSE
    PAUSED --> TRACKING: RESUME
    TRACKING --> COMPLETED: goal reached
    COMPLETED --> ROUTING: SET_DESTINATION
    TRACKING --> EMERGENCY_STOP: EMERGENCY_STOP
    EMERGENCY_STOP --> READY: RESET_EMERGENCY
    TRACKING --> FAILED: critical module failed
```

(Transitions valid from several states are listed once; the authoritative table is
`rtkad.system.manager.ALLOWED`, and a test checks that every state is reachable.)

* The **system manager** is the single owner of the state. Every transition is validated,
  logged with its reason, reflected in every log line (`state=...`) and broadcast as an
  event.
* The **safety monitor** evaluates every cycle: GNSS freshness, RTK quality with the
  3 s recovery hysteresis for the camera fallback, perception/camera freshness, actuator
  connection, failed critical modules → `SafetyStatus`.

## 12. HMI

`HMI adapters → Command/Event layer → system manager`:

* inputs: keyboard/CLI (`hmi.keyboard` + `hmi.commands` grammar), viewer buttons, voice
  intent (`hmi.voice`: prototype keywords, optional LLM restricted to known destination
  keys, API key from the environment) → `Command(START_AUTONOMOUS | STOP_AUTONOMOUS | PAUSE |
  RESUME | SET_DESTINATION | SET_PARKING_TARGET | CHANGE_MODE | EMERGENCY_STOP |
  RESET_EMERGENCY | SHUTDOWN)` on the bounded command queue;
* outputs: `SystemStatus.operator_message`, events → `AudioAnnouncer` (collision warning,
  destination reached, POI announcements from the map).

No control code reads a key, a button or a microphone.

## 13. Visualization and debugging

* `DebugSnapshot` (`visualization.snapshot`) is the structured debug data assembled from
  topics only; it is what the viewer shows and what the recorder writes (JSONL).
* `DebugViewer`: bird's-eye map (lanes, road edges, POIs, route, sampled candidates,
  selected trajectory, ego footprint with steered wheels, lookahead point, objects by class,
  planner obstacles with collision radius, pedestrian/hazard zones, trail, goal), status panel
  (system, localization, planner, decision, controller, tracking error, perception, faults,
  metrics), time series (speed/target, steering/raw, cross-track error, level/brake) and
  operator buttons. In simulation the GUI timer drives the deterministic executor.
* `tools/plot_run.py` analyses a recording offline; `tools/render_scenario.py` renders
  viewer frames headlessly (used for the images below).

| obstacle avoidance | pedestrian stop | RTK loss (camera fallback) |
|---|---|---|
| ![](images/viewer_obstacle_avoidance.png) | ![](images/viewer_pedestrian_stop.png) | ![](images/viewer_rtk_loss.png) |

## 14. Configuration

* One YAML file per module in `configs/` (`vehicle`, `localization`, `map`, `planner`,
  `controller`, `perception`, `system`, `runtime`, `visualization`, `hmi`, `simulation`),
  plus profiles (`configs/profiles/{sim,vehicle,replay}.yaml`) applied as a deep-merge
  overlay and `--set key.path=value` overrides.
* The schema (`rtkad.config.schema`) documents every parameter with its unit and legacy
  origin. Loading is strict: unknown keys, wrong types and out-of-range values fail at
  startup with the offending path. Tests check that the YAML files document every
  parameter and match the schema defaults.

## 15. Logging, metrics and errors

* `rtkad.common.log`: one configuration entry point; every line carries time, level,
  thread, logger, executor cycle and system state; optional JSON-lines file; throttled
  logging for per-cycle messages.
* `rtkad.common.metrics`: rolling latency statistics (mean/p50/p95/max), rates, counters,
  gauges; the executor records per-module step time and deadline overruns; modules record
  planning time, fix age, perception latency, cross-track error; a periodic report adds CPU
  usage and queue sizes/drops.
* Errors (`rtkad.common.errors`) carry a severity: `RECOVERABLE` (request failed),
  `TEMPORARY` (retry next cycle; the safety logic decides), `FATAL` (module/stack cannot
  continue). Examples: `ConfigError`, `ModelLoadError` (fatal), `LocalizationUnavailable`,
  `PlannerFailure`, `ModelInferenceFailure`, `InvalidTrajectory` (temporary),
  `MapQueryFailure`, `RoutingFailure`, `ProtocolError` (recoverable).

## 16. Testing strategy

| level | what | where |
|---|---|---|
| characterization | pins the prototype's behaviour and defects | `tests/legacy/` |
| golden equivalence | new code vs legacy code on random inputs: spline, Frenet planner, pure pursuit, speed-level logic, road-following PID and heuristic, object back-projection, NMEA reader, STM32 frames | `tests/unit/test_planning.py`, `test_control.py`, `test_perception.py`, `test_gnss.py` |
| unit | geometry, frames, config, bus, executors, map/routing, localization, behaviour, safety, state machine, HMI, drivers with fake serial ports | `tests/unit/` |
| closed loop | deterministic simulation scenarios on the campus map | `tests/integration/test_closed_loop.py` |
| replay | the recorded 107 s campus drive through the full stack | `tests/integration/test_replay.py` |
| tooling | viewer rendering, CLI, recording | `tests/integration/test_visualization_cli.py` |

Run everything with `pytest` (≈30 s); `ruff check`, `black --check` and `mypy` (strict) run
on `src/`, `tests/` and `tools/`.

## 17. Simulation model (assumptions)

Kinematic bicycle at the reference point; steering first-order lag (0.2 s); throttle
level → steady-state speed `1 km/h × level` above a deadband of level 1, first-order lag
1.5 s; brake deceleration 3 m/s². These throttle parameters are assumptions (no
characterisation of the cart exists) and are configuration (`configs/simulation.yaml`).
Simulated perception reports ground-truth objects inside a 110° field of view with a
capture latency, and a road-following measurement from a pinhole projection of the route.
