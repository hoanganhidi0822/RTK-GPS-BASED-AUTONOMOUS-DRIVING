# Refactoring report

This report explains how the prototype (repository root: `main_seg.py`, `RTK_GPS/`,
`OPTIMAL_TRAJECTORY/`, `OBSTACLES/`, `VISUALIZATION/`, …) was turned into the `rtkad` stack
(`src/rtkad`), which decisions were taken and why, what changed in behaviour, and what is
still open. The detailed review of the prototype is in
[`legacy_architecture_review.md`](legacy_architecture_review.md); the resulting design is in
[`architecture.md`](architecture.md).

## 1. Summary

| | prototype | refactored |
|---|---|---|
| structure | 3 diverging `main*.py` loops (500–650 lines), module-global state in an untracked `config` module, ROS 2 copy of everything | 16 packages with one-way dependencies, composition root, typed immutable messages |
| concurrency | 5+ threads sharing attributes without locks or timestamps; blocking serial reads inside the control loop; Qt in a worker thread; busy-wait | fixed-rate autonomy loop + I/O/GPU service threads, message bus (latest-value topics, bounded queues), watchdogs, bounded shutdown, deterministic executor for tests |
| state | ~25 booleans/timers inside the loop | explicit 12-state machine with a transition table, logged reasons, events |
| configuration | magic numbers in code, argparse inside a library | 11 YAML files + profiles, typed schema, strict validation |
| map / routing | 15 checkpoints + 4 hand-written edge→file dictionaries, route written to a file and re-read | lane-level HD map generated reproducibly from the same recordings, validation report, direction-aware A* |
| perception | models loaded at import time, CUDA-only paths, raw outputs consumed downstream | adapters with lifecycle and diagnostics, typed raw outputs, post-processing isolated, scheduler |
| tests | none | 214 tests: characterization, golden equivalence vs legacy code, unit, 10 closed-loop scenarios, replay of a recorded drive |
| tooling | print statements | context logging, metrics, debug viewer, JSONL recording, offline plots, benchmarks, ruff/black/mypy strict |
| per-cycle compute | ~20 ms planning path + blocking I/O | ~3.2 ms for the whole autonomy cycle ([benchmarks](benchmarks.md)) |

## 2. Problems of the previous implementation

The full list with evidence is in the [legacy review](legacy_architecture_review.md). The
ones that drove the redesign:

* **Safety-critical** – global mutable blackboard shared by all threads (C1); circular
  import re-executing the entry script and opening the serial ports two or three times (C2);
  control loop blocked in GNSS/STM32 I/O with no watchdog, so the board kept executing the
  last command (C3); heading average flipping the yaw by 180° around north (C4); Qt GUI in
  a worker thread (C5); bicycles/motorcycles never treated as obstacles (C6); planner blind
  to the first quarter of each path (C7, still open, see §7); API keys in the repository (C8).
* **Correctness** – dead code believed to be active (abnormal deceleration detection,
  curvature slow-down); no timestamps; Frenet projection by global brute force (jumps on
  loops, first cycle from s = 0); 0.2 m left bias from the lateral grid; pure pursuit
  skipping vertical segments; routing through files with duplicated/overlapping traces
  (12.7 m backward jumps); float angle producing a malformed STM32 frame at the goal.
* **Engineering** – monolithic loop, no interfaces, no tests, magic numbers, prints, three
  copies of every module.

## 3. What was done, by area

| area | new implementation | key files |
|---|---|---|
| data model | frozen dataclasses with units/frames per field; read-only arrays; `Header(stamp, frame, seq)` | `rtkad/msgs/*` |
| frames | explicit frames (WGS84, MAP=ENU, BASE_LINK, CAMERA, GNSS_ANTENNA, LEGACY_MAP) and transform functions; `SE2` | `common/frames.py`, `common/geometry.py` |
| runtime | bus with typed channels; `Module`/`Service` lifecycle; sequential and threaded executors; error policy; health registry | `runtime/*` |
| localization | pure NMEA parser with checksum; epoch assembler; reader thread with reconnect/back-off; circular heading mean; quality classification; staleness; pose history | `drivers/gnss/*`, `localization/*` |
| map | lane graph storage, file format (legacy lat/lon CSV), queries, validation, reproducible builder from traces | `mapping/*`, `data/maps/hcmute_campus/*` |
| routing | direction-aware start lane, A*, approximate-goal snapping, legacy file mode | `routing/router.py`, `system/route_providers.py` |
| planning | reference line (O(n) spline), windowed Frenet estimation, decision layer, vectorised Frenet planner (identical selection), collision checker, validation | `planning/*` |
| control | pure pursuit (parametric lookahead), time-constant filters, legacy speed-level regulator reproduced exactly, road-following PID, watchdogs, actuation mapping | `control/*` |
| actuator | validated frame encoder, writer thread with heartbeat + stale-command braking, dry-run actuator | `drivers/stm32.py` |
| perception | adapters (YOLO, Depth Anything V2, SegFormer) with lifecycle/diagnostics; typed raw outputs; post-processing and road following as pure numpy; scheduler; camera and perception threads | `perception/*`, `drivers/camera.py` |
| system | safety monitor; state machine; auto/manual engage; latched emergency stop; replanning | `system/*` |
| HMI | command grammar, keyboard thread, voice intent (whitelisted LLM), event-driven audio, POI monitor | `hmi/*` |
| visualization | `DebugSnapshot`, engineering viewer, recorder, offline plots, headless rendering | `visualization/*`, `tools/plot_run.py`, `tools/render_scenario.py` |
| simulation | bicycle model with STM32-level inputs, simulated GNSS/perception, scripted actors | `simulation/*` |
| configuration | schema + YAML + profiles + CLI overrides | `config/*`, `configs/*` |
| tooling | `rtkad` CLI, map builder, benchmark, lint/type/test configuration, GitHub Actions CI (Python 3.10 and 3.12) | `app/cli.py`, `tools/*`, `pyproject.toml`, `.github/workflows/ci.yml` |

## 4. Architecture decisions

**ADR-1 — Framework-agnostic core with an in-process bus (not ROS 2 now).** The prototype's
ROS 2 port copied the monolithic code into nodes and was incomplete (speed command fixed to
0). The core is now plain Python with explicit inputs/outputs; each module can be wrapped by
a thin `rclpy` node later (same pattern as Autoware's "core library + ROS wrapper"). This
keeps the stack testable without ROS and deterministic in simulation.

**ADR-2 — Immutable messages, latest-value topics, bounded queues.** Removes every shared
mutable object between threads. State-like data uses single-slot topics (never block,
newest wins, staleness from stamps); ordered event streams use bounded queues with explicit
drop policies. Critical sections are O(1) and never nested → no deadlocks.

**ADR-3 — One fixed-rate autonomy loop + service threads.** Localization → system →
planning → control run sequentially at 10 Hz in one thread (deterministic order, same-cycle
latency, the prototype's loop order). Only blocking I/O and GPU inference get threads. No
multiprocessing: the heavy work releases the GIL and frames are shared zero-copy.

**ADR-4 — Deterministic executor for simulation and tests.** The same modules run on a
simulated clock in one thread; closed-loop scenarios are fast (~30× real time) and
reproducible, which is what makes them usable as regression tests.

**ADR-5 — ENU map frame.** The prototype used ENU rotated by 180°. All algorithms are
rotation invariant, so switching to the standard frame changes no behaviour (checked by
tests with `map_to_legacy`), while making every quantity match the usual conventions.

**ADR-6 — Lane graph generated from the recordings.** Instead of editing edge→file tables
by hand, a declarative spec + builder produces the lanes, splits traces at nodes, fixes the
recording artefacts and reports data problems. Topology is derived with explicit rules
(shared node, heading continuity, maximum gap) so the router cannot produce U-turns or
drive through unrecorded road.

**ADR-7 — Keep the planning/control algorithms, prove equivalence.** Frenet planner, pure
pursuit, speed-level regulator and road-following PID/heuristic are the tuned behaviour of
the real vehicle. They were re-implemented cleanly and verified against the legacy code
(golden tests) instead of being replaced by untested alternatives.

**ADR-8 — Keep the open-loop speed-level regulator.** The actuator takes throttle levels
and no throttle characterisation exists; a speed PI controller would be a guess. The
regulator sits behind `SpeedLevelController`, so it can be swapped once the cart is
characterised.

**ADR-9 — Perception adapters own the model lifecycle.** Lazy imports make the rest of the
stack installable and testable without torch; models are loaded and warmed up before the
executor starts (fail fast); downstream code only sees `PerceptionResult`.

**ADR-10 — Explicit state machine with a transition table.** Every mode of the prototype
(waiting for the HMI, driving, seg-mode fallback, person stop, replanning, goal) is a named
state or a behaviour-layer decision; illegal transitions are rejected and logged.

**ADR-11 — Configuration as a typed schema.** Every tunable lives in one place with its
unit and origin; invalid configurations fail at startup with the offending key path.

## 5. Behaviour changes (deliberate)

| # | change | reason | prototype behaviour / how to restore |
|---|---|---|---|
| 1 | Heading smoothing uses a circular mean | arithmetic mean of 359° and 1° is 180° → yaw flip, full steering lock | bug fix |
| 2 | GNSS silence > 0.5 s → `SAFETY_STOP` | the prototype blocked in the serial read and sent nothing; the board kept the last command | bug fix (`system.safety.localization_timeout_s`) |
| 3 | Bicycles, motorcycles, buses are obstacles / hazards | they were detected and dropped (class ids mismatch) | `perception.detector.class_map` |
| 4 | Pedestrian / sensor-fault stop applies the brake | soft stop at level 1 left ~2 m to a standing pedestrian in simulation vs ~5 m with braking; the brake was already used while driving (planner failure) | `control.longitudinal.stop_brake: false` |
| 5 | Pedestrian resume timer restarts if the pedestrian returns | the prototype could resume while a pedestrian was back in the zone | bug fix |
| 6 | Lateral grid includes d = 0 | the prototype always drove 0.2 m left of the recorded line | `planning.frenet.include_zero_offset: false` |
| 7 | Frenet `s` from a windowed projection (global at start / when far) | global argmin jumps on loops; first cycle planned from s = 0 | bug fix |
| 8 | Pure-pursuit lookahead via parametric intersection | vertical segments were skipped (lookahead = path end) | bug fix; identical otherwise (tested) |
| 9 | Obstacles transformed with the pose at image capture; results older than 0.5 s ignored | detections were re-used indefinitely and transformed with the current pose | `planning.behavior.perception_max_age_s` |
| 10 | Routes from the lane graph; destination = lane end at the node | start on the wrong-direction trace possible; overlapping traces made the route jump 12.7 m backwards; goal position varied by up to ~70 m with the direction | `route.source: waypoint_file` + `route.waypoint_file` |
| 11 | Map traces decimated at 0.3 m, overlaps trimmed, joins blended | standstill jitter produced random headings and spline wiggles | edit `build_spec.yaml` and rebuild |
| 12 | Goal = Euclidean 2.5 m; the brake is held at the destination (`COMPLETED → HOLD`) | per-axis box; the prototype braked only while the arrival sound played | — |
| 13 | Planner failure → `REPLANNING` (brake, retry every cycle), optional timeout → `EMERGENCY_STOP` | 5 immediate retries (re-reading GNSS), then `sleep(1)` in the control loop | `system.safety.max_replanning_s: null` keeps retrying |
| 14 | Old RTK corrections → `DEGRADED` (camera fallback) instead of waiting | the prototype waited for an epoch with age < 1.3 s | `gnss.max_correction_age_s` |
| 15 | STM32 heartbeat 20 Hz; braking stop if the controller stops publishing | no watchdog | `actuator.command_timeout_s` |
| 16 | Candidates beyond the end of the reference line are infeasible | IndexError crash in the prototype | bug fix |
| 17 | Speed shown as measured | the GUI multiplied it by 1.5 | — |
| 18 | Filters use time constants | per-iteration coefficients depended on the loop rate; identical at 10 Hz | `control.steering_filter.*`, `control.longitudinal.level_tau_s` |

Dead prototype code was **not** ported, so it changes nothing: the abnormal-deceleration
and sudden-acceleration handling (`prev_gps_speed` never set), the curvature slow-down
(overwritten by the speed bands), the 6 s intersection hand-over delay (masked by
`or still_turning`), the 200 px lane width (computed, never used).

## 6. Trade-offs

* **Faithfulness vs. improvement.** Algorithms with tuned behaviour were kept and proven
  equivalent; changes are limited to defects and safety (table above), each switchable where
  sensible. Consequence: known weaknesses of the algorithms (e.g. the depth heuristic, circle
  collision model) remain.
* **Threads vs. processes.** Threads keep frames zero-copy and the design simple; the cost
  is that Python post-processing shares the GIL with the control loop (measured: < 1 ms).
* **Latest-value topics vs. queues.** Consumers may skip intermediate messages; this is
  intended for state data and avoided (queues) where every item matters.
* **Single autonomy thread.** A slow planning cycle delays control of that cycle; with ~3 ms
  per cycle against a 100 ms budget this is acceptable, and `planning_divider` decouples
  them if needed. Planning in its own thread would add latency and non-determinism.
* **Simulation fidelity.** The throttle/brake model is an assumption; the simulation is a
  regression and integration tool, not a vehicle identification.

## 7. Not improved / limitations

* **No hardware in the loop in this work.** GNSS/STM32/camera drivers are tested with fake
  devices, model adapters with fake models; they must be validated on the cart (see
  checklist in §9).
* **Depth estimation** is still the prototype heuristic (per-frame min-max normalised
  relative depth); distances are not metrically consistent between frames. Intrinsics keep
  the prototype values by default (they differ from the calibration file; switch with
  `perception.intrinsics.source: calibration_file` after checking).
* **Collision checking** is still point obstacles vs. a 2.2 m circle, and the first quarter
  of each candidate is not checked (C7). Pedestrians close to the vehicle are covered by the
  yield zone, other objects are not.
* **No object tracking or prediction**; obstacles are static per cycle.
* **Longitudinal control** remains open-loop levels (ADR-8); Frenet `s(t)` does not drive
  the speed.
* **Map data gaps**: the THUAN direction K→A was only partially recorded, the C–D–E branch
  has 60 m holes (excluded), the spur to the front of the central building is a dead end;
  no parking slots or stop lines are mapped (the API supports them).
* **STM32 protocol** has no delimiter or checksum (requires a firmware change).
* **Time**: GNSS epochs are stamped on reception (no PPS / receiver time); no IMU fusion (the
  BNO055 code of the prototype is unused).
* **ROS 2 port** (`autonomous_car/`) was not migrated.
* **Repository hygiene**: moving the prototype into `legacy/` and removing the tracked
  `__pycache__`/colcon `build/` artefacts was not possible in this session; the prototype
  therefore still sits at the repository root (untouched, except the removal of hard-coded
  API keys). The keys remain in git history and must be **rotated**.
* **Operator GUI features** of the prototype (face-recognition greeting, microphone capture
  and cloud speech recognition) were not ported; the intent layer and audio announcements
  were.

## 8. Next steps (suggested order)

1. Validate on the vehicle with the replay/dry-run profile first, then at low speed:
   GNSS stamping and lever arm, STM32 sign conventions and brake behaviour, camera
   intrinsics, perception latency (`ModelDiagnostics`).
2. Characterise throttle levels → speed and replace the band regulator with a PI speed
   controller following a velocity profile (curvature, goal, hazards).
3. Replace the circle/point collision check with footprint (oriented box) checks over the
   whole candidate, with inflated tracked objects.
4. Add multi-object tracking (e.g. Kalman + Hungarian on BASE_LINK positions) and constant
   velocity prediction for moving pedestrians/cyclists.
5. Replace the depth heuristic with metric depth (Depth Anything metric model or a
   ground-plane model using the camera height and pitch).
6. Re-record the missing lanes (THUAN K→A, C–D–E) and add stop lines / parking slots.
7. GNSS + IMU fusion (EKF) for heading and short RTK outages.
8. Thin `rclpy` wrappers around the modules if ROS 2 tooling (rosbag, RViz) is wanted.
9. Move the prototype into `legacy/` and remove tracked build artefacts (`__pycache__`, ROS 2 `build/`).

## 9. Migration guide

**Running**

```bash
pip install -e ".[dev,viz]"          # + [hw] on the vehicle, + [perception] for the models
rtkad --profile sim --destination khu_d            # simulation with the debug viewer
rtkad --profile sim --destination go --headless    # fast headless simulation
rtkad --profile replay                             # replay the recorded GNSS log
rtkad --profile vehicle                            # on the cart (was: bash run.sh)
python tools/build_map.py data/maps/hcmute_campus/build_spec.yaml   # rebuild the map
pytest && ruff check . && black --check . && mypy                   # quality gates
```

**Where the prototype constants went** (selection)

| prototype | new configuration key |
|---|---|
| `lookahead_distance = 4.5`, `L = 1.8` | `control.pure_pursuit.lookahead_m`, `vehicle.wheelbase_m` |
| `alpha_steering = 0.7 / 0.6 / 0.8` | `control.steering_filter.tau_s / tau_road_following_s / tau_road_following_intersection_s` |
| `alpha_speed = 0.91`, speed bands 8/10 and 6/7 km/h | `control.longitudinal.level_tau_s`, `cruise_band`, `hazard_band` |
| `danger_zone = 1.6`, `8.5`, `SAFETY_ZONE_X/Z = 4/8` | `planning.behavior.pedestrian_zone`, `hazard_zone` |
| `MAX_SPEED`, `MAX_ACCEL`, `MAX_ROAD_WIDTH`, `D_ROAD_W`, `DT`, `MINT/MAXT`, `K*`, `ROBOT_RADIUS` | `planning.frenet.*`, `planning.collision.robot_radius_m` |
| `seg_delay_thang = 1`, RTK hold 3 s | `planning.behavior.road_following_handover_s`, `system.safety.rtk_recover_hold_s` |
| `base_latitude/base_longitude` | `localization.origin` (must equal the map origin) |
| `camera_index = 2`, intrinsics, `DEPTH_SCALE_FACTOR`, classes | `perception.camera.device_index`, `perception.intrinsics`, `perception.depth.scale_factor`, `perception.detector.class_map` |
| SegFormer rows/offsets/PID gains | `perception.segmentation.*`, `control.road_following.*` |
| `/dev/ttyUSB0`, auto-detected GNSS port | `actuator.port`, `gnss.port` |

**Data compatibility** – the lane files use the prototype's `lat,lon` format; the recorded
traces, camera calibration files, model weights (`OBSTACLES/Segformer/model_iou_v2`,
`autonomous_car/perception_node/checkpoints/depth_anything_v2_vits.pth`, `yolo11n.pt`) and
GNSS CSV logs are used as they are. A pre-merged waypoint file can still be driven with
`route.source: waypoint_file`.

## 10. Performance

Measured with `python tools/benchmark.py` on the same machine and inputs (see
[`benchmarks.md`](benchmarks.md)):

| operation | legacy [ms] | new [ms] | speed-up |
|---|---|---|---|
| reference line build (256 points, 571 m) | 40.2 | 1.0 | ~40× |
| Frenet state estimation | 10.1 | 0.15 | ~67× |
| Frenet planning cycle (identical result) | 9.6 | 2.1 | ~4.5× |
| complete autonomy cycle (sim, all modules) | — | 3.2 | — |

The prototype's cycle additionally blocked on the GNSS serial read; the new cycle never
blocks and runs at a fixed 10 Hz.
