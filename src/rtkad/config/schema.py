"""Typed configuration schema.

Every tunable of the stack lives here with its unit and legacy origin. The YAML files in
``configs/`` are converted into these dataclasses by :mod:`rtkad.config.loader`, which rejects
unknown keys and wrong types; each dataclass validates its own value ranges in
``__post_init__`` so that an invalid configuration fails at startup, not on the road.

Filter time constants replace the prototype's per-iteration low-pass coefficients: the
prototype ran at ~10 Hz, so ``tau = -0.1 s / ln(alpha)`` reproduces its behaviour while making
the filters independent of the actual loop rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from rtkad.msgs.localization import FixQuality
from rtkad.msgs.perception import ObjectClass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _positive(name: str, value: float) -> None:
    _require(value > 0.0 and math.isfinite(value), f"{name} must be > 0 (got {value})")


def _non_negative(name: str, value: float) -> None:
    _require(value >= 0.0 and math.isfinite(value), f"{name} must be >= 0 (got {value})")


# --------------------------------------------------------------------------- vehicle


@dataclass(frozen=True, slots=True)
class MountConfig:
    """Planar mounting pose of a sensor in BASE_LINK."""

    x_m: float = 0.0
    y_m: float = 0.0
    z_m: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0


@dataclass(frozen=True, slots=True)
class VehicleConfig:
    wheelbase_m: float = 1.8  # legacy L / WB
    length_m: float = 2.4  # footprint for visualization / clearance [m]
    width_m: float = 1.2
    rear_overhang_m: float = 0.3  # BASE_LINK (rear axle) to rear bumper [m]
    max_steer_deg: float = 30.0  # controller saturation (legacy pure-pursuit clip)
    gnss_antenna: MountConfig = field(default_factory=MountConfig)
    camera: MountConfig = field(default_factory=MountConfig)

    def __post_init__(self) -> None:
        _positive("wheelbase_m", self.wheelbase_m)
        _positive("length_m", self.length_m)
        _positive("width_m", self.width_m)
        _require(0.0 < self.max_steer_deg < 60.0, "max_steer_deg must be in (0, 60)")


class Rounding(Enum):
    TRUNCATE = "truncate"  # legacy: int(x)
    NEAREST = "nearest"


@dataclass(frozen=True, slots=True)
class ActuatorConfig:
    """STM32 steering/throttle/brake board (7-character ASCII frames)."""

    port: str | None = "/dev/ttyUSB0"  # None = auto-detect (first non-NMEA ttyUSB)
    baudrate: int = 115200
    max_steer_deg: int = 35  # protocol limit
    max_speed_level: int = 10  # protocol limit
    rounding: Rounding = Rounding.TRUNCATE
    send_rate_hz: float = 20.0  # frames are re-sent at this rate (heartbeat)
    command_timeout_s: float = 0.5  # no fresh command -> send a braking stop frame
    write_timeout_s: float = 0.05
    reconnect_backoff_min_s: float = 0.5
    reconnect_backoff_max_s: float = 5.0

    def __post_init__(self) -> None:
        _require(0 < self.max_steer_deg <= 35, "max_steer_deg must be in (0, 35]")
        _require(0 < self.max_speed_level <= 10, "max_speed_level must be in (0, 10]")
        _positive("send_rate_hz", self.send_rate_hz)
        _positive("command_timeout_s", self.command_timeout_s)
        _require(
            0.0 < self.reconnect_backoff_min_s <= self.reconnect_backoff_max_s,
            "reconnect backoff must satisfy 0 < min <= max",
        )


# --------------------------------------------------------------------------- localization


@dataclass(frozen=True, slots=True)
class GeoOriginConfig:
    lat_deg: float = 10.8532570333  # legacy base_latitude
    lon_deg: float = 106.7715131967  # legacy base_longitude


@dataclass(frozen=True, slots=True)
class GnssConfig:
    port: str | None = None  # None = auto-detect the port that streams NMEA
    baudrate: int = 115200
    read_timeout_s: float = 0.1
    max_correction_age_s: float = 1.3  # legacy: epochs with age >= 1.3 s are discarded
    reconnect_backoff_min_s: float = 0.2
    reconnect_backoff_max_s: float = 2.0

    def __post_init__(self) -> None:
        _positive("read_timeout_s", self.read_timeout_s)
        _positive("max_correction_age_s", self.max_correction_age_s)


@dataclass(frozen=True, slots=True)
class LocalizationConfig:
    origin: GeoOriginConfig = field(default_factory=GeoOriginConfig)
    heading_smoothing_window: int = 5  # legacy yaw_buffer maxlen (now a circular mean)
    heading_max_rate_deg_s: float = 80.0  # legacy anti-jump limiter
    rtk_qualities: tuple[FixQuality, ...] = (FixQuality.RTK_FIXED, FixQuality.INS_FUSION)
    stale_timeout_s: float = 0.5  # no GNSS epoch for this long -> LOST

    def __post_init__(self) -> None:
        _require(self.heading_smoothing_window >= 1, "heading_smoothing_window must be >= 1")
        _positive("heading_max_rate_deg_s", self.heading_max_rate_deg_s)
        _positive("stale_timeout_s", self.stale_timeout_s)
        _require(len(self.rtk_qualities) > 0, "rtk_qualities must not be empty")


# --------------------------------------------------------------------------- map / routing


@dataclass(frozen=True, slots=True)
class MapConfig:
    map_file: str = "data/maps/hcmute_campus/map.yaml"


@dataclass(frozen=True, slots=True)
class RoutingConfig:
    start_search_radius_m: float = 10.0  # legacy projection threshold
    start_max_heading_error_deg: float = 60.0  # lane direction must match the vehicle
    goal_snap_radius_m: float = 40.0  # unreachable goal -> nearest reachable lane end

    def __post_init__(self) -> None:
        _positive("start_search_radius_m", self.start_search_radius_m)
        _require(0.0 < self.start_max_heading_error_deg <= 180.0, "invalid heading error")
        _non_negative("goal_snap_radius_m", self.goal_snap_radius_m)


class RouteSource(Enum):
    LANE_GRAPH = "lane_graph"  # route computed on the HD map
    WAYPOINT_FILE = "waypoint_file"  # legacy: a pre-merged lat,lon file


@dataclass(frozen=True, slots=True)
class RouteConfig:
    source: RouteSource = RouteSource.LANE_GRAPH
    waypoint_file: str | None = None  # used when source = waypoint_file
    default_destination: str | None = None  # requested automatically at startup
    auto_engage: bool = True  # legacy: driving starts as soon as the route is ready


# --------------------------------------------------------------------------- planning


@dataclass(frozen=True, slots=True)
class ReferenceLineConfig:
    projection_window_m: float = 15.0  # search window around the previous s [m]
    reinitialize_distance_m: float = 5.0  # |d| above this -> global re-projection [m]

    def __post_init__(self) -> None:
        _positive("projection_window_m", self.projection_window_m)
        _positive("reinitialize_distance_m", self.reinitialize_distance_m)


class InitialSpeedMode(Enum):
    FIXED = "fixed"  # legacy: constant c_speed = 2.8 m/s
    MEASURED = "measured"  # GNSS speed


@dataclass(frozen=True, slots=True)
class FrenetConfig:
    """Frenet sampling planner (values of the prototype, see legacy file header)."""

    max_speed_mps: float = 20.0 / 3.6
    max_accel_mps2: float = 3.0
    max_curvature_1pm: float = 10.0
    lateral_min_m: float = -1.0
    lateral_max_m: float = 6.0 * 0.67  # legacy MAX_ROAD_WIDTH * 0.67
    lateral_step_m: float = 0.6
    include_zero_offset: bool = True  # legacy grid had no d=0 (0.2 m left bias)
    dt_s: float = 0.3
    min_horizon_s: float = 4.0
    max_horizon_s: float = 5.0
    target_speed_mps: float = 18.0 / 3.6
    target_speed_step_mps: float = 0.1 / 3.6
    target_speed_samples: int = 1
    k_jerk: float = 0.1
    k_time: float = 0.1
    k_deviation: float = 1.0
    k_lateral: float = 2.0
    k_longitudinal: float = 1.0
    initial_speed_mode: InitialSpeedMode = InitialSpeedMode.FIXED
    initial_speed_mps: float = 2.8
    debug_max_candidates: int = 60

    def __post_init__(self) -> None:
        _require(self.lateral_min_m < self.lateral_max_m, "lateral_min_m must be < max")
        _positive("lateral_step_m", self.lateral_step_m)
        _positive("dt_s", self.dt_s)
        _require(0.0 < self.min_horizon_s < self.max_horizon_s, "0 < min_horizon < max_horizon")
        _require(self.min_horizon_s > self.dt_s, "horizon must be longer than dt")
        _require(self.target_speed_samples >= 0, "target_speed_samples must be >= 0")
        _positive("max_speed_mps", self.max_speed_mps)
        _positive("initial_speed_mps", self.initial_speed_mps)
        # otherwise every candidate is rejected by the max_speed check (planner never succeeds)
        top = self.target_speed_mps + self.target_speed_samples * self.target_speed_step_mps
        _require(top <= self.max_speed_mps, "sampled target speeds must not exceed max_speed_mps")
        _require(self.initial_speed_mps <= self.max_speed_mps, "initial_speed_mps > max_speed_mps")


@dataclass(frozen=True, slots=True)
class CollisionConfig:
    robot_radius_m: float = 2.2  # legacy ROBOT_RADIUS
    ignore_near_fraction: float = 0.25  # legacy: first quarter of each candidate not checked

    def __post_init__(self) -> None:
        _positive("robot_radius_m", self.robot_radius_m)
        _require(0.0 <= self.ignore_near_fraction < 1.0, "ignore_near_fraction in [0, 1)")


@dataclass(frozen=True, slots=True)
class ZoneConfig:
    """Rectangular zone in BASE_LINK in front of the vehicle."""

    half_width_m: float
    length_m: float

    def __post_init__(self) -> None:
        _positive("half_width_m", self.half_width_m)
        _positive("length_m", self.length_m)

    def contains(self, x_forward: float, y_left: float) -> bool:
        return 0.0 <= x_forward <= self.length_m and abs(y_left) <= self.half_width_m


@dataclass(frozen=True, slots=True)
class BehaviorConfig:
    cruise_speed_mps: float = 9.0 / 3.6  # centre of the legacy 8-10 km/h band
    hazard_speed_mps: float = 6.5 / 3.6
    road_following_speed_mps: float = 6.0 / 3.6
    pedestrian_zone: ZoneConfig = field(default_factory=lambda: ZoneConfig(1.6, 8.5))
    pedestrian_confirm_s: float = 0.01  # legacy: person must persist > 0.01 s
    pedestrian_resume_s: float = 1.5  # legacy: zone clear for 1.5 s before resuming
    hazard_zone: ZoneConfig = field(default_factory=lambda: ZoneConfig(4.0, 8.0))
    hazard_classes: tuple[ObjectClass, ...] = (
        ObjectClass.PEDESTRIAN,
        ObjectClass.CYCLIST,
        ObjectClass.VEHICLE,
    )
    planner_obstacle_classes: tuple[ObjectClass, ...] = (ObjectClass.CYCLIST, ObjectClass.VEHICLE)
    goal_tolerance_m: float = 2.5
    goal_slowdown_radius_m: float = 8.0
    perception_max_age_s: float = 0.5  # older object lists are ignored
    # legacy seg_delay_thang; the prototype's 6 s intersection delay (seg_delay_cua) never had
    # an effect because trajectory steering is kept for as long as an intersection is seen
    road_following_handover_s: float = 1.0

    def __post_init__(self) -> None:
        _positive("goal_tolerance_m", self.goal_tolerance_m)
        _positive("goal_slowdown_radius_m", self.goal_slowdown_radius_m)
        _non_negative("pedestrian_confirm_s", self.pedestrian_confirm_s)
        _non_negative("pedestrian_resume_s", self.pedestrian_resume_s)
        _positive("perception_max_age_s", self.perception_max_age_s)


@dataclass(frozen=True, slots=True)
class PlanningConfig:
    reference_line: ReferenceLineConfig = field(default_factory=ReferenceLineConfig)
    frenet: FrenetConfig = field(default_factory=FrenetConfig)
    collision: CollisionConfig = field(default_factory=CollisionConfig)
    behavior: BehaviorConfig = field(default_factory=BehaviorConfig)


# --------------------------------------------------------------------------- control


@dataclass(frozen=True, slots=True)
class PurePursuitConfig:
    lookahead_m: float = 4.5  # legacy lookahead_distance
    use_actual_lookahead_distance: bool = False  # legacy uses the nominal Ld in the formula

    def __post_init__(self) -> None:
        _positive("lookahead_m", self.lookahead_m)


@dataclass(frozen=True, slots=True)
class SteeringFilterConfig:
    tau_s: float = -0.1 / math.log(0.7)  # legacy alpha 0.7 @ 10 Hz
    tau_road_following_s: float = -0.1 / math.log(0.6)  # legacy alpha 0.6 (straight)
    tau_road_following_intersection_s: float = -0.1 / math.log(0.8)  # legacy alpha 0.8
    max_rate_deg_s: float | None = None  # optional slew-rate limit (legacy: none)

    def __post_init__(self) -> None:
        _positive("tau_s", self.tau_s)
        _positive("tau_road_following_s", self.tau_road_following_s)
        _positive("tau_road_following_intersection_s", self.tau_road_following_intersection_s)
        if self.max_rate_deg_s is not None:
            _positive("max_rate_deg_s", self.max_rate_deg_s)


@dataclass(frozen=True, slots=True)
class SpeedBandConfig:
    """Bang-bang regulator of the open-loop throttle level around a GNSS speed band."""

    low_kmh: float
    high_kmh: float
    level_below: int  # speed < low
    level_inside: int  # low <= speed < high
    level_above: int  # speed >= high

    def __post_init__(self) -> None:
        _require(0.0 <= self.low_kmh < self.high_kmh, "speed band needs 0 <= low < high")

    def level(self, speed_kmh: float) -> int:
        if speed_kmh >= self.high_kmh:
            return self.level_above
        if speed_kmh < self.low_kmh:
            return self.level_below
        return self.level_inside


@dataclass(frozen=True, slots=True)
class LongitudinalConfig:
    cruise_band: SpeedBandConfig = field(default_factory=lambda: SpeedBandConfig(8, 10, 10, 9, 4))
    hazard_band: SpeedBandConfig = field(default_factory=lambda: SpeedBandConfig(6, 7, 8, 7, 5))
    level_tau_s: float = -0.1 / math.log(0.91)  # legacy alpha 0.91 @ 10 Hz
    stop_level: int = 1  # legacy "stop" for pedestrians / sensor faults
    # the prototype did not brake for pedestrians / sensor faults (level 1 only); in simulation
    # that leaves ~2 m to a standing pedestrian instead of ~5 m (docs/refactoring_report.md)
    stop_brake: bool = True
    emergency_level: int = 0
    road_following_level: int = 6  # legacy seg-mode target
    resume_level: int = 4  # legacy speed_filtered after a pedestrian stop clears
    goal_cap_max_level: int = 8  # legacy slow_down_speed(distance, 8)
    goal_cap_offset_m: float = 5.0  # sigmoid centre [m]
    goal_cap_gain_1pm: float = 1.0  # sigmoid slope [1/m]
    rounding: Rounding = Rounding.TRUNCATE

    def __post_init__(self) -> None:
        _positive("level_tau_s", self.level_tau_s)
        for name in ("stop_level", "emergency_level", "road_following_level", "resume_level"):
            _require(0 <= getattr(self, name) <= 10, f"{name} must be in [0, 10]")


@dataclass(frozen=True, slots=True)
class RoadFollowingControlConfig:
    """PID on the image-space road-following error (legacy SegFormer PID)."""

    kp_deg_per_px: float = 0.1
    ki: float = 0.0001
    kd: float = 0.013
    integral_limit: float = 5.0
    output_limit_deg: float = 20.0
    windup_reset_deg: float = 20.0

    def __post_init__(self) -> None:
        _positive("output_limit_deg", self.output_limit_deg)
        _non_negative("integral_limit", self.integral_limit)


@dataclass(frozen=True, slots=True)
class ControlConfig:
    pure_pursuit: PurePursuitConfig = field(default_factory=PurePursuitConfig)
    steering_filter: SteeringFilterConfig = field(default_factory=SteeringFilterConfig)
    longitudinal: LongitudinalConfig = field(default_factory=LongitudinalConfig)
    road_following: RoadFollowingControlConfig = field(default_factory=RoadFollowingControlConfig)
    trajectory_timeout_s: float = 0.5
    localization_timeout_s: float = 0.5

    def __post_init__(self) -> None:
        _positive("trajectory_timeout_s", self.trajectory_timeout_s)
        _positive("localization_timeout_s", self.localization_timeout_s)


# --------------------------------------------------------------------------- perception


class CameraSourceType(Enum):
    DEVICE = "device"
    VIDEO = "video"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class CameraConfig:
    source: CameraSourceType = CameraSourceType.DEVICE
    device_index: int = 2  # legacy camera_index
    video_path: str | None = None
    width_px: int = 640
    height_px: int = 480
    fps: float = 60.0
    undistort: bool = True
    camera_matrix_file: str = "OBSTACLES/camera_param/camera_matrix.txt"
    distortion_file: str = "OBSTACLES/camera_param/distortion_coefficients.txt"
    open_retries: int = 5
    reopen_backoff_s: float = 1.0

    def __post_init__(self) -> None:
        _require(self.width_px > 0 and self.height_px > 0, "image size must be positive")
        _positive("fps", self.fps)


class IntrinsicsSource(Enum):
    CONFIG = "config"  # legacy hard-coded fx=fy=267, cx=320, cy=245
    CALIBRATION_FILE = "calibration_file"


@dataclass(frozen=True, slots=True)
class IntrinsicsConfig:
    source: IntrinsicsSource = IntrinsicsSource.CONFIG
    fx_px: float = 267.0
    fy_px: float = 267.0
    cx_px: float = 320.0
    cy_px: float = 245.0


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    enabled: bool = True
    weights: str = "yolo11n.pt"
    # COCO id -> class. Legacy requested [0,1,2,3,4,7] but only kept 2/5/7 as obstacles:
    # bicycles (1) and motorcycles (3) were silently dropped and 4 is "airplane".
    class_map: dict[int, ObjectClass] = field(
        default_factory=lambda: {
            0: ObjectClass.PEDESTRIAN,
            1: ObjectClass.CYCLIST,
            2: ObjectClass.VEHICLE,
            3: ObjectClass.CYCLIST,
            5: ObjectClass.VEHICLE,
            7: ObjectClass.VEHICLE,
        }
    )
    min_confidence: float = 0.25  # ultralytics default used by the prototype
    min_box_px: float = 10.0
    max_box_px: float = 400.0

    def __post_init__(self) -> None:
        _require(0.0 <= self.min_confidence <= 1.0, "min_confidence in [0, 1]")
        _require(0.0 <= self.min_box_px < self.max_box_px, "0 <= min_box_px < max_box_px")


@dataclass(frozen=True, slots=True)
class DepthConfig:
    enabled: bool = True
    encoder: str = "vits"
    checkpoint: str = "autonomous_car/perception_node/checkpoints/depth_anything_v2_vits.pth"
    input_size_px: int = 518
    scale_factor: float = 1.25  # legacy DEPTH_SCALE_FACTOR: z = scale / normalised disparity
    max_depth_m: float = 30.0
    max_lateral_m: float = 8.0

    def __post_init__(self) -> None:
        _require(self.encoder in ("vits", "vitb", "vitl", "vitg"), "unknown depth encoder")
        _positive("scale_factor", self.scale_factor)


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    enabled: bool = True
    model_dir: str = "OBSTACLES/Segformer/model_iou_v2"
    input_width_px: int = 640
    input_height_px: int = 480
    road_class: int = 1
    car_class: int = 2
    measurement_row_px: int = 200
    fallback_row_offset_px: int = 50
    car_side_row_start_px: int = 190
    intersection_row_px: int = 240
    intersection_width_px: int = 600
    center_offset_px: int = 40
    left_edge_offset_px: int = 105
    right_edge_offset_px: int = 40
    reference_column_px: float = 325.0  # legacy X_REF


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    detect_every_n_frames: int = 3  # legacy: YOLO + depth on every 3rd frame
    detect_every_n_frames_road_following: int = 4  # legacy: every 4th frame in seg mode
    segment_every_n_frames: int = 1  # legacy: segmentation on every frame in seg mode

    def __post_init__(self) -> None:
        for name in (
            "detect_every_n_frames",
            "detect_every_n_frames_road_following",
            "segment_every_n_frames",
        ):
            _require(getattr(self, name) >= 1, f"{name} must be >= 1")


@dataclass(frozen=True, slots=True)
class PerceptionConfig:
    backend: str = "torch"  # "torch" (real models) or "none" (no inference)
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    fp16_autocast: bool = True  # CUDA only
    torch_compile: bool = False  # legacy compiled with max-autotune (slow startup)
    warmup_iterations: int = 2
    camera: CameraConfig = field(default_factory=CameraConfig)
    intrinsics: IntrinsicsConfig = field(default_factory=IntrinsicsConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)

    def __post_init__(self) -> None:
        _require(self.backend in ("torch", "none"), "perception.backend must be torch|none")
        _require(self.device in ("auto", "cuda", "cpu"), "perception.device must be auto|cuda|cpu")
        _require(self.warmup_iterations >= 0, "warmup_iterations must be >= 0")


# --------------------------------------------------------------------------- system / runtime


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    localization_timeout_s: float = 0.5
    rtk_recover_hold_s: float = 3.0  # legacy: RTK fixed continuously 3 s before leaving seg mode
    road_following_fallback: bool = True  # legacy seg_mode on RTK loss
    perception_timeout_s: float = 1.0
    require_perception: bool = True  # legacy stops on camera error
    require_actuator: bool = True
    max_replanning_s: float | None = None  # None = retry while braking (legacy behaviour)

    def __post_init__(self) -> None:
        _positive("localization_timeout_s", self.localization_timeout_s)
        _non_negative("rtk_recover_hold_s", self.rtk_recover_hold_s)
        _positive("perception_timeout_s", self.perception_timeout_s)


@dataclass(frozen=True, slots=True)
class SystemConfig:
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    initialization_timeout_s: float | None = None  # None = wait for localization forever


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    autonomy_rate_hz: float = 10.0  # localization -> system -> planning -> control
    planning_divider: int = 1  # plan every N autonomy cycles
    command_queue_size: int = 32
    event_queue_size: int = 64
    max_consecutive_errors: int = 10  # module step exceptions before the module is FAILED
    metrics_log_period_s: float = 5.0
    shutdown_timeout_s: float = 2.0
    log_level: str = "INFO"
    log_json_file: str | None = None

    def __post_init__(self) -> None:
        _positive("autonomy_rate_hz", self.autonomy_rate_hz)
        _require(self.planning_divider >= 1, "planning_divider must be >= 1")
        _require(self.command_queue_size >= 1, "command_queue_size must be >= 1")
        _require(
            self.log_level.upper() in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
            "invalid log_level",
        )


@dataclass(frozen=True, slots=True)
class VisualizationConfig:
    enabled: bool = True
    rate_hz: float = 10.0
    view_behind_m: float = 10.0
    view_ahead_m: float = 35.0
    view_side_m: float = 20.0
    follow_heading: bool = False  # True = ego-up view (legacy), False = north-up
    show_candidates: bool = True
    history_s: float = 30.0
    record_file: str | None = None  # JSON-lines DebugSnapshot recording

    def __post_init__(self) -> None:
        _positive("rate_hz", self.rate_hz)


@dataclass(frozen=True, slots=True)
class HmiConfig:
    keyboard: bool = True
    audio: bool = True
    sounds: dict[str, str] = field(
        default_factory=lambda: {
            "collision_warning": "VISUALIZATION/sound/forward_collision_warning.wav",
            "destination_reached": "VISUALIZATION/sound/reach.wav",
            "click": "VISUALIZATION/sound/click.wav",
        }
    )
    poi_announcements: bool = True
    audio_queue_size: int = 8


# --------------------------------------------------------------------------- simulation


@dataclass(frozen=True, slots=True)
class SimObstacleConfig:
    object_class: ObjectClass
    x_m: float  # MAP start position (or lane-relative if lane_id is given)
    y_m: float
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    appear_s: float = 0.0
    disappear_s: float | None = None
    lane_id: str | None = None  # if set, x_m = arc length on the lane, y_m = lateral offset


@dataclass(frozen=True, slots=True)
class SimFixQualityWindow:
    start_s: float
    end_s: float
    quality: FixQuality


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    start_lane: str | None = "T_A_BB"  # initial pose on this lane ...
    start_s_m: float = 5.0  # ... at this arc length
    start_lateral_m: float = 0.0
    start_yaw_offset_deg: float = 0.0
    speed_per_level_kmh: float = 1.0  # steady-state speed per throttle level
    level_deadband: int = 1  # levels <= deadband do not move the vehicle
    speed_time_constant_s: float = 1.5
    brake_decel_mps2: float = 3.0
    steering_time_constant_s: float = 0.2
    gnss_rate_hz: float = 10.0
    gnss_position_noise_m: float = 0.0
    gnss_heading_noise_deg: float = 0.0
    seed: int = 0
    fix_quality_windows: tuple[SimFixQualityWindow, ...] = ()
    obstacles: tuple[SimObstacleConfig, ...] = ()
    perception_rate_hz: float = 10.0
    perception_latency_s: float = 0.1
    perception_range_m: float = 30.0
    road_following_noise_px: float = 0.0

    def __post_init__(self) -> None:
        _positive("speed_time_constant_s", self.speed_time_constant_s)
        _positive("gnss_rate_hz", self.gnss_rate_hz)
        _positive("perception_rate_hz", self.perception_rate_hz)


# --------------------------------------------------------------------------- root


class ProfileMode(Enum):
    SIM = "sim"
    VEHICLE = "vehicle"
    REPLAY = "replay"


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    name: str = "sim"
    mode: ProfileMode = ProfileMode.SIM
    replay_file: str | None = None  # GNSS CSV for replay mode
    replay_speed: float = 1.0


@dataclass(frozen=True, slots=True)
class StackConfig:
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    actuator: ActuatorConfig = field(default_factory=ActuatorConfig)
    gnss: GnssConfig = field(default_factory=GnssConfig)
    localization: LocalizationConfig = field(default_factory=LocalizationConfig)
    map: MapConfig = field(default_factory=MapConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    route: RouteConfig = field(default_factory=RouteConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    hmi: HmiConfig = field(default_factory=HmiConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    base_dir: Path = field(default_factory=Path.cwd)  # relative paths are resolved from here

    def __post_init__(self) -> None:
        _require(
            self.control.pure_pursuit.lookahead_m > 0.0,
            "control.pure_pursuit.lookahead_m must be > 0",
        )
        _require(
            self.vehicle.max_steer_deg <= self.actuator.max_steer_deg,
            "vehicle.max_steer_deg must not exceed actuator.max_steer_deg",
        )

    def resolve(self, path: str | Path) -> Path:
        """Resolve a configured path relative to :attr:`base_dir`."""
        p = Path(path).expanduser()
        return p if p.is_absolute() else (self.base_dir / p)
