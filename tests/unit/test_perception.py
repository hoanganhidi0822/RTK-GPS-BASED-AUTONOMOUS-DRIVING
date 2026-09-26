from __future__ import annotations

import ast
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from legacy_support import REPO_ROOT
from rtkad.common.clock import MonotonicClock
from rtkad.common.errors import ModelInferenceFailure
from rtkad.common.frames import FrameId
from rtkad.config.schema import (
    DepthConfig,
    DetectorConfig,
    PerceptionConfig,
    SchedulerConfig,
    SegmentationConfig,
)
from rtkad.msgs.base import Header
from rtkad.msgs.perception import CameraFrame, CarSide, ObjectClass, PerceptionResult
from rtkad.msgs.system import SafetyStatus
from rtkad.perception.adapters.yolo import results_to_detections
from rtkad.perception.interfaces import DepthMap, Detections2D, ModelAdapter, SegmentationMask
from rtkad.perception.pipeline import PerceptionPipeline
from rtkad.perception.postprocess import Intrinsics, estimate_objects, normalise_depth
from rtkad.perception.road_following import measure_road
from rtkad.perception.scheduler import InferenceScheduler
from rtkad.perception.service import PerceptionService
from rtkad.runtime.bus import Topic

LEGACY_K = Intrinsics(267.0, 267.0, 320.0, 245.0)


def legacy_objects(dets: Detections2D, depth_raw: np.ndarray) -> tuple[list, list]:
    """Transcription of OBSTACLES/obstacle_seg.py:146-211 (without drawing)."""
    depth_map = (depth_raw - depth_raw.min()) / (depth_raw.max() - depth_raw.min()) * 65535
    inv_k = np.linalg.inv(np.array([[267, 0, 320], [0, 267, 245], [0, 0, 1]]))
    persons, obstacles = [], []
    for box, class_id in zip(dets.boxes_xyxy, dets.class_ids, strict=True):
        if class_id not in [0, 1, 2, 3, 4, 7]:
            continue
        xmin, ymin, xmax, ymax = box
        w, h = xmax - xmin, ymax - ymin
        if w < 10 or h < 10 or w > 400 or h > 400:
            continue
        vals = depth_map[int(ymin) : int(ymax), int(xmin) : int(xmax)]
        if vals.size == 0:
            continue
        dv = np.median(vals)
        if dv <= 1e-3:
            continue
        z_camera = (65535 / dv) * 1.25
        cam = inv_k @ (np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, 1]) * z_camera)
        x_real, z_real = cam[0], cam[2]
        if z_real < 30 and abs(x_real) <= 8:
            if class_id == 0:
                persons.append((x_real, z_real))
            elif class_id in (2, 5, 7):
                obstacles.append((x_real, z_real))
    return persons, obstacles


@pytest.mark.legacy
def test_object_estimation_matches_legacy() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = 12
        x0 = rng.uniform(0, 600, n)
        y0 = rng.uniform(100, 440, n)
        boxes = np.column_stack((x0, y0, x0 + rng.uniform(5, 120, n), y0 + rng.uniform(5, 120, n)))
        dets = Detections2D(
            boxes.astype(np.float32),
            rng.choice([0, 1, 2, 3, 4, 7], n).astype(np.int64),
            np.full(n, 0.9, np.float32),
        )
        depth = rng.uniform(0.1, 5.0, (480, 640)).astype(np.float32)
        persons, vehicles = legacy_objects(dets, depth)
        objs = estimate_objects(
            dets, normalise_depth(DepthMap(depth)), LEGACY_K, DetectorConfig(), DepthConfig()
        )
        new_persons = [(-o.y, o.x) for o in objs if o.object_class is ObjectClass.PEDESTRIAN]
        new_vehicles = [(-o.y, o.x) for o in objs if o.object_class is ObjectClass.VEHICLE]
        assert np.allclose(new_persons, persons, atol=1e-3) or (not persons and not new_persons)
        assert np.allclose(new_vehicles, vehicles, atol=1e-3) or (not vehicles and not new_vehicles)
        # safety fix: bicycles (1) and motorcycles (3) are now reported, airplanes (4) are not
        cyclists = [o for o in objs if o.object_class is ObjectClass.CYCLIST]
        assert all(o.object_class is not ObjectClass.UNKNOWN for o in objs)
        assert len(objs) == len(persons) + len(vehicles) + len(cyclists)


def _legacy_road_functions() -> dict:
    path = REPO_ROOT / "OBSTACLES/Segformer/road_segmentation.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {
        "find_midpoint_segment",
        "find_right_lane",
        "find_left_lane",
        "is_intersection",
        "detect_car_position_from_mask",
    }
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    ns: dict = {"np": np}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), ns)
    return ns


def legacy_target(ns: dict, labels: np.ndarray) -> tuple[float, bool, str]:
    """The x_coord logic of get_steering_angle()."""
    side = ns["detect_car_position_from_mask"](labels, car_class=2, row_start=190)
    crossing = ns["is_intersection"](labels, row=240, threshold=600, road_class=1)
    row = 200
    if side == "right":
        _, center, left, right = ns["find_left_lane"](labels, row)
    elif side == "left":
        _, center, left, right = ns["find_right_lane"](labels, row)
    else:
        _, center, left, right = ns["find_midpoint_segment"](labels, row)
    x_center = center + 40
    x_left = np.clip(left[0] + 105, 0, labels.shape[1] - 1)
    x_right = np.clip(right[0] - 40, 0, labels.shape[1] - 1)
    x = x_left if side == "right" else x_right if side == "left" else x_center
    return float(x), bool(crossing), side


@pytest.mark.legacy
def test_road_following_matches_legacy() -> None:
    ns = _legacy_road_functions()
    rng = np.random.default_rng(5)
    cfg = SegmentationConfig()
    for trial in range(60):
        labels = np.zeros((480, 640), dtype=np.int64)
        left = int(rng.integers(0, 300))
        right = int(rng.integers(left + 1, 640))
        top = int(rng.choice([150, 230, 260]))  # sometimes the measurement row has no road
        labels[top:, left:right] = 1
        for _ in range(int(rng.integers(0, 3))):
            cx = int(rng.integers(0, 600))
            labels[300:400, cx : cx + 40] = 2
        if trial % 7 == 0:
            labels[:] = 0
        x, crossing, side = legacy_target(ns, labels)
        m = measure_road(labels, cfg)
        assert m.target_px == pytest.approx(x)
        assert m.is_intersection is crossing
        assert (
            m.car_side
            is {"left": CarSide.LEFT, "right": CarSide.RIGHT, "center": CarSide.NONE}[side]
        )
        assert m.error_px == pytest.approx(x - 325.0)


def test_scheduler_matches_legacy_frame_pattern() -> None:
    sched = InferenceScheduler(SchedulerConfig())
    plans = [sched.next(road_following=False) for _ in range(9)]
    assert [p.detect for p in plans] == [True, False, False] * 3  # legacy count 3, 6, 9
    rf = [sched.next(road_following=True) for _ in range(4)]
    assert all(p.segment for p in rf)
    assert sum(p.detect for p in rf) == 1
    no_seg = InferenceScheduler(SchedulerConfig(), segmentation_available=False)
    assert not no_seg.next(road_following=True).segment


class FakeModel(ModelAdapter):
    def __init__(self, name: str, output: object, fail: bool = False) -> None:
        super().__init__("cpu")
        self.name = name
        self.output = output
        self.fail = fail
        self.calls = 0

    def _load(self) -> None:
        pass

    def _warmup_once(self, image: np.ndarray) -> None:
        self.calls += 1

    def _infer(self, image: np.ndarray) -> object:
        self.calls += 1
        if self.fail:
            raise RuntimeError("CUDA out of memory")
        return self.output

    def detect(self, image: np.ndarray) -> Detections2D:
        return self._timed(self._infer, image)  # type: ignore[return-value]

    estimate = detect  # type: ignore[assignment]
    segment = detect  # type: ignore[assignment]


def _frame(seq: int, t: float) -> CameraFrame:
    img = np.zeros((480, 640, 3), np.uint8)
    return CameraFrame(Header(t, FrameId.CAMERA, seq), seq, img)


def _pipeline(fail_depth: bool = False) -> tuple[PerceptionPipeline, FakeModel, FakeModel]:
    dets = Detections2D(
        np.array([[300, 200, 340, 300]], np.float32), np.array([0]), np.array([0.8], np.float32)
    )
    depth = np.ones((480, 640), np.float32)
    depth[200:300, 300:340] = 3.0
    det = FakeModel("yolo", dets)
    dep = FakeModel("depth", DepthMap(depth), fail=fail_depth)
    road = np.zeros((480, 640), np.int64)
    road[180:, 100:500] = 1
    seg = FakeModel("seg", SegmentationMask(road))
    for m in (det, dep, seg):
        m.load()
    return PerceptionPipeline(PerceptionConfig(), LEGACY_K, det, dep, seg), det, seg


def test_pipeline_schedules_and_stamps() -> None:
    pipe, det, seg = _pipeline()
    r1 = pipe.process(_frame(1, 10.0), road_following=False)  # detection frame
    r2 = pipe.process(_frame(2, 10.1), road_following=False)  # cached objects
    assert det.calls == 1
    assert len(r1.objects) == 1
    assert r1.objects[0].object_class is ObjectClass.PEDESTRIAN
    assert r2.objects == r1.objects
    assert r2.objects_stamp == 10.0  # stamp of the frame the objects were measured on
    assert r2.header.stamp == 10.1
    assert r2.road_following is None
    r3 = pipe.process(_frame(3, 10.2), road_following=True)
    assert seg.calls == 1
    assert r3.road_following is not None
    assert r3.road_following.target_px == pytest.approx(339.0)  # centre 299 + 40
    assert {d.name for d in r3.diagnostics} == {"yolo", "depth", "seg"}


def test_pipeline_survives_model_failure() -> None:
    pipe, _, _ = _pipeline(fail_depth=True)
    r = pipe.process(_frame(1, 1.0), road_following=False)
    assert r.objects == ()
    diag = {d.name: d for d in r.diagnostics}
    assert diag["depth"].failure_count == 1
    assert "out of memory" in (diag["depth"].last_error or "")


def test_adapter_requires_load() -> None:
    m = FakeModel("x", None)
    with pytest.raises(ModelInferenceFailure, match="before load"):
        m.detect(np.zeros((1, 1, 3), np.uint8))


def test_results_to_detections() -> None:
    def tensor(a: list) -> SimpleNamespace:
        arr = np.asarray(a)
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: arr))

    boxes = SimpleNamespace(
        xyxy=tensor([[1, 2, 30, 40], [5, 6, 70, 80]]), cls=tensor([0, 2]), conf=tensor([0.9, 0.5])
    )
    boxes.__len__ = lambda: 2  # type: ignore[attr-defined]

    class R:
        def __init__(self) -> None:
            self.boxes = type(
                "B",
                (),
                {"__len__": lambda s: 2, "xyxy": boxes.xyxy, "cls": boxes.cls, "conf": boxes.conf},
            )()

    d = results_to_detections([R()])
    assert d.boxes_xyxy.shape == (2, 4)
    assert list(d.class_ids) == [0, 2]
    assert results_to_detections([]).boxes_xyxy.shape == (0, 4)


def test_service_reports_camera_timeout() -> None:
    pipe, _, _ = _pipeline()
    frames: Topic[CameraFrame] = Topic("frames")
    safety: Topic[SafetyStatus] = Topic("safety")
    out: Topic[PerceptionResult] = Topic("out")
    svc = PerceptionService(pipe, frames, safety, out, MonotonicClock(), camera_timeout_s=0.1)
    stop = threading.Event()
    t = threading.Thread(target=svc.run, args=(stop,))
    t.start()
    frames.publish(_frame(1, MonotonicClock().now()))
    time.sleep(0.05)
    first = out.latest()
    time.sleep(0.5)
    stop.set()
    t.join(2.0)
    assert first is not None
    assert first.camera_ok
    last = out.latest()
    assert last is not None
    assert not last.camera_ok
