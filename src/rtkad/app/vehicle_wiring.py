"""Hardware wiring (profile ``vehicle``) and operator services (keyboard, audio)."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from rtkad.config.schema import CameraSourceType
from rtkad.msgs.localization import GnssFix
from rtkad.msgs.system import Event
from rtkad.runtime import topics
from rtkad.runtime.bus import BoundedQueue, Broadcast
from rtkad.runtime.executor import ThreadedExecutor

if TYPE_CHECKING:
    from rtkad.app.stack import Stack


def add_vehicle_services(
    stack: Stack, executor: ThreadedExecutor, gnss_q: BoundedQueue[GnssFix]
) -> None:
    from rtkad.drivers.gnss.serial_service import GnssSerialService
    from rtkad.drivers.stm32 import Stm32Service

    cfg, bus = stack.cfg, stack.bus
    executor.add_service(GnssSerialService(cfg.gnss, gnss_q, stack.clock, stack.metrics))
    executor.add_service(
        Stm32Service(
            cfg.actuator,
            bus.topic(topics.ACTUATOR_COMMAND),
            bus.topic(topics.ACTUATOR_STATUS),
            stack.clock,
        )
    )
    cam = cfg.perception.camera
    if cfg.perception.backend != "none" and cam.source is not CameraSourceType.NONE:
        from rtkad.drivers.camera import CameraService
        from rtkad.perception.factory import build_pipeline
        from rtkad.perception.service import PerceptionService

        pipeline = build_pipeline(cfg)
        assert pipeline is not None
        executor.add_service(
            CameraService(
                cam,
                bus.topic(topics.CAMERA_FRAME),
                stack.clock,
                cfg.resolve(cam.camera_matrix_file) if cam.undistort else None,
                cfg.resolve(cam.distortion_file) if cam.undistort else None,
                cfg.resolve(cam.video_path) if cam.video_path else None,
                stack.metrics,
            )
        )
        service = PerceptionService(
            pipeline,
            bus.topic(topics.CAMERA_FRAME),
            bus.topic(topics.SAFETY_STATUS),
            bus.topic(topics.PERCEPTION),
            stack.clock,
            cfg.system.safety.perception_timeout_s,
            stack.metrics,
        )
        service.warmup(cfg.perception.warmup_iterations, cam.width_px, cam.height_px)
        executor.add_service(service)


def add_operator_services(
    stack: Stack, executor: ThreadedExecutor, events: Broadcast[Event]
) -> None:
    cfg = stack.cfg
    if cfg.hmi.keyboard and sys.stdin.isatty():
        from rtkad.hmi.keyboard import KeyboardHmi

        executor.add_service(KeyboardHmi(stack.bus.queue(topics.COMMANDS), stack.clock))
    if cfg.hmi.audio:
        from rtkad.hmi.audio import AudioAnnouncer

        sounds = {name: cfg.resolve(path) for name, path in cfg.hmi.sounds.items()}
        poi_audio = {}
        if stack.hd_map is not None:
            poi_audio = {p.id: cfg.resolve(p.audio_file) for p in stack.hd_map.pois if p.audio_file}
        executor.add_service(AudioAnnouncer(events.subscribe("audio"), sounds, poi_audio))
