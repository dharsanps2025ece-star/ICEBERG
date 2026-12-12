"""TEST 5: Failure-handling tests (missing model, invalid video, interrupted stream, inference error)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from config import ModelSpec, PipelineConfig
from src.camera import StreamDisconnectedError, VideoSource, VideoSourceError
from src.detector import InferenceError, ModelNotFoundError, RoadDetector, UnsupportedModelError
from src.pipeline import RoadPerceptionPipeline, detect_frame
from src.preprocessing import FramePreprocessor


def test_missing_model_raises_model_not_found(tmp_path: Path) -> None:
    missing_spec = ModelSpec(
        name="road_damage",
        weights_path=tmp_path / "nonexistent.pt",
        description="Missing model",
        architecture="YOLOv8s",
        source_url="local://missing",
        dataset="test",
        license_name="Apache-2.0",
        task_type="detect",
    )
    detector = RoadDetector([missing_spec], device="cpu")
    with pytest.raises(ModelNotFoundError):
        detector.load_models()


def test_unsupported_model_name_raises_error() -> None:
    cfg = PipelineConfig(enabled_models=["nonexistent_model_xyz"], save_annotated_video=False)
    pipeline = RoadPerceptionPipeline(config=cfg)
    with pytest.raises(UnsupportedModelError):
        pipeline.start()


def test_invalid_video_file_raises_video_source_error(tmp_path: Path) -> None:
    cam = VideoSource(str(tmp_path / "missing_video.mp4"))
    with pytest.raises(VideoSourceError):
        cam.open()


def test_corrupted_empty_frame_raises_value_error() -> None:
    prep = FramePreprocessor()
    with pytest.raises(ValueError):
        prep.process(np.array([], dtype=np.uint8))


def test_stream_temporary_disconnection_recovers() -> None:
    class _FlakyCapture:
        def __init__(self, attempt_num: int):
            self.attempt_num = attempt_num
            self.reads = 0

        def isOpened(self) -> bool:
            return True

        def set(self, prop, val) -> bool:
            return True

        def get(self, prop) -> float:
            return 30.0

        def read(self):
            self.reads += 1
            # First connection fails on 2nd frame; reconnected instance succeeds
            if self.attempt_num == 1 and self.reads >= 2:
                return False, None
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    attempts = {"count": 0}

    def factory(_src):
        attempts["count"] += 1
        return _FlakyCapture(attempts["count"])

    cam = VideoSource(
        source="http://192.168.1.50:8080/video",
        max_reconnect_attempts=2,
        reconnect_delay_seconds=0.0,
        capture_factory=factory,
    )
    cam.open()
    ok1, f1 = cam.read()
    assert ok1 and f1 is not None
    ok2, f2 = cam.read()
    assert ok2 and f2 is not None
    assert cam.reconnect_count == 1
    cam.close()


def test_stream_permanent_disconnection_raises_error() -> None:
    class _DeadCapture:
        def isOpened(self) -> bool:
            return True

        def set(self, prop, val) -> bool:
            return True

        def get(self, prop) -> float:
            return 30.0

        def read(self):
            return False, None

        def release(self) -> None:
            pass

    cam = VideoSource(
        source="rtsp://192.168.1.50:8554/live",
        max_reconnect_attempts=2,
        reconnect_delay_seconds=0.0,
        capture_factory=lambda _src: _DeadCapture(),
    )
    cam.open()
    with pytest.raises(StreamDisconnectedError):
        cam.read()
    cam.close()


def test_inference_failure_is_not_silently_ignored(tmp_path: Path) -> None:
    weights = tmp_path / "broken.pt"
    weights.write_bytes(b"dummy")
    spec = ModelSpec(
        name="road_damage",
        weights_path=weights,
        description="Broken model",
        architecture="YOLOv8s",
        source_url="local://test",
        dataset="test",
        license_name="Apache-2.0",
        task_type="detect",
    )

    class _ExplodingYOLO:
        names = {0: "pothole"}
        task = "detect"

        def to(self, device):
            return self

        def predict(self, **kwargs):
            raise RuntimeError("CUDA OOM simulation")

    detector = RoadDetector([spec], device="cpu", yolo_loader=lambda _: _ExplodingYOLO())
    detector.load_models()
    pipeline = RoadPerceptionPipeline(
        config=PipelineConfig(save_annotated_video=False),
        detector=detector,
    )
    with pytest.raises(InferenceError, match="CUDA OOM simulation"):
        detect_frame(np.zeros((240, 320, 3), dtype=np.uint8), pipeline=pipeline)
