"""End-to-end integration tests on synthetic MP4 video and optional live-weights check."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import MODELS_DIR, PipelineConfig, build_default_model_registry
from scripts.generate_sample_video import generate_synthetic_road_video
from src.detector import RoadDetector
from src.pipeline import RoadPerceptionPipeline
from tests.test_output_validation import FakeYOLO, _FakeBox, _make_dummy_spec


def test_end_to_end_prerecorded_video_pipeline(tmp_path: Path) -> None:
    video_path = generate_synthetic_road_video(
        tmp_path / "road.mp4", num_frames=10, width=640, height=360, fps=10.0
    )
    spec = _make_dummy_spec(tmp_path)

    def _dynamic_boxes(call_idx: int, _src):
        # Alternate between a pothole detection and an empty frame
        if call_idx % 2 == 0:
            return [_FakeBox(3, 0.87, [260.0, 200.0, 340.0, 250.0])]
        return []

    fake_model = FakeYOLO(str(spec.weights_path), predictions=_dynamic_boxes)
    detector = RoadDetector([spec], device="cpu", yolo_loader=lambda _: fake_model)
    detector.load_models()

    cfg = PipelineConfig(
        source=str(video_path),
        output_dir=tmp_path / "output",
        run_name="e2e_run",
        enable_tracking=True,
        save_annotated_video=True,
    )
    pipeline = RoadPerceptionPipeline(config=cfg, detector=detector)
    summary = pipeline.run()

    assert summary["frames_processed"] == 10
    assert summary["total_detections"] == 5

    json_path = Path(summary["exports"]["json"])
    csv_path = Path(summary["exports"]["csv"])
    jsonl_path = Path(summary["exports"]["jsonl"])
    vid_path = Path(summary["annotated_video"])

    assert json_path.exists()
    assert csv_path.exists()
    assert jsonl_path.exists()
    assert vid_path.exists() and vid_path.stat().st_size > 0

    records = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(records) == 5
    assert records[0]["class_name"] == "pothole"
    assert records[0]["track_id"] == 1


def test_live_road_damage_weights_if_present(tmp_path: Path) -> None:
    """Runs real Ultralytics model load & inference if local weights were downloaded."""
    registry = build_default_model_registry(MODELS_DIR)
    spec = registry["road_damage"]
    if not spec.weights_path.exists():
        pytest.skip("road_damage_yolov8s.pt not downloaded locally yet")

    video_path = generate_synthetic_road_video(
        tmp_path / "live_smoke.mp4", num_frames=6, width=640, height=360, fps=10.0
    )
    cfg = PipelineConfig(
        source=str(video_path),
        output_dir=tmp_path / "output",
        run_name="live_smoke",
        enabled_models=["road_damage"],
        save_annotated_video=True,
    )
    pipeline = RoadPerceptionPipeline(config=cfg)
    summary = pipeline.run()
    assert summary["frames_processed"] == 6
    assert Path(summary["exports"]["json"]).exists()
    assert Path(summary["exports"]["csv"]).exists()
