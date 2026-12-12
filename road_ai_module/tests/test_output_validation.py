"""TEST 4: Output schema, timestamps, bbox coordinate mapping, IDs, deduplication, and empty-frame tests."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from config import ModelSpec, PipelineConfig, RoadContextConfig
from src.detector import RoadDetector, apply_road_context_filter, deduplicate_detections
from src.exporter import CSV_COLUMNS, DetectionExporter
from src.pipeline import RoadPerceptionPipeline, detect_frame
from src.preprocessing import FramePreprocessor


class _FakeTensor:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value

    def tolist(self):
        return list(self._value)


class _FakeBox:
    def __init__(self, cls_id: int, conf: float, xyxy):
        self.cls = [_FakeTensor(cls_id)]
        self.conf = [_FakeTensor(conf)]
        self.xyxy = [_FakeTensor(xyxy)]


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeYOLO:
    """Deterministic fake Ultralytics YOLO model for unit and integration tests."""

    def __init__(self, weights_path: str, names=None, predictions=None):
        self.weights_path = weights_path
        self.names = names or {
            0: "Longitudinal Crack",
            1: "Transverse Crack",
            2: "Alligator Crack",
            3: "Pothole",
            4: "Other",
        }
        self.task = "detect"
        self._predictions = predictions if predictions is not None else []
        self._call_count = 0

    def to(self, device: str):
        return self

    def predict(self, source, **kwargs):
        if callable(self._predictions):
            boxes = self._predictions(self._call_count, source)
        elif self._call_count < len(self._predictions):
            boxes = self._predictions[self._call_count]
        else:
            boxes = []
        self._call_count += 1
        return [_FakeResult(boxes)]


def _make_dummy_spec(tmp_path: Path, name: str = "road_damage") -> ModelSpec:
    weights = tmp_path / f"{name}.pt"
    weights.write_bytes(b"dummy-weights")
    return ModelSpec(
        name=name,
        weights_path=weights,
        description="Dummy test model",
        architecture="YOLOv8s",
        source_url="local://test",
        dataset="test",
        license_name="Apache-2.0",
        task_type="detect",
        class_name_map={
            "longitudinal crack": "longitudinal_crack",
            "transverse crack": "transverse_crack",
            "alligator crack": "alligator_crack",
            "pothole": "pothole",
            "other": "other_road_damage",
        },
    )


def test_standardized_schema_tracking_and_coordinate_scaling(tmp_path: Path) -> None:
    spec = _make_dummy_spec(tmp_path)
    # Input frame is 1920x1080; preprocessor downscales to 1280x720 (scale = 1.5)
    # Box in 1280x720 is (200, 100, 400, 300) -> original 1920x1080 must be (300, 150, 600, 450)
    fake_model = FakeYOLO(
        str(spec.weights_path),
        predictions=[
            [_FakeBox(3, 0.92345, [200.0, 100.0, 400.0, 300.0])],
            [_FakeBox(3, 0.91000, [204.0, 102.0, 404.0, 302.0])],
        ],
    )
    detector = RoadDetector([spec], device="cpu", yolo_loader=lambda _: fake_model)
    detector.load_models()

    cfg = PipelineConfig(
        output_dir=tmp_path / "out",
        run_name="test_run",
        enable_tracking=True,
        save_annotated_video=False,
    )
    pipeline = RoadPerceptionPipeline(config=cfg, detector=detector)
    pipeline.start(enable_export=True)

    frame_1080p = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dets_f1 = pipeline.process_frame(frame_1080p, frame_number=1)
    dets_f2 = pipeline.process_frame(frame_1080p, frame_number=2)

    pipeline.exporter.write_frame_detections(dets_f1)
    pipeline.exporter.write_frame_detections(dets_f2)
    paths = pipeline.stop()

    assert len(dets_f1) == 1
    assert len(dets_f2) == 1

    d1, d2 = dets_f1[0], dets_f2[0]
    assert d1["detection_id"] == "F00000001_D001"
    assert d2["detection_id"] == "F00000002_D001"
    assert d1["track_id"] == 1
    assert d2["track_id"] == 1  # Persistent track ID across frames
    assert d1["source_model"] == "road_damage"
    assert d1["class_id"] == 3
    assert d1["class_name"] == "pothole"
    assert d1["confidence"] == 0.9234
    assert d1["bbox"] == {"x1": 300, "y1": 150, "x2": 600, "y2": 450}
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}.*Z$", d1["timestamp_utc"])
    datetime.fromisoformat(d1["timestamp_utc"].replace("Z", "+00:00"))

    # Validate JSON export
    json_data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert len(json_data) == 2
    assert json_data[0]["detection_id"] == "F00000001_D001"

    # Validate CSV columns & rows
    with open(paths["csv"], "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_COLUMNS
        rows = list(reader)
        assert len(rows) == 2
        assert rows[0]["class_name"] == "pothole"
        assert rows[0]["x1"] == "300" and rows[0]["y2"] == "450"


def test_tracking_disabled_sets_track_id_null(tmp_path: Path) -> None:
    spec = _make_dummy_spec(tmp_path)
    fake_model = FakeYOLO(
        str(spec.weights_path),
        predictions=[[_FakeBox(3, 0.88, [100.0, 100.0, 200.0, 200.0])]],
    )
    detector = RoadDetector([spec], device="cpu", yolo_loader=lambda _: fake_model)
    detector.load_models()

    cfg = PipelineConfig(enable_tracking=False, save_annotated_video=False)
    pipeline = RoadPerceptionPipeline(config=cfg, detector=detector)
    dets = detect_frame(np.zeros((480, 640, 3), dtype=np.uint8), pipeline=pipeline)
    assert len(dets) == 1
    assert dets[0]["track_id"] is None
    assert json.loads(json.dumps(dets[0]))["track_id"] is None


def test_empty_detections_export_valid_json_and_csv(tmp_path: Path) -> None:
    exporter = DetectionExporter(output_dir=tmp_path, run_prefix="empty_test")
    exporter.write_frame_detections([])
    exporter.write_frame_detections([])
    paths = exporter.close()

    assert exporter.records_written == 0
    assert json.loads(paths["json"].read_text(encoding="utf-8")) == []
    with open(paths["csv"], "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
        assert rows == [CSV_COLUMNS]


def test_deduplication_suppresses_overlapping_same_class() -> None:
    dets = [
        {
            "source_model": "road_damage",
            "class_name": "pothole",
            "confidence": 0.90,
            "_bbox_tuple": (100, 100, 200, 200),
        },
        {
            "source_model": "road_damage",
            "class_name": "pothole",
            "confidence": 0.72,
            "_bbox_tuple": (104, 102, 198, 198),
        },
        {
            "source_model": "road_damage",
            "class_name": "alligator_crack",
            "confidence": 0.81,
            "_bbox_tuple": (100, 100, 200, 200),
        },
    ]
    kept = deduplicate_detections(dets, iou_threshold=0.60)
    assert len(kept) == 2
    assert {d["class_name"] for d in kept} == {"pothole", "alligator_crack"}


def test_road_context_filters_non_blocking_traffic(tmp_path: Path) -> None:
    # Build obstruction detector with fake COCO detections
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"dummy")
    spec = ModelSpec(
        name="road_obstruction",
        weights_path=weights,
        description="COCO test",
        architecture="YOLO11n",
        source_url="local://test",
        dataset="COCO",
        license_name="AGPL-3.0",
        task_type="detect",
        include_classes=("car", "cow"),
        class_name_map={"car": "vehicle_obstruction_candidate", "cow": "animal_obstruction"},
    )
    # Frame 1000x1000:
    # - car outside ego-lane (x=10..90, y=550..700) -> filtered out immediately
    # - cow inside ego-lane (x=450..550, y=650..850) -> flagged immediately
    # - stationary car inside ego-lane (x=400..600, y=650..850) -> flagged only after min_stationary_frames=3
    boxes_per_frame = [
        [
            _FakeBox(0, 0.90, [10.0, 550.0, 90.0, 700.0]),
            _FakeBox(1, 0.85, [450.0, 650.0, 550.0, 850.0]),
            _FakeBox(0, 0.88, [400.0, 650.0, 600.0, 850.0]),
        ]
        for _ in range(3)
    ]
    fake_model = FakeYOLO(
        str(weights),
        names={0: "car", 1: "cow"},
        predictions=boxes_per_frame,
    )
    detector = RoadDetector([spec], device="cpu", yolo_loader=lambda _: fake_model)
    detector.load_models()

    cfg = PipelineConfig(
        enable_tracking=True,
        save_annotated_video=False,
        max_frame_width=None,
        max_frame_height=None,
        road_context=RoadContextConfig(min_stationary_frames=3),
    )
    pipeline = RoadPerceptionPipeline(config=cfg, detector=detector)
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)

    f1 = pipeline.process_frame(frame, frame_number=1)
    f2 = pipeline.process_frame(frame, frame_number=2)
    f3 = pipeline.process_frame(frame, frame_number=3)

    # Frame 1 & 2: only animal_obstruction (cow), stationary car not yet confirmed
    assert [d["class_name"] for d in f1] == ["animal_obstruction"]
    assert [d["class_name"] for d in f2] == ["animal_obstruction"]
    # Frame 3: animal + stationary ego-lane car; off-lane car remains excluded
    assert sorted(d["class_name"] for d in f3) == [
        "animal_obstruction",
        "vehicle_obstruction_candidate",
    ]
