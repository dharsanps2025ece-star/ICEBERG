"""Automated tests for the Driver Speed Advisory engine."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from advisory_config import AdvisoryConfig
from speed_advisor import ADVISORY_CSV_COLUMNS, DriverSpeedAdvisor, build_advisory_timeline_from_file


def test_clear_road_returns_base_speed() -> None:
    advisor = DriverSpeedAdvisor(AdvisoryConfig(base_speed_kmh=50, hazard_hold_frames=0))
    res = advisor.evaluate_frame([], frame_number=1)
    assert res["unit"] == "km/h"
    assert res["base_speed_kmh"] == 50
    assert res["suggested_speed_kmh"] == 50
    assert res["speed_reduction_kmh"] == 0
    assert res["advisory_level"] == "NORMAL"


def test_pothole_near_vs_ahead_reduces_speed() -> None:
    advisor = DriverSpeedAdvisor(AdvisoryConfig(base_speed_kmh=50, hazard_hold_frames=0))

    # Distant pothole (y2 = 300 in 720p -> norm_y2 = 0.417 < 0.72) -> 30 km/h
    ahead = advisor.evaluate_frame(
        [
            {
                "detection_id": "F00000001_D001",
                "track_id": 1,
                "class_name": "pothole",
                "confidence": 0.85,
                "bbox": {"x1": 500, "y1": 250, "x2": 580, "y2": 300},
            }
        ],
        frame_number=1,
        frame_width=1280,
        frame_height=720,
    )
    assert ahead["suggested_speed_kmh"] == 30
    assert ahead["advisory_level"] == "SLOW_DOWN"

    # Close pothole (y2 = 650 in 720p -> norm_y2 = 0.90 >= 0.72) -> 20 km/h
    near = advisor.evaluate_frame(
        [
            {
                "detection_id": "F00000002_D001",
                "track_id": 1,
                "class_name": "pothole",
                "confidence": 0.90,
                "bbox": {"x1": 480, "y1": 540, "x2": 660, "y2": 650},
            }
        ],
        frame_number=2,
        frame_width=1280,
        frame_height=720,
    )
    assert near["suggested_speed_kmh"] == 20
    assert near["speed_reduction_kmh"] == 30


def test_hold_window_prevents_flicker_on_dropped_frame() -> None:
    advisor = DriverSpeedAdvisor(AdvisoryConfig(base_speed_kmh=50, hazard_hold_frames=2))
    r1 = advisor.evaluate_frame(
        [
            {
                "detection_id": "F00000001_D001",
                "track_id": 1,
                "class_name": "speed_breaker",
                "confidence": 0.80,
                "bbox": {"x1": 400, "y1": 400, "x2": 700, "y2": 450},
            }
        ],
        frame_number=1,
    )
    assert r1["suggested_speed_kmh"] == 20

    # Empty frame within hold window keeps 20 km/h
    r2 = advisor.evaluate_frame([], frame_number=2)
    r3 = advisor.evaluate_frame([], frame_number=3)
    r4 = advisor.evaluate_frame([], frame_number=4)
    assert r2["suggested_speed_kmh"] == 20
    assert r3["suggested_speed_kmh"] == 20
    # After hold expires, recovers to base speed
    assert r4["suggested_speed_kmh"] == 50
    assert r4["advisory_level"] == "NORMAL"


def test_build_advisory_timeline_from_detections_json(tmp_path: Path) -> None:
    det_file = tmp_path / "detections.json"
    det_file.write_text(
        json.dumps(
            [
                {
                    "detection_id": "F00000001_D001",
                    "track_id": 1,
                    "frame_number": 1,
                    "timestamp_utc": "2026-12-12T10:00:00Z",
                    "elapsed_seconds": 0.05,
                    "source_model": "road_damage",
                    "class_id": 3,
                    "class_name": "pothole",
                    "confidence": 0.91,
                    "bbox": {"x1": 400, "y1": 520, "x2": 580, "y2": 640},
                }
            ]
        ),
        encoding="utf-8",
    )

    out = build_advisory_timeline_from_file(det_file, tmp_path / "adv_out")
    latest = json.loads(out["latest_json"].read_text(encoding="utf-8"))
    timeline = json.loads(out["timeline_json"].read_text(encoding="utf-8"))
    assert len(timeline) == 1
    assert latest["suggested_speed_kmh"] == 20
    assert latest["unit"] == "km/h"

    with open(out["timeline_csv"], "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ADVISORY_CSV_COLUMNS
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["suggested_speed_kmh"] == "20"
