"""Rule-based Driver Speed Advisory calculator consuming road_ai_module detections."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from advisory_config import AdvisoryConfig, HazardSpeedRule


ADVISORY_CSV_COLUMNS = [
    "frame_number",
    "timestamp_utc",
    "unit",
    "base_speed_kmh",
    "suggested_speed_kmh",
    "speed_reduction_kmh",
    "advisory_level",
    "advisory_message",
    "hazard_count",
    "dominant_class",
    "dominant_track_id",
    "dominant_confidence",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class DriverSpeedAdvisor:
    """Computes dashboard-ready suggested speeds (km/h) from road_ai_module detections."""

    def __init__(self, config: Optional[AdvisoryConfig] = None) -> None:
        self.config = config or AdvisoryConfig()
        self._last_reduced_speed: Optional[int] = None
        self._last_advisory_level: str = "NORMAL"
        self._last_message: str = "Road clear - maintain normal speed"
        self._hold_counter: int = 0

    def _compute_hazard_cap(
        self,
        det: dict,
        frame_width: int,
        frame_height: int,
    ) -> Optional[dict]:
        conf = float(det.get("confidence", 0.0))
        if conf < self.config.min_confidence:
            return None

        cls_name = str(det.get("class_name", "")).strip().lower()
        rule = self.config.rules.get(
            cls_name,
            HazardSpeedRule(
                target_speed_kmh=max(self.config.min_speed_kmh, self.config.base_speed_kmh - 10),
                near_speed_kmh=max(self.config.min_speed_kmh, self.config.base_speed_kmh - 20),
                advisory_level="CAUTION",
                label=f"Road hazard ({cls_name or 'unknown'})",
            ),
        )

        bbox = det.get("bbox") or {}
        x1 = float(bbox.get("x1", 0))
        y1 = float(bbox.get("y1", 0))
        x2 = float(bbox.get("x2", 0))
        y2 = float(bbox.get("y2", 0))

        fw = max(1.0, float(frame_width))
        fh = max(1.0, float(frame_height))
        norm_y2 = min(1.0, max(0.0, y2 / fh))
        area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / (fw * fh)

        is_near = (
            norm_y2 >= self.config.near_y_threshold
            or area_ratio >= self.config.near_area_threshold
        )
        raw_cap = rule.near_speed_kmh if is_near else rule.target_speed_kmh
        capped_speed = max(
            self.config.min_speed_kmh,
            min(self.config.base_speed_kmh, int(raw_cap)),
        )

        return {
            "detection_id": det.get("detection_id"),
            "track_id": det.get("track_id"),
            "class_name": cls_name,
            "confidence": round(conf, 4),
            "proximity": "NEAR" if is_near else "AHEAD",
            "target_speed_kmh": capped_speed,
            "advisory_level": rule.advisory_level,
            "label": rule.label,
        }

    def evaluate_frame(
        self,
        detections: List[dict],
        frame_number: int = 1,
        timestamp_utc: Optional[str] = None,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
    ) -> dict:
        """Return a dashboard-ready advisory dictionary for a single frame's detections."""
        fw = frame_width or self.config.default_frame_width
        fh = frame_height or self.config.default_frame_height
        ts = timestamp_utc or _utc_now()

        evaluated_hazards: List[dict] = []
        for det in detections:
            hazard = self._compute_hazard_cap(det, fw, fh)
            if hazard is not None:
                evaluated_hazards.append(hazard)

        if evaluated_hazards:
            # Lowest target_speed_kmh (highest risk), tie-broken by highest confidence
            dominant = min(
                evaluated_hazards,
                key=lambda h: (h["target_speed_kmh"], -h["confidence"]),
            )
            suggested_speed = dominant["target_speed_kmh"]

            # Additional mild penalty (-5 km/h) when multiple distinct hazards appear together
            if len(evaluated_hazards) >= 3:
                suggested_speed = max(self.config.min_speed_kmh, suggested_speed - 5)

            level = dominant["advisory_level"]
            message = f"{dominant['label']} - suggested speed {suggested_speed} km/h"

            self._last_reduced_speed = suggested_speed
            self._last_advisory_level = level
            self._last_message = message
            self._hold_counter = self.config.hazard_hold_frames
        elif self._hold_counter > 0 and self._last_reduced_speed is not None:
            # Smooth brief single-frame detection drops
            self._hold_counter -= 1
            suggested_speed = self._last_reduced_speed
            level = self._last_advisory_level
            message = self._last_message
            dominant = None
        else:
            suggested_speed = self.config.base_speed_kmh
            level = "NORMAL"
            message = f"Road clear - maintain {suggested_speed} km/h"
            dominant = None
            self._last_reduced_speed = None

        return {
            "frame_number": int(frame_number),
            "timestamp_utc": ts,
            "unit": "km/h",
            "base_speed_kmh": self.config.base_speed_kmh,
            "suggested_speed_kmh": int(suggested_speed),
            "speed_reduction_kmh": int(self.config.base_speed_kmh - suggested_speed),
            "advisory_level": level,
            "advisory_message": message,
            "hazard_count": len(evaluated_hazards),
            "dominant_hazard": dominant,
            "active_hazards": evaluated_hazards,
        }

    def reset(self) -> None:
        self._last_reduced_speed = None
        self._last_advisory_level = "NORMAL"
        self._last_message = "Road clear - maintain normal speed"
        self._hold_counter = 0


def build_advisory_timeline_from_file(
    detections_json_path: Path,
    output_dir: Path,
    config: Optional[AdvisoryConfig] = None,
    frame_width: int = 1280,
    frame_height: int = 720,
) -> Dict[str, Path]:
    """Convert an exported detections.json (or .jsonl) into dashboard advisory JSON and CSV files."""
    path = Path(detections_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Detections file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        records = json.loads(path.read_text(encoding="utf-8"))

    by_frame: Dict[int, List[dict]] = defaultdict(list)
    for rec in records:
        by_frame[int(rec["frame_number"])].append(rec)

    advisor = DriverSpeedAdvisor(config=config)
    timeline: List[dict] = []

    if by_frame:
        max_frame = max(by_frame.keys())
        for fnum in range(1, max_frame + 1):
            frame_dets = by_frame.get(fnum, [])
            ts = frame_dets[0]["timestamp_utc"] if frame_dets else _utc_now()
            timeline.append(
                advisor.evaluate_frame(
                    frame_dets,
                    frame_number=fnum,
                    timestamp_utc=ts,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
            )
    else:
        timeline.append(advisor.evaluate_frame([], frame_number=1))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timeline_json = output_dir / "advisory_timeline.json"
    latest_json = output_dir / "advisory_latest.json"
    timeline_csv = output_dir / "advisory_timeline.csv"

    timeline_json.write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(timeline[-1], indent=2), encoding="utf-8")

    with open(timeline_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ADVISORY_CSV_COLUMNS)
        writer.writeheader()
        for item in timeline:
            dom = item["dominant_hazard"] or {}
            writer.writerow(
                {
                    "frame_number": item["frame_number"],
                    "timestamp_utc": item["timestamp_utc"],
                    "unit": item["unit"],
                    "base_speed_kmh": item["base_speed_kmh"],
                    "suggested_speed_kmh": item["suggested_speed_kmh"],
                    "speed_reduction_kmh": item["speed_reduction_kmh"],
                    "advisory_level": item["advisory_level"],
                    "advisory_message": item["advisory_message"],
                    "hazard_count": item["hazard_count"],
                    "dominant_class": dom.get("class_name", ""),
                    "dominant_track_id": "" if dom.get("track_id") is None else dom.get("track_id"),
                    "dominant_confidence": dom.get("confidence", ""),
                }
            )

    return {
        "timeline_json": timeline_json,
        "latest_json": latest_json,
        "timeline_csv": timeline_csv,
    }
