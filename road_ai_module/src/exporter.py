"""Incremental JSON, JSONL, and CSV exporter for standardized detection records."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional


CSV_COLUMNS = [
    "detection_id",
    "track_id",
    "frame_number",
    "timestamp_utc",
    "elapsed_seconds",
    "source_model",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]


def validate_detection_record(record: dict) -> None:
    """Validate that a detection dictionary adheres to the standardized output schema."""
    required_keys = {
        "detection_id",
        "track_id",
        "frame_number",
        "timestamp_utc",
        "elapsed_seconds",
        "source_model",
        "class_id",
        "class_name",
        "confidence",
        "bbox",
    }
    missing = required_keys - set(record.keys())
    if missing:
        raise ValueError(f"Detection record missing required keys: {sorted(missing)}")

    bbox = record["bbox"]
    if not isinstance(bbox, dict) or not {"x1", "y1", "x2", "y2"}.issubset(bbox.keys()):
        raise ValueError("Detection 'bbox' must be a dict containing x1, y1, x2, y2.")


class DetectionExporter:
    """Writes standardized detections incrementally to CSV and JSONL, plus final JSON array."""

    def __init__(
        self,
        output_dir: Path,
        run_prefix: str = "detections",
        export_json: bool = True,
        export_jsonl: bool = True,
        export_csv: bool = True,
        flush_every_n_frames: int = 10,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_prefix = run_prefix
        self.export_json = export_json
        self.export_jsonl = export_jsonl
        self.export_csv = export_csv
        self.flush_every_n_frames = max(1, int(flush_every_n_frames))

        self.csv_path = self.output_dir / f"{run_prefix}.csv"
        self.jsonl_path = self.output_dir / f"{run_prefix}.jsonl"
        self.json_path = self.output_dir / f"{run_prefix}.json"
        self.summary_path = self.output_dir / f"{run_prefix}_summary.json"

        self._csv_file = None
        self._csv_writer = None
        self._jsonl_file = None
        self._records_written: int = 0
        self._frames_seen: int = 0
        self._in_memory_records: List[dict] = []

        self._open_files()

    def _open_files(self) -> None:
        if self.export_csv:
            self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=CSV_COLUMNS)
            self._csv_writer.writeheader()
            self._csv_file.flush()

        # Always stream to JSONL if export_jsonl OR export_json is enabled so long runs stay memory-safe
        if self.export_jsonl or self.export_json:
            self._jsonl_file = open(self.jsonl_path, "w", encoding="utf-8")

    def write_frame_detections(self, detections: Iterable[dict]) -> None:
        """Write detections for a single frame; handles empty detection lists safely."""
        self._frames_seen += 1
        for det in detections:
            validate_detection_record(det)
            if self._csv_writer is not None:
                bbox = det["bbox"]
                self._csv_writer.writerow(
                    {
                        "detection_id": det["detection_id"],
                        "track_id": "" if det["track_id"] is None else det["track_id"],
                        "frame_number": det["frame_number"],
                        "timestamp_utc": det["timestamp_utc"],
                        "elapsed_seconds": det["elapsed_seconds"],
                        "source_model": det["source_model"],
                        "class_id": det["class_id"],
                        "class_name": det["class_name"],
                        "confidence": det["confidence"],
                        "x1": bbox["x1"],
                        "y1": bbox["y1"],
                        "x2": bbox["x2"],
                        "y2": bbox["y2"],
                    }
                )
            if self._jsonl_file is not None:
                self._jsonl_file.write(json.dumps(det, ensure_ascii=False) + "\n")
            elif self.export_json:
                self._in_memory_records.append(det)

            self._records_written += 1

        if self._frames_seen % self.flush_every_n_frames == 0:
            self.flush()

    def flush(self) -> None:
        if self._csv_file is not None:
            self._csv_file.flush()
        if self._jsonl_file is not None:
            self._jsonl_file.flush()

    def write_summary(self, summary: dict) -> Path:
        """Write run metadata and performance summary separately from detection records."""
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return self.summary_path

    def close(self) -> Dict[str, Optional[Path]]:
        """Flush incremental streams and finalize standard JSON output."""
        self.flush()
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        if self._jsonl_file is not None:
            self._jsonl_file.close()
            self._jsonl_file = None

        if self.export_json:
            self._write_final_json_array()

        if not self.export_jsonl and self.jsonl_path.exists():
            self.jsonl_path.unlink(missing_ok=True)

        return {
            "csv": self.csv_path if self.export_csv else None,
            "jsonl": self.jsonl_path if self.export_jsonl else None,
            "json": self.json_path if self.export_json else None,
        }

    def _write_final_json_array(self) -> None:
        """Assemble a valid JSON array from incremental JSONL without loading huge streams twice."""
        with open(self.json_path, "w", encoding="utf-8") as out_f:
            out_f.write("[\n")
            first = True
            if self.jsonl_path.exists():
                with open(self.jsonl_path, "r", encoding="utf-8") as in_f:
                    for line in in_f:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        if not first:
                            out_f.write(",\n")
                        out_f.write("  " + stripped)
                        first = False
            else:
                for rec in self._in_memory_records:
                    if not first:
                        out_f.write(",\n")
                    out_f.write("  " + json.dumps(rec, ensure_ascii=False))
                    first = False
            out_f.write("\n]\n")

    @property
    def records_written(self) -> int:
        return self._records_written
