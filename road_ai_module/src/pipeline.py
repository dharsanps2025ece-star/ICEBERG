"""End-to-end perception pipeline and team-integration API."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from config import PipelineConfig, build_default_model_registry
from src.camera import VideoSource
from src.detector import (
    RoadDetector,
    UnsupportedModelError,
    apply_road_context_filter,
    get_ego_lane_polygon_px,
)
from src.exporter import DetectionExporter
from src.preprocessing import FramePreprocessor
from src.tracking import SimpleIoUTracker

logger = logging.getLogger(__name__)


CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "pothole": (0, 0, 255),
    "alligator_crack": (0, 128, 255),
    "longitudinal_crack": (0, 215, 255),
    "transverse_crack": (255, 191, 0),
    "other_road_damage": (200, 120, 255),
    "speed_breaker": (255, 0, 255),
    "rumbler_strip": (220, 80, 220),
    "construction_cone": (0, 165, 255),
    "construction_machinery": (0, 140, 220),
    "waterlogging_candidate": (255, 100, 0),
}
DEFAULT_BOX_COLOR = (50, 220, 50)


def _format_timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def draw_detections_on_frame(
    frame: np.ndarray,
    detections: List[dict],
    frame_number: int,
    fps: float,
    config: PipelineConfig,
) -> np.ndarray:
    """Render bounding boxes, labels, confidence scores, and HUD stats onto a frame copy."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    if config.draw_ego_lane_roi and config.road_context.enable_context_filter:
        poly = get_ego_lane_polygon_px(w, h, config.road_context.ego_lane_polygon_norm)
        cv2.polylines(canvas, [poly], isClosed=True, color=(255, 255, 0), thickness=2)

    for det in detections:
        bbox = det["bbox"]
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
        color = CLASS_COLORS.get(det["class_name"], DEFAULT_BOX_COLOR)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        tid_str = f" ID:{det['track_id']}" if det["track_id"] is not None else ""
        label = f"{det['class_name']}{tid_str} {det['confidence']:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_y = max(y1 - 6, th + 6)
        cv2.rectangle(
            canvas,
            (x1, text_y - th - 6),
            (x1 + tw + 6, text_y + baseline - 2),
            color,
            thickness=-1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 3, text_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    hud = f"Frame: {frame_number} | FPS: {fps:.1f} | Detections: {len(detections)}"
    cv2.rectangle(canvas, (8, 8), (520, 38), (20, 20, 20), thickness=-1)
    cv2.putText(
        canvas,
        hud,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    return canvas


class RoadPerceptionPipeline:
    """Stateful pipeline for running road perception on frames, video files, or live streams."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        detector: Optional[RoadDetector] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.preprocessor = FramePreprocessor(
            max_width=self.config.max_frame_width,
            max_height=self.config.max_frame_height,
        )
        self.tracker = (
            SimpleIoUTracker(
                iou_threshold=self.config.tracker_iou_threshold,
                max_missed_frames=self.config.tracker_max_missed_frames,
            )
            if self.config.enable_tracking
            else None
        )
        self._external_detector = detector
        self.detector: Optional[RoadDetector] = detector
        self.exporter: Optional[DetectionExporter] = None
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.annotated_video_path: Optional[Path] = None

        self._started: bool = False
        self._start_perf: float = 0.0
        self._frame_number: int = 0
        self._processed_frames: int = 0
        self._total_detections: int = 0
        self._run_output_dir: Optional[Path] = None

    def _build_selected_specs(self):
        registry = self.config.model_registry or build_default_model_registry()
        selected = []
        for name in self.config.enabled_models:
            if name not in registry:
                raise UnsupportedModelError(
                    f"Unsupported model '{name}'. Available models: {sorted(registry.keys())}"
                )
            selected.append(registry[name])
        return selected

    def start(self, enable_export: bool = False) -> "RoadPerceptionPipeline":
        """Load configured models and initialize timing/export state."""
        if self._started:
            return self

        if self.detector is None:
            specs = self._build_selected_specs()
            self.detector = RoadDetector(
                model_specs=specs,
                device=self.config.device,
                imgsz=self.config.inference_imgsz,
                half_precision=self.config.half_precision,
                confidence_override=self.config.confidence_override,
                iou_override=self.config.iou_override,
                dedup_iou_threshold=self.config.dedup_iou_threshold,
            )
            self.detector.load_models()
        elif not self.detector.loaded_models:
            self.detector.load_models()

        self._start_perf = time.perf_counter()
        self._frame_number = 0
        self._processed_frames = 0
        self._total_detections = 0
        if self.tracker is not None:
            self.tracker.reset()

        if enable_export:
            run_name = self.config.run_name or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
            self._run_output_dir = Path(self.config.output_dir) / run_name
            self._run_output_dir.mkdir(parents=True, exist_ok=True)
            self.exporter = DetectionExporter(
                output_dir=self._run_output_dir,
                run_prefix="detections",
                export_json=self.config.export_json,
                export_jsonl=self.config.export_jsonl,
                export_csv=self.config.export_csv,
                flush_every_n_frames=self.config.flush_every_n_frames,
            )

        self._started = True
        return self

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: Optional[int] = None,
    ) -> List[dict]:
        """Run perception on a single BGR frame and return standardized detection dictionaries."""
        if not self._started or self.detector is None:
            self.start(enable_export=False)

        if frame_number is None:
            self._frame_number += 1
            current_frame_num = self._frame_number
        else:
            current_frame_num = int(frame_number)
            self._frame_number = max(self._frame_number, current_frame_num)

        prep = self.preprocessor.process(frame)
        raw_dets = self.detector.infer(prep, road_context=self.config.road_context)

        for det in raw_dets:
            det["track_id"] = None

        track_states = {}
        if self.tracker is not None and raw_dets:
            track_states = self.tracker.update(
                raw_dets,
                frame_number=current_frame_num,
                frame_width=prep.original_width,
                frame_height=prep.original_height,
            )

        filtered_dets = apply_road_context_filter(
            raw_dets,
            track_states=track_states,
            frame_width=prep.original_width,
            frame_height=prep.original_height,
            road_context=self.config.road_context,
            tracking_enabled=self.tracker is not None,
        )

        timestamp_utc = _format_timestamp_utc()
        elapsed_seconds = round(time.perf_counter() - self._start_perf, 4)

        standardized: List[dict] = []
        for idx, det in enumerate(filtered_dets, start=1):
            standardized.append(
                {
                    "detection_id": f"F{current_frame_num:08d}_D{idx:03d}",
                    "track_id": det.get("track_id"),
                    "frame_number": current_frame_num,
                    "timestamp_utc": timestamp_utc,
                    "elapsed_seconds": elapsed_seconds,
                    "source_model": det["source_model"],
                    "class_id": det["class_id"],
                    "class_name": det["class_name"],
                    "confidence": det["confidence"],
                    "bbox": det["bbox"],
                }
            )

        self._processed_frames += 1
        self._total_detections += len(standardized)
        return standardized

    def run(self, source: Optional[Union[str, int]] = None) -> dict:
        """Process an entire prerecorded video or live smartphone stream."""
        video_source_arg = source if source is not None else self.config.source
        if video_source_arg == "":
            raise ValueError("A video file path or stream URL must be provided.")

        self.start(enable_export=True)
        exported_paths: Dict[str, Optional[Path]] = {}
        avg_fps = 0.0
        reconnects = 0

        try:
            with VideoSource(
                source=video_source_arg,
                buffer_size=self.config.stream_buffer_size,
                max_reconnect_attempts=self.config.max_reconnect_attempts,
                reconnect_delay_seconds=self.config.reconnect_delay_seconds,
            ) as cam:
                if self.config.save_annotated_video and self._run_output_dir is not None:
                    self.annotated_video_path = self._run_output_dir / "annotated_output.mp4"

                frame_idx = 0
                while True:
                    if self.config.max_frames is not None and frame_idx >= self.config.max_frames:
                        break

                    ok, frame = cam.read()
                    if not ok or frame is None:
                        break

                    frame_idx += 1
                    stride = self.config.frame_skip + 1
                    if (frame_idx - 1) % stride != 0:
                        continue

                    t0 = time.perf_counter()
                    detections = self.process_frame(frame, frame_number=frame_idx)
                    dt = max(1e-6, time.perf_counter() - t0)
                    inst_fps = 1.0 / dt

                    if self.exporter is not None:
                        self.exporter.write_frame_detections(detections)

                    if self.config.save_annotated_video or self.config.display_window:
                        annotated = draw_detections_on_frame(
                            frame,
                            detections,
                            frame_number=frame_idx,
                            fps=inst_fps,
                            config=self.config,
                        )
                        if self.config.save_annotated_video and self.annotated_video_path is not None:
                            if self.video_writer is None:
                                h, w = annotated.shape[:2]
                                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                                out_fps = cam.fps / float(stride)
                                self.video_writer = cv2.VideoWriter(
                                    str(self.annotated_video_path),
                                    fourcc,
                                    max(1.0, out_fps),
                                    (w, h),
                                )
                            self.video_writer.write(annotated)

                        if self.config.display_window:
                            cv2.imshow("Road Condition Perception", annotated)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                logger.info("Stopped by user keypress ('q').")
                                break

                reconnects = cam.reconnect_count
                total_elapsed = max(1e-6, time.perf_counter() - self._start_perf)
                avg_fps = self._processed_frames / total_elapsed
        finally:
            exported_paths = self.stop(
                extra_summary={
                    "source": str(video_source_arg),
                    "average_fps": round(avg_fps, 2),
                    "stream_reconnects": reconnects,
                }
            )

        return {
            "output_dir": str(self._run_output_dir) if self._run_output_dir else None,
            "frames_processed": self._processed_frames,
            "total_detections": self._total_detections,
            "average_fps": round(avg_fps, 2),
            "annotated_video": (
                str(self.annotated_video_path)
                if self.annotated_video_path and self.annotated_video_path.exists()
                else None
            ),
            "exports": {k: (str(v) if v else None) for k, v in exported_paths.items()},
        }

    def stop(self, extra_summary: Optional[dict] = None) -> Dict[str, Optional[Path]]:
        """Release video writer, close UI windows, and finalize exported JSON/CSV files."""
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        if self.config.display_window:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

        annotated_path_str = (
            str(self.annotated_video_path)
            if self.annotated_video_path and self.annotated_video_path.exists()
            else None
        )

        exported_paths: Dict[str, Optional[Path]] = {}
        if self.exporter is not None:
            summary = {
                "models_loaded": list(self.detector.loaded_models.keys()) if self.detector else [],
                "device": self.detector.device_description if self.detector else "unknown",
                "frames_processed": self._processed_frames,
                "total_detections": self._total_detections,
                "tracking_enabled": self.tracker is not None,
                "annotated_video": annotated_path_str,
            }
            if extra_summary:
                summary.update(extra_summary)
            self.exporter.write_summary(summary)
            exported_paths = self.exporter.close()
            self.exporter = None

        self._started = False
        return exported_paths

    def __enter__(self) -> "RoadPerceptionPipeline":
        return self.start(enable_export=False)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def detect_frame(
    frame: np.ndarray,
    pipeline: Optional[RoadPerceptionPipeline] = None,
    config: Optional[PipelineConfig] = None,
) -> List[dict]:
    """Stateless-style integration helper accepting a BGR frame and returning detections."""
    if pipeline is not None:
        return pipeline.process_frame(frame)

    with RoadPerceptionPipeline(config=config) as local_pipeline:
        return local_pipeline.process_frame(frame)
