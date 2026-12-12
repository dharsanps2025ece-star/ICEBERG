"""Short integration example demonstrating how team modules consume RoadPerceptionPipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PipelineConfig
from src.pipeline import RoadPerceptionPipeline, detect_frame


def example_single_frame(image_or_video_path: str) -> None:
    """Example 1: Pull frames yourself and call detect_frame()."""
    cap = cv2.VideoCapture(image_or_video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame from {image_or_video_path}")

    cfg = PipelineConfig(enabled_models=["road_damage"], device="auto")
    with RoadPerceptionPipeline(config=cfg) as pipeline:
        detections = detect_frame(frame, pipeline=pipeline)
        print("Single-frame detections:")
        print(json.dumps(detections, indent=2))


def example_full_stream(source: str) -> None:
    """Example 2: Let RoadPerceptionPipeline run an entire file or live smartphone stream."""
    cfg = PipelineConfig(
        source=source,
        enabled_models=["road_damage"],
        enable_tracking=True,
        save_annotated_video=True,
        display_window=False,
    )
    pipeline = RoadPerceptionPipeline(config=cfg)
    summary = pipeline.run()
    print("Pipeline run summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python examples/integration_example.py <video_or_stream_source>")
        sys.exit(1)
    example_full_stream(sys.argv[1])
