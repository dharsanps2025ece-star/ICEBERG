"""Command-line entry point for the Road Condition Perception Module."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

from config import MODELS_DIR, OUTPUT_DIR, PipelineConfig, build_default_model_registry
from src.detector import RoadDetector, UnsupportedModelError
from src.pipeline import RoadPerceptionPipeline


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    registry = build_default_model_registry(MODELS_DIR)
    parser = argparse.ArgumentParser(
        description="Road Condition Intelligence - AI & Live Camera Perception Module"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="",
        help=(
            "Video input source: path to MP4/AVI file, HTTP MJPEG URL "
            "(e.g. http://<phone-ip>:8080/video), RTSP URL, or webcam index."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["road_damage"],
        help=f"Models to run. Available: {', '.join(sorted(registry.keys()))}",
    )
    parser.add_argument(
        "--check-models",
        action="store_true",
        help="Verify model weights load, print supported classes and device, then exit.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Root directory for exported JSON, CSV, and annotated video outputs.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional output subfolder name (defaults to UTC timestamp).",
    )
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--iou", type=float, default=None, help="Override NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size (e.g. 640).")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: 'auto', 'cuda', 'cuda:0', or 'cpu'.",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Enable FP16 half-precision inference when running on CUDA.",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=0,
        help="Number of frames to skip between processed frames (0 = process all).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on number of frames read from the source.",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Disable multi-frame tracking (track_id will be null).",
    )
    parser.add_argument(
        "--no-save-video",
        action="store_true",
        help="Disable saving annotated_output.mp4.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live OpenCV preview window (press 'q' to quit).",
    )
    parser.add_argument(
        "--draw-roi",
        action="store_true",
        help="Draw the ego-lane ROI polygon used for road obstruction filtering.",
    )
    parser.add_argument(
        "--max-reconnects",
        type=int,
        default=5,
        help="Maximum live-stream reconnection attempts on temporary dropouts.",
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=2.0,
        help="Delay in seconds between live-stream reconnection attempts.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def run_model_check(model_names: List[str], device: str, imgsz: int) -> int:
    registry = build_default_model_registry(MODELS_DIR)
    specs = []
    for name in model_names:
        if name not in registry:
            raise UnsupportedModelError(
                f"Unsupported model '{name}'. Available: {sorted(registry.keys())}"
            )
        specs.append(registry[name])

    detector = RoadDetector(model_specs=specs, device=device, imgsz=imgsz)
    loaded = detector.load_models()

    report = {
        "device": detector.device_description,
        "models": {},
    }
    for name, item in loaded.items():
        report["models"][name] = {
            "weights_path": str(item.spec.weights_path),
            "architecture": item.spec.architecture,
            "task": item.task,
            "license": item.spec.license_name,
            "raw_classes": item.raw_names,
            "normalized_map": item.spec.class_name_map,
        }
    print(json.dumps(report, indent=2))
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose)

    try:
        if args.check_models:
            return run_model_check(args.models, device=args.device, imgsz=args.imgsz)

        if not args.source:
            parser.error("--source is required unless --check-models is specified.")

        config = PipelineConfig(
            source=args.source,
            output_dir=args.output_dir,
            run_name=args.run_name,
            enabled_models=args.models,
            device=args.device,
            half_precision=args.half,
            inference_imgsz=args.imgsz,
            frame_skip=max(0, args.frame_skip),
            confidence_override=args.conf,
            iou_override=args.iou,
            enable_tracking=not args.no_track,
            save_annotated_video=not args.no_save_video,
            display_window=args.show,
            draw_ego_lane_roi=args.draw_roi,
            max_reconnect_attempts=args.max_reconnects,
            reconnect_delay_seconds=args.reconnect_delay,
            max_frames=args.max_frames,
        )

        pipeline = RoadPerceptionPipeline(config=config)
        summary = pipeline.run()
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        logging.getLogger(__name__).error("Execution failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
