"""CLI runner generating suggested speed data for the dashboard from files or live camera."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from advisory_config import AdvisoryConfig
from speed_advisor import (
    ADVISORY_CSV_COLUMNS,
    DriverSpeedAdvisor,
    build_advisory_timeline_from_file,
)


BASE_DIR = Path(__file__).resolve().parent
ROAD_AI_DIR = BASE_DIR.parent / "road_ai_module"


def run_live_with_advisory(
    source: str,
    output_dir: Path,
    models: list[str],
    base_speed_kmh: int,
    imgsz: int,
    frame_skip: int,
    show: bool,
    max_frames: int | None,
) -> dict:
    """Stream frames through road_ai_module and write live advisory_latest.json + CSV."""
    if str(ROAD_AI_DIR) not in sys.path:
        sys.path.insert(0, str(ROAD_AI_DIR))

    import cv2
    from config import PipelineConfig
    from src.camera import VideoSource
    from src.pipeline import RoadPerceptionPipeline, draw_detections_on_frame

    output_dir.mkdir(parents=True, exist_ok=True)
    latest_json_path = output_dir / "advisory_latest.json"
    timeline_json_path = output_dir / "advisory_timeline.json"
    timeline_csv_path = output_dir / "advisory_timeline.csv"

    pipe_cfg = PipelineConfig(
        source=source,
        enabled_models=models,
        inference_imgsz=imgsz,
        frame_skip=max(0, frame_skip),
        save_annotated_video=False,
        display_window=False,
    )
    adv_cfg = AdvisoryConfig(base_speed_kmh=base_speed_kmh)
    advisor = DriverSpeedAdvisor(config=adv_cfg)

    timeline = []
    pipeline = RoadPerceptionPipeline(config=pipe_cfg).start(enable_export=False)

    try:
        with VideoSource(source=source) as cam, open(
            timeline_csv_path, "w", newline="", encoding="utf-8"
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=ADVISORY_CSV_COLUMNS)
            writer.writeheader()

            frame_idx = 0
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break
                ok, frame = cam.read()
                if not ok or frame is None:
                    break

                frame_idx += 1
                stride = max(1, frame_skip + 1)
                if (frame_idx - 1) % stride != 0:
                    continue

                t0 = time.perf_counter()
                detections = pipeline.process_frame(frame, frame_number=frame_idx)
                fps = 1.0 / max(1e-6, time.perf_counter() - t0)

                fh, fw = frame.shape[:2]
                ts = (
                    detections[0]["timestamp_utc"]
                    if detections
                    else None
                )
                advisory = advisor.evaluate_frame(
                    detections,
                    frame_number=frame_idx,
                    timestamp_utc=ts,
                    frame_width=fw,
                    frame_height=fh,
                )
                timeline.append(advisory)

                # Atomic-style overwrite of advisory_latest.json for dashboard polling
                tmp_latest = output_dir / "advisory_latest.tmp"
                tmp_latest.write_text(json.dumps(advisory, indent=2), encoding="utf-8")
                tmp_latest.replace(latest_json_path)

                dom = advisory["dominant_hazard"] or {}
                writer.writerow(
                    {
                        "frame_number": advisory["frame_number"],
                        "timestamp_utc": advisory["timestamp_utc"],
                        "unit": advisory["unit"],
                        "base_speed_kmh": advisory["base_speed_kmh"],
                        "suggested_speed_kmh": advisory["suggested_speed_kmh"],
                        "speed_reduction_kmh": advisory["speed_reduction_kmh"],
                        "advisory_level": advisory["advisory_level"],
                        "advisory_message": advisory["advisory_message"],
                        "hazard_count": advisory["hazard_count"],
                        "dominant_class": dom.get("class_name", ""),
                        "dominant_track_id": "" if dom.get("track_id") is None else dom.get("track_id"),
                        "dominant_confidence": dom.get("confidence", ""),
                    }
                )
                csv_file.flush()

                if show:
                    canvas = draw_detections_on_frame(
                        frame, detections, frame_number=frame_idx, fps=fps, config=pipe_cfg
                    )
                    banner = f"Suggested Speed: {advisory['suggested_speed_kmh']} km/h [{advisory['advisory_level']}]"
                    cv2.rectangle(canvas, (8, 44), (560, 76), (20, 20, 20), thickness=-1)
                    cv2.putText(
                        canvas,
                        banner,
                        (16, 67),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 215, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("Road Perception + Driver Advisory", canvas)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        pipeline.stop()
        if show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        timeline_json_path.write_text(json.dumps(timeline, indent=2), encoding="utf-8")

    return {
        "frames_evaluated": len(timeline),
        "latest_json": str(latest_json_path),
        "timeline_json": str(timeline_json_path),
        "timeline_csv": str(timeline_csv_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Driver Advisory Suggested-Speed Generator (km/h)"
    )
    parser.add_argument(
        "--detections",
        type=Path,
        default=None,
        help="Path to an existing detections.json or detections.jsonl from road_ai_module.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Live stream URL (e.g. http://<phone-ip>:8080/video) or MP4 path for real-time advisory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "output",
        help="Directory to write advisory_latest.json, advisory_timeline.json, and advisory_timeline.csv.",
    )
    parser.add_argument(
        "--base-speed",
        type=int,
        default=50,
        help="Baseline road speed limit in km/h (default: 50).",
    )
    parser.add_argument("--models", nargs="+", default=["road_damage"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--frame-skip", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if not args.detections and not args.source:
        parser.error("Provide either --detections <detections.json> OR --source <video_or_stream_url>.")

    if args.detections:
        paths = build_advisory_timeline_from_file(
            detections_json_path=args.detections,
            output_dir=args.output_dir,
            config=AdvisoryConfig(base_speed_kmh=args.base_speed),
        )
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
        return 0

    summary = run_live_with_advisory(
        source=args.source,
        output_dir=args.output_dir,
        models=args.models,
        base_speed_kmh=args.base_speed,
        imgsz=args.imgsz,
        frame_skip=args.frame_skip,
        show=args.show,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
