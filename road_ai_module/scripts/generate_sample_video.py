"""Generate a deterministic synthetic road MP4 video for offline smoke testing."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import INPUT_DIR


def generate_synthetic_road_video(
    output_path: Path,
    num_frames: int = 45,
    width: int = 640,
    height: int = 360,
    fps: float = 15.0,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    try:
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            # Sky / horizon
            frame[: height // 2, :] = (160, 140, 120)
            # Asphalt road trapezoid
            road_poly = np.array(
                [
                    [int(width * 0.35), height // 2],
                    [int(width * 0.65), height // 2],
                    [width - 20, height],
                    [20, height],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(frame, [road_poly], (65, 65, 70))

            # Moving dashed lane divider
            offset = (i * 12) % 60
            for y in range(height // 2 + offset, height, 60):
                cv2.line(
                    frame,
                    (width // 2, y),
                    (width // 2, min(height, y + 28)),
                    (230, 230, 230),
                    3,
                )

            # Synthetic dark pothole-like patch moving down the lane
            patch_y = height // 2 + 20 + ((i * 5) % (height // 2 - 40))
            cv2.ellipse(
                frame,
                (int(width * 0.48), patch_y),
                (28, 14),
                0,
                0,
                360,
                (30, 30, 32),
                -1,
            )
            writer.write(frame)
    finally:
        writer.release()

    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic road test MP4.")
    parser.add_argument(
        "--output",
        type=Path,
        default=INPUT_DIR / "synthetic_road_test.mp4",
        help="Output MP4 path.",
    )
    parser.add_argument("--frames", type=int, default=45, help="Number of frames.")
    args = parser.parse_args()
    out = generate_synthetic_road_video(args.output, num_frames=args.frames)
    print(f"Generated synthetic test video: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
