"""Frame validation, aspect-preserving resizing, and coordinate mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessedFrame:
    """Container holding a preprocessed image and its inverse scaling metadata."""

    image: np.ndarray
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    scale_x: float
    scale_y: float


class FramePreprocessor:
    """Prepares raw BGR video frames for YOLO inference while preserving coordinate mapping."""

    def __init__(
        self,
        max_width: Optional[int] = 1280,
        max_height: Optional[int] = 720,
    ) -> None:
        if max_width is not None and max_width <= 0:
            raise ValueError("max_width must be positive when specified.")
        if max_height is not None and max_height <= 0:
            raise ValueError("max_height must be positive when specified.")
        self.max_width = max_width
        self.max_height = max_height

    def process(self, frame: np.ndarray) -> PreprocessedFrame:
        """Validate and optionally downscale a BGR frame without distorting aspect ratio."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame is empty or not a valid numpy array.")
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            raise ValueError(f"Expected 3- or 4-channel image, got shape {frame.shape}.")

        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        orig_h, orig_w = frame.shape[:2]
        scale = 1.0

        if self.max_width is not None and orig_w > self.max_width:
            scale = min(scale, self.max_width / float(orig_w))
        if self.max_height is not None and orig_h > self.max_height:
            scale = min(scale, self.max_height / float(orig_h))

        if scale < 1.0:
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w, new_h = orig_w, orig_h
            resized = frame

        return PreprocessedFrame(
            image=resized,
            original_width=orig_w,
            original_height=orig_h,
            processed_width=new_w,
            processed_height=new_h,
            scale_x=orig_w / float(new_w),
            scale_y=orig_h / float(new_h),
        )

    @staticmethod
    def map_bbox_to_original(
        bbox_xyxy: Tuple[float, float, float, float],
        prep: PreprocessedFrame,
    ) -> Tuple[int, int, int, int]:
        """Map a bounding box from preprocessed coordinates back to original frame pixels."""
        x1, y1, x2, y2 = bbox_xyxy
        ox1 = int(round(x1 * prep.scale_x))
        oy1 = int(round(y1 * prep.scale_y))
        ox2 = int(round(x2 * prep.scale_x))
        oy2 = int(round(y2 * prep.scale_y))

        ox1 = max(0, min(ox1, prep.original_width - 1))
        oy1 = max(0, min(oy1, prep.original_height - 1))
        ox2 = max(ox1 + 1, min(ox2, prep.original_width))
        oy2 = max(oy1 + 1, min(oy2, prep.original_height))
        return ox1, oy1, ox2, oy2
