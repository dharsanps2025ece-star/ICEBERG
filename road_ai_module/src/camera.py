"""Video acquisition module for prerecorded files and live smartphone network streams."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoSourceError(RuntimeError):
    """Base error raised when opening or reading a video source fails."""


class StreamDisconnectedError(VideoSourceError):
    """Raised when a live network stream disconnects and exceeds reconnection retries."""


def is_live_stream(source: Union[str, int]) -> bool:
    """Return True if the configured source is a network stream URL or camera index."""
    if isinstance(source, int):
        return True
    s = str(source).strip()
    if s.isdigit():
        return True
    lowered = s.lower()
    return lowered.startswith(("http://", "https://", "rtsp://", "rtmp://"))


class VideoSource:
    """Unified OpenCV video reader for MP4/AVI files and HTTP MJPEG / RTSP smartphone streams."""

    def __init__(
        self,
        source: Union[str, int],
        buffer_size: int = 1,
        max_reconnect_attempts: int = 5,
        reconnect_delay_seconds: float = 2.0,
        capture_factory: Optional[Callable[[Union[str, int]], cv2.VideoCapture]] = None,
    ) -> None:
        self.raw_source = source
        self.is_stream = is_live_stream(source)
        self.buffer_size = max(1, int(buffer_size))
        self.max_reconnect_attempts = max(0, int(max_reconnect_attempts))
        self.reconnect_delay_seconds = max(0.0, float(reconnect_delay_seconds))
        self._capture_factory = capture_factory or self._default_capture_factory

        self.cap: Optional[cv2.VideoCapture] = None
        self.width: int = 0
        self.height: int = 0
        self.fps: float = 30.0
        self.total_frames: Optional[int] = None
        self.reconnect_count: int = 0

    @staticmethod
    def _default_capture_factory(source: Union[str, int]) -> cv2.VideoCapture:
        if isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit()):
            return cv2.VideoCapture(int(source))
        if isinstance(source, str) and source.lower().startswith("rtsp://"):
            return cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        return cv2.VideoCapture(source)

    def _parsed_source(self) -> Union[str, int]:
        if isinstance(self.raw_source, int):
            return self.raw_source
        s = str(self.raw_source).strip()
        if s.isdigit():
            return int(s)
        return s

    def open(self) -> None:
        """Open the video file or connect to the live camera stream."""
        parsed = self._parsed_source()
        if not self.is_stream:
            path = Path(str(parsed))
            if not path.exists() or not path.is_file():
                raise VideoSourceError(f"Video file not found: {path}")

        cap = self._capture_factory(parsed)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            kind = "camera stream" if self.is_stream else "video file"
            raise VideoSourceError(f"Unable to open {kind}: {self.raw_source}")

        if self.is_stream:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)

        self.cap = cap
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = reported_fps if 1.0 <= reported_fps <= 240.0 else 30.0

        if not self.is_stream:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.total_frames = count if count > 0 else None
        else:
            self.total_frames = None

        # Verify at least frame dimensions are valid when reading prerecorded files
        logger.info(
            "Opened %s '%s' (%dx%d @ %.2f FPS)",
            "live stream" if self.is_stream else "video file",
            self.raw_source,
            self.width,
            self.height,
            self.fps,
        )

    def _attempt_reconnect(self) -> bool:
        """Try reconnecting to a dropped live stream."""
        if not self.is_stream or self.max_reconnect_attempts <= 0:
            return False

        for attempt in range(1, self.max_reconnect_attempts + 1):
            logger.warning(
                "Stream read failed. Reconnecting to '%s' (attempt %d/%d)...",
                self.raw_source,
                attempt,
                self.max_reconnect_attempts,
            )
            self.release_capture()
            if self.reconnect_delay_seconds > 0:
                time.sleep(self.reconnect_delay_seconds)
            try:
                self.open()
                self.reconnect_count += 1
                logger.info("Reconnected to stream '%s'.", self.raw_source)
                return True
            except VideoSourceError:
                continue
        return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame; reconnect automatically on temporary live stream dropouts."""
        if self.cap is None:
            raise VideoSourceError("VideoSource is not open. Call open() first.")

        ok, frame = self.cap.read()
        if ok and frame is not None and getattr(frame, "size", 0) > 0:
            if self.width == 0 or self.height == 0:
                self.height, self.width = frame.shape[:2]
            return True, frame

        if not self.is_stream:
            return False, None

        if self._attempt_reconnect() and self.cap is not None:
            ok, frame = self.cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0:
                if self.width == 0 or self.height == 0:
                    self.height, self.width = frame.shape[:2]
                return True, frame

        raise StreamDisconnectedError(
            f"Lost connection to live stream '{self.raw_source}' after "
            f"{self.max_reconnect_attempts} reconnect attempt(s)."
        )

    def release_capture(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            finally:
                self.cap = None

    def close(self) -> None:
        self.release_capture()

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
