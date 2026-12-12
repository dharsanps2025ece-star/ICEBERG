"""Lightweight class-aware IoU multi-object tracker for persistent Track IDs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


BBox = Tuple[int, int, int, int]


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / float(union)


@dataclass
class TrackState:
    """State stored for each actively tracked object."""

    track_id: int
    key: Tuple[str, str]  # (source_model, class_name)
    bbox: BBox
    last_frame: int
    hits: int = 1
    missed: int = 0
    ego_lane_hits: int = 0
    norm_centers: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=15))

    def average_step_motion(self) -> float:
        """Return average Euclidean normalized center displacement per observed step."""
        if len(self.norm_centers) < 2:
            return 0.0
        pts = list(self.norm_centers)
        total = 0.0
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            total += ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return total / float(len(pts) - 1)


class SimpleIoUTracker:
    """Greedy IoU tracker scoped by (source_model, class_name)."""

    def __init__(self, iou_threshold: float = 0.30, max_missed_frames: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max(1, int(max_missed_frames))
        self._next_track_id: int = 1
        self._tracks: Dict[int, TrackState] = {}

    def update(
        self,
        detections: List[dict],
        frame_number: int,
        frame_width: int,
        frame_height: int,
    ) -> Dict[int, TrackState]:
        """Assign persistent `track_id` values in-place and return active track states."""
        # Group detections by (source_model, class_name) so unrelated classes never collide
        groups: Dict[Tuple[str, str], List[int]] = {}
        for idx, det in enumerate(detections):
            key = (det["source_model"], det["class_name"])
            groups.setdefault(key, []).append(idx)

        matched_track_ids = set()
        assigned_states: Dict[int, TrackState] = {}

        for key, det_indices in groups.items():
            candidate_tracks = [
                t for t in self._tracks.values() if t.key == key and t.track_id not in matched_track_ids
            ]

            pairs: List[Tuple[float, int, int]] = []
            for det_idx in det_indices:
                det_box = detections[det_idx]["_bbox_tuple"]
                for track in candidate_tracks:
                    iou = compute_iou(det_box, track.bbox)
                    if iou >= self.iou_threshold:
                        pairs.append((iou, det_idx, track.track_id))

            pairs.sort(key=lambda item: item[0], reverse=True)
            matched_dets = set()
            for _, det_idx, tid in pairs:
                if det_idx in matched_dets or tid in matched_track_ids:
                    continue
                matched_dets.add(det_idx)
                matched_track_ids.add(tid)

                det = detections[det_idx]
                box = det["_bbox_tuple"]
                track = self._tracks[tid]
                track.bbox = box
                track.last_frame = frame_number
                track.hits += 1
                track.missed = 0
                if det.get("_in_ego_lane", False):
                    track.ego_lane_hits += 1
                else:
                    track.ego_lane_hits = 0
                track.norm_centers.append(self._normalized_center(box, frame_width, frame_height))

                det["track_id"] = tid
                assigned_states[det_idx] = track

            # Create new tracks for unmatched detections
            for det_idx in det_indices:
                if det_idx in matched_dets:
                    continue
                det = detections[det_idx]
                box = det["_bbox_tuple"]
                tid = self._next_track_id
                self._next_track_id += 1
                track = TrackState(
                    track_id=tid,
                    key=key,
                    bbox=box,
                    last_frame=frame_number,
                    hits=1,
                    missed=0,
                    ego_lane_hits=1 if det.get("_in_ego_lane", False) else 0,
                )
                track.norm_centers.append(self._normalized_center(box, frame_width, frame_height))
                self._tracks[tid] = track
                matched_track_ids.add(tid)
                det["track_id"] = tid
                assigned_states[det_idx] = track

        # Age unmatched tracks and prune expired ones
        expired: List[int] = []
        for tid, track in self._tracks.items():
            if tid not in matched_track_ids:
                track.missed += 1
                if track.missed > self.max_missed_frames:
                    expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        return assigned_states

    @staticmethod
    def _normalized_center(box: BBox, width: int, height: int) -> Tuple[float, float]:
        x1, y1, x2, y2 = box
        cx = ((x1 + x2) * 0.5) / max(1.0, float(width))
        cy = ((y1 + y2) * 0.5) / max(1.0, float(height))
        return cx, cy

    def reset(self) -> None:
        self._next_track_id = 1
        self._tracks.clear()
