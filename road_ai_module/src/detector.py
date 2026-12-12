"""Multi-model YOLO loader, inference runner, deduplication, and road-context filtering."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from config import ModelSpec, RoadContextConfig
from src.preprocessing import FramePreprocessor, PreprocessedFrame
from src.tracking import TrackState, compute_iou

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when a configured model weights file does not exist locally."""


class UnsupportedModelError(KeyError):
    """Raised when an unknown model name is requested."""


class ModelLoadError(RuntimeError):
    """Raised when Ultralytics/PyTorch fails to load a model checkpoint."""


class InferenceError(RuntimeError):
    """Raised when YOLO inference fails on a frame."""


def resolve_device(requested: str = "auto") -> Tuple[str, str]:
    """Resolve inference device ('cuda:0' when available, else 'cpu') and return description."""
    req = (requested or "auto").strip().lower()
    cuda_available = torch.cuda.is_available()

    if req == "auto":
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            return "cuda:0", f"cuda:0 ({gpu_name})"
        return "cpu", "cpu (CUDA not available)"

    if req.startswith("cuda"):
        if cuda_available:
            device_idx = 0
            if ":" in req:
                try:
                    device_idx = int(req.split(":", 1)[1])
                except ValueError:
                    device_idx = 0
            if device_idx < torch.cuda.device_count():
                gpu_name = torch.cuda.get_device_name(device_idx)
                return f"cuda:{device_idx}", f"cuda:{device_idx} ({gpu_name})"
        logger.warning(
            "Requested device '%s' is unavailable; falling back to CPU.", requested
        )
        return "cpu", "cpu (fallback from unavailable CUDA)"

    if req == "cpu":
        return "cpu", "cpu (explicitly configured)"

    logger.warning("Unknown device '%s'; falling back to CPU.", requested)
    return "cpu", f"cpu (fallback from '{requested}')"


@dataclass
class LoadedModel:
    """Runtime handle for a loaded Ultralytics YOLO model."""

    spec: ModelSpec
    model: object
    device: str
    raw_names: Dict[int, str]
    task: str


def _normalize_class_name(raw_name: str, class_name_map: Dict[str, str]) -> str:
    key = raw_name.strip().lower()
    if key in class_name_map:
        return class_name_map[key]
    return key.replace(" ", "_").replace("-", "_")


def deduplicate_detections(detections: List[dict], iou_threshold: float = 0.60) -> List[dict]:
    """Suppress overlapping duplicate boxes of the same (source_model, class_name)."""
    if len(detections) <= 1:
        return detections

    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept: List[dict] = []
    for candidate in sorted_dets:
        c_box = candidate["_bbox_tuple"]
        c_key = (candidate["source_model"], candidate["class_name"])
        is_duplicate = False
        for existing in kept:
            if (existing["source_model"], existing["class_name"]) != c_key:
                continue
            if compute_iou(c_box, existing["_bbox_tuple"]) >= iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(candidate)
    return kept


def get_ego_lane_polygon_px(
    width: int,
    height: int,
    norm_vertices: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """Convert normalized ego-lane polygon vertices to integer pixel coordinates."""
    pts = [
        [int(round(x * width)), int(round(y * height))]
        for x, y in norm_vertices
    ]
    return np.array(pts, dtype=np.int32)


def is_box_in_ego_lane(
    bbox: Tuple[int, int, int, int],
    polygon_px: np.ndarray,
) -> bool:
    """Return True if the bottom-center (ground contact) of bbox lies inside the ego-lane ROI."""
    x1, _, x2, y2 = bbox
    bottom_center = (float((x1 + x2) * 0.5), float(y2))
    return cv2.pointPolygonTest(polygon_px, bottom_center, False) >= 0


class RoadDetector:
    """Loads one or more pretrained YOLO checkpoints and runs unified inference."""

    def __init__(
        self,
        model_specs: Sequence[ModelSpec],
        device: str = "auto",
        imgsz: int = 640,
        half_precision: bool = False,
        confidence_override: Optional[float] = None,
        iou_override: Optional[float] = None,
        dedup_iou_threshold: float = 0.60,
        yolo_loader=None,
    ) -> None:
        if not model_specs:
            raise ValueError("At least one ModelSpec must be provided to RoadDetector.")

        self.model_specs = list(model_specs)
        self.device, self.device_description = resolve_device(device)
        self.imgsz = int(imgsz)
        self.half_precision = bool(half_precision and self.device.startswith("cuda"))
        self.confidence_override = confidence_override
        self.iou_override = iou_override
        self.dedup_iou_threshold = dedup_iou_threshold
        self._yolo_loader = yolo_loader
        self.loaded_models: Dict[str, LoadedModel] = {}

    def load_models(self) -> Dict[str, LoadedModel]:
        """Verify weight files exist and load all configured YOLO models."""
        if self._yolo_loader is None:
            from ultralytics import YOLO

            loader = YOLO
        else:
            loader = self._yolo_loader

        self.loaded_models.clear()
        for spec in self.model_specs:
            weights = Path(spec.weights_path)
            if not weights.exists() or not weights.is_file():
                raise ModelNotFoundError(
                    f"Model weights not found for '{spec.name}' at '{weights}'. "
                    f"Download weights explicitly using: "
                    f"python scripts/download_models.py --models {spec.name}"
                )

            try:
                yolo_model = loader(str(weights))
                if hasattr(yolo_model, "to"):
                    yolo_model.to(self.device)
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load model '{spec.name}' from '{weights}': {exc}"
                ) from exc

            raw_names = getattr(yolo_model, "names", {}) or {}
            if isinstance(raw_names, list):
                raw_names = {idx: str(name) for idx, name in enumerate(raw_names)}
            else:
                raw_names = {int(k): str(v) for k, v in raw_names.items()}

            task = str(getattr(yolo_model, "task", spec.task_type))
            loaded = LoadedModel(
                spec=spec,
                model=yolo_model,
                device=self.device,
                raw_names=raw_names,
                task=task,
            )
            self.loaded_models[spec.name] = loaded
            logger.info(
                "Loaded model '%s' (%s, task=%s) on %s with %d classes: %s",
                spec.name,
                weights.name,
                task,
                self.device_description,
                len(raw_names),
                raw_names,
            )

        return self.loaded_models

    def infer(
        self,
        prep: PreprocessedFrame,
        road_context: Optional[RoadContextConfig] = None,
    ) -> List[dict]:
        """Run all loaded models on a preprocessed frame and return raw detection dicts."""
        if not self.loaded_models:
            raise ModelLoadError("No models are loaded. Call load_models() before infer().")

        ego_poly = None
        if road_context is not None and road_context.enable_context_filter:
            ego_poly = get_ego_lane_polygon_px(
                prep.original_width,
                prep.original_height,
                road_context.ego_lane_polygon_norm,
            )

        all_detections: List[dict] = []
        for model_name, loaded in self.loaded_models.items():
            spec = loaded.spec
            conf = (
                self.confidence_override
                if self.confidence_override is not None
                else spec.confidence_threshold
            )
            iou = self.iou_override if self.iou_override is not None else spec.iou_threshold

            try:
                predict_kwargs = {
                    "source": prep.image,
                    "conf": conf,
                    "iou": iou,
                    "imgsz": self.imgsz,
                    "device": self.device,
                    "verbose": False,
                }
                if self.half_precision:
                    predict_kwargs["half"] = True
                results = loaded.model.predict(**predict_kwargs)
            except Exception as exc:
                raise InferenceError(
                    f"Inference failed in model '{model_name}': {exc}"
                ) from exc

            if not results:
                continue

            result = results[0]
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue

            for box in boxes:
                raw_cls_id = int(box.cls[0].item() if hasattr(box.cls[0], "item") else box.cls[0])
                score = float(box.conf[0].item() if hasattr(box.conf[0], "item") else box.conf[0])
                raw_name = loaded.raw_names.get(raw_cls_id, f"class_{raw_cls_id}")
                raw_lower = raw_name.strip().lower()

                if spec.include_classes and raw_lower not in spec.include_classes:
                    continue

                canonical_name = _normalize_class_name(raw_name, spec.class_name_map)
                min_cls_conf = spec.per_class_confidence.get(
                    canonical_name, spec.per_class_confidence.get(raw_lower, conf)
                )
                if score < min_cls_conf:
                    continue

                xyxy = box.xyxy[0].tolist() if hasattr(box.xyxy[0], "tolist") else list(box.xyxy[0])
                ox1, oy1, ox2, oy2 = FramePreprocessor.map_bbox_to_original(
                    (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    prep,
                )

                in_ego_lane = (
                    is_box_in_ego_lane((ox1, oy1, ox2, oy2), ego_poly)
                    if ego_poly is not None
                    else True
                )

                all_detections.append(
                    {
                        "source_model": spec.name,
                        "class_id": raw_cls_id,
                        "class_name": canonical_name,
                        "raw_class_name": raw_name,
                        "confidence": round(score, 4),
                        "bbox": {
                            "x1": ox1,
                            "y1": oy1,
                            "x2": ox2,
                            "y2": oy2,
                        },
                        "_bbox_tuple": (ox1, oy1, ox2, oy2),
                        "_in_ego_lane": in_ego_lane,
                    }
                )

        return deduplicate_detections(all_detections, iou_threshold=self.dedup_iou_threshold)


def apply_road_context_filter(
    detections: List[dict],
    track_states: Dict[int, TrackState],
    frame_width: int,
    frame_height: int,
    road_context: RoadContextConfig,
    tracking_enabled: bool,
) -> List[dict]:
    """Filter road_obstruction detections so normal non-blocking traffic is not misclassified."""
    if not road_context.enable_context_filter:
        return detections

    frame_area = max(1.0, float(frame_width * frame_height))
    filtered: List[dict] = []

    for idx, det in enumerate(detections):
        if det["source_model"] != "road_obstruction":
            filtered.append(det)
            continue

        if not det.get("_in_ego_lane", False):
            continue

        x1, y1, x2, y2 = det["_bbox_tuple"]
        box_area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
        if box_area_ratio < road_context.min_box_area_ratio:
            continue

        if det["class_name"] in road_context.immediate_flag_classes:
            filtered.append(det)
            continue

        if tracking_enabled and idx in track_states:
            state = track_states[idx]
            if (
                state.ego_lane_hits >= road_context.min_stationary_frames
                and state.average_step_motion() <= road_context.max_normalized_motion_per_frame
            ):
                filtered.append(det)
        else:
            width_ratio = (x2 - x1) / max(1.0, float(frame_width))
            if width_ratio >= road_context.min_untracked_obstruction_width_ratio:
                filtered.append(det)

    return filtered
