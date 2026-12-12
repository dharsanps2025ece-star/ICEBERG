"""Central configuration and pretrained model registry for the Road AI Perception Module."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and runtime settings for a single pretrained detection model."""

    name: str
    weights_path: Path
    description: str
    architecture: str
    source_url: str
    dataset: str
    license_name: str
    task_type: str  # "detect" or "segment"
    hf_repo_id: Optional[str] = None
    hf_filename: Optional[str] = None
    direct_url: Optional[str] = None
    ultralytics_builtin: Optional[str] = None
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    enabled_by_default: bool = False
    # Optional mapping from raw model class names (lowercased) to canonical names.
    class_name_map: Dict[str, str] = field(default_factory=dict)
    # If non-empty, only raw classes (lowercased) in this set are kept.
    include_classes: Tuple[str, ...] = ()
    # Optional per-class confidence overrides (keyed by canonical or raw lowercased name).
    per_class_confidence: Dict[str, float] = field(default_factory=dict)
    known_limitations: str = ""


def build_default_model_registry(models_dir: Path = MODELS_DIR) -> Dict[str, ModelSpec]:
    """Build the verified pretrained model registry."""
    return {
        "road_damage": ModelSpec(
            name="road_damage",
            weights_path=models_dir / "road_damage_yolov8s.pt",
            description=(
                "Primary 5-class road distress detector covering longitudinal cracks, "
                "transverse cracks, alligator cracks, potholes, and other road distress."
            ),
            architecture="YOLOv8s (11.1M parameters)",
            source_url="https://huggingface.co/vinothvikas1987/pothole-detection-yolov8",
            dataset="RDD (Road Damage Dataset - Japan, India, Czech Republic; 26,869 images)",
            license_name="Apache-2.0 (weights) / AGPL-3.0 (Ultralytics runtime)",
            task_type="detect",
            hf_repo_id="vinothvikas1987/pothole-detection-yolov8",
            hf_filename="best.pt",
            confidence_threshold=0.30,
            iou_threshold=0.45,
            enabled_by_default=True,
            class_name_map={
                "longitudinal crack": "longitudinal_crack",
                "transverse crack": "transverse_crack",
                "alligator crack": "alligator_crack",
                "pothole": "pothole",
                "other": "other_road_damage",
            },
            known_limitations=(
                "Degrades in heavy rain/fog and night driving; misses thin hairline cracks "
                "(<5 px at 640 px); 'Other' class has lower validation precision (mAP@50=0.494)."
            ),
        ),
        "road_damage_rdd2022_m": ModelSpec(
            name="road_damage_rdd2022_m",
            weights_path=models_dir / "rdd2022_yolov8m.pt",
            description=(
                "Alternative higher-capacity 4-class RDD2022 detector (DetectionBench YOLOv8m)."
            ),
            architecture="YOLOv8m (25.9M parameters)",
            source_url="https://huggingface.co/dronefreak/rdd2022-yolov8m",
            dataset="RDD2022 (CRDDC2022 multi-country road damage dataset)",
            license_name="AGPL-3.0",
            task_type="detect",
            hf_repo_id="dronefreak/rdd2022-yolov8m",
            hf_filename="best.pt",
            confidence_threshold=0.30,
            iou_threshold=0.45,
            enabled_by_default=False,
            class_name_map={
                "longitudinal_crack": "longitudinal_crack",
                "transverse_crack": "transverse_crack",
                "alligator_crack": "alligator_crack",
                "pothole": "pothole",
                "d00": "longitudinal_crack",
                "d10": "transverse_crack",
                "d20": "alligator_crack",
                "d40": "pothole",
            },
            known_limitations=(
                "4 core RDD2022 classes only; does not cover 'other' damage, waterlogging, "
                "speed breakers, construction zones, or obstructions."
            ),
        ),
        "speed_breaker": ModelSpec(
            name="speed_breaker",
            weights_path=models_dir / "speed_breaker_yolov8x.pt",
            description="Pretrained speed breaker and rumbler detector for ADAS.",
            architecture="YOLOv8x",
            source_url="https://huggingface.co/Aditya2302/yolov8x-speed-breaker",
            dataset="Aditya2302/speed-breaker-rumbler-dataset",
            license_name="AGPL-3.0",
            task_type="detect",
            hf_repo_id="Aditya2302/yolov8x-speed-breaker",
            hf_filename="best.pt",
            confidence_threshold=0.35,
            iou_threshold=0.45,
            enabled_by_default=False,
            class_name_map={
                "speed breaker": "speed_breaker",
                "speed_breaker": "speed_breaker",
                "speed-breaker": "speed_breaker",
                "speedbump": "speed_breaker",
                "speed bump": "speed_breaker",
                "rumbler": "rumbler_strip",
                "rumblers": "rumbler_strip",
            },
            known_limitations=(
                "YOLOv8x is heavy (~137 MB) and lowers combined FPS when run alongside "
                "road_damage; verify false positives on zebra crossings and road shadows."
            ),
        ),
        "construction_zone": ModelSpec(
            name="construction_zone",
            weights_path=models_dir / "construction_yolo11s.pt",
            description=(
                "Construction hazard detector used selectively for road work-zone cues "
                "(safety cones, machinery, road workers)."
            ),
            architecture="YOLO11s",
            source_url="https://huggingface.co/yihong1120/Construction-Hazard-Detection",
            dataset="Custom construction hazard dataset (Roboflow construction-hazard-detection)",
            license_name="AGPL-3.0",
            task_type="detect",
            hf_repo_id="yihong1120/Construction-Hazard-Detection",
            hf_filename="models/yolo11/pt/yolo11s.pt",
            confidence_threshold=0.35,
            iou_threshold=0.45,
            enabled_by_default=False,
            include_classes=("safety cone", "machinery", "safety vest", "hardhat"),
            class_name_map={
                "safety cone": "construction_cone",
                "machinery": "construction_machinery",
                "safety vest": "construction_worker_vest",
                "hardhat": "construction_worker_helmet",
            },
            known_limitations=(
                "Trained on construction-site PPE/machinery rather than highway signage; "
                "flags cones/machinery/workers rather than an explicit 'construction_zone' polygon."
            ),
        ),
        "road_obstruction": ModelSpec(
            name="road_obstruction",
            weights_path=models_dir / "yolo11n.pt",
            description=(
                "COCO pretrained detector paired with ego-lane ROI and stationary-context "
                "filtering to avoid labeling normal traffic as road obstructions."
            ),
            architecture="YOLO11n (MS COCO 80-class)",
            source_url="https://github.com/ultralytics/assets/releases",
            dataset="MS COCO (80 object classes)",
            license_name="AGPL-3.0",
            task_type="detect",
            ultralytics_builtin="yolo11n.pt",
            confidence_threshold=0.35,
            iou_threshold=0.45,
            enabled_by_default=False,
            include_classes=(
                "person",
                "bicycle",
                "car",
                "motorcycle",
                "bus",
                "truck",
                "dog",
                "cow",
                "horse",
                "sheep",
            ),
            class_name_map={
                "person": "pedestrian_obstruction_candidate",
                "bicycle": "bicycle_obstruction_candidate",
                "car": "vehicle_obstruction_candidate",
                "motorcycle": "motorcycle_obstruction_candidate",
                "bus": "bus_obstruction_candidate",
                "truck": "truck_obstruction_candidate",
                "dog": "animal_obstruction",
                "cow": "animal_obstruction",
                "horse": "animal_obstruction",
                "sheep": "animal_obstruction",
            },
            known_limitations=(
                "COCO lacks fallen trees, boulders, concrete barriers, and debris. "
                "Monocular 2D video without depth/ego-speed cannot perfectly separate a "
                "stopped car ahead from one moving at the camera vehicle's speed."
            ),
        ),
        "waterlogging": ModelSpec(
            name="waterlogging",
            weights_path=models_dir / "waterlogging_yolov8n_seg.pt",
            description=(
                "Experimental water-surface segmentation checkpoint; useful as a prototype "
                "water detector but NOT validated specifically on dashcam road waterlogging."
            ),
            architecture="YOLOv8n-seg",
            source_url="https://github.com/duchieu260503/Flood-detection",
            dataset="Kaggle gvclsu/water-segmentation-dataset + custom Roboflow water labels",
            license_name="AGPL-3.0 (Ultralytics YOLOv8)",
            task_type="segment",
            direct_url="https://raw.githubusercontent.com/duchieu260503/Flood-detection/main/best.pt",
            confidence_threshold=0.40,
            iou_threshold=0.45,
            enabled_by_default=False,
            class_name_map={
                "water": "waterlogging_candidate",
                "flood": "waterlogging_candidate",
                "0": "waterlogging_candidate",
            },
            known_limitations=(
                "Author documents single-water-area limitation and stationary water-level setup. "
                "Production dashcam road waterlogging requires Phase-2 fine-tuning on roadway flooding data."
            ),
        ),
    }


@dataclass
class RoadContextConfig:
    """Ego-lane ROI and road-context filtering rules for road obstruction detection."""

    enable_context_filter: bool = True
    # Normalized (x, y) polygon vertices representing the ego driving lane ahead.
    ego_lane_polygon_norm: Tuple[Tuple[float, float], ...] = (
        (0.34, 0.55),
        (0.66, 0.55),
        (0.92, 0.98),
        (0.08, 0.98),
    )
    # Minimum fraction of frame area for a vehicle/person to be considered near enough to matter.
    min_box_area_ratio: float = 0.008
    # When tracking is active, minimum consecutive frames inside the ego-lane ROI before flagging
    # a vehicle/person as a potential stationary/blocking obstruction.
    min_stationary_frames: int = 8
    # Maximum normalized center displacement per frame to treat an object as nearly stationary in image space.
    max_normalized_motion_per_frame: float = 0.006
    # Animals in ego-lane are flagged immediately without waiting for stationary frames.
    immediate_flag_classes: Tuple[str, ...] = ("animal_obstruction",)
    # If tracking is disabled, do NOT blindly emit every vehicle/person as an obstruction;
    # only emit immediate hazard classes (animals) or objects covering >= 20% of frame width in ego lane.
    min_untracked_obstruction_width_ratio: float = 0.28


@dataclass
class PipelineConfig:
    """Top-level configuration for the Road Perception Pipeline."""

    # Input / output paths
    source: str = ""
    output_dir: Path = OUTPUT_DIR
    run_name: Optional[str] = None

    # Model selection
    enabled_models: List[str] = field(default_factory=lambda: ["road_damage"])
    model_registry: Dict[str, ModelSpec] = field(default_factory=build_default_model_registry)
    device: str = "auto"  # "auto", "cuda", "cuda:0", or "cpu"
    half_precision: bool = False  # FP16 on CUDA if desired

    # Preprocessing & inference tuning
    inference_imgsz: int = 640
    max_frame_width: Optional[int] = 1280
    max_frame_height: Optional[int] = 720
    frame_skip: int = 0  # 0 = process every frame; N = skip N frames between inferences
    confidence_override: Optional[float] = None
    iou_override: Optional[float] = None
    dedup_iou_threshold: float = 0.60

    # Tracking
    enable_tracking: bool = True
    tracker_iou_threshold: float = 0.30
    tracker_max_missed_frames: int = 15

    # Road context filtering
    road_context: RoadContextConfig = field(default_factory=RoadContextConfig)

    # Stream & reconnection
    stream_buffer_size: int = 1
    max_reconnect_attempts: int = 5
    reconnect_delay_seconds: float = 2.0
    max_frames: Optional[int] = None

    # Output options
    save_annotated_video: bool = True
    display_window: bool = False
    draw_ego_lane_roi: bool = False
    export_json: bool = True
    export_jsonl: bool = True
    export_csv: bool = True
    flush_every_n_frames: int = 10
