# Road Condition Intelligence — AI & Live Camera Perception Module

**ICEBERG Hackfest 2026**  
Modular computer vision and live video perception engine built with **Python 3.11**, **OpenCV**, **PyTorch**, and **Ultralytics YOLO**.

This module handles **only** video acquisition, preprocessing, multi-model road condition perception, optional object tracking, annotated video rendering, and standardized JSON/CSV output generation. GPS matching, cloud/database storage, driver advisory speed logic, and dashboards are intentionally excluded for clean team separation.

---

## 1. Model Research, Sources & Compatibility

A single pretrained YOLO model **does not** cover all nine project conditions. Rather than training a monolithic custom model from scratch for the initial prototype, this module uses a **multi-model architecture** with verified pretrained checkpoints and documents exact capabilities and gaps.

### 1.1 Model-Class Compatibility Table

| Project Condition | Supported in Initial Prototype? | Selected Model Key | Actual Supported Classes (Raw Model Labels) | Normalized Output `class_name` | Task Type |
|---|---|---|---|---|---|
| 1. Potholes | Yes | `road_damage` | `Pothole` (ID 3) | `pothole` | Bounding-box |
| 2. Longitudinal road cracks | Yes | `road_damage` | `Longitudinal Crack` (ID 0) | `longitudinal_crack` | Bounding-box |
| 3. Transverse road cracks | Yes | `road_damage` | `Transverse Crack` (ID 1) | `transverse_crack` | Bounding-box |
| 4. Alligator cracks | Yes | `road_damage` | `Alligator Crack` (ID 2) | `alligator_crack` | Bounding-box |
| 5. Other damaged road surfaces | Yes (lower recall/precision) | `road_damage` | `Other` (ID 4 — manholes, patches, oil spills, markings) | `other_road_damage` | Bounding-box |
| 6. Waterlogging / flooded roads | **Experimental only** (Phase-2 fine-tuning needed) | `waterlogging` (opt-in) | Single water-surface segmentation class | `waterlogging_candidate` | Instance segmentation (`boxes` + `masks`) |
| 7. Road obstructions | Partial (COCO + Ego-Lane ROI context filter) | `road_obstruction` (opt-in) | `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `dog`, `cow`, `horse`, `sheep` | `*_obstruction_candidate`, `animal_obstruction` | Bounding-box + ROI/motion filter |
| 8. Construction zones | Partial (work-zone cues) | `construction_zone` (opt-in) | `Safety Cone`, `machinery`, `Safety Vest`, `Hardhat` | `construction_cone`, `construction_machinery`, `construction_worker_*` | Bounding-box |
| 9. Speed breakers | Yes (heavy model) | `speed_breaker` (opt-in) | Speed breaker / rumbler classes from checkpoint | `speed_breaker`, `rumbler_strip` | Bounding-box |

### 1.2 Verified Model Details & Licensing

1. **`road_damage` (Default Primary Model)**
   - **Model & Architecture:** YOLOv8s (`11.1M` parameters)
   - **Source:** [`vinothvikas1987/pothole-detection-yolov8`](https://huggingface.co/vinothvikas1987/pothole-detection-yolov8) (`best.pt`)
   - **Dataset:** Road Damage Dataset (RDD — 26,869 training images across Japan, India, Czech Republic)
   - **Supported Classes (`data.yaml`):** `0: Longitudinal Crack`, `1: Transverse Crack`, `2: Alligator Crack`, `3: Pothole`, `4: Other`
   - **Weight Availability:** Yes (`best.pt`, ~67 MB; also `best.onnx`, `best.torchscript`)
   - **License:** Weights tagged `Apache-2.0`; Ultralytics YOLOv8 runtime framework is `AGPL-3.0` (commercial license available from Ultralytics)
   - **Known Limitations:** Degrades in heavy rain, fog, and night conditions; thin hairline cracks (<5 px at 640 px) can be missed; `Other` class has lower published validation mAP@50 (`0.494`) and high visual diversity.

2. **`road_damage_rdd2022_m` (Optional 4-Class Alternative)**
   - **Model & Architecture:** YOLOv8m (`25.9M` parameters)
   - **Source:** [`dronefreak/rdd2022-yolov8m`](https://huggingface.co/dronefreak/rdd2022-yolov8m) (`best.pt`), trained via [DetectionBench](https://github.com/dronefreak/DetectionBench)
   - **Dataset:** [`dronefreak/RDD2022`](https://huggingface.co/datasets/dronefreak/RDD2022) (CRDDC2022 / [`sekilab/RoadDamageDetector`](https://github.com/sekilab/RoadDamageDetector))
   - **Supported Classes:** `longitudinal_crack` (D00), `transverse_crack` (D10), `alligator_crack` (D20), `pothole` (D40)
   - **License:** `AGPL-3.0`
   - **Known Limitations:** Does not detect `Other` damage, waterlogging, speed breakers, construction zones, or obstructions.

3. **`speed_breaker` (Optional)**
   - **Model & Architecture:** YOLOv8x
   - **Source:** [`Aditya2302/yolov8x-speed-breaker`](https://huggingface.co/Aditya2302/yolov8x-speed-breaker) (`best.pt`, ~136.7 MB)
   - **Dataset:** `Aditya2302/speed-breaker-rumbler-dataset`
   - **License:** `AGPL-3.0`
   - **Known Limitations:** YOLOv8x is compute-heavy and lowers combined multi-model FPS; verify false positives on faded zebra crossings or shadows on local test roads.

4. **`construction_zone` (Optional)**
   - **Model & Architecture:** YOLO11s (`models/yolo11/pt/yolo11s.pt`)
   - **Source:** [`yihong1120/Construction-Hazard-Detection`](https://huggingface.co/yihong1120/Construction-Hazard-Detection)
   - **Dataset:** Custom Roboflow `construction-hazard-detection`
   - **Actual Classes (`class_names.txt`):** `Hardhat`, `Mask`, `NO-Hardhat`, `NO-Mask`, `NO-Safety Vest`, `Person`, `Safety Cone`, `Safety Vest`, `machinery`, `utility pole`, `vehicle` (filtered by this module to road-relevant `Safety Cone`, `machinery`, `Safety Vest`, `Hardhat`)
   - **License:** `AGPL-3.0`
   - **Known Limitations:** Trained on general construction-site safety scenes rather than highway work-zone signage; does not output a single `"construction_zone"` bounding box.

5. **`road_obstruction` (Optional, Context-Filtered)**
   - **Model & Architecture:** Ultralytics YOLO11n (`yolo11n.pt`)
   - **Source:** [Ultralytics Releases](https://github.com/ultralytics/assets/releases)
   - **Dataset:** MS COCO (80 classes)
   - **License:** `AGPL-3.0`
   - **Known Limitations & Road-Context Logic:** A raw COCO detector cannot distinguish a parked/blocking obstacle from normal moving traffic or sidewalk pedestrians. This module filters COCO detections using:
     1. A configurable **Ego-Lane ROI trapezoid** (`RoadContextConfig.ego_lane_polygon_norm`) so sidewalk pedestrians and adjacent-lane vehicles are ignored.
     2. Minimum bounding-box area filtering to exclude distant background traffic.
     3. Tracking-based **stationary-in-lane confirmation** (`min_stationary_frames` + low normalized center displacement) before flagging vehicles/pedestrians as `*_obstruction_candidate`.
     4. **Future Phase:** COCO lacks fallen trees, boulders, concrete barriers, and road debris—these require a custom fine-tuned dataset in Phase 2.

6. **`waterlogging` (Experimental Only)**
   - **Model & Architecture:** YOLOv8n-seg
   - **Source:** [`duchieu260503/Flood-detection`](https://github.com/duchieu260503/Flood-detection) (`best.pt`, ~6.75 MB)
   - **Dataset:** Kaggle `gvclsu/water-segmentation-dataset` + custom Roboflow water labels
   - **License:** `AGPL-3.0` (Ultralytics YOLOv8)
   - **Known Limitations:** No verified, benchmarked pretrained dashcam road-waterlogging YOLO model was found on Hugging Face during research. This checkpoint is documented by its author as working best for single-water-area static scenes rather than moving dashcam puddles. **Phase-2 custom training** on roadway flooding / puddle datasets (e.g., Kaggle Roadway Flooding or Roboflow road-waterlogging data) is required for production reliability.

---

## 2. Project Structure

```text
road_ai_module/
├── models/                       # Local .pt weights (downloaded via scripts/download_models.py)
├── input/                        # Prerecorded test videos (MP4/AVI)
├── output/                       # Per-run JSON, JSONL, CSV, summary, and annotated MP4
├── scripts/
│   ├── download_models.py        # Explicit downloader with source & license output
│   └── generate_sample_video.py  # Generates synthetic test MP4 for offline smoke tests
├── src/
│   ├── __init__.py               # Public exports (RoadPerceptionPipeline, detect_frame)
│   ├── camera.py                 # Unified MP4/AVI + HTTP MJPEG/RTSP reader with auto-reconnect
│   ├── preprocessing.py          # Frame validation, aspect-preserving downscale, bbox mapping
│   ├── detector.py               # Multi-model YOLO loader, inference, dedup, context filtering
│   ├── tracking.py               # Class-aware IoU tracker (persistent Track IDs)
│   ├── exporter.py               # Incremental CSV & JSONL writer + final JSON array export
│   └── pipeline.py               # RoadPerceptionPipeline & detect_frame() API
├── tests/
│   ├── test_output_validation.py # Schema, CSV/JSON, bbox bounds, dedup, context filter tests
│   ├── test_failure_handling.py  # Missing model, invalid video, reconnects, inference errors
│   └── test_pipeline_integration.py # End-to-end synthetic MP4 + conditional live-weight test
├── config.py                     # Model registry, thresholds, ROI & pipeline settings
├── main.py                       # CLI entry point
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 3. Windows 11 Setup Instructions (Target: i5 13th Gen + RTX 4050 + 16 GB RAM)

Open **PowerShell** in `road_ai_module`:

```powershell
# 1. Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip
python -m pip install --upgrade pip

# 3. Install CUDA-enabled PyTorch FIRST (recommended for NVIDIA RTX 4050)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Install remaining dependencies
pip install -r requirements.txt
```

*(If you do not have an NVIDIA GPU or CUDA driver, skip step 3; step 4 will install CPU PyTorch and the module will automatically fall back to `cpu`.)*

### Download Pretrained Weights Explicitly

Nothing is downloaded silently during inference. List available models and download what you need:

```powershell
# Inspect model catalog, licenses, and local presence
python scripts/download_models.py --list

# Download the primary road-damage model (~67 MB)
python scripts/download_models.py --models road_damage

# Optional: download specialized models
python scripts/download_models.py --models road_damage speed_breaker construction_zone road_obstruction
```

---

## 4. Staged Testing & Execution Guide

### TEST 1: Model Loading & Device Verification

```powershell
python main.py --check-models --models road_damage
```

Prints active compute device (`cuda:0 (NVIDIA GeForce RTX 4050...)` or `cpu`), model task, license, and exact class dictionary.

### TEST 2: Prerecorded Video Inference

Place an MP4/AVI in `input/` (or generate a synthetic test clip via `python scripts/generate_sample_video.py`), then run:

```powershell
python main.py --source input\sample_road.mp4 --models road_damage --show
```

Outputs are saved to `output/run_<timestamp>/`:
- `detections.json`
- `detections.jsonl` (written incrementally during long runs)
- `detections.csv`
- `detections_summary.json`
- `annotated_output.mp4`

### TEST 3: Live Smartphone Camera Stream (Local Wi-Fi)

1. **Install a streaming app on Android:**
   - Recommended for HTTP MJPEG: **IP Webcam** (free on Google Play).
   - Recommended for RTSP: **IP Webcam** (also exposes RTSP) or **DroidCam** / **Larix Broadcaster**.
2. **Connect phone and laptop to the same Wi-Fi network** (or use the phone's mobile hotspot and connect the laptop to it; disable AP/client isolation if using campus/public Wi-Fi).
3. **Obtain the stream URL from the app:**
   - In *IP Webcam*, tap **Start server**. The app displays the phone's local IP and port on screen (for example `http://<phone-ip>:8080`).
   - Its MJPEG video feed endpoint is typically `http://<phone-ip>:8080/video` (or `/videofeed`), and RTSP is typically `rtsp://<phone-ip>:8080/h264_ulaw.sdp` (check the exact URL shown in your app).
4. **Verify the stream before running Python:**
   - Open `http://<phone-ip>:8080` in your laptop browser (for MJPEG) or open the URL in **VLC -> Media -> Open Network Stream**.
5. **Run the perception module against the stream:**
   ```powershell
   python main.py --source "http://<phone-ip>:8080/video" --models road_damage --show
   ```
   Press `q` in the OpenCV window to stop cleanly and finalize JSON/CSV/video outputs.

#### Stream Connection Troubleshooting
- **Connection refused / timeout:** Verify both devices are on the same subnet (`ipconfig` on Windows vs Wi-Fi details on Android) and allow Python through Windows Defender Firewall on Private networks.
- **High latency / delayed frames:** Keep `stream_buffer_size = 1` (default) and use `--frame-skip 1` or `--imgsz 640` if running multiple heavy models.
- **Temporary Wi-Fi drop:** The pipeline automatically attempts reconnection (`--max-reconnects 5 --reconnect-delay 2.0`).

### TEST 4 & TEST 5: Automated Tests

```powershell
pytest -v
```

---

## 5. Standardized Output Schema

### Detection ID vs Track ID
- `detection_id`: Unique ID for **one observation in one frame** (e.g., `F00000001_D001`). Two consecutive frames detecting the same pothole will have **different** `detection_id` values.
- `track_id`: Persistent integer ID assigned by `SimpleIoUTracker` across consecutive frames when tracking is enabled (`--no-track` sets `track_id` to `null`). Downstream team members should aggregate by `track_id` (alongside GPS) rather than counting every frame's `detection_id` as a separate physical defect.

### JSON Example (`detections.json`)

```json
[
  {
    "detection_id": "F00000001_D001",
    "track_id": 1,
    "frame_number": 1,
    "timestamp_utc": "2026-12-12T09:15:30.123456Z",
    "elapsed_seconds": 0.0512,
    "source_model": "road_damage",
    "class_id": 3,
    "class_name": "pothole",
    "confidence": 0.92,
    "bbox": {
      "x1": 340,
      "y1": 220,
      "x2": 510,
      "y2": 370
    }
  }
]
```

### CSV Example (`detections.csv`)

```csv
detection_id,track_id,frame_number,timestamp_utc,elapsed_seconds,source_model,class_id,class_name,confidence,x1,y1,x2,y2
F00000001_D001,1,1,2026-12-12T09:15:30.123456Z,0.0512,road_damage,3,pothole,0.92,340,220,510,370
```

---

## 6. Integration Interface for Team Members

Other Python modules (GPS logger, advisory engine, dashboard) can consume detections directly in code without modifying `src/`:

### Option A: Single-Frame Function

```python
import cv2
from config import PipelineConfig
from src.pipeline import RoadPerceptionPipeline, detect_frame

config = PipelineConfig(enabled_models=["road_damage"], device="auto")
pipeline = RoadPerceptionPipeline(config=config).start()

frame = cv2.imread("sample_road_frame.jpg")
detections = detect_frame(frame, pipeline=pipeline)
for det in detections:
    print(det["class_name"], det["confidence"], det["bbox"], det["track_id"])

pipeline.stop()
```

### Option B: Pipeline Lifecycle Class (Video / Stream)

```python
from config import PipelineConfig
from src.pipeline import RoadPerceptionPipeline

config = PipelineConfig(
    source="input/sample_road.mp4",
    enabled_models=["road_damage"],
    enable_tracking=True,
    save_annotated_video=True,
)
pipeline = RoadPerceptionPipeline(config=config)
summary = pipeline.run()
print("Exported JSON:", summary["exports"]["json"])
print("Exported CSV:", summary["exports"]["csv"])
```

---

## 7. Performance Notes (RTX 4050 Laptop vs CPU)

- **GPU vs CPU:** PyTorch CUDA on an RTX 4050 laptop executes YOLOv8s `640x640` inference dramatically faster than CPU-only execution and supports optional `--half` (FP16) acceleration.
- **Input Resolution Trade-off:** `FramePreprocessor` caps input frames at `1280x720` before YOLO's `640` resize, cutting CPU/GPU memory transfer on 1080p/4K smartphone feeds while always mapping bounding boxes back to original frame pixel coordinates.
- **Frame Skipping:** Use `--frame-skip 1` or `--frame-skip 2` when combining multiple models (`road_damage` + `speed_breaker` + `construction_zone`) to sustain real-time responsiveness.
- **Memory Management:** Long-running streams write detections incrementally to `detections.jsonl` and `detections.csv` rather than holding all frames or detection objects in RAM.
