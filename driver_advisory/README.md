# Driver Advisory & Suggested Speed Engine

Standalone module that consumes detections from `road_ai_module` and produces **dashboard-ready `suggested_speed_kmh`** data without modifying `road_ai_module`'s perception schema.

## Output Schema (`advisory_latest.json` / `advisory_timeline.json`)

```json
{
  "frame_number": 1,
  "timestamp_utc": "2026-12-12T10:00:00Z",
  "unit": "km/h",
  "base_speed_kmh": 50,
  "suggested_speed_kmh": 20,
  "speed_reduction_kmh": 30,
  "advisory_level": "SLOW_DOWN",
  "advisory_message": "Pothole ahead - suggested speed 20 km/h",
  "hazard_count": 1,
  "dominant_hazard": {
    "detection_id": "F00000001_D001",
    "track_id": 1,
    "class_name": "pothole",
    "confidence": 0.91,
    "proximity": "NEAR",
    "target_speed_kmh": 20,
    "advisory_level": "SLOW_DOWN",
    "label": "Pothole ahead"
  },
  "active_hazards": [...]
}
```

## Usage (Using `road_ai_module`'s `.venv`)

### Option 1: Generate Suggested Speed from Saved `detections.json`
```powershell
cd C:\Users\hp\.gemini\antigravity\scratch\driver_advisory
..\road_ai_module\.venv\Scripts\python.exe run_advisory.py --detections ..\road_ai_module\output\<run_folder>\detections.json --base-speed 50
```

### Option 2: Live Video or Smartphone Stream (`advisory_latest.json` updated in real time)
```powershell
cd C:\Users\hp\.gemini\antigravity\scratch\driver_advisory
..\road_ai_module\.venv\Scripts\python.exe run_advisory.py --source "http://<phone-ip>:8080/video" --base-speed 50 --frame-skip 2 --show
```

Your existing dashboard can poll `driver_advisory\output\advisory_latest.json` (for live speed) or read `driver_advisory\output\advisory_timeline.csv` / `advisory_timeline.json`.
