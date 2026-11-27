# VisionX – AI Object Detection System
## Technical Documentation

---

## 1. Project Overview

**VisionX** is a Windows desktop application built for the Python Developer technical assignment at Micro Integrated Semiconductor Systems Pvt. Ltd.

It performs real-time object detection on images, videos, and live webcam feeds using a locally running YOLOv8n AI model — completely offline on CPU.

---

## 2. Key Features

- **Media Input**: Upload Image (JPG, PNG, etc.), Upload Video (MP4, AVI, etc.), and Live Webcam Detection (`Start Camera`, `Stop Camera`, `Capture Image`).
- **Local YOLOv8n Inference**: Fast, CPU-optimized object detection using the 80 standard COCO classes.
- **Adjustable Confidence Threshold**: Real-time slider (0.05 to 0.95, default 0.40) applied consistently across image, video, and camera detection.
- **Detection Statistics Dashboard**: Live panel displaying total objects detected, distinct object classes, average confidence score, and object-wise count breakdown.
- **Video Tracking**: ByteTrack integration via `model.track(persist=True)` to prevent double-counting across frames.
- **Detection History (SQLite)**: Built-in history viewer (`📜 History`) to inspect all past sessions saved in the local database.
- **Model & Sensitivity Comparison**: Side-by-side performance analysis (`⚖️ Model Comparison`) comparing inference time (ms) and sensitivity across different confidence levels, including educational documentation on Confidence vs. Accuracy.
- **CSV Report Export**: One-click export (`📤 Export CSV`) of all detection results and database history to `.csv` format.
- **Send to Server**: Parameterized SQLite database storage for persistence without external server dependencies.

---

## 3. Technologies Used

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.13 | Core programming language |
| PySide6 | 6.x | Desktop GUI framework |
| Ultralytics YOLO | 8.x | YOLOv8n object detection model |
| OpenCV | 4.x/5.x | Image and video processing |
| SQLite | Built-in | Local structured database storage |
| CSV | Built-in | Structured report generation |
| PyInstaller | 6.x | Windows EXE packaging |

---

## 4. Project Folder Structure

```
VisionX/
│
├── main.py          ← Desktop application interface, workers & dialogs
├── detector.py      ← YOLO inference, tracking & camera detection logic
├── database.py      ← SQLite database operations & CSV export
├── requirements.txt ← Python package dependencies
├── schema.sql       ← Full SQL schema documentation
├── README.md        ← Technical documentation & operating manual
│
├── models/
│   └── best.pt      ← YOLOv8n weights (~6.2 MB, local CPU model)
│
├── outputs/         ← Saved annotated images, videos & CSV reports
│
└── assets/
    └── logo.png     ← Company logo
```

---

## 5. Installation Instructions

> **Requirements:** Python 3.10+, Windows 10/11, 8 GB RAM minimum, CPU (no GPU required).

### Step 1 – Clone or navigate to the folder

```bash
cd VisionX
```

### Step 2 – Install dependencies

```bash
pip install -r requirements.txt
```

---

## 6. How to Run the Application

```bash
python main.py
```

The desktop application will launch immediately.

---

## 7. User Interface Guide

### Top Bar: Company Identity & Status
- **Company Logo & App Name**: Micro Integrated Semiconductor Systems Pvt. Ltd. / VisionX.
- **Model Status**: Displays whether YOLOv8n is loaded and ready.

### Row 1: Media Input & Camera
- **📁 Upload Image**: Select an image file. Displays in the Original preview.
- **🎬 Upload Video**: Select a video file. Displays the first frame.
- **📷 Start Camera**: Starts a real-time webcam feed with live YOLO bounding-box detection.
- **⏹ Stop Camera**: Halts camera streaming and preserves the last detected frame.
- **🖼 Capture Image**: Captures the current camera frame and runs full detection on it.

### Row 2: Detection, Reports & Configuration
- **🔍 Detect**: Runs YOLO detection on the uploaded image or video.
- **📊 Output**: Displays a comprehensive modal dialog with detection metrics and class counts.
- **💾 Send to Server**: Saves the detection session (UUID, timestamp, class breakdown, threshold, avg confidence, output path) to `visionx_results.db`.
- **📜 History**: Opens the SQLite Detection History viewer showing all past runs.
- **⚖️ Model Comparison**: Compares detection sensitivity and inference timing across two confidence thresholds on any test image.
- **📤 Export CSV**: Exports detection records and database history directly to a CSV spreadsheet.
- **Confidence Slider**: Real-time slider from 0.05 to 0.95 (default 0.40) with live label display.

### Three-Panel Layout
1. **Original Preview**: Displays the un-annotated uploaded media or camera capture.
2. **Detection Result Preview**: Displays the annotated image/video/camera feed with bounding boxes, labels, and confidence tags.
3. **Statistics Dashboard**: Displays live metrics (Total Objects, Distinct Classes, Average Confidence %, Object Breakdown).

---

## 8. Feature Specifications & Methodology

### A. Detection Statistics Dashboard
After detection, the right-hand panel immediately updates with:
- **Total Objects**: Sum of detected instances.
- **Distinct Classes**: Count of unique categories found (e.g. 2 classes: `bus`, `person`).
- **Average Confidence**: Mean confidence score across all valid detections (e.g. `85.4% (0.854)`).
- **Object-wise Breakdown**: Number of instances per class sorted by frequency.

### B. Detection History (SQLite)
Clicking **📜 History** displays all historical sessions in a tabular `QTableWidget` reading from `visionx_results.db`:
- Record ID & Session UUID
- Date & Time (ISO-8601)
- File Name & Media Type
- Object-wise counts & Total objects
- Confidence Threshold & Average Confidence
- Annotated output file path

### C. Adjustable Confidence Threshold
- Controlled via the horizontal slider in Row 2.
- Moving the slider immediately adjusts the threshold (e.g. `0.25` or `0.65`).
- The chosen threshold is consistently passed to:
  - `detector.detect_image(model, path, conf=threshold)`
  - `VideoWorker(model, path, conf=threshold)`
  - `CameraWorker(model, camera_index, conf=threshold)`

### D. Model & Threshold Comparison
Clicking **⚖️ Model Comparison** runs genuine CPU inference on a test image at two user-selected confidence cutoffs (e.g. `0.25` Permissive vs `0.60` Conservative).
- Measures CPU inference time in milliseconds using `time.perf_counter()`.
- Compares detected object lists, confidence scores, and class counts side-by-side.
- **Educational Note**: The dialog explicitly explains that higher confidence scores do not equal higher real-world model accuracy—lower thresholds increase sensitivity (higher recall) while higher thresholds increase precision (lower false alarms). True accuracy requires testing against human-labeled ground truth datasets.

### E. Export Detection Reports to CSV
Clicking **📤 Export CSV** generates a structured spreadsheet using Python's standard `csv` module.
Columns included:
- `Record ID`, `Session ID`, `File Name`, `File Type`
- `Detection Date and Time`
- `Object Names`, `Object-Wise Counts`, `Total Detected Objects`, `Unknown Objects`
- `Confidence Threshold`, `Average Confidence`
- `Output File Path`

---

## 9. Database Structure

Database file: `visionx_results.db` (SQLite, created automatically at startup).

| Column | Type | Description |
|---|---|---|
| id | INTEGER | Auto-increment primary key |
| session_id | TEXT | UUID for detection run |
| file_name | TEXT | Uploaded/captured file name |
| file_type | TEXT | "image", "video", "camera", or "camera_capture" |
| detected_at | TEXT | ISO-8601 timestamp (YYYY-MM-DD HH:MM:SS) |
| object_names | TEXT | Comma-separated class names |
| object_counts | TEXT | "label:count, …" pairs |
| total_objects | INTEGER | Total detected object count |
| unknown_objects | INTEGER | Count labelled "unknown" |
| output_path | TEXT | Path to annotated output file |
| confidence_threshold | REAL | Threshold used during inference (e.g. 0.40) |
| avg_confidence | REAL | Average confidence score across detections (0.00 to 1.00) |

Full schema: [`schema.sql`](schema.sql)

---

## 10. Building the Windows Executable

```bash
pip install pyinstaller
cd VisionX
pyinstaller --onefile --windowed \
  --add-data "assets;assets" \
  --add-data "models;models" \
  --name VisionX \
  main.py
```

Output: `dist\VisionX.exe`

---

*VisionX – AI Object Detection System*  
*Developed for Micro Integrated Semiconductor Systems Pvt. Ltd. technical assignment*
