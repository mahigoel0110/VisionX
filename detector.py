"""
detector.py – YOLO Object Detection Logic
==========================================
This module handles all interaction with the YOLO model.
It is intentionally kept separate from the UI so that
the detection logic can be tested and replaced independently.

Supported model: YOLOv8n (nano) – lightest pretrained model,
suitable for CPU-only systems with limited RAM.
"""

import os
import cv2
from ultralytics import YOLO

# ── Model configuration ────────────────────────────────────────────────────────
# Default weights path.  If a custom model is placed at models/best.pt, the
# application will use that instead of the pretrained weights.
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "best.pt")
FALLBACK_MODEL_NAME = "yolov8n.pt"   # Downloaded automatically on first run

# Inference image size (pixels).  416 is a good balance of speed and accuracy
# on CPU.  Increase to 640 for better accuracy at the cost of speed.
INFERENCE_SIZE = 640

# Confidence threshold: predictions below this value are discarded.
CONFIDENCE_THRESHOLD = 0.40

# How the "unknown" label appears in output/database.
UNKNOWN_LABEL = "unknown"


def load_model():
    """
    Load the YOLO model from disk.

    Returns the loaded YOLO model object.
    Raises RuntimeError with a friendly message if loading fails.

    Model selection priority:
        1. models/best.pt  – custom weights supplied by the user
        2. yolov8n.pt      – Ultralytics pretrained weights (auto-downloaded)
    """
    if os.path.isfile(DEFAULT_MODEL_PATH):
        weights = DEFAULT_MODEL_PATH
        print(f"[Detector] Loading custom model: {weights}")
    else:
        weights = FALLBACK_MODEL_NAME
        print(f"[Detector] Custom model not found. Using pretrained: {weights}")

    try:
        model = YOLO(weights)
        return model
    except Exception as exc:
        raise RuntimeError(f"Failed to load YOLO model '{weights}': {exc}") from exc


def detect_image(model, image_path, conf=CONFIDENCE_THRESHOLD):
    """
    Run YOLO detection on a single image.

    Parameters
    ----------
    model      : loaded YOLO model
    image_path : absolute path to the input image file
    conf       : float confidence threshold (default 0.40)

    Returns
    -------
    annotated_frame : numpy array (BGR) – image with bounding boxes drawn
    detections      : list of dicts, each with keys:
                        'label'      – class name (str)
                        'confidence' – score 0–1 (float)
                        'box'        – [x1, y1, x2, y2] (list of int)
    counts          : dict mapping label → count  (e.g. {'person': 3, 'car': 1})
    """
    # Read image with OpenCV
    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Cannot read image file: {image_path}")

    # Run inference on CPU, forcing device='cpu' to avoid CUDA errors
    results = model.predict(
        source=frame,
        imgsz=INFERENCE_SIZE,
        conf=float(conf),
        device="cpu",
        verbose=False,
    )

    detections = []
    counts = {}

    # results is a list (one item per image); we always pass one image
    result = results[0]

    for box in result.boxes:
        # Class index → human-readable name from the model's names dict
        class_id = int(box.cls[0])
        label = model.names.get(class_id, UNKNOWN_LABEL)
        confidence = float(box.conf[0])

        # Bounding box coordinates as integers
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({
            "label": label,
            "confidence": confidence,
            "box": [x1, y1, x2, y2],
        })

        # Count occurrences of each class
        counts[label] = counts.get(label, 0) + 1

    # Use the annotated frame that Ultralytics renders automatically
    annotated_frame = result.plot()

    return annotated_frame, detections, counts


def detect_video_frame(model, frame, conf=CONFIDENCE_THRESHOLD):
    """
    Run YOLO tracking on a single video frame.

    Using model.track() (instead of model.predict()) enables persistent
    tracking IDs across frames so that the same person or vehicle is not
    counted multiple times in the final report.

    Parameters
    ----------
    model : loaded YOLO model
    frame : numpy array (BGR) – one video frame read by OpenCV
    conf  : float confidence threshold (default 0.40)

    Returns
    -------
    annotated_frame  : numpy array (BGR) with boxes and IDs drawn
    detections       : list of dicts with keys: label, confidence, box, track_id
    """
    # track() maintains object IDs between calls within the same session
    results = model.track(
        source=frame,
        imgsz=INFERENCE_SIZE,
        conf=float(conf),
        device="cpu",
        persist=True,   # keep the same tracker alive between frames
        verbose=False,
    )

    detections = []
    result = results[0]

    for box in result.boxes:
        class_id = int(box.cls[0])
        label = model.names.get(class_id, UNKNOWN_LABEL)
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Track ID may not exist if the tracker lost the object
        track_id = int(box.id[0]) if box.id is not None else -1

        detections.append({
            "label": label,
            "confidence": confidence,
            "box": [x1, y1, x2, y2],
            "track_id": track_id,
        })

    annotated_frame = result.plot()
    return annotated_frame, detections


def summarise_video_detections(all_detections):
    """
    Produce a unique-object count from all frame detections.

    Uses tracking IDs so the same person walking across 100 frames
    is counted only ONCE.

    Parameters
    ----------
    all_detections : list of detection dicts collected across all video frames
                     (each dict must contain 'label' and 'track_id')

    Returns
    -------
    counts : dict mapping label → number of unique tracked objects
    """
    # Map: track_id → label (we store the first label seen for that ID)
    seen_tracks = {}

    for det in all_detections:
        tid = det.get("track_id", -1)
        label = det["label"]

        if tid == -1:
            # Tracker returned no ID for this detection; we still count it
            # but we cannot deduplicate – add with a synthetic unique key
            # so it doesn't collapse all untracked boxes into one entry.
            # We generate a unique key using a counter to avoid merging them.
            key = f"untracked_{id(det)}"
            seen_tracks[key] = label
        elif tid not in seen_tracks:
            seen_tracks[tid] = label

    # Build counts from the unique tracks
    counts = {}
    for label in seen_tracks.values():
        counts[label] = counts.get(label, 0) + 1

    return counts


def detect_camera_frame(model, frame, conf=CONFIDENCE_THRESHOLD):
    """
    Run YOLO detection on a single raw camera frame (numpy array).

    This is different from detect_video_frame() in one important way:
    we use model.predict() here instead of model.track().

    Parameters
    ----------
    model : loaded YOLO model
    frame : numpy array (BGR) – one frame captured from cv2.VideoCapture
    conf  : float confidence threshold (default 0.40)

    Returns
    -------
    annotated_frame : numpy array (BGR) with bounding boxes drawn
    counts          : dict mapping label → count for this single frame
    avg_confidence  : average confidence score across detections in this frame
    """
    results = model.predict(
        source=frame,
        imgsz=INFERENCE_SIZE,
        conf=float(conf),
        device="cpu",
        verbose=False,
    )

    result = results[0]
    counts = {}
    confs = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        label = model.names.get(class_id, UNKNOWN_LABEL)
        confidence = float(box.conf[0])
        counts[label] = counts.get(label, 0) + 1
        confs.append(confidence)

    avg_conf = (sum(confs) / len(confs)) if confs else 0.0

    # result.plot() draws the boxes and labels directly on the frame
    annotated_frame = result.plot()
    return annotated_frame, counts, avg_conf


def get_supported_classes(model):
    """
    Return the list of class names the loaded model can detect.

    This is shown in the UI so the user understands what the model
    can and cannot recognise.
    """
    return list(model.names.values())

