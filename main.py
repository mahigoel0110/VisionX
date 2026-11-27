"""
main.py – VisionX AI Object Detection System
=============================================
Entry point for the application.

This file contains:
  - The main window (MainWindow) built with PySide6.
  - Background worker threads (VideoWorker, CameraWorker).
  - Detection Statistics Dashboard.
  - SQLite Detection History viewer (HistoryDialog).
  - Model & Confidence Comparison tool (ComparisonDialog).
  - CSV Report Export functionality.
  - All button handlers connecting UI to detector.py and database.py.
"""

import os
import sys
import time
from datetime import datetime
import cv2
import numpy as np

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QFileDialog, QHBoxLayout, QVBoxLayout, QTextEdit,
    QProgressBar, QMessageBox, QSizePolicy, QScrollArea,
    QFrame, QSlider, QDialog, QTableWidget, QTableWidgetItem,
    QHeaderView, QGroupBox,
)
from PySide6.QtGui import QImage, QPixmap, QFont, QColor, QPalette, QIcon
from PySide6.QtCore import Qt, QThread, Signal, QSize

import detector
import database

# ── Constants ─────────────────────────────────────────────────────────────────
APP_NAME   = "VisionX – AI Object Detection System"
COMPANY    = "Micro Integrated Semiconductor Systems Pvt. Ltd."

# Support both normal Python execution and PyInstaller frozen .exe
if getattr(sys, "frozen", False):
    BASE_DIR     = os.path.dirname(sys.executable)   # writable: outputs/, db
    RESOURCE_DIR = sys._MEIPASS                      # bundled read-only: assets/
else:
    BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
    RESOURCE_DIR = BASE_DIR

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOGO_PATH  = os.path.join(RESOURCE_DIR, "assets", "logo.png")

# Colours used in the dark theme
BG_DARK    = "#1E1E2E"   # main background
BG_PANEL   = "#2A2A3E"   # panel / card background
ACCENT     = "#4F8EF7"   # blue accent (buttons, borders)
TEXT_WHITE = "#E0E0F0"
TEXT_GRAY  = "#9090A0"
BTN_HOVER  = "#6AAEF7"


# ══════════════════════════════════════════════════════════════════════════════
# Background Workers (QThread)
# ══════════════════════════════════════════════════════════════════════════════
class VideoWorker(QThread):
    """
    QThread subclass that processes a video file frame by frame.

    Signals:
        frame_ready – emits (annotated_frame_ndarray) for each processed frame
        progress    – emits (int) percentage 0-100
        finished    – emits (counts_dict, output_path, avg_confidence_float) when done
        error       – emits (error_message_str) on failure
    """
    frame_ready = Signal(object)              # numpy BGR frame
    progress    = Signal(int)                 # percentage 0-100
    finished    = Signal(dict, str, float)    # counts, output_path, avg_confidence
    error       = Signal(str)                 # error message

    def __init__(self, model, video_path, conf=0.40):
        super().__init__()
        self.model      = model
        self.video_path = video_path
        self.conf       = float(conf)
        self._stop      = False

    def stop(self):
        """Ask the worker to stop after the current frame."""
        self._stop = True

    def run(self):
        """Main execution method."""
        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            self.error.emit(f"Cannot open video: {self.video_path}")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        base_name    = os.path.splitext(os.path.basename(self.video_path))[0]
        output_path  = os.path.join(OUTPUT_DIR, f"{base_name}_detected.mp4")
        fourcc       = cv2.VideoWriter_fourcc(*"mp4v")
        writer       = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        all_detections = []
        frame_index    = 0

        while True:
            if self._stop:
                break

            ret, frame = cap.read()
            if not ret:
                break

            try:
                annotated, dets = detector.detect_video_frame(self.model, frame, conf=self.conf)
            except Exception as exc:
                self.error.emit(f"Frame {frame_index} error: {exc}")
                break

            all_detections.extend(dets)
            writer.write(annotated)
            self.frame_ready.emit(annotated.copy())

            frame_index += 1
            if total_frames > 0:
                pct = int((frame_index / total_frames) * 100)
                self.progress.emit(pct)

        cap.release()
        writer.release()

        counts = detector.summarise_video_detections(all_detections)
        avg_conf = (
            sum(d["confidence"] for d in all_detections) / len(all_detections)
        ) if all_detections else 0.0

        self.finished.emit(counts, output_path, avg_conf)


class CameraWorker(QThread):
    """
    QThread that continuously captures frames from webcam, runs YOLO,
    and emits annotated frames, object counts, and average confidence.

    Signals:
        frame_ready – emits (annotated_frame, counts_dict, avg_confidence_float)
        error       – emits (error_message_str)
    """
    frame_ready = Signal(object, dict, float)
    error       = Signal(str)

    def __init__(self, model, camera_index=0, conf=0.40):
        super().__init__()
        self.model        = model
        self.camera_index = camera_index
        self.conf         = float(conf)
        self._stop        = False

    def set_confidence(self, conf):
        """Update confidence threshold on the fly."""
        self.conf = float(conf)

    def stop(self):
        """Signal the worker loop to stop."""
        self._stop = True

    def run(self):
        cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            self.error.emit(
                f"Cannot open camera (index {self.camera_index}).\n"
                "Please verify your webcam is connected and not in use by another app."
            )
            return

        while not self._stop:
            ret, frame = cap.read()
            if not ret:
                continue

            try:
                annotated, counts, avg_conf = detector.detect_camera_frame(
                    self.model, frame, conf=self.conf
                )
            except Exception as exc:
                print(f"[Camera] Frame skipped: {exc}")
                continue

            self.frame_ready.emit(annotated.copy(), counts, avg_conf)

        cap.release()


# ══════════════════════════════════════════════════════════════════════════════
# Helper Functions
# ══════════════════════════════════════════════════════════════════════════════
def ndarray_to_pixmap(frame):
    """Convert an OpenCV BGR numpy array to a QPixmap for display."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimage = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage)


def scale_pixmap(pixmap, label):
    """Scale a pixmap to fit inside a QLabel while keeping aspect ratio."""
    return pixmap.scaled(
        label.size(),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def build_summary_text(counts, file_name, file_type, avg_confidence=0.0, threshold=0.40):
    """
    Generate the Detection Statistics Dashboard text.
    Displays:
      - Total number of detected objects
      - Object-wise counts
      - Number of distinct object classes detected
      - Average confidence score
      - Current confidence threshold
    """
    total = sum(counts.values()) if counts else 0
    distinct_classes = len(counts) if counts else 0

    lines = [
        "════════════════════════════════════",
        "     DETECTION STATISTICS",
        "════════════════════════════════════",
        f"File Name   : {file_name}",
        f"Media Type  : {file_type}",
        f"Threshold   : {threshold:.2f}",
        "────────────────────────────────────",
        "── SUMMARY METRICS ──",
        f"Total Objects    : {total}",
        f"Distinct Classes : {distinct_classes}",
        f"Avg Confidence   : {avg_confidence:.1%} ({avg_confidence:.3f})",
        "────────────────────────────────────",
        "── OBJECT-WISE BREAKDOWN ──",
    ]

    if counts:
        for label, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            lines.append(f"  • {label.capitalize():<18} : {cnt:>3}")
    else:
        lines.append("  (No objects detected)")

    unknown = counts.get("unknown", 0) if counts else 0
    if unknown > 0:
        lines.append(f"  • {'Unknown':<18} : {unknown:>3}")

    lines.append("════════════════════════════════════")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Dialog: Detection History (SQLite Viewer & CSV Exporter)
# ══════════════════════════════════════════════════════════════════════════════
class HistoryDialog(QDialog):
    """
    Dialog to view, search, and export detection history stored in SQLite.
    Fulfills Requirement B & E.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("VisionX – Detection History & SQLite Records")
        self.setMinimumSize(980, 520)
        self.setStyleSheet(f"""
            QDialog {{ background-color: {BG_DARK}; color: {TEXT_WHITE}; }}
            QLabel {{ color: {TEXT_WHITE}; font-size: 13px; }}
            QTableWidget {{
                background-color: {BG_PANEL};
                color: {TEXT_WHITE};
                gridline-color: #3A3A5A;
                border: 1px solid #3A3A5A;
                border-radius: 6px;
                font-size: 12px;
            }}
            QHeaderView::section {{
                background-color: #34344A;
                color: {TEXT_WHITE};
                padding: 6px;
                font-weight: bold;
                border: 1px solid #3A3A5A;
            }}
            QPushButton {{
                background-color: {ACCENT};
                color: {TEXT_WHITE};
                border: none;
                border-radius: 6px;
                padding: 7px 16px;
                font-weight: bold;
            }}
            QPushButton:hover {{ background-color: {BTN_HOVER}; }}
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(14, 14, 14, 14)

        header = QLabel("📜 Saved Detection Sessions (Stored in SQLite Database)")
        header.setStyleSheet("font-size: 16px; font-weight: bold; color: #FFFFFF;")
        layout.addWidget(header)

        self.table = QTableWidget()
        self.table.setColumnCount(9)
        self.table.setHorizontalHeaderLabels([
            "ID", "Date & Time", "File Name", "Media Type",
            "Total Objects", "Object Counts", "Threshold", "Avg Conf", "Output Path"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.table)

        btn_row = QHBoxLayout()
        self.btn_refresh = QPushButton("🔄  Refresh")
        self.btn_export  = QPushButton("📥  Export History to CSV")
        self.btn_close   = QPushButton("Close")

        self.btn_refresh.clicked.connect(self.load_records)
        self.btn_export.clicked.connect(self.export_csv)
        self.btn_close.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_refresh)
        btn_row.addWidget(self.btn_export)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

        self.load_records()

    def load_records(self):
        """Fetch all rows from SQLite and display them."""
        try:
            records = database.fetch_all_records()
        except RuntimeError as exc:
            QMessageBox.critical(self, "Database Error", str(exc))
            return

        self.table.setRowCount(len(records))
        for row_idx, r in enumerate(records):
            keys = r.keys()
            threshold = r["confidence_threshold"] if "confidence_threshold" in keys else 0.40
            avg_conf  = r["avg_confidence"] if "avg_confidence" in keys else 0.00

            items = [
                str(r["id"]),
                str(r["detected_at"]),
                str(r["file_name"]),
                str(r["file_type"]),
                str(r["total_objects"]),
                str(r["object_counts"]),
                f"{threshold:.2f}" if isinstance(threshold, (int, float)) else str(threshold),
                f"{avg_conf:.1%}" if isinstance(avg_conf, (int, float)) else str(avg_conf),
                str(r["output_path"] or "—"),
            ]
            for col_idx, text in enumerate(items):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row_idx, col_idx, item)

    def export_csv(self):
        """Export all database records to a user-chosen CSV file."""
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        default_name = f"visionx_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        default_path = os.path.join(OUTPUT_DIR, default_name)

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Detection History as CSV",
            default_path,
            "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return

        try:
            count = database.export_records_to_csv(path)
            QMessageBox.information(
                self,
                "CSV Export Complete",
                f"Successfully exported {count} detection record(s) to:\n{path}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))


# ══════════════════════════════════════════════════════════════════════════════
# Dialog: Model & Threshold Comparison
# ══════════════════════════════════════════════════════════════════════════════
class ComparisonDialog(QDialog):
    """
    Comparison tool:
      - If only one model is available (YOLOv8n), compares detection results
        at two different confidence thresholds on the same test image.
      - Measures real inference time (ms) on CPU.
      - Explains why confidence score is NOT the same as model accuracy.
    Fulfills Requirement D.
    """
    def __init__(self, model, current_image_path=None, parent=None):
        super().__init__(parent)
        self.model = model
        self.image_path = current_image_path
        self.setWindowTitle("VisionX – Model & Detection Comparison")
        self.setMinimumSize(920, 640)
        self.setStyleSheet(f"""
            QDialog {{ background-color: {BG_DARK}; color: {TEXT_WHITE}; }}
            QLabel {{ color: {TEXT_WHITE}; font-size: 13px; }}
            QTextEdit {{
                background-color: {BG_PANEL};
                color: {TEXT_WHITE};
                border: 1px solid #3A3A5A;
                border-radius: 6px;
                font-family: 'Consolas', monospace;
                font-size: 12px;
                padding: 8px;
            }}
            QPushButton {{
                background-color: {ACCENT};
                color: {TEXT_WHITE};
                border: none;
                border-radius: 6px;
                padding: 7px 16px;
                font-weight: bold;
            }}
            QPushButton:hover {{ background-color: {BTN_HOVER}; }}
            QGroupBox {{
                color: {TEXT_WHITE};
                border: 1px solid #3A3A5A;
                border-radius: 6px;
                margin-top: 10px;
                font-weight: bold;
                padding: 10px;
            }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 10px; }}
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(14, 14, 14, 14)

        # Header title
        title = QLabel("⚖️  Detection Performance & Sensitivity Comparison")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #FFFFFF;")
        layout.addWidget(title)

        # Image selection row
        img_row = QHBoxLayout()
        self.lbl_img = QLabel(f"Test Image: {os.path.basename(self.image_path) if self.image_path else 'None selected'}")
        self.lbl_img.setStyleSheet("color: #B0B0C0;")
        btn_pick_img = QPushButton("📁 Select Image")
        btn_pick_img.clicked.connect(self._select_image)
        img_row.addWidget(self.lbl_img)
        img_row.addStretch()
        img_row.addWidget(btn_pick_img)
        layout.addLayout(img_row)

        # Controls row for Threshold A and Threshold B
        thresh_group = QGroupBox("Comparison Configuration (Confidence Thresholds)")
        thresh_layout = QHBoxLayout(thresh_group)

        self.slider_a = QSlider(Qt.Orientation.Horizontal)
        self.slider_a.setRange(5, 95)
        self.slider_a.setValue(25)  # 0.25 default (Permissive)
        self.lbl_val_a = QLabel("Config A (Permissive): 0.25")
        self.slider_a.valueChanged.connect(
            lambda v: self.lbl_val_a.setText(f"Config A (Permissive): {v/100:.2f}")
        )

        self.slider_b = QSlider(Qt.Orientation.Horizontal)
        self.slider_b.setRange(5, 95)
        self.slider_b.setValue(60)  # 0.60 default (Conservative)
        self.lbl_val_b = QLabel("Config B (Conservative): 0.60")
        self.slider_b.valueChanged.connect(
            lambda v: self.lbl_val_b.setText(f"Config B (Conservative): {v/100:.2f}")
        )

        col_a = QVBoxLayout()
        col_a.addWidget(self.lbl_val_a)
        col_a.addWidget(self.slider_a)

        col_b = QVBoxLayout()
        col_b.addWidget(self.lbl_val_b)
        col_b.addWidget(self.slider_b)

        self.btn_run_compare = QPushButton("▶  Run Comparison")
        self.btn_run_compare.clicked.connect(self._run_comparison)

        thresh_layout.addLayout(col_a)
        thresh_layout.addSpacing(20)
        thresh_layout.addLayout(col_b)
        thresh_layout.addSpacing(20)
        thresh_layout.addWidget(self.btn_run_compare)
        layout.addWidget(thresh_group)

        # Results display (two side-by-side text boxes)
        res_row = QHBoxLayout()
        self.res_a_text = QTextEdit()
        self.res_a_text.setReadOnly(True)
        self.res_a_text.setPlaceholderText("Results for Configuration A will appear here...")

        self.res_b_text = QTextEdit()
        self.res_b_text.setReadOnly(True)
        self.res_b_text.setPlaceholderText("Results for Configuration B will appear here...")

        res_row.addWidget(self.res_a_text)
        res_row.addWidget(self.res_b_text)
        layout.addLayout(res_row, stretch=1)

        # Mandatory Machine Learning Accuracy Disclaimer
        disclaimer = QLabel(
            "⚠️ Machine Learning Note on Model Confidence vs. Accuracy:\n"
            "• Confidence score is the model's internal probability estimate for a detected bounding box.\n"
            "• Higher confidence does NOT mean the model is objectively more accurate.\n"
            "• A lower threshold increases sensitivity (finds more objects), but can include false positives.\n"
            "• A higher threshold increases precision (filters uncertain boxes), but can cause false negatives.\n"
            "• Ground-truth accuracy can only be measured against human-verified labeled datasets (mAP/Precision/Recall)."
        )
        disclaimer.setStyleSheet(
            "background-color: #26263A; border-left: 3px solid #4F8EF7; "
            "color: #D0D0E0; font-size: 11px; padding: 6px; border-radius: 4px;"
        )
        layout.addWidget(disclaimer)

        # Bottom close button
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close, alignment=Qt.AlignmentFlag.AlignRight)

    def _select_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Test Image for Comparison",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp);;All Files (*)"
        )
        if path:
            self.image_path = path
            self.lbl_img.setText(f"Test Image: {os.path.basename(path)}")

    def _run_comparison(self):
        """Execute genuine inference at both thresholds and measure CPU timing."""
        if not self.image_path or not os.path.isfile(self.image_path):
            fallback = os.path.join(OUTPUT_DIR, "bus_test.jpg")
            if os.path.isfile(fallback):
                self.image_path = fallback
                self.lbl_img.setText(f"Test Image: {os.path.basename(fallback)} (Sample)")
            else:
                QMessageBox.warning(self, "No Image", "Please select a valid image file first.")
                return

        conf_a = self.slider_a.value() / 100.0
        conf_b = self.slider_b.value() / 100.0

        # Run Configuration A
        t0 = time.perf_counter()
        _, dets_a, counts_a = detector.detect_image(self.model, self.image_path, conf=conf_a)
        time_a_ms = (time.perf_counter() - t0) * 1000

        # Run Configuration B
        t0 = time.perf_counter()
        _, dets_b, counts_b = detector.detect_image(self.model, self.image_path, conf=conf_b)
        time_b_ms = (time.perf_counter() - t0) * 1000

        self.res_a_text.setText(self._format_card("Configuration A (Permissive)", conf_a, time_a_ms, dets_a, counts_a))
        self.res_b_text.setText(self._format_card("Configuration B (Conservative)", conf_b, time_b_ms, dets_b, counts_b))

    def _format_card(self, title, threshold, timing_ms, detections, counts):
        total = len(detections)
        avg_conf = (sum(d["confidence"] for d in detections) / total) if total > 0 else 0.0

        lines = [
            f"══ {title} ══",
            f"Model            : YOLOv8n (CPU Inference)",
            f"Confidence Cutoff: {threshold:.2f}",
            f"Inference Time   : {timing_ms:.1f} ms",
            f"Total Objects    : {total}",
            f"Distinct Classes : {len(counts)}",
            f"Avg Confidence   : {avg_conf:.1%} ({avg_conf:.3f})",
            "────────────────────────────────────────",
            "Class Breakdown:",
        ]
        if counts:
            for label, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                lines.append(f"  • {label.capitalize():<16} : {cnt}")
            lines.append("────────────────────────────────────────",)
            lines.append("Detected Instances (Label & Score):")
            for idx, d in enumerate(detections, start=1):
                lines.append(f"  [{idx:02d}] {d['label']:<15} conf={d['confidence']:.2f}")
        else:
            lines.append("  (No objects met this confidence threshold)")

        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Main Application Window
# ══════════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(1240, 780)

        # ── Application state ─────────────────────────────────────────────
        self.model                = None    # loaded YOLO model
        self.current_file         = None    # path of the uploaded file
        self.current_type         = None    # 'image', 'video', 'camera', 'camera_capture'
        self.last_counts          = {}      # detection counts from the latest run
        self.last_detections      = []      # raw detection objects from latest run
        self.last_avg_confidence  = 0.0     # average confidence score
        self.last_output          = ""      # path to the saved annotated output
        self.confidence_threshold = 0.40    # user-adjustable threshold (Default 0.40)
        self.video_worker         = None    # background QThread for video
        self.camera_worker        = None    # background QThread for live camera
        self.last_raw_frame       = None    # stores the latest raw camera frame

        # ── UI setup ──────────────────────────────────────────────────────
        self._apply_dark_theme()
        self._build_ui()

        # ── Initialise database ───────────────────────────────────────────
        try:
            database.init_db()
        except RuntimeError as exc:
            QMessageBox.warning(self, "Database Warning", str(exc))

        # ── Load model asynchronously so window opens immediately ─────────
        from PySide6.QtCore import QTimer
        QTimer.singleShot(100, self._load_model)

    # ── Theme ─────────────────────────────────────────────────────────────────
    def _apply_dark_theme(self):
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window,          QColor(BG_DARK))
        palette.setColor(QPalette.ColorRole.WindowText,      QColor(TEXT_WHITE))
        palette.setColor(QPalette.ColorRole.Base,            QColor(BG_PANEL))
        palette.setColor(QPalette.ColorRole.AlternateBase,   QColor(BG_DARK))
        palette.setColor(QPalette.ColorRole.Text,            QColor(TEXT_WHITE))
        palette.setColor(QPalette.ColorRole.Button,          QColor(ACCENT))
        palette.setColor(QPalette.ColorRole.ButtonText,      QColor(TEXT_WHITE))
        palette.setColor(QPalette.ColorRole.Highlight,       QColor(ACCENT))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor(TEXT_WHITE))
        self.setPalette(palette)
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background-color: {BG_DARK};
                color: {TEXT_WHITE};
                font-family: 'Segoe UI', Arial, sans-serif;
                font-size: 13px;
            }}
            QPushButton {{
                background-color: {ACCENT};
                color: {TEXT_WHITE};
                border: none;
                border-radius: 6px;
                padding: 7px 15px;
                font-size: 12px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {BTN_HOVER};
            }}
            QPushButton:disabled {{
                background-color: #34344A;
                color: {TEXT_GRAY};
            }}
            QLabel#header_title {{
                font-size: 20px;
                font-weight: bold;
                color: {TEXT_WHITE};
            }}
            QLabel#header_company {{
                font-size: 11px;
                color: {TEXT_GRAY};
            }}
            QLabel#panel_title {{
                font-size: 12px;
                font-weight: bold;
                color: {TEXT_GRAY};
                padding: 4px 0;
            }}
            QLabel#preview_label {{
                background-color: {BG_PANEL};
                border: 1px solid #3A3A5A;
                border-radius: 6px;
                color: {TEXT_GRAY};
            }}
            QTextEdit {{
                background-color: {BG_PANEL};
                color: {TEXT_WHITE};
                border: 1px solid #3A3A5A;
                border-radius: 6px;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 12px;
                padding: 8px;
            }}
            QProgressBar {{
                background-color: {BG_PANEL};
                border: 1px solid #3A3A5A;
                border-radius: 4px;
                height: 14px;
                text-align: center;
            }}
            QProgressBar::chunk {{
                background-color: {ACCENT};
                border-radius: 4px;
            }}
            QFrame#divider {{
                background-color: #3A3A5A;
                max-height: 1px;
            }}
            QSlider::groove:horizontal {{
                border: 1px solid #3A3A5A;
                height: 6px;
                background: {BG_PANEL};
                border-radius: 3px;
            }}
            QSlider::sub-page:horizontal {{
                background: {ACCENT};
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: #FFFFFF;
                border: 1px solid {ACCENT};
                width: 14px;
                margin-top: -5px;
                margin-bottom: -5px;
                border-radius: 7px;
            }}
        """)

    # ── UI construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(10)
        root_layout.setContentsMargins(16, 12, 16, 12)

        root_layout.addWidget(self._build_header())

        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFrameShape(QFrame.Shape.HLine)
        root_layout.addWidget(divider)

        root_layout.addLayout(self._build_control_area())

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        root_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Ready. Upload an image or video, or start camera to begin.")
        self.status_label.setStyleSheet(f"color: {TEXT_GRAY}; font-size: 12px;")
        root_layout.addWidget(self.status_label)

        root_layout.addLayout(self._build_preview_area(), stretch=1)

    def _build_header(self):
        header = QWidget()
        layout = QHBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        self.logo_label = QLabel()
        if os.path.isfile(LOGO_PATH):
            pix = QPixmap(LOGO_PATH).scaled(
                60, 60,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.logo_label.setPixmap(pix)
        else:
            self.logo_label.setText("MISS")
            self.logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.logo_label.setFixedSize(60, 60)
            self.logo_label.setStyleSheet(
                f"background-color: {ACCENT}; color: white; "
                "font-weight: bold; font-size: 11px; border-radius: 6px;"
            )
        layout.addWidget(self.logo_label)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        app_title = QLabel(APP_NAME)
        app_title.setObjectName("header_title")
        company_lbl = QLabel(COMPANY)
        company_lbl.setObjectName("header_company")
        title_col.addWidget(app_title)
        title_col.addWidget(company_lbl)
        layout.addLayout(title_col)
        layout.addStretch()

        self.model_status = QLabel("⏳ Loading YOLO model…")
        self.model_status.setStyleSheet(f"color: {TEXT_GRAY}; font-size: 12px;")
        layout.addWidget(self.model_status)

        return header

    def _build_control_area(self):
        control_layout = QVBoxLayout()
        control_layout.setSpacing(8)

        # Row 1: Media buttons
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self.btn_upload_image = QPushButton("📁  Upload Image")
        self.btn_upload_video = QPushButton("🎬  Upload Video")
        self.btn_start_camera = QPushButton("📷  Start Camera")
        self.btn_stop_camera  = QPushButton("⏹  Stop Camera")
        self.btn_capture      = QPushButton("🖼  Capture Image")

        self.btn_stop_camera.setEnabled(False)
        self.btn_capture.setEnabled(False)

        self.btn_upload_image.clicked.connect(self.on_upload_image)
        self.btn_upload_video.clicked.connect(self.on_upload_video)
        self.btn_start_camera.clicked.connect(self.on_start_camera)
        self.btn_stop_camera.clicked.connect(self.on_stop_camera)
        self.btn_capture.clicked.connect(self.on_capture_image)

        for btn in (self.btn_upload_image, self.btn_upload_video,
                    self.btn_start_camera, self.btn_stop_camera, self.btn_capture):
            row1.addWidget(btn)

        row1.addStretch()
        control_layout.addLayout(row1)

        # Row 2: Analysis, History, Comparison, Export, and Slider
        row2 = QHBoxLayout()
        row2.setSpacing(8)

        self.btn_detect  = QPushButton("🔍  Detect")
        self.btn_output  = QPushButton("📊  Output")
        self.btn_send    = QPushButton("💾  Send to Server")
        self.btn_history = QPushButton("📜  History")
        self.btn_compare = QPushButton("⚖️  Model Comparison")
        self.btn_export  = QPushButton("📤  Export CSV")

        self.btn_detect.setEnabled(False)
        self.btn_output.setEnabled(False)
        self.btn_send.setEnabled(False)

        self.btn_detect.clicked.connect(self.on_detect)
        self.btn_output.clicked.connect(self.on_output)
        self.btn_send.clicked.connect(self.on_send_to_server)
        self.btn_history.clicked.connect(self.on_history)
        self.btn_compare.clicked.connect(self.on_model_comparison)
        self.btn_export.clicked.connect(self.on_export_csv)

        for btn in (self.btn_detect, self.btn_output, self.btn_send,
                    self.btn_history, self.btn_compare, self.btn_export):
            row2.addWidget(btn)

        row2.addSpacing(15)

        self.lbl_threshold_title = QLabel("Confidence:")
        self.lbl_threshold_title.setStyleSheet("font-weight: bold; color: #E0E0F0;")
        row2.addWidget(self.lbl_threshold_title)

        self.slider_confidence = QSlider(Qt.Orientation.Horizontal)
        self.slider_confidence.setRange(5, 95)
        self.slider_confidence.setValue(40)
        self.slider_confidence.setFixedWidth(120)
        self.slider_confidence.setToolTip("Adjust confidence threshold (0.05 to 0.95). Default: 0.40")
        self.slider_confidence.valueChanged.connect(self._on_confidence_slider_changed)
        row2.addWidget(self.slider_confidence)

        self.lbl_threshold_val = QLabel("0.40")
        self.lbl_threshold_val.setStyleSheet("color: #4F8EF7; font-weight: bold; min-width: 32px;")
        row2.addWidget(self.lbl_threshold_val)

        row2.addStretch()
        control_layout.addLayout(row2)

        return control_layout

    def _build_preview_area(self):
        row = QHBoxLayout()
        row.setSpacing(12)

        def make_panel(title, widget):
            col = QVBoxLayout()
            lbl = QLabel(title)
            lbl.setObjectName("panel_title")
            col.addWidget(lbl)
            col.addWidget(widget, stretch=1)
            container = QWidget()
            container.setLayout(col)
            return container

        self.original_label = QLabel("Original preview will appear here")
        self.original_label.setObjectName("preview_label")
        self.original_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.original_label.setMinimumSize(300, 300)

        self.result_label = QLabel("Detection result will appear here")
        self.result_label.setObjectName("preview_label")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.result_label.setMinimumSize(300, 300)

        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setPlaceholderText("Detection statistics dashboard will appear here after detection.")
        self.summary_text.setFixedWidth(290)

        row.addWidget(make_panel("Original", self.original_label), stretch=2)
        row.addWidget(make_panel("Detection Result", self.result_label), stretch=2)
        row.addWidget(make_panel("Statistics Dashboard", self.summary_text), stretch=0)

        return row

    # ── Confidence Slider Handler ─────────────────────────────────────────────
    def _on_confidence_slider_changed(self, value):
        self.confidence_threshold = value / 100.0
        self.lbl_threshold_val.setText(f"{self.confidence_threshold:.2f}")

        if self.camera_worker and self.camera_worker.isRunning():
            self.camera_worker.set_confidence(self.confidence_threshold)

        self._set_status(f"Confidence threshold set to {self.confidence_threshold:.2f}")

    # ── Model loading ─────────────────────────────────────────────────────────
    def _load_model(self):
        try:
            self.model = detector.load_model()
            self.model_status.setText("✅ Model ready (YOLOv8n)")
            self.model_status.setStyleSheet("color: #4CAF50; font-size: 12px;")
        except RuntimeError as exc:
            self.model_status.setText("❌ Model failed")
            self.model_status.setStyleSheet("color: #F44336; font-size: 12px;")
            QMessageBox.critical(self, "Model Error", str(exc))

    # ── Media Upload Handlers ─────────────────────────────────────────────────
    def on_upload_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.tiff *.webp);;All Files (*)",
        )
        if not path:
            return

        frame = cv2.imread(path)
        if frame is None:
            QMessageBox.warning(self, "Invalid Image",
                                "Could not read the selected image file. Please choose a valid image.")
            return

        self.current_file        = path
        self.current_type        = "image"
        self.last_counts         = {}
        self.last_detections     = []
        self.last_avg_confidence = 0.0
        self.last_output         = ""

        self._show_in_label(frame, self.original_label)
        self.result_label.clear()
        self.result_label.setText("Click Detect to run object detection.")
        self.summary_text.clear()

        self.btn_detect.setEnabled(True)
        self.btn_output.setEnabled(False)
        self.btn_send.setEnabled(False)
        self._set_status(f"Image loaded: {os.path.basename(path)}")

    def on_upload_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv *.wmv);;All Files (*)",
        )
        if not path:
            return

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.warning(self, "Invalid Video",
                                "Cannot open the selected video file. Please try a different file.")
            return

        ret, first_frame = cap.read()
        cap.release()

        if not ret or first_frame is None:
            QMessageBox.warning(self, "Empty Video", "The video file appears to be empty or corrupt.")
            return

        self.current_file        = path
        self.current_type        = "video"
        self.last_counts         = {}
        self.last_detections     = []
        self.last_avg_confidence = 0.0
        self.last_output         = ""

        self._show_in_label(first_frame, self.original_label)
        self.result_label.clear()
        self.result_label.setText("Click Detect to process the video.")
        self.summary_text.clear()

        self.btn_detect.setEnabled(True)
        self.btn_output.setEnabled(False)
        self.btn_send.setEnabled(False)
        self._set_status(f"Video loaded: {os.path.basename(path)}")

    # ── Detection Execution ───────────────────────────────────────────────────
    def on_detect(self):
        if not self.current_file:
            QMessageBox.information(self, "No File", "Please upload a file first.")
            return
        if self.model is None:
            QMessageBox.critical(self, "No Model", "YOLO model is not loaded yet. Please wait.")
            return

        if self.current_type == "image":
            self._detect_image()
        else:
            self._detect_video()

    def _detect_image(self):
        self._set_status(f"Running detection (threshold={self.confidence_threshold:.2f})…")
        self.btn_detect.setEnabled(False)

        try:
            annotated, detections, counts = detector.detect_image(
                self.model, self.current_file, conf=self.confidence_threshold
            )
        except (ValueError, RuntimeError) as exc:
            QMessageBox.critical(self, "Detection Error", str(exc))
            self.btn_detect.setEnabled(True)
            self._set_status("Detection failed.")
            return

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        base = os.path.splitext(os.path.basename(self.current_file))[0]
        out_path = os.path.join(OUTPUT_DIR, f"{base}_detected.jpg")
        cv2.imwrite(out_path, annotated)

        total = len(detections)
        avg_conf = (sum(d["confidence"] for d in detections) / total) if total > 0 else 0.0

        self.last_counts         = counts
        self.last_detections     = detections
        self.last_avg_confidence = avg_conf
        self.last_output         = out_path

        self._show_in_label(annotated, self.result_label)

        file_name = os.path.basename(self.current_file)
        summary = build_summary_text(
            counts, file_name, "Image",
            avg_confidence=avg_conf, threshold=self.confidence_threshold
        )
        self.summary_text.setText(summary)

        self.btn_detect.setEnabled(True)
        self.btn_output.setEnabled(True)
        self.btn_send.setEnabled(True)
        self._set_status(f"Detection complete. {total} object(s) detected. Output saved.")

    def _detect_video(self):
        if self.video_worker and self.video_worker.isRunning():
            self.video_worker.stop()
            self.video_worker.wait()

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self._set_status(f"Processing video with tracking (threshold={self.confidence_threshold:.2f})…")
        self.btn_detect.setEnabled(False)
        self.btn_upload_image.setEnabled(False)
        self.btn_upload_video.setEnabled(False)

        self.video_worker = VideoWorker(self.model, self.current_file, conf=self.confidence_threshold)
        self.video_worker.frame_ready.connect(self._on_video_frame)
        self.video_worker.progress.connect(self.progress_bar.setValue)
        self.video_worker.finished.connect(self._on_video_finished)
        self.video_worker.error.connect(self._on_video_error)
        self.video_worker.start()

    def _on_video_frame(self, frame):
        self._show_in_label(frame, self.result_label)

    def _on_video_finished(self, counts, output_path, avg_conf):
        self.last_counts         = counts
        self.last_avg_confidence = avg_conf
        self.last_output         = output_path

        file_name = os.path.basename(self.current_file)
        summary = build_summary_text(
            counts, file_name, "Video",
            avg_confidence=avg_conf, threshold=self.confidence_threshold
        )
        self.summary_text.setText(summary)

        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)
        self.btn_detect.setEnabled(True)
        self.btn_upload_image.setEnabled(True)
        self.btn_upload_video.setEnabled(True)
        self.btn_output.setEnabled(True)
        self.btn_send.setEnabled(True)
        self._set_status(f"Video detection complete. Saved to: {output_path}")

    def _on_video_error(self, message):
        self.progress_bar.setVisible(False)
        self.btn_detect.setEnabled(True)
        self.btn_upload_image.setEnabled(True)
        self.btn_upload_video.setEnabled(True)
        QMessageBox.critical(self, "Video Error", message)
        self._set_status("Video detection failed.")

    # ── Camera Handlers ───────────────────────────────────────────────────────
    def on_start_camera(self):
        if self.model is None:
            QMessageBox.critical(self, "No Model", "YOLO model is not loaded yet. Please wait.")
            return

        if self.camera_worker and self.camera_worker.isRunning():
            return

        self.current_file        = None
        self.current_type        = "camera"
        self.last_counts         = {}
        self.last_detections     = []
        self.last_avg_confidence = 0.0
        self.last_output         = ""
        self.last_raw_frame      = None

        self.original_label.clear()
        self.original_label.setText("📷  Live Camera Feed")
        self.result_label.clear()
        self.result_label.setText("Waiting for first detected frame…")
        self.summary_text.clear()

        self.btn_start_camera.setEnabled(False)
        self.btn_stop_camera.setEnabled(True)
        self.btn_capture.setEnabled(True)
        self.btn_upload_image.setEnabled(False)
        self.btn_upload_video.setEnabled(False)
        self.btn_detect.setEnabled(False)

        self.camera_worker = CameraWorker(self.model, camera_index=0, conf=self.confidence_threshold)
        self.camera_worker.frame_ready.connect(self._on_camera_frame)
        self.camera_worker.error.connect(self._on_camera_error)
        self.camera_worker.start()

        self._set_status(f"📷 Camera started. Live YOLO running (threshold={self.confidence_threshold:.2f})…")

    def on_stop_camera(self):
        if self.camera_worker and self.camera_worker.isRunning():
            self.camera_worker.stop()
            self.camera_worker.wait(3000)

        self.btn_start_camera.setEnabled(True)
        self.btn_stop_camera.setEnabled(False)
        self.btn_capture.setEnabled(False)
        self.btn_upload_image.setEnabled(True)
        self.btn_upload_video.setEnabled(True)

        if self.last_counts:
            self.btn_output.setEnabled(True)
            self.btn_send.setEnabled(True)

        self._set_status("Camera stopped. Last detection result preserved.")

    def on_capture_image(self):
        if self.last_raw_frame is None:
            QMessageBox.information(self, "No Frame", "Camera has not captured a frame yet.")
            return

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        capture_path = os.path.join(OUTPUT_DIR, f"capture_{timestamp}.jpg")
        cv2.imwrite(capture_path, self.last_raw_frame)

        self._show_in_label(self.last_raw_frame, self.original_label)
        self._set_status("Running detection on captured frame…")

        try:
            annotated, detections, counts = detector.detect_image(
                self.model, capture_path, conf=self.confidence_threshold
            )
        except (ValueError, RuntimeError) as exc:
            QMessageBox.critical(self, "Detection Error", str(exc))
            self._set_status("Capture detection failed.")
            return

        out_path = os.path.join(OUTPUT_DIR, f"capture_{timestamp}_detected.jpg")
        cv2.imwrite(out_path, annotated)

        total = len(detections)
        avg_conf = (sum(d["confidence"] for d in detections) / total) if total > 0 else 0.0

        self.current_file        = capture_path
        self.current_type        = "camera_capture"
        self.last_counts         = counts
        self.last_detections     = detections
        self.last_avg_confidence = avg_conf
        self.last_output         = out_path

        self._show_in_label(annotated, self.result_label)

        file_name = os.path.basename(capture_path)
        summary = build_summary_text(
            counts, file_name, "Camera Capture",
            avg_confidence=avg_conf, threshold=self.confidence_threshold
        )
        self.summary_text.setText(summary)

        self.btn_output.setEnabled(True)
        self.btn_send.setEnabled(True)
        self._set_status(f"Capture detected {total} object(s). Saved to {out_path}")

    def _on_camera_frame(self, annotated_frame, counts, avg_conf):
        self.last_raw_frame = annotated_frame
        self.last_counts = counts
        self.last_avg_confidence = avg_conf

        self._show_in_label(annotated_frame, self.result_label)

        summary = build_summary_text(
            counts, "Live Webcam Feed", "Camera",
            avg_confidence=avg_conf, threshold=self.confidence_threshold
        )
        self.summary_text.setText(summary)

    def _on_camera_error(self, message):
        self.btn_start_camera.setEnabled(True)
        self.btn_stop_camera.setEnabled(False)
        self.btn_capture.setEnabled(False)
        self.btn_upload_image.setEnabled(True)
        self.btn_upload_video.setEnabled(True)
        QMessageBox.critical(self, "Camera Error", message)
        self._set_status("Camera failed to open.")

    # ── Output Details Dialog ─────────────────────────────────────────────────
    def on_output(self):
        if not self.last_counts and not self.last_detections:
            QMessageBox.information(self, "No Results", "Run detection first to view detailed output.")
            return

        file_name = os.path.basename(self.current_file) if self.current_file else "—"
        total_objects = sum(self.last_counts.values()) if self.last_counts else 0

        lines = [
            "=== VisionX Detailed Detection Report ===",
            "",
            f"File Name           : {file_name}",
            f"Media Type          : {self.current_type.capitalize() if self.current_type else '—'}",
            f"Confidence Cutoff   : {self.confidence_threshold:.2f}",
            f"Average Confidence  : {self.last_avg_confidence:.1%} ({self.last_avg_confidence:.3f})",
            f"Distinct Classes    : {len(self.last_counts)}",
            f"Total Objects       : {total_objects}",
            f"Output File Path    : {self.last_output or 'Not saved'}",
            "",
            "─── Object Counts ───",
        ]

        if self.last_counts:
            for label, cnt in sorted(self.last_counts.items(), key=lambda x: -x[1]):
                lines.append(f"  • {label.capitalize():<20} : {cnt:>4}")
        else:
            lines.append("  No objects detected above threshold.")

        lines += [
            "",
            "─── Notes & Methodology ───",
            "• Video counts reflect unique persistent objects deduplicated via ByteTrack IDs.",
            "• Image counts represent bounding-box detections in the single frame.",
            "• Pretrained YOLOv8n recognizes the 80 standard COCO classes.",
            "• Detections with confidence below the cutoff are discarded to minimize false positives.",
        ]

        dialog = QMessageBox(self)
        dialog.setWindowTitle("Detection Output")
        dialog.setText("\n".join(lines))
        dialog.setIcon(QMessageBox.Icon.Information)
        dialog.setStyleSheet(f"""
            QLabel {{ color: {TEXT_WHITE}; font-family: Consolas, monospace;
                      font-size: 13px; min-width: 520px; }}
            QMessageBox {{ background-color: {BG_PANEL}; }}
            QPushButton {{ background-color: {ACCENT}; color: white;
                           padding: 6px 16px; border-radius: 4px; }}
        """)
        dialog.exec()

    # ── SQLite Database Save (Send to Server) ─────────────────────────────────
    def on_send_to_server(self):
        if not self.last_counts and not self.current_file:
            QMessageBox.information(self, "Nothing to Save", "Run detection first before saving.")
            return

        file_name = os.path.basename(self.current_file) if self.current_file else "live_camera_capture"
        file_type = self.current_type or "unknown"

        try:
            session_id = database.save_detection(
                file_name=file_name,
                file_type=file_type,
                counts=self.last_counts,
                output_path=self.last_output,
                confidence_threshold=self.confidence_threshold,
                avg_confidence=self.last_avg_confidence,
            )
            QMessageBox.information(
                self,
                "Saved Successfully",
                f"Detection results saved to local database (visionx_results.db).\n\n"
                f"Session ID : {session_id}\n"
                f"File       : {file_name}\n"
                f"Threshold  : {self.confidence_threshold:.2f}\n"
                f"Avg Conf   : {self.last_avg_confidence:.1%}\n"
                f"Objects    : {sum(self.last_counts.values())}",
            )
            self._set_status(f"Results saved. Session ID: {session_id}")
        except RuntimeError as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))
            self._set_status("Database save failed.")

    # ── Detection History (Requirement B) ─────────────────────────────────────
    def on_history(self):
        """Open the Detection History dialog to view previous database records."""
        dialog = HistoryDialog(self)
        dialog.exec()

    # ── Model & Threshold Comparison (Requirement D) ──────────────────────────
    def on_model_comparison(self):
        """Open the Model & Confidence Comparison tool."""
        test_img = self.current_file if (self.current_type in ("image", "camera_capture") and self.current_file) else None
        dialog = ComparisonDialog(self.model, current_image_path=test_img, parent=self)
        dialog.exec()

    # ── CSV Export (Requirement E) ────────────────────────────────────────────
    def on_export_csv(self):
        """Export detection records and history to a CSV file."""
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        default_name = f"visionx_detection_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        default_path = os.path.join(OUTPUT_DIR, default_name)

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Detection Report to CSV",
            default_path,
            "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return

        try:
            count = database.export_records_to_csv(path)
            QMessageBox.information(
                self,
                "Export Complete",
                f"Successfully exported {count} record(s) from history to CSV:\n\n{path}\n\n"
                f"Columns included:\n"
                f"• File name, Detection date & time, Object names\n"
                f"• Object-wise counts, Total objects, Threshold, Avg confidence"
            )
            self._set_status(f"Exported {count} record(s) to CSV.")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Failed to export CSV: {exc}")

    # ── Utility helpers ───────────────────────────────────────────────────────
    def _show_in_label(self, frame, label):
        pixmap = ndarray_to_pixmap(frame)
        label.setPixmap(scale_pixmap(pixmap, label))

    def _set_status(self, message):
        self.status_label.setText(message)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        for lbl in (self.original_label, self.result_label):
            if lbl.pixmap() and not lbl.pixmap().isNull():
                lbl.setPixmap(scale_pixmap(lbl.pixmap(), lbl))

    def closeEvent(self, event):
        if self.video_worker and self.video_worker.isRunning():
            self.video_worker.stop()
            self.video_worker.wait(3000)
        if self.camera_worker and self.camera_worker.isRunning():
            self.camera_worker.stop()
            self.camera_worker.wait(3000)
        event.accept()


# ══════════════════════════════════════════════════════════════════════════════
# Entry Point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("VisionX")
    app.setOrganizationName("MISS Pvt. Ltd.")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
