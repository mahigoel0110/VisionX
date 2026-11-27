-- schema.sql
-- VisionX – AI Object Detection System
-- SQLite Database Schema
-- =====================================================================
-- This file documents the full database structure.
-- The table is created automatically by database.py at startup.
-- You can also run this file manually against the SQLite database using:
--     sqlite3 visionx_results.db < schema.sql
-- =====================================================================

CREATE TABLE IF NOT EXISTS detection_results (

    -- Auto-incrementing primary key
    id              INTEGER  PRIMARY KEY AUTOINCREMENT,

    -- Unique UUID generated for every detection session
    -- UNIQUE constraint prevents accidental duplicate rows
    session_id      TEXT     NOT NULL UNIQUE,

    -- Original uploaded file name (e.g. street.jpg, traffic.mp4)
    file_name       TEXT     NOT NULL,

    -- 'image' or 'video'
    file_type       TEXT     NOT NULL,

    -- ISO-8601 timestamp of when detection was run (YYYY-MM-DD HH:MM:SS)
    detected_at     TEXT     NOT NULL,

    -- Comma-separated list of distinct detected class names
    -- e.g. "person, car, bottle"
    object_names    TEXT     NOT NULL,

    -- Comma-separated label:count pairs
    -- e.g. "person:3, car:1, bottle:8"
    object_counts   TEXT     NOT NULL,

    -- Sum of all detected object counts
    total_objects   INTEGER  NOT NULL,

    -- Count of detections with the 'unknown' label (default 0)
    unknown_objects INTEGER  NOT NULL DEFAULT 0,

    -- Absolute path to the saved annotated output image or video
    -- Empty string if no output file was saved
    output_path          TEXT,

    -- Confidence threshold used during inference (e.g. 0.40)
    confidence_threshold REAL DEFAULT 0.40,

    -- Average confidence score across all detected objects (0.0 to 1.0)
    avg_confidence       REAL DEFAULT 0.00
);

-- =====================================================================
-- Notes on unknown_objects:
-- A standard pretrained YOLOv8 model recognises 80 COCO classes.
-- Objects outside those classes are NOT automatically labelled unknown.
-- The unknown count reflects only detections where the model explicitly
-- assigns a class named 'unknown' (e.g. from a custom-trained model).
-- Low-confidence detections below the threshold are simply discarded.
-- =====================================================================

