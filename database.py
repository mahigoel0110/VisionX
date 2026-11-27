"""
database.py – SQLite Database Operations
==========================================
This module creates and manages the local SQLite database used to store
object detection results.

The database is created automatically when the application starts.
All queries use parameterized statements (? placeholders) to prevent
SQL injection and avoid quoting errors.
"""

import os
import csv
import sqlite3
import uuid
from datetime import datetime

# Database file location – stored inside the project folder
DB_PATH = os.path.join(os.path.dirname(__file__), "visionx_results.db")


def get_connection():
    """
    Open and return a connection to the SQLite database.
    Raises RuntimeError if the connection cannot be established.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row  # lets us access columns by name
        return conn
    except sqlite3.Error as exc:
        raise RuntimeError(f"Cannot connect to database: {exc}") from exc


def init_db():
    """
    Create the detection_results table if it does not already exist.
    Called once when the application starts up.

    Ensures confidence_threshold and avg_confidence columns exist,
    migrating older database files if necessary.
    """
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS detection_results (
        id                   INTEGER  PRIMARY KEY AUTOINCREMENT,
        session_id           TEXT     NOT NULL UNIQUE,
        file_name            TEXT     NOT NULL,
        file_type            TEXT     NOT NULL,
        detected_at          TEXT     NOT NULL,
        object_names         TEXT     NOT NULL,
        object_counts        TEXT     NOT NULL,
        total_objects        INTEGER  NOT NULL,
        unknown_objects      INTEGER  NOT NULL DEFAULT 0,
        output_path          TEXT,
        confidence_threshold REAL     DEFAULT 0.40,
        avg_confidence       REAL     DEFAULT 0.00
    );
    """
    conn = get_connection()
    try:
        conn.execute(create_table_sql)

        # Check existing columns to add new ones if updating from older schema
        cur = conn.execute("PRAGMA table_info(detection_results)")
        cols = [r[1] for r in cur.fetchall()]
        if "confidence_threshold" not in cols:
            conn.execute("ALTER TABLE detection_results ADD COLUMN confidence_threshold REAL DEFAULT 0.40")
        if "avg_confidence" not in cols:
            conn.execute("ALTER TABLE detection_results ADD COLUMN avg_confidence REAL DEFAULT 0.00")

        conn.commit()
        print("[Database] Table ready.")
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to initialise database: {exc}") from exc
    finally:
        conn.close()


def save_detection(file_name, file_type, counts, output_path="", confidence_threshold=0.40, avg_confidence=0.0):
    """
    Save one detection session to the database.

    Parameters
    ----------
    file_name            : original file name (str)
    file_type            : 'image', 'video', or 'camera'
    counts               : dict mapping label → count  (e.g. {'person': 3, 'car': 1})
    output_path          : path to the saved annotated output file (str, may be empty)
    confidence_threshold : float threshold used during detection (e.g. 0.40)
    avg_confidence       : average confidence score across detections (float 0.0 - 1.0)

    Returns
    -------
    session_id  : the UUID assigned to this record (str)

    Raises
    ------
    RuntimeError if the insert fails (e.g. duplicate session_id, disk full)
    """
    # Generate a unique ID for this detection session
    session_id = str(uuid.uuid4())

    # Current timestamp in ISO-8601 format
    detected_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Comma-separated list of detected object names
    object_names = ", ".join(counts.keys()) if counts else "none"

    # Human-readable string of counts, e.g. "person:3, car:1"
    object_counts_str = ", ".join(
        f"{label}:{cnt}" for label, cnt in counts.items()
    ) if counts else "none"

    # Total number of detections across all classes
    total_objects = sum(counts.values())

    # Unknown objects: count detections labelled "unknown"
    unknown_objects = counts.get("unknown", 0)

    insert_sql = """
    INSERT INTO detection_results
        (session_id, file_name, file_type, detected_at,
         object_names, object_counts, total_objects, unknown_objects, output_path,
         confidence_threshold, avg_confidence)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    conn = get_connection()
    try:
        conn.execute(insert_sql, (
            session_id,
            file_name,
            file_type,
            detected_at,
            object_names,
            object_counts_str,
            total_objects,
            unknown_objects,
            output_path,
            round(float(confidence_threshold), 2),
            round(float(avg_confidence), 3),
        ))
        conn.commit()
        print(f"[Database] Saved session {session_id}")
        return session_id
    except sqlite3.IntegrityError as exc:
        raise RuntimeError(f"Duplicate record error: {exc}") from exc
    except sqlite3.Error as exc:
        raise RuntimeError(f"Database save failed: {exc}") from exc
    finally:
        conn.close()


def fetch_all_records():
    """
    Retrieve all saved detection records from the database.
    Returns a list of sqlite3.Row objects (accessible as dicts).
    """
    conn = get_connection()
    try:
        cursor = conn.execute(
            "SELECT * FROM detection_results ORDER BY id DESC"
        )
        return cursor.fetchall()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to read database: {exc}") from exc
    finally:
        conn.close()


def export_records_to_csv(csv_path):
    """
    Export all detection records from the database into a CSV file.

    Parameters
    ----------
    csv_path : full destination file path for the .csv file

    Returns
    -------
    int : number of records exported
    """
    records = fetch_all_records()

    headers = [
        "Record ID",
        "Session ID",
        "File Name",
        "File Type",
        "Detection Date and Time",
        "Object Names",
        "Object-Wise Counts",
        "Total Detected Objects",
        "Unknown Objects",
        "Confidence Threshold",
        "Average Confidence",
        "Output File Path",
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in records:
            keys = r.keys()
            threshold = r["confidence_threshold"] if "confidence_threshold" in keys else 0.40
            avg_conf = r["avg_confidence"] if "avg_confidence" in keys else 0.00
            writer.writerow([
                r["id"],
                r["session_id"],
                r["file_name"],
                r["file_type"],
                r["detected_at"],
                r["object_names"],
                r["object_counts"],
                r["total_objects"],
                r["unknown_objects"],
                f"{threshold:.2f}" if isinstance(threshold, (int, float)) else str(threshold),
                f"{avg_conf:.3f}" if isinstance(avg_conf, (int, float)) else str(avg_conf),
                r["output_path"] or "",
            ])

    return len(records)


