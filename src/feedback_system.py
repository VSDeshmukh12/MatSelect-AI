"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec ("Feedback components").
 Not recovered from the original project files.
=============================================================================

Lightweight, file-backed feedback log. Records a user's accept/reject
rating on a specific material recommendation so closed_loop.py can later
propose (never silently auto-apply) a weight adjustment.

Storage: append-only CSV at outputs/feedback_log.csv. No external database
is used; this is a prototype mechanism appropriate for a local/desktop
demo, not a production feedback pipeline.
"""
import os
import csv
from datetime import datetime, timezone

# UPGRADE: anchored to the project root (independent of the launch directory).
FEEDBACK_LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "outputs", "feedback_log.csv")
FIELDNAMES = ["timestamp_utc", "application_profile", "material_name",
              "rank", "rating", "comment"]


def record_feedback(application_profile: str, material_name: str, rank: int,
                     rating: str, comment: str = "", path: str = FEEDBACK_LOG_PATH):
    """
    rating: expected to be one of "accept" / "reject" (kept as free text so
            the UI can also pass a 1-5 scale if desired).
    """
    file_exists = os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "application_profile": application_profile,
            "material_name": material_name,
            "rank": rank,
            "rating": rating,
            "comment": comment,
        })


def load_feedback(path: str = FEEDBACK_LOG_PATH):
    import pandas as pd
    if not os.path.exists(path):
        return pd.DataFrame(columns=FIELDNAMES)
    return pd.read_csv(path)
