from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT_PATH = ROOT / "data" / "audit_log.csv"

FIELDS = [
    "timestamp",
    "case_id",
    "examiner",
    "action",
    "status",
    "confidence",
]


def ensure_audit_file():
    AUDIT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not AUDIT_PATH.exists():
        with AUDIT_PATH.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=FIELDS,
            )
            writer.writeheader()


def log_event(
    case_id,
    examiner,
    action,
    status="Completed",
    confidence=None,
):
    ensure_audit_file()

    row = {
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "case_id": case_id or "-",
        "examiner": examiner or "-",
        "action": action,
        "status": status,
        "confidence": (
            ""
            if confidence is None
            else f"{float(confidence):.1f}%"
        ),
    }

    with AUDIT_PATH.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS,
        )
        writer.writerow(row)


def load_audit_log():
    ensure_audit_file()

    rows = []

    with AUDIT_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:
        reader = csv.DictReader(f)
        rows.extend(reader)

    rows.reverse()

    return rows
