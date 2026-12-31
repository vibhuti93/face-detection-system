"""CSV audit logging for matched face detections."""

from __future__ import annotations

import csv
import datetime as dt
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from face_sentinel.pipeline import FaceMatchResult

logger = logging.getLogger(__name__)

FIELDNAMES = [
    "timestamp",
    "event_type",
    "label",
    "fused_score",
    "similarity_pct",
    "norm_arc",
    "norm_facenet",
    "blur_score",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
]


def save_audit_log(
    matches: Sequence[FaceMatchResult],
    output_path: str | Path = "outputs/sentinel_audit_log.csv",
    *,
    event_type: str = "MATCH_FOUND",
    label: str = "Target",
) -> Path | None:
    """Append match entries to a CSV audit log.

    Returns the written Path, or None if there are no matches to record.
    """
    if not matches:
        logger.info("No matches to write to audit log.")
        return None

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        for m in matches:
            score = m.fused_score if m.fused_score is not None else 1.0
            similarity_pct = max(0.0, min(100.0, (1.0 - min(score, 1.0) * 0.5) * 100.0))
            writer.writerow(
                {
                    "timestamp": timestamp,
                    "event_type": event_type,
                    "label": label,
                    "fused_score": f"{score:.4f}",
                    "similarity_pct": f"{similarity_pct:.2f}",
                    "norm_arc": "" if m.norm_arc is None else f"{m.norm_arc:.4f}",
                    "norm_facenet": "" if m.norm_face is None else f"{m.norm_face:.4f}",
                    "blur_score": f"{m.blur_score:.2f}",
                    "bbox_x1": m.box.x1,
                    "bbox_y1": m.box.y1,
                    "bbox_x2": m.box.x2,
                    "bbox_y2": m.box.y2,
                }
            )

    logger.info("Saved %d match record(s) to %s", len(matches), path)
    return path
