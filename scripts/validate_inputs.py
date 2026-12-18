"""Validate local generation input before loading any models."""
import csv
import re
import sys
from pathlib import Path


def validate(path, duration, route):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError("Input CSV must contain at least one row")
    seen = set()
    for row in rows:
        sample_id = row.get("id", "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", sample_id):
            raise ValueError("Each id must be a safe filename using letters, digits, _ or -")
        if sample_id in seen:
            raise ValueError("Duplicate sample id: " + sample_id)
        seen.add(sample_id)
        if not row.get("text_prompt", "").strip():
            raise ValueError("Missing text_prompt: " + sample_id)
        if route == "nullkv" and not row.get("visible_speech_state_prompt", "").strip():
            raise ValueError("nullkv requires visible_speech_state_prompt: " + sample_id)
        cuts = row.get("shot_cut_frames", "").strip().strip("[]")
        values = [int(value.strip()) for value in cuts.split(",") if value.strip()]
        if values != sorted(set(values)) or any(value <= 0 or value >= duration * 16 + 1 for value in values):
            raise ValueError("Shot cuts must be unique increasing frame indices within the clip")
    return len(rows)


if __name__ == "__main__":
    count = validate(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    print("Validated", count, "input rows")
