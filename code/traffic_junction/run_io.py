"""Atomic checkpoint and progress file writes."""
import json
import time


def save_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    for attempt in range(15):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(0.03)


def save_json(path, value):
    save_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


