"""Generated takes in OUTPUT_DIR: list, inspect, and delete them safely."""

from datetime import datetime
from pathlib import Path

import soundfile as sf

from .config import OUTPUT_DIR

COLUMNS = ["Take", "Length", "Created", "Size"]


def _takes():
    return sorted(OUTPUT_DIR.glob("*.wav"), key=lambda path: path.stat().st_mtime, reverse=True)


def take_path(name):
    """Resolve a take name from the browser; refuse anything outside OUTPUT_DIR."""
    if not name or Path(name).name != name or not name.endswith(".wav"):
        return None
    path = (OUTPUT_DIR / name).resolve()
    if path.parent != OUTPUT_DIR.resolve() or not path.is_file():
        return None
    return path


def history_rows():
    rows = []
    for path in _takes():
        try:
            seconds = sf.info(path).duration
        except RuntimeError:
            seconds = 0.0
        stat = path.stat()
        rows.append([
            path.name,
            f"{int(seconds // 60)}:{int(seconds % 60):02d}",
            datetime.fromtimestamp(stat.st_mtime).strftime("%d %b · %H:%M"),
            f"{stat.st_size / 1_000_000:.1f} MB",
        ])
    return rows


def history_summary():
    takes = _takes()
    size = sum(path.stat().st_size for path in takes) / 1_000_000
    return len(takes), size


def delete_take(name):
    path = take_path(name)
    if path is None:
        return False
    path.unlink(missing_ok=True)
    return True


def clear_takes():
    count = 0
    for path in _takes():
        path.unlink(missing_ok=True)
        count += 1
    return count
