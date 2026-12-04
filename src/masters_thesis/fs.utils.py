"""General filesystem utilities for safely cleaning up local artifacts."""

from __future__ import annotations

import os
import stat
from pathlib import Path


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string (KB, MB, GB)."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PB"


def delete_file(file_path: str | Path, dry_run: bool = False) -> int:
    """
    Safely delete a single file if it exists, returning the number of bytes freed.
    Handles read-only files (e.g., artifacts copied from Hugging Face Hub cache).
    """
    path = Path(file_path)
    if not path.exists():
        print(f"  [SKIP] Not found: {path}")
        return 0

    if not path.is_file():
        raise IsADirectoryError(f"Expected a file, got a directory: {path}")

    size = path.stat().st_size
    if dry_run:
        print(f"  [DRY RUN] Would delete: {path} ({format_bytes(size)})")
        return size

    # Ensure write permissions in case the file was copied as read-only (0444)
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    path.unlink()
    print(f"  [DELETED] {path} ({format_bytes(size)})")
    return size