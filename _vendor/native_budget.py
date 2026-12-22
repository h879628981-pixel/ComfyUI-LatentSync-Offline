"""Worker-only CPU guard, independent of torch and the ComfyUI import path."""
import os
from pathlib import Path


def require_worker():
    if os.environ.get("LATENTSYNC_WORKER") != "1":
        raise RuntimeError("Native bindings must run in the LatentSync child process")


def check_allocation(size, device, operation):
    import psutil
    if device != "cpu":
        raise ValueError("Expected CPU budget in native worker")
    free = psutil.virtual_memory().available
    root = Path("/sys/fs/cgroup")
    if (root/"memory.max").is_file():
        limit = (root/"memory.max").read_text().strip()
        if limit != "max":
            free = min(free, int(limit)-int((root/"memory.current").read_text()))
    if size > max(0, free * 0.9):
        raise MemoryError(f"{operation} needs {size} bytes, available {free}")
