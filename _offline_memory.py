"""Additional allocation checks, including older ComfyUI with no CPU admission API."""

GIB = 1024 ** 3
MAX_FRAMES = 750
MAX_PIXELS = 3840 * 2160
MAX_CLIP_PIXELS = 1920 * 1080 * 250
MAX_SECONDS = MAX_FRAMES // 25


class MemoryBudgetExceeded(RuntimeError):
    """A job would exceed its compute or memory budget."""


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def validate_frames(frames, height, width, targets):
    pixels = height * width
    if min(height, width, frames, targets) < 1:
        raise ValueError("Empty frames or audio")
    if pixels > MAX_PIXELS or max(height, width) > 4096:
        raise MemoryBudgetExceeded("LatentSync requires at most 3840x2160 pixels and 4096 per side")
    if max(frames, targets) > MAX_FRAMES:
        raise MemoryBudgetExceeded(f"LatentSync allows up to {MAX_FRAMES} frames or {MAX_SECONDS}s of audio")
    if max(frames, targets) * pixels > MAX_CLIP_PIXELS:
        raise MemoryBudgetExceeded(f"LatentSync input or output exceeds {MAX_CLIP_PIXELS} pixels per clip")
    return pixels


def _available_cpu():
    try:
        from comfy import system_memory
    except ImportError:
        # Some upstream versions only report host memory. Include cgroup v2.
        import psutil
        from pathlib import Path
        free = psutil.virtual_memory().available
        root = Path("/sys/fs/cgroup")
        if (root / "memory.max").exists():
            limit = (root / "memory.max").read_text().strip()
            if limit != "max":
                free = min(free, int(limit) - int((root / "memory.current").read_text()))
        return max(0, free)
    return system_memory.virtual_memory_available()


def check_allocation(required_bytes, device, operation):
    if required_bytes <= 0:
        return
    import torch
    from comfy import memory_management, model_management

    target = torch.device(device)
    if target.type == "cpu":
        native = getattr(memory_management, "check_cpu_allocation", None)
        if native is not None:
            native(required_bytes, target, operation)
            return
        available = _available_cpu()
    elif target.type == "cuda":
        free, _ = torch.cuda.mem_get_info(target)
        reusable = max(0, torch.cuda.memory_reserved(target) - torch.cuda.memory_allocated(target))
        available = min(model_management.get_free_memory(target), free + reusable)
    else:
        raise RuntimeError(f"Unsupported allocation target {target}")
    budget = max(0, int(available * 0.9))
    if required_bytes > budget:
        raise MemoryBudgetExceeded(
            f"{operation} needs {required_bytes / 2**20:.1f} MiB of additional memory on "
            f"{target}, but the available budget is {budget / 2**20:.1f} MiB. "
            "Reduce image dimensions, batch size, or frame count and try again."
        )
