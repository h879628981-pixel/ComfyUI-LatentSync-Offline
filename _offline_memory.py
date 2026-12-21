"""Additional allocation checks, including older ComfyUI with no CPU admission API."""

from math import gcd


class MemoryBudgetExceeded(RuntimeError):
    """A job would exceed its compute or memory budget."""


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def validate_frames(frames, height, width, targets):
    if min(height, width, frames, targets) < 1:
        raise ValueError("Empty frames or audio")
    return height * width


def audio_frames(shape, sample_rate):
    """One ComfyUI AUDIO track, with duration rounded up to the next 25 Hz frame."""
    if sample_rate <= 0 or len(shape) != 3 or shape[0] != 1 or min(shape[1:]) < 1:
        raise ValueError("Expected one non-empty AUDIO track and a positive sample rate")
    return (shape[-1] * 25 + sample_rate - 1) // sample_rate


def host_bytes(source, targets, pixels, samples, sample_rate):
    """Additional peak RAM after loading inputs, including downstream encoding."""
    buffers = source * (pixels * 3 + 512 * 512 * 3) + targets * pixels * 15
    # Downmix, 16 kHz waveform, Whisper windows and resample_poly filter scratch.
    audio = samples * 8 + targets * (640 * 8 + 50 * 384 * 4)
    if sample_rate != 16000:
        taps = 20 * (max(16000, sample_rate) // gcd(16000, sample_rate)) + 1
        audio += taps * 64
    scratch = min(16, source) * pixels * 12 + 768 * 1024**2
    # During output conversion the uint8 result can coexist with three RGB float buffers.
    return max(buffers + audio + scratch, targets * pixels * (3 + 36))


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
