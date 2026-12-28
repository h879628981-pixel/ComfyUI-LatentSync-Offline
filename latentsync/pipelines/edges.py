"""Per-frame fades in output time. Both inputs are aligned uint8 RGB frames."""


def generated_weight(position, total, head, tail):
    # An edge of one frame keeps just the outermost original frame.
    head, tail = min(head, total), min(tail, total)
    left = position / max(1, head - 1) if position < head else 1.0
    remaining = total - 1 - position
    right = remaining / max(1, tail - 1) if remaining < tail else 1.0
    return min(left, right)


def write_frame(output, original, generated, weight):
    if weight == 1.0:
        output[:] = generated
    elif weight == 0.0:
        output[:] = original
    else:
        import numpy as np
        from ..._offline_memory import check_allocation

        # Subtract in float32 to prevent uint8 wraparound. Only one frame of scratch.
        check_allocation(original.size * 4, "cpu", "LatentSync edge blend")
        delta = np.subtract(generated, original, dtype=np.float32)
        delta *= weight
        delta += original
        np.rint(delta, out=delta)
        output[:] = delta
