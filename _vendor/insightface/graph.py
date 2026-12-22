"""Read ONNX metadata on the two supported, self-contained model files.

Use the ONNX proto field numbers. Only the ephemeral SCRFD input and output
shape annotations change. The model files, nodes and initializers stay intact.
"""
from itertools import islice


def _varint(buf, pos):
    result = 0
    for shift in range(0, 64, 7):
        if pos == len(buf):
            break
        byte = buf[pos]
        pos += 1
        result |= (byte & 127) << shift
        if byte < 128:
            return result, pos
    raise ValueError("Invalid ONNX varint")


def _fields(buf):
    # Views avoid copying the initializers while inspecting the graph.
    pos = 0
    while pos < len(buf):
        start = pos
        tag, pos = _varint(buf, pos)
        field, wire = divmod(tag, 8)
        if wire == 2:
            size, pos = _varint(buf, pos)
            value = buf[pos:pos + size]
            pos += size
        elif wire == 0:
            value, pos = _varint(buf, pos)
        elif wire in (1, 5):
            value = None
            pos += 8 if wire == 1 else 4
        else:
            raise ValueError("Unsupported wire type in ONNX metadata")
        if not field or pos > len(buf):
            raise ValueError("Truncated or malformed ONNX field")
        yield field, value, buf[start:pos]


def _messages(buf, number):
    for field, value, _ in _fields(buf):
        if field == number:
            if not isinstance(value, memoryview):
                raise ValueError("Expected ONNX message or string")
            yield value


def _single(buf, number):
    result, = _messages(buf, number)
    return result


def node_names(model):
    # ModelProto.graph (7), GraphProto.node (1), NodeProto.name (3).
    graph = _single(memoryview(model), 7)
    for node in islice(_messages(graph, 1), 8):
        yield bytes(next(_messages(node, 3), b"")).decode("utf-8")


def _encode(number):
    out = bytearray()
    while number >= 128:
        out.append((number & 127) | 128)
        number >>= 7
    out.append(number)
    return bytes(out)


def _message(field, payload):
    return _encode(field * 8 + 2) + _encode(len(payload)) + payload


def _rewrite(buf, fields, edit):
    # Traverse only ModelProto.graph or ValueInfoProto.type.tensor_type.shape.
    if not fields:
        return edit(buf)
    number = fields[0]
    replacement = _rewrite(_single(buf, number), fields[1:], edit)
    return b"".join(_message(number, replacement) if f == number else raw
                    for f, _, raw in _fields(buf))


def _set_axes(info, sizes):
    def replace(shape):
        dims = list(_messages(shape, 1))
        if len(dims) != len(sizes):
            raise ValueError("Unexpected SCRFD tensor rank")
        sizes_iter = iter(sizes)
        out = bytearray()
        for field, dim, raw in _fields(shape):
            size = next(sizes_iter) if field == 1 else None
            if size is None:
                out.extend(raw)
            else:
                # Dimension.dim_value (1) replaces dim_param (2).
                extra = b"".join(r for f, _, r in _fields(dim) if f not in (1, 2))
                out.extend(_message(1, bytes([8]) + _encode(size) + extra))
        return bytes(out)
    return _rewrite(info, (2, 1, 2), replace)


def static_scrfd(model, side):
    """Specialize the single dynamic detector at LatentSync's resolution."""
    def edit(graph):
        # GraphProto.input (11), GraphProto.output (12).
        inputs = _messages(graph, 11)
        first = next(inputs, None)
        if first is None:
            raise ValueError("SCRFD has no input")
        shape = _single(_single(_single(first, 2), 1), 2)
        dims = list(_messages(shape, 1))
        if len(dims) != 4:
            raise ValueError("SCRFD expects NCHW")
        if all(any(f == 1 and val > 0 for f, val, _ in _fields(dim)) for dim in dims[2:]):
            # Upstream honors native fixed shapes without rewriting the graph.
            return bytes(graph)
        outputs = list(_messages(graph, 12))
        if len(outputs) != 9:
            raise ValueError("Expected nine buffalo_l SCRFD outputs")
        changed = False
        index = 0
        out = bytearray()
        for field, value, raw in _fields(graph):
            if field == 11 and not changed:
                out.extend(_message(11, _set_axes(value, [None, None, side, side])))
                changed = True
            elif field == 12:
                shape = _single(_single(_single(value, 2), 1), 2)
                rank = len(list(_messages(shape, 1)))
                stride = (8, 16, 32)[index % 3]
                count = 2 * (side // stride) ** 2
                sizes = [count, (1, 4, 10)[index // 3]]
                if rank == 3:
                    sizes.insert(0, 1)
                out.extend(_message(12, _set_axes(value, sizes)))
                index += 1
            else:
                out.extend(raw)
        return bytes(out)
    return _rewrite(memoryview(model), (7,), edit)
