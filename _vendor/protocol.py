"""One job, one local socket. Never unpickle worker data or bind a port."""
import json
import math
import struct

import numpy as np

HEADER_LIMIT = 8192
DTYPES = {"uint8": np.dtype("uint8"), "float32": np.dtype("float32")}


def _receive(channel, target):
    view = memoryview(target).cast("B")
    while view:
        count = channel.recv_into(view)
        if not count:
            raise EOFError("LatentSync native worker disconnected")
        view = view[count:]


def send(channel, data, array=None):
    if array is not None:
        if array.dtype.name not in DTYPES or not array.dtype.isnative:
            raise ValueError("Unexpected native array type")
        data = dict(data, shape=array.shape, dtype=array.dtype.name)
    header = json.dumps(data, allow_nan=False).encode()
    if len(header)>HEADER_LIMIT:
        raise ValueError("Invalid LatentSync worker header")
    channel.sendall(struct.pack("!I",len(header))+header)
    if array is not None and array.size:
        channel.sendall(memoryview(np.ascontiguousarray(array)).cast("B"))


def receive(channel, check, max_bytes=None):
    prefix = bytearray(4)
    _receive(channel, prefix)
    size, = struct.unpack("!I", prefix)
    if not 1 <= size <= HEADER_LIMIT:
        raise ValueError("Invalid LatentSync worker header size")
    raw = bytearray(size)
    _receive(channel, raw)
    data = json.loads(raw)
    if "error" in data:
        raise RuntimeError("LatentSync native worker: " + data["error"])
    if "shape" not in data:
        return data, None
    shape = data.pop("shape")
    dtype = DTYPES[data.pop("dtype")]
    if len(shape) not in (2,3) or not all(type(x) is int and 0 <= x <= 2**31-1 for x in shape):
        raise ValueError("Invalid native reply shape")
    n = math.prod(shape)*dtype.itemsize
    if max_bytes is not None and n > max_bytes:
        raise ValueError("Oversized native reply")
    check(2*n, "cpu", "LatentSync frame transport")
    array = np.frombuffer(bytearray(n), dtype=dtype).reshape(shape)
    if n:
        _receive(channel, array)
    return data, array
