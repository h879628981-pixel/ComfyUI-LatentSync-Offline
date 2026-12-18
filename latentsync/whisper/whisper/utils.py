# Modified for isolated ComfyUI inference. See PACKAGING.md.
import zlib
from typing import Iterator, TextIO


def exact_div(x, y):
    assert x % y == 0
    return x // y
