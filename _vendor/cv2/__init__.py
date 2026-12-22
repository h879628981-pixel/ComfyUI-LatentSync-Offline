"""OpenCV registers cv2.* extension names. Load only inside the native worker."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from ..native_budget import require_worker
require_worker()
spec = spec_from_file_location("cv2", Path(__file__).with_name("cv2.abi3.so"))
_native = module_from_spec(spec)
spec.loader.exec_module(_native)
_native.setNumThreads(1)
__version__ = _native.__version__
def __getattr__(name):
    return getattr(_native, name)
