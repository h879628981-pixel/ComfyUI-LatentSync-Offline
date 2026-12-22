"""Private inference binding. The worker loads CUDA libraries via its own ELF path."""
from ..native_budget import require_worker
require_worker()
from .capi._pybind_state import get_available_providers, disable_telemetry_events, SessionOptions
from .capi.onnxruntime_inference_collection import InferenceSession
from .capi.build_and_package_info import __version__, cuda_version
disable_telemetry_events()
