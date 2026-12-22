"""Isolate the two native runtimes from other nodes in the ComfyUI process."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import socket
import subprocess
import sys
import sysconfig
from types import SimpleNamespace

from .protocol import receive, send
from .._offline_memory import check_allocation

_active = ContextVar("latentsync_worker")


def _environment():
    allowed = {"PATH","LANG","LC_ALL","CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES",
               "CUDA_DEVICE_ORDER","NVIDIA_DRIVER_CAPABILITIES","LD_LIBRARY_PATH","CUDA_MODULE_LOADING"}
    env = {k:v for k,v in os.environ.items() if k in allowed}
    site = Path(sysconfig.get_path("platlib"))
    libs = [*sorted((site/"nvidia").glob("*/lib")), site/"torch/lib"]
    paths = [str(path) for path in libs if path.is_dir()]
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env.update(LD_LIBRARY_PATH=os.pathsep.join(paths), LATENTSYNC_WORKER="1", ORT_DISABLE_TELEMETRY="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return env


@contextmanager
def session():
    if sys.version_info[:2] != (3,12) or sys.platform != "linux" or os.uname().machine != "x86_64":
        raise RuntimeError("LatentSync private CUDA libraries require CPython 3.12 on Linux x86_64")
    check_allocation(512*1024**2, "cpu", "LatentSync native worker")
    with _channel() as (reader,writer):
        reader.settimeout(120)
        proc = subprocess.Popen([sys.executable, "-EsBu", "-m", "_vendor.worker",str(writer.fileno())],
                                cwd=Path(__file__).resolve().parents[1],env=_environment(),
                                stdin=subprocess.DEVNULL,pass_fds=(writer.fileno(),))
        writer.close()
        token = _active.set(reader)
        try:
            info, _ = receive(reader,check_allocation,0)
            if (info.get("ort") != "1.29.0" or info.get("cuda") != "13.0"
                    or info.get("cv2") != "5.0.0" or "CUDAExecutionProvider" not in info["providers"]):
                raise RuntimeError("Unexpected LatentSync native libraries")
            yield info
        finally:
            _active.reset(token)
            try:
                reader.settimeout(0.5)
                send(reader, {"op":"stop"})
            except OSError:
                pass
            reader.close()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


@contextmanager
def _channel():
    a,b = socket.socketpair()
    with a,b:
        yield a,b


def _call(op,array=None,*,limit=0,**args):
    sock = _active.get()
    if array is not None:
        check_allocation(array.nbytes*2,"cpu","LatentSync source transport")
    send(sock,dict(op=op,**args),array)
    return receive(sock,check_allocation,limit)


def open_faces(root, device):
    meta,_ = _call("open",root=str(root),device=int(device))
    if meta.get("device") != device:
        raise RuntimeError("LatentSync native worker device mismatch")


def release_faces():
    _call("release")


def faces(frame):
    _,data = _call("faces",frame,limit=max(1,frame.shape[0]*frame.shape[1])*217*4)
    if data.ndim!=2 or data.shape[1]!=217 or data.dtype.name!="float32":
        raise ValueError("Invalid detector output")
    return [SimpleNamespace(bbox=r[:4],det_score=r[4],landmark_2d_106=r[5:].reshape(106,2)) for r in data]


def resized(image=None):
    _,out = _call("mask" if image is None else "resize",image,limit=512*512*3)
    if out.shape!=(512,512,3) or out.dtype.name!="uint8":
        raise ValueError("Invalid face crop")
    return out


def erode(mask, size):
    _,out = _call("erode",mask,limit=mask.nbytes,size=int(size))
    if out.shape != mask.shape or out.dtype != mask.dtype:
        raise ValueError("Invalid erosion mask")
    return out
