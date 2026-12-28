# LatentSync 1.6 Offline · 0.3.4

This Linux x86-64 build keeps the node IDs, existing input defaults, tensor types and output slots of 0.3.3. Install one version in a clean `custom_nodes/comfyui-latentsync-offline` directory.

The sampler appends two optional frame counts, `edge_head` and `edge_tail`. Omitting both preserves the original restoration path. Each partial blend checks the CPU memory budget before allocating one float32 RGB frame. No new weights or dependencies are required. Install this version on the worker before submitting workflows with nonzero fades.

## Source and offline distributions

The source tree contains the Python implementations, configuration, interface declarations, small runtime assets and license notices. Git deliberately excludes wheels, native libraries, model weights and built archives. The [source preparation instructions](README.md#离线安装和权重) restore 16 libraries from OpenCV and 5 from ONNX Runtime GPU. The [local helper](tools/prepare_native.py) does not fetch anything, import third-party modules, run wheel code or modify site-packages. It reads [source hashes](_vendor/SOURCES.json) and a [per-file manifest](tools/native.sha256). Use a working directory on a filesystem that supports hard links.

For an offline deployment, copy the prepared runtime tree including the ignored shared libraries and all license notices. Exclude the checkout metadata, wheel cache and test outputs. The preparation helper is optional once the libraries are in place. Preserve a separate checksum for the exact archive you distribute. Source archives and rebuilt bundles have different digests.

## Runtime boundaries

- The host provides CPython 3.12, glibc 2.28 or later, libstdc++, libgomp, NVIDIA driver, CUDA 13 runtime, cuBLAS, cuRAND, cuDNN, CUDA-enabled torch and torchvision, numpy 2, scipy, Pillow, kornia, einops, safetensors, packaging, tqdm, psutil and PyYAML. The optional file-based Whisper helper expects the system FFmpeg executable. The graph uses an AUDIO tensor.
- Private dependencies live in `_vendor`. Wheel names, versions, URLs and source SHA-256 values are recorded in [SOURCES.json](_vendor/SOURCES.json). Each distribution includes license material. Model weights and their terms are separate. See [README](README.md) for the exact six model paths. Only a local two-file buffalo_l layout is supported. Use authorized models and check their terms before deployment.
- The detector reads only det_10g.onnx and 2d106det.onnx. It rejects managed model packs with a manifest. A new worker is created for each sampling run, communicates over a local socket pair, drops face sessions after alignment and exits on completion or failure. The worker verifies both CUDA provider bindings. There is no CPU inference fallback for face detection.
- The parent retains the ComfyUI ModelPatcher, tensors, full-frame output allocation, unload, cancellation and DeepCache cleanup logic. The dependency tree never changes the parent Python search path.

| Source | Package path | Included scope |
| --- | --- | --- |
| Diffusers 0.39.0 | `_vendor/diffusers` | Local DDIM scheduler, timestep, normalization and feed-forward layers. Adapted minimal config, output and pipeline interfaces, SD VAE ft-mse inference graph and legacy attention key mapping. No Hub, training, generic pipeline or remote code loading |
| OmegaConf 2.3.0 and ANTLR 4.9.3 | `_vendor/omegaconf`, `_vendor/antlr4` | Relative imports, parses the packaged YAML |
| ffmpeg-python 0.2.0 | `_vendor/ffmpeg` | Python wrapper, standard Python 3 string types replace the future compatibility import |
| InsightFace 2.0 | `_vendor/insightface` | Inference subset for SCRFD and 106 landmarks. Reads the necessary graph metadata directly and uses NumPy for alignment. No model acquisition, identity recognition or GUI |
| ONNX Runtime GPU 1.29.0 | `_vendor/onnxruntime` | CPython 3.12 Linux x86-64 CUDA 13 bindings, native providers and session API. GPU libraries are resolved in the worker process |
| OpenCV Headless 5.0.0.93 | `_vendor/cv2`, `_vendor/opencv_python_headless.libs` | Original abi3 binary and associated shared libraries, restricted to the child process |
| DeepCache 0.1.1 | `_vendor/deepcache.py` | Adapted inference helper with restoration after errors |

## Validation and scope

For 0.3.4, verify the two new optional ports against the live schema. An exact schema comparison with 0.3.3 will flag the additions. Check zero fades, both directions, one-frame clips, overlapping fades, 16-frame window boundaries and the alternating direction of repeated source frames. The earlier GPU results below cover 0.3.3 only.

Run these from a prepared source checkout. The first command checks the library bytes without loading them. The second checks registration, schema, memory guards and DeepCache cleanup without model weights or a GPU.

```bash
python -IB tools/prepare_native.py --check
python -B -m unittest discover -s tests -v
```

The 0.3.3 offline runtime was tested with ComfyUI 0.49.0, CPython 3.12.3, glibc 2.39, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, NumPy 2.5.5 and an RTX 5090. The host had no global installations of Diffusers, OmegaConf, ffmpeg-python, InsightFace, ONNX Runtime or OpenCV. Only the two LatentSync nodes were added. Three runs produced 96 frames at 1920 × 1080 and 25 fps using 20 steps and DeepCache interval 3. Tests included invalid frame counts, CPU and CUDA budget rejection, recovery in the same process and model unloading.

These results cover the prepared runtime with local inputs and weights. They do not guarantee compatibility with other Python ABIs, GPUs, or CUDA versions. Check both face models, output duration and cleanup on your own target after preparing the source.

## Provenance

- Based on [ByteDance LatentSync](https://github.com/bytedance/LatentSync/tree/a229c3948406bc2cf6eaf4873e662e70c6a04746). See LICENSE. This distribution adapts the inference code, models, face alignment, mask and audio frontend. It strips training and file I/O paths and uses a local DDIM scheduler configuration. Existing source attributions for AnimateDiff, Diffusers and StyleSync are retained.
- The Whisper frontend and mel filters are based on [OpenAI Whisper](https://github.com/openai/whisper) and the feature adapter credits [MuseTalk](https://github.com/TMElyralab/MuseTalk). See LICENSE-whisper and LICENSE-MuseTalk.
- The [DeepCache 0.1.1 wheel](https://pypi.org/project/DeepCache/0.1.1/) has SHA-256 `aa4aa5f8e9a2e5a41d59900305c3c86c20834537d0c67bf2d8bb7075618ae48a`. The adapted helper in `_vendor/deepcache.py` restores prior instance attributes in reverse order and rolls back partial installation. See LICENSE-DeepCache. The original module path forwards to this implementation. Do not install the wheel at runtime.
