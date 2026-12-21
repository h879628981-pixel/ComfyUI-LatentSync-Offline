# Offline package 0.3.2

The package ID and install directory are `comfyui-latentsync-offline`. Both node schemas declare `custom_nodes.comfyui-latentsync-offline` as their provider. Version 0.3.2 replaces the earlier test package ID. Update any installer pins and allowlists to use the new ID and ZIP digest. Install one copy only.

The workflow IDs `LatentSyncLoader` and `LatentSyncSampler`, input order, defaults, types and output slots are unchanged. Models, video loaders, media files and encoders are separate.

## Provenance

- Based on [ByteDance LatentSync](https://github.com/bytedance/LatentSync/tree/a229c3948406bc2cf6eaf4873e662e70c6a04746). See LICENSE. This distribution adapts the inference code, models, face alignment, mask and audio frontend. It strips training and file I/O paths and uses a local DDIM scheduler configuration. Existing source attributions for AnimateDiff, Diffusers and StyleSync are retained.
- The Whisper frontend and mel filters are based on [OpenAI Whisper](https://github.com/openai/whisper) and the feature adapter credits [MuseTalk](https://github.com/TMElyralab/MuseTalk). See LICENSE-whisper and LICENSE-MuseTalk.
- The [DeepCache 0.1.1 wheel](https://pypi.org/project/DeepCache/0.1.1/) has SHA-256 `aa4aa5f8e9a2e5a41d59900305c3c86c20834537d0c67bf2d8bb7075618ae48a`. The adapted helper in `_vendor/deepcache.py` restores prior instance attributes in reverse order and rolls back partial installation. See LICENSE-DeepCache. The original module path forwards to this implementation. Do not install the wheel at runtime.

## Changes in 0.3.1

The sampler accepts the full audio duration and original frame dimensions. Earlier fixed input ceilings have been removed. Reader policies remain external. The sampler estimates RAM for resampling, crops, inference, the full output and encoding. It budgets GPU memory for a single denoising window and the source alignment matrices. Very short audio is padded for Whisper only. Output duration still uses the original sample count.

## Reference environment

The 0.3.0 reference runs used Linux x86_64, glibc 2.39, Python 3.12.3, ComfyUI 0.45.0 and 0.49.0, and an NVIDIA RTX 5090. These observed versions document the reference environment. The host supplies the dependencies.

| Component | Observed versions |
| --- | --- |
| PyTorch | torch 2.12.1+cu130, torchvision 0.27.1+cu130 |
| Diffusion | diffusers 0.39.0, omegaconf 2.3.1, einops 0.8.0, kornia 0.8.3 |
| Arrays and audio | numpy 2.3.5, scipy 1.18.0, ffmpeg-python 0.2.0 |
| Face detection | insightface 2.0, onnxruntime-gpu 1.29.0, opencv-python-headless 5.0.0.93 |
| Utilities | packaging 26.3, tqdm 4.70.0 |

## Test scope

The 0.3.0 GPU reference used a single visible face, 96 frames at 1920 × 1080, 3.84 seconds of 16 kHz mono audio, 20 steps, guidance 1.5 and DeepCache interval 3. Two fixed seeds produced the same MP4 bytes as 0.2.0 with the same encoder. Seven consecutive jobs were run with classic caching on ComfyUI 0.49.0. These measurements apply only to that archive and sample.

The tests in this version cover registration, the previous media boundaries, memory estimates and DeepCache cleanup without model weights. Validate every new ZIP on the intended GPU with a fresh graph, long inputs, memory pressure and a follow-up job in the same process. Compare model unloading separately from clearing cached outputs. CPU inference, low-memory modes and multiple faces are outside the reference test scope.

## Runtime

The host provides PyTorch, torchvision, NumPy, diffusers, OmegaConf, scipy, einops, kornia, ffmpeg-python, packaging, tqdm, InsightFace, GPU ONNX Runtime and OpenCV. The package does not install dependencies, download checkpoints or change the host path. Preinstall the CUDA-compatible variants for the host. The CUDA ONNX execution provider must be available. Check model and dependency terms separately before use.

The Core ModelPatcher manages one group containing the FP16 UNet, VAE and Whisper model. Sampling uses 16-frame blocks with one preallocated uint8 destination, then emits the full float32 IMAGE. Memory checks cover the checkpoint, tensor conversions, alignment, inference, restoration and output. Estimates include headroom for common encoders. ComfyUI determines output cache lifetime. Use its classic cache for a dedicated sequential worker that should discard prior seeds. The package never calls the global free endpoint.

Before distribution, compare the loaded node manifest with the included schema, verify the ZIP hash, test an uncached output, simulate a failed allocation check and verify that a subsequent job succeeds in the same process. Keep test outputs and the package digest outside the ZIP.
