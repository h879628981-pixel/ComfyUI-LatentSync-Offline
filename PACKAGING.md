# Offline package 0.3.0

The package and manifest use the existing directory name `comfyui-latentsync-test` for workflow compatibility. Install one copy only. The two node IDs, input order, defaults, types and output slots are unchanged from 0.2.0. Models, video loaders, media files and encoders are separate.

## Provenance

- Based on [ByteDance LatentSync](https://github.com/bytedance/LatentSync/tree/a229c3948406bc2cf6eaf4873e662e70c6a04746). See LICENSE. This distribution adapts the inference code, models, face alignment, mask and audio frontend. It strips training and file I/O paths and uses a local DDIM scheduler configuration. Existing source attributions for AnimateDiff, Diffusers and StyleSync are retained.
- The Whisper frontend and mel filters are based on [OpenAI Whisper](https://github.com/openai/whisper) and the feature adapter credits [MuseTalk](https://github.com/TMElyralab/MuseTalk). See LICENSE-whisper and LICENSE-MuseTalk.
- The [DeepCache 0.1.1 wheel](https://pypi.org/project/DeepCache/0.1.1/) has SHA-256 `aa4aa5f8e9a2e5a41d59900305c3c86c20834537d0c67bf2d8bb7075618ae48a`. The adapted helper in `_vendor/deepcache.py` restores prior instance attributes in reverse order and rolls back partial installation. See LICENSE-DeepCache. The original module path forwards to this implementation. Do not install the wheel at runtime.

## Runtime

The host provides PyTorch, torchvision, NumPy, diffusers, OmegaConf, scipy, einops, kornia, ffmpeg-python, packaging, tqdm, InsightFace, GPU ONNX Runtime and OpenCV. The package does not install dependencies, download checkpoints or change the host path. Preinstall the CUDA-compatible variants for the host. The CUDA ONNX execution provider must be available. Check model and dependency terms separately before use.

The Core ModelPatcher manages one group containing the FP16 UNet, VAE and Whisper model. Sampling uses 16-frame blocks with one preallocated uint8 destination, then emits the full float32 IMAGE. Memory checks cover the checkpoint, tensor conversions, alignment, inference, restoration and output. Estimates include headroom for common encoders. ComfyUI determines output cache lifetime. Use its classic cache for a dedicated sequential worker that should discard prior seeds. The package never calls the global free endpoint.

Before distribution, compare the loaded node manifest with the included schema, verify the ZIP hash, test an uncached output, reject oversized inputs and verify that a subsequent job succeeds in the same process. Keep test outputs and the package digest outside the ZIP.
