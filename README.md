# ComfyUI LatentSync Offline

Two ComfyUI nodes for synchronizing a face in a video with an audio track using LatentSync 1.6. Use media you have permission to edit. Label synthetic results when you share them.

## Changes from upstream

This adapter takes the [ByteDance LatentSync inference pipeline](https://github.com/ByteDance/LatentSync/tree/a229c3948406bc2cf6eaf4873e662e70c6a04746) and connects it to ComfyUI. It accepts decoded tensors. Supply a separate video reader, audio reader and encoder in the workflow.

- `LatentSyncLoader` builds the UNet, VAE and Whisper Tiny on the CPU and registers them with one ComfyUI ModelPatcher. ComfyUI can load and offload all three together.
- `LatentSyncSampler` processes up to 16 frames at a time and writes restored frames into a single output buffer. It reuses source frames by index for longer audio.
- The bundled DeepCache helper clears its features between windows and restores the original methods after completion or interruption. No separate DeepCache wheel is required.

## Installation and model directory

Use the lowercase package ID `comfyui-latentsync-offline` for the installation directory. From the ComfyUI directory, run the following command for a fresh installation.

```sh
git clone https://github.com/h879628981-pixel/ComfyUI-LatentSync-Offline.git custom_nodes/comfyui-latentsync-offline
```

**Upgrading from 0.3.1 or earlier?** Stop ComfyUI first. For a Git install, move the existing checkout to `custom_nodes/comfyui-latentsync-offline` and update it there. For a managed install, uninstall the old package before installing the new ID. Keep only one copy in `custom_nodes`. Restart ComfyUI. Existing workflows keep the same node IDs and model paths.

Install the [runtime dependencies](PACKAGING.md) in your ComfyUI environment. This build requires CUDA. Place the following files under the configured ComfyUI models directory before starting ComfyUI. The loader checks these exact paths and never downloads missing weights. The scheduler, UNet configuration and face mask ship with the package.

```text
models/
  latentsync/1.6/
    latentsync_unet.pt
    whisper/tiny.pt
    sd-vae-ft-mse/config.json
    sd-vae-ft-mse/diffusion_pytorch_model.safetensors
  insightface/models/buffalo_l/
    det_10g.onnx
    2d106det.onnx
```

Sources include [LatentSync 1.6](https://huggingface.co/ByteDance/LatentSync-1.6), [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) and [InsightFace](https://github.com/deepinsight/insightface). Model weights are not included.

## Workflow

1. Connect the **LatentSync 1.6 Loader** output to the **LatentSync 1.6 Lip Sync** pipeline input.
2. Feed a 25 fps RGB IMAGE batch, its frame count and VHS_VIDEOINFO, plus a separate AUDIO track. A compatible video loader must supply the metadata. Keep a single face visible in each source frame.
3. Use 20 steps, guidance scale 1.5, 512 px face crops and a fixed seed for comparisons. For acceleration set `enable_deepcache=true` and `deepcache_interval=3`. DeepCache reuses features and can change fine details. Existing graphs retain the previous defaults of off and interval 2.
4. Connect the four outputs to your downstream workflow in the order IMAGE, frame count, original AUDIO and updated video metadata. Encode at 25 fps. The audio controls duration. Shorter video plays forward and backward to fill the target.

## Input requirements and memory

Feed 25 fps RGB frames and a single nonempty audio track with a positive sample rate. The model processes 512 × 512 face crops and restores them at the source frame size. The sampler downmixes and resamples a copy of the audio to 16 kHz, preserves the original audio for output and rounds the duration up to the next video frame. Whisper processes long audio in successive 30-second windows.

Version 0.3.1 removes the fixed duration, frame count, frame size, pixel count, sample rate and channel count ceilings. The input reader controls file size and decoding. The sampler sees only decoded data and checks available RAM and VRAM before large allocations. A compressed file can expand substantially before the sampler runs. The full float32 RGB output alone needs `frames × width × height × 12` bytes, about 2.23 GiB for 96 frames at 1080p.

For a dedicated sequential worker, ComfyUI's `--cache-classic` startup option discards results no longer used by the current graph while allowing unchanged inputs and loaded models to be reused. It affects every workflow in that process. The sampler does not change this setting. DeepCache only reuses features during denoising.

Run the included checks with `python -B -m unittest discover -s tests`. They require no checkpoints. See [packaging notes](PACKAGING.md) for the reference environment, test scope and attribution.
