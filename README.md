# ComfyUI LatentSync Offline

Two ComfyUI nodes for synchronizing a face in a video with an audio track using LatentSync 1.6. Use media you have permission to edit. Label synthetic results when you share them.

## Installation

Clone this repository under the original module name from the ComfyUI directory.

```sh
git clone https://github.com/h879628981-pixel/ComfyUI-LatentSync-Offline.git custom_nodes/comfyui-latentsync-test
```

Install the [runtime dependencies](PACKAGING.md) in your ComfyUI environment. This build requires CUDA. Place the files under the configured models directory before starting ComfyUI.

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

## Resource limits

The sampler checks both source and target. Each is limited to 750 frames, 8,294,400 pixels per frame, 4,096 pixels per side and 518,400,000 pixels in total. At 1080p this allows 250 frames or 10 seconds. Audio must be one clip up to 30 seconds, 8–192 kHz and 1–8 channels. Large jobs may still be rejected based on available host and GPU memory.

An upstream loader has already allocated its IMAGE when the sampler starts. Apply the same limits before decoding untrusted input. For a dedicated worker running many seeds, start ComfyUI with `--cache-classic` to discard unused prior graph results. Changing this setting affects all workflows in that process. Unloading models and clearing output caches have different effects.

Run the included checks with `python -B -m unittest discover -s tests`. They require no checkpoints. See [packaging notes](PACKAGING.md) for changes and attribution.
