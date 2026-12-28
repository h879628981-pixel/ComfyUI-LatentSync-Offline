"""Tensor bridge for the ByteDance LatentSync 1.6 reference inference path."""
from pathlib import Path
from threading import Lock
from ._offline_memory import audio_frames, check_allocation, host_bytes, validate_frames

HERE = Path(__file__).resolve().parent
LOCK = Lock()
GIB = 1024**3


class LatentSyncLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "unet_config": (["stage2_512.yaml"],),
            "checkpoint": (["latentsync_unet.pt"],),
            "whisper_model": (["tiny.pt"],),
        }}

    RETURN_TYPES = ("LATENTSYNC_PIPE",)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "load_model"
    CATEGORY = "LatentSync"

    def load_model(self, unet_config, checkpoint, whisper_model):
        import folder_paths
        from comfy import model_management as mm
        if (unet_config, checkpoint, whisper_model) != ("stage2_512.yaml", "latentsync_unet.pt", "tiny.pt"):
            raise ValueError("This package supports only LatentSync 1.6, 512px, Whisper Tiny")
        base = Path(folder_paths.models_dir)
        root = base / "latentsync/1.6"
        face = base / "insightface/models/buffalo_l"
        vae_dir = root / "sd-vae-ft-mse"
        for file in [root / checkpoint, root / "whisper" / whisper_model, vae_dir / "config.json",
                     vae_dir / "diffusion_pytorch_model.safetensors", face / "det_10g.onnx", face / "2d106det.onnx"]:
            if not file.is_file():
                raise FileNotFoundError(f"Missing local model: {file}")
        dev = mm.get_torch_device()
        if dev.type != "cuda":
            raise RuntimeError("LatentSync 1.6 requires a CUDA device")
        with LOCK:
            return self._build(root, checkpoint, whisper_model, unet_config, vae_dir, dev)

    @staticmethod
    def _build(root, checkpoint, whisper_model, unet_config, vae_dir, dev):
        import torch
        from comfy.model_patcher import ModelPatcher
        check_allocation(13 * GIB, "cpu", "LatentSync checkpoint")
        from ._vendor.omegaconf import OmegaConf
        from ._vendor.diffusers import AutoencoderKL, DDIMScheduler
        from .latentsync.models.unet import UNet3DConditionModel
        from .latentsync.whisper.audio2feature import Audio2Feature
        from .latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
        conf = OmegaConf.load(HERE / "configs/unet" / unet_config)
        if (conf.model.cross_attention_dim, conf.data.resolution, conf.data.num_frames) != (384, 512, 16):
            raise ValueError("Unsupported LatentSync model configuration")
        dtype = torch.float16
        print("[LS16] loading FP16 UNet, Whisper Tiny, VAE", dev, flush=True)
        scheduler = DDIMScheduler.from_pretrained(str(HERE / "configs"), local_files_only=True)
        encoder = Audio2Feature(model_path=str(root / "whisper" / whisper_model), device="cpu",
                                num_frames=conf.data.num_frames, audio_feat_length=conf.data.audio_feat_length)
        vae = AutoencoderKL.from_pretrained(str(vae_dir), local_files_only=True, use_safetensors=True, torch_dtype=dtype)
        vae.register_to_config(scaling_factor=0.18215, shift_factor=0)
        unet, _ = UNet3DConditionModel.from_local_checkpoint(OmegaConf.to_container(conf.model), str(root / checkpoint), device="cpu")
        unet.eval().to(dtype=dtype)
        pipe = LipsyncPipeline(vae=vae.eval(), audio_encoder=encoder, unet=unet, scheduler=scheduler)
        # The root has a writable device. Whisper.device itself is read-only.
        # Register all three modules under one patcher, without storing a CUDA pipeline.
        weights = torch.nn.ModuleDict({"unet": unet, "vae": vae, "whisper": encoder.model})
        patcher = ModelPatcher(weights, load_device=dev, offload_device=torch.device("cpu"))
        print("[LS16] loaded", pipe.unet.dtype, pipe.vae.dtype, flush=True)
        return ((pipe, patcher),)


class LatentSyncSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pipeline": ("LATENTSYNC_PIPE",), "images": ("IMAGE",),
            "frame_count": ("INT", {"default": 0, "min": 0, "max": 0xffffffff}),
            "audio": ("AUDIO",), "video_info": ("VHS_VIDEOINFO",),
            "seed": ("INT", {"default": 1247, "min": 0, "max": 0xffffffff}),
            "guidance_scale": ("FLOAT", {"default": 1.5, "min": 1., "max": 3., "step": .05}),
            "inference_steps": ("INT", {"default": 20, "min": 1, "max": 50}),
            "resolution": (["512"],), "enable_deepcache": ("BOOLEAN", {"default": False}),
        }, "optional": {
            "deepcache_interval": ("INT", {"default": 2, "min": 2, "max": 3}),
            "edge_head": ("INT", {"default": 0, "min": 0, "max": 0xffffffff}),
            "edge_tail": ("INT", {"default": 0, "min": 0, "max": 0xffffffff}),
        }}

    RETURN_TYPES = ("IMAGE", "INT", "AUDIO", "VHS_VIDEOINFO")
    RETURN_NAMES = ("images", "frame_count", "audio", "video_info")
    FUNCTION = "process"
    CATEGORY = "LatentSync"

    def process(self, pipeline, images, frame_count, audio, video_info, seed, guidance_scale,
                inference_steps, resolution, enable_deepcache, deepcache_interval=2,
                edge_head=0, edge_tail=0):
        import torch
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        if resolution != "512":
            raise ValueError("LatentSync 1.6 requires 512px faces")
        if enable_deepcache and deepcache_interval not in (2, 3):
            raise ValueError("Choose DeepCache interval 2 or 3")
        if any(type(n) is not int or not 0 <= n <= 0xffffffff for n in (edge_head, edge_tail)):
            raise ValueError("edge_head and edge_tail must be non-negative frame counts (uint32)")
        frames, h, w, channels = images.shape
        fps = float(video_info.get("loaded_fps", video_info.get("fps", 25)))
        if not (abs(fps - 25) <= .001) or frame_count != frames or channels != 3:
            raise ValueError(f"Expected 25 fps RGB. Received {fps=} {frames=} {frame_count=} {channels=}")
        sr = int(audio["sample_rate"])
        wave = audio["waveform"]
        count = audio_frames(wave.shape, sr)
        pixels = validate_frames(frames, h, w, count)
        dev = mm.get_torch_device()
        pipe, patcher = pipeline
        if dev.type != "cuda" or dev != patcher.load_device:
            raise RuntimeError("LatentSync model device changed. Reload the model.")
        with LOCK, torch.cuda.device(dev), torch.random.fork_rng(devices=[dev.index or 0]), torch.no_grad():
            source = min(frames, count)
            check_allocation(host_bytes(source, count, pixels, wave.numel(), sr),
                             "cpu", "LatentSync frame and audio buffers")
            mm.throw_exception_if_processing_interrupted()
            mono = wave[0].detach().to(device="cpu", dtype=torch.float32).mean(dim=0)
            if sr != 16000:
                from scipy.signal import resample_poly
                from math import gcd
                factor = gcd(16000, sr)
                mono = torch.from_numpy(resample_poly(mono.numpy(), 16000 // factor, sr // factor)).float()
            if not torch.isfinite(mono).all():
                raise ValueError("Audio contains invalid samples")
            # Whisper's STFT needs context even for a sub-frame clip. Preserve the original AUDIO.
            if mono.numel() < 640:
                mono = torch.nn.functional.pad(mono, (0, 640 - mono.numel()))
            check_allocation(source * pixels * 3 + min(16, source) * pixels * 12,
                             "cpu", "LatentSync RGB input")
            video = torch.empty((source, h, w, 3), dtype=torch.uint8, device="cpu")
            for j in range(0, source, 16):
                stop = min(j + 16, source)
                chunk = images[j:stop].detach().to(device="cpu", dtype=torch.float32, copy=True)
                video[j:stop].copy_(chunk.mul_(255).round_().clamp_(0, 255))
                del chunk

            # Only one denoising window and the per-source affine matrices persist on GPU.
            workspace = (14 if enable_deepcache else 10) * GIB + min(count, 16) * 512 * 512 * 4 + source * 6 * 4
            # Allow ComfyUI to offload other managed weights before checking the
            # remaining workspace. Plain third-party layers need a full load.
            missing = max(0, patcher.model_size() - patcher.loaded_size())
            check_allocation(missing, dev, "LatentSync model transfer")
            mm.load_models_gpu([patcher], memory_required=workspace, force_full_load=True)
            check_allocation(workspace, dev, "LatentSync denoising")
            print(f"[LS16] source={frames}x{w}x{h} fps={fps} target={count} seed={seed}", flush=True)
            progress = ProgressBar(((count + 15) // 16) * inference_steps)
            helper = None

            def step(i, t, latents):
                mm.throw_exception_if_processing_interrupted()
                if helper is not None and i + 1 == inference_steps:
                    helper.cached_output.clear()
                progress.update(1)

            torch.random.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            from ._vendor import native
            try:
                if enable_deepcache:
                    from ._vendor.deepcache import DeepCacheSDHelper
                    helper = DeepCacheSDHelper(pipe=pipe)
                    helper.set_params(cache_interval=deepcache_interval, cache_branch_id=0)
                    helper.enable()
                    print(f"[LS16] DeepCache branch=0 interval={deepcache_interval}", flush=True)
                with native.session():
                    arr = pipe(video_frames=video.numpy(), waveform=mono.contiguous(), target_frames=count, video_fps=25,
                               num_frames=16, num_inference_steps=inference_steps, guidance_scale=guidance_scale,
                               edge_head=edge_head, edge_tail=edge_tail,
                               weight_dtype=torch.float16, height=512, width=512, callback=step,
                               mask_image_path=str(HERE / "latentsync/utils/mask.png"))
            finally:
                pipe.image_processor = None
                if helper is not None:
                    helper.disable()
            del video, mono
            if tuple(arr.shape) != (count, h, w, 3):
                raise RuntimeError(f"Unexpected generated video shape: {arr.shape}")
            # Account for the final IMAGE plus two transient float32 RGB copies
            # often created by a downstream encoder during clamping and scaling.
            check_allocation(count * pixels * 36, "cpu", "LatentSync output and encoding headroom")
            out = torch.from_numpy(arr).float().div_(255)
            print(f"[LS16] output={count}x{w}x{h} steps={inference_steps}", flush=True)
            return (out, count, audio, {**video_info, "loaded_fps":25.0,
                    "loaded_frame_count":count, "loaded_duration":count/25})
