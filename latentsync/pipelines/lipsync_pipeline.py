# Modified for isolated ComfyUI inference. See PACKAGING.md.
# Adapted from https://github.com/guoyww/AnimateDiff/blob/main/animatediff/pipelines/pipeline_animation.py

import inspect
import math

from typing import Callable, List, Optional, Union


import numpy as np
import torch
import torchvision
from torchvision import transforms

from packaging import version

from ..._vendor.diffusers.configuration_utils import FrozenDict
from ..._vendor.diffusers.models import AutoencoderKL
from ..._vendor.diffusers.pipelines import DiffusionPipeline
from ..._vendor.diffusers.schedulers import DDIMScheduler
from ..._vendor import native
from ..._vendor.diffusers.utils import deprecate, logging

from einops import rearrange
from comfy.model_management import throw_exception_if_processing_interrupted

from ..._offline_memory import check_allocation, validate_frames
from .edges import generated_weight, write_frame
from ..models.unet import UNet3DConditionModel

from ..utils.image_processor import ImageProcessor, load_fixed_mask
from ..whisper.audio2feature import Audio2Feature
import tqdm


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class LipsyncPipeline(DiffusionPipeline):
    _optional_components = []

    def __init__(
        self,
        vae: AutoencoderKL,
        audio_encoder: Audio2Feature,
        unet: UNet3DConditionModel,
        scheduler: DDIMScheduler,
    ):
        super().__init__()

        if hasattr(scheduler.config, "steps_offset") and scheduler.config.steps_offset != 1:
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} is outdated. `steps_offset`"
                f" should be set to 1 instead of {scheduler.config.steps_offset}. Please make sure "
                "to update the config accordingly as leaving `steps_offset` might led to incorrect results"
                " in future versions. If you have downloaded this checkpoint from the Hugging Face Hub,"
                " it would be very nice if you could open a Pull request for the `scheduler/scheduler_config.json`"
                " file"
            )
            deprecate("steps_offset!=1", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(scheduler.config)
            new_config["steps_offset"] = 1
            scheduler._internal_dict = FrozenDict(new_config)

        if hasattr(scheduler.config, "clip_sample") and scheduler.config.clip_sample is True:
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} has not set the configuration `clip_sample`."
                " `clip_sample` should be set to False in the configuration file. Please make sure to update the"
                " config accordingly as not setting `clip_sample` in the config might lead to incorrect results in"
                " future versions. If you have downloaded this checkpoint from the Hugging Face Hub, it would be very"
                " nice if you could open a Pull request for the `scheduler/scheduler_config.json` file"
            )
            deprecate("clip_sample not set", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(scheduler.config)
            new_config["clip_sample"] = False
            scheduler._internal_dict = FrozenDict(new_config)

        is_unet_version_less_0_9_0 = hasattr(unet.config, "_diffusers_version") and version.parse(
            version.parse(unet.config._diffusers_version).base_version
        ) < version.parse("0.9.0.dev0")
        is_unet_sample_size_less_64 = hasattr(unet.config, "sample_size") and unet.config.sample_size < 64
        if is_unet_version_less_0_9_0 and is_unet_sample_size_less_64:
            deprecation_message = (
                "The configuration file of the unet has set the default `sample_size` to smaller than"
                " 64 which seems highly unlikely. If your checkpoint is a fine-tuned version of any of the"
                " following: \n- CompVis/stable-diffusion-v1-4 \n- CompVis/stable-diffusion-v1-3 \n-"
                " CompVis/stable-diffusion-v1-2 \n- CompVis/stable-diffusion-v1-1 \n- runwayml/stable-diffusion-v1-5"
                " \n- runwayml/stable-diffusion-inpainting \n you should change 'sample_size' to 64 in the"
                " configuration file. Please make sure to update the config accordingly as leaving `sample_size=32`"
                " in the config might lead to incorrect results in future versions. If you have downloaded this"
                " checkpoint from the Hugging Face Hub, it would be very nice if you could open a Pull request for"
                " the `unet/config.json` file"
            )
            deprecate("sample_size<64", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(unet.config)
            new_config["sample_size"] = 64
            unet._internal_dict = FrozenDict(new_config)

        self.register_modules(
            vae=vae,
            audio_encoder=audio_encoder,
            unet=unet,
            scheduler=scheduler,
        )

        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)

        self.set_progress_bar_config(desc="Steps")

    def enable_vae_slicing(self):
        self.vae.enable_slicing()

    def disable_vae_slicing(self):
        self.vae.disable_slicing()

    @property
    def _execution_device(self):
        if self.device != torch.device("meta") or not hasattr(self.unet, "_hf_hook"):
            return self.device
        for module in self.unet.modules():
            if (
                hasattr(module, "_hf_hook")
                and hasattr(module._hf_hook, "execution_device")
                and module._hf_hook.execution_device is not None
            ):
                return torch.device(module._hf_hook.execution_device)
        return self.device

    def decode_latents(self, latents):
        frames = latents.shape[0] * latents.shape[2]
        pixels = frames * latents.shape[-2] * latents.shape[-1] * self.vae_scale_factor**2
        check_allocation(self._vae_working_bytes(pixels, latents.dtype), latents.device,
                         "LatentSync VAE decode and composite")
        latents = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
        latents = rearrange(latents, "b c f h w -> (b f) c h w")
        decoded_latents = self.vae.decode(latents).sample
        return decoded_latents

    def _vae_working_bytes(self, pixels, dtype):
        # Full-size input, residual and output maps plus RGB copies and latent moments.
        # The sampler separately budgets denoising and CUDA kernel workspace.
        channels = self.vae.config.block_out_channels[0]
        return pixels * (3 * channels + 16) * dtype.itemsize

    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://arxiv.org/abs/2010.02502
        # and should be between [0, 1]

        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    def check_inputs(self, height, width, callback_steps):
        assert height == width, "Height and width must be equal"

        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if (callback_steps is None) or (
            callback_steps is not None and (not isinstance(callback_steps, int) or callback_steps <= 0)
        ):
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"
                f" {type(callback_steps)}."
            )

    def prepare_latents(self, num_frames, num_channels_latents, height, width, dtype, device, generator):
        shape = (
            1,
            num_channels_latents,
            1,
            height // self.vae_scale_factor,
            width // self.vae_scale_factor,
        )  # (b, c, f, h, w)
        rand_device = "cpu" if device.type == "mps" else device
        check_allocation(math.prod(shape) * dtype.itemsize * (1 + 2 * num_frames), device,
                         "LatentSync noise and repeated latent block")
        latents = torch.randn(shape, generator=generator, device=rand_device, dtype=dtype).to(device)
        latents = latents.repeat(1, 1, num_frames, 1, 1)

        # scale the initial noise by the standard deviation required by the scheduler
        latents = latents * self.scheduler.init_noise_sigma
        return latents

    def prepare_mask_latents(
        self, mask, masked_image, height, width, dtype, device, generator, do_classifier_free_guidance
    ):
        # resize the mask to latents shape as we concatenate the mask to the latents
        # we do that before converting to dtype to avoid breaking in case we're using cpu_offload
        # and half precision
        check_allocation(mask.shape[0] * mask.shape[1] * (height // self.vae_scale_factor)
                         * (width // self.vae_scale_factor) * mask.element_size(),
                         mask.device, "LatentSync resized face masks")
        check_allocation(self._vae_working_bytes(masked_image.shape[0] * height * width, dtype),
                         device, "LatentSync masked VAE encode and guidance")
        mask = torch.nn.functional.interpolate(
            mask, size=(height // self.vae_scale_factor, width // self.vae_scale_factor)
        )
        masked_image = masked_image.to(device=device, dtype=dtype)

        # encode the mask image into latents space so we can concatenate it to the latents
        masked_image_latents = self.vae.encode(masked_image).latent_dist.sample(generator=generator)
        masked_image_latents = (masked_image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor

        # aligning device to prevent device errors when concating it with the latent model input
        masked_image_latents = masked_image_latents.to(device=device, dtype=dtype)
        mask = mask.to(device=device, dtype=dtype)

        # assume batch size = 1
        mask = rearrange(mask, "f c h w -> 1 c f h w")
        masked_image_latents = rearrange(masked_image_latents, "f c h w -> 1 c f h w")

        mask = torch.cat([mask] * 2) if do_classifier_free_guidance else mask
        masked_image_latents = (
            torch.cat([masked_image_latents] * 2) if do_classifier_free_guidance else masked_image_latents
        )
        return mask, masked_image_latents

    def prepare_image_latents(self, images, device, dtype, generator, do_classifier_free_guidance):
        pixels = images.shape[0] * images.shape[-2] * images.shape[-1]
        check_allocation(self._vae_working_bytes(pixels, dtype), device, "LatentSync reference VAE encode and guidance")
        images = images.to(device=device, dtype=dtype)
        image_latents = self.vae.encode(images).latent_dist.sample(generator=generator)
        image_latents = (image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        image_latents = rearrange(image_latents, "f c h w -> 1 c f h w")
        image_latents = torch.cat([image_latents] * 2) if do_classifier_free_guidance else image_latents

        return image_latents

    def set_progress_bar_config(self, **kwargs):
        if not hasattr(self, "_progress_bar_config"):
            self._progress_bar_config = {}
        self._progress_bar_config.update(kwargs)

    @staticmethod
    def paste_surrounding_pixels_back(decoded_latents, pixel_values, masks, device, weight_dtype):
        # Paste the surrounding pixels back, because we only want to change the mouth region
        pixel_values = pixel_values.to(device=device, dtype=weight_dtype)
        masks = masks.to(device=device, dtype=weight_dtype)
        combined_pixel_values = decoded_latents * masks + pixel_values * (1 - masks)
        return combined_pixel_values

    @staticmethod
    def pixel_values_to_images(pixel_values: torch.Tensor):
        pixel_values = rearrange(pixel_values, "f c h w -> f h w c")
        pixel_values = (pixel_values / 2 + 0.5).clamp(0, 1)
        images = (pixel_values * 255).to(torch.uint8)
        images = images.cpu().numpy()
        return images

    def affine_transform_video(self, video_frames: np.ndarray):
        # Align once, in source order, so the landmark smoothing state is unchanged.
        count, h, w, _ = video_frames.shape
        side = self.image_processor.resolution
        restorer = self.image_processor.restorer
        check_allocation(count * (3 * side**2 + 16) + h * w * 3 + side**2 * 12,
                         "cpu", "LatentSync aligned faces and frame scratch")
        check_allocation(count * 6 * restorer.dtype.itemsize + h * w * 6 + side**2 * 32,
                         restorer.device, "LatentSync alignment matrices and warp")
        faces = torch.empty((count, 3, side, side), device="cpu", dtype=torch.uint8)
        boxes = np.empty((count, 4), dtype=np.int32)
        affine_matrices = torch.empty((count, 1, 2, 3), device=restorer.device, dtype=restorer.dtype)
        print(f"Affine transforming {count} faces...")
        for index, frame in enumerate(tqdm.tqdm(video_frames)):
            throw_exception_if_processing_interrupted()
            face, box, matrix = self.image_processor.affine_transform(frame)
            if face.shape != faces.shape[1:] or face.dtype != torch.uint8 or matrix.shape != (1, 2, 3):
                raise RuntimeError(f"Unexpected aligned face or transformation at source frame {index}")
            faces[index].copy_(face)
            boxes[index] = box
            affine_matrices[index].copy_(matrix)
        return faces, boxes, affine_matrices

    @staticmethod
    def source_indices(start, stop, count):
        """Match forward + reversed copies, including both repeated endpoints."""
        if count < 1 or start < 0 or stop <= start:
            raise ValueError("Invalid LatentSync frame range")
        indices = []
        for pos in range(start, stop):
            loop, index = divmod(pos, count)
            indices.append(count - 1 - index if loop % 2 else index)
        return indices

    def restore_batch(self, faces, video_frames, boxes, affine_matrices, indices, output,
                      start, target_frames, edge_head, edge_tail):
        if len(faces) != len(indices) or len(output) != len(indices):
            raise RuntimeError("LatentSync decoded batch has an unexpected frame count")
        for offset, index in enumerate(indices):
            throw_exception_if_processing_interrupted()
            x1, y1, x2, y2 = boxes[index]
            height = int(y2 - y1)
            width = int(x2 - x1)
            face = torchvision.transforms.functional.resize(
                faces[offset], size=(height, width), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
            )
            out_frame = self.image_processor.restorer.restore_img(video_frames[index], face, affine_matrices[index])
            if out_frame.shape != output.shape[1:] or out_frame.dtype != np.uint8:
                raise RuntimeError(f"Unexpected restored frame at source index {index}")
            if edge_head or edge_tail:
                # Fade once across the entire clip using the same ping-pong source
                # index as face restoration, even when audio outlasts the video.
                weight = generated_weight(start + offset, target_frames, edge_head, edge_tail)
                write_frame(output[offset], video_frames[index], out_frame, weight)
            else:
                output[offset] = out_frame
            del out_frame

    @torch.no_grad()
    def __call__(
        self,
        video_frames: np.ndarray,
        waveform: torch.Tensor,
        target_frames: int,
        num_frames: int = 16,
        video_fps: int = 25,
        audio_sample_rate: int = 16000,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 20,
        guidance_scale: float = 1.5,
        weight_dtype: Optional[torch.dtype] = torch.float16,
        eta: float = 0.0,
        mask_image_path: str = "latentsync/utils/mask.png",

        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: Optional[int] = 1,
        edge_head: int = 0,
        edge_tail: int = 0,
        **kwargs,
    ):
        height = self.unet.config.sample_size * self.vae_scale_factor if height is None else height
        width = self.unet.config.sample_size * self.vae_scale_factor if width is None else width
        self.check_inputs(height, width, callback_steps)
        if height != 512 or width != 512 or not 1 <= num_frames <= 16 or target_frames < 1:
            raise ValueError("LatentSync 1.6 needs 512px crops, blocks of 1–16 and a positive frame count")
        if (not isinstance(video_frames, np.ndarray) or video_frames.ndim != 4
                or video_frames.shape[-1] != 3 or video_frames.dtype != np.uint8 or not video_frames.size):
            raise ValueError("LatentSync requires a non-empty uint8 RGB frame array")
        validate_frames(*video_frames.shape[:3], target_frames)
        throw_exception_if_processing_interrupted()
        source_count = min(len(video_frames), target_frames)
        output_shape = (target_frames, *video_frames.shape[1:])
        output_bytes = math.prod(output_shape)  # uint8
        if output_bytes > np.iinfo(np.intp).max:
            raise ValueError("LatentSync output exceeds the addressable array size")
        check_allocation(output_bytes + source_count * 3 * height * width, "cpu",
                         "LatentSync output and unique source crops")
        is_train = self.unet.training
        self.unet.eval()
        device = self._execution_device
        self.set_progress_bar_config(disable=True)

        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        do_classifier_free_guidance = guidance_scale > 1.0

        # 3. set timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 4. Prepare extra step kwargs.
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        whisper_feature = self.audio_encoder.audio2feat(waveform)
        if not len(whisper_feature):
            raise ValueError("Whisper returned no audio features")
        whisper_chunks = self.audio_encoder.feature2chunks(feature_array=whisper_feature, fps=video_fps)
        del whisper_feature

        if len(whisper_chunks) < target_frames:
            raise RuntimeError("Whisper features shorter than audio")
        print("[LS16] audio chunks",len(whisper_chunks),"target frames",target_frames,flush=True)
        whisper_chunks = whisper_chunks[:target_frames]

        throw_exception_if_processing_interrupted()
        mask_image = load_fixed_mask(height, mask_image_path)
        self.image_processor = ImageProcessor(height, device=str(device), mask_image=mask_image)
        try:
            faces, boxes, affine_matrices = self.affine_transform_video(video_frames[:source_count])
        finally:
            # Subsequent stages only need the restorer and mask, not the ORT sessions.
            self.image_processor.face_detector = None
            native.release_faces()
        check_allocation(output_bytes, "cpu", "LatentSync uint8 output frames")
        synced_video_frames = np.empty(output_shape, dtype=np.uint8)

        num_channels_latents = self.vae.config.latent_channels

        # The reference draws a single noise frame once and repeats it for the whole video.
        # Keep the same RNG sequence and reuse just one block of repeated noise.
        latent_template = self.prepare_latents(
            min(num_frames, target_frames),
            num_channels_latents,
            height,
            width,
            weight_dtype,
            device,
            generator,
        )

        num_inferences = (target_frames + num_frames - 1) // num_frames
        print("[LS16] batches",num_inferences,"steps",len(timesteps),flush=True)
        for i in range(num_inferences):
            throw_exception_if_processing_interrupted()
            start = i * num_frames
            stop = min(start + num_frames, target_frames)
            indices = self.source_indices(start, stop, source_count)
            check_allocation(len(indices) * (height * width * 3 + 50 * 384 * 4), "cpu",
                             "LatentSync indexed crops and Whisper batch")
            print("[LS16] batch",i+1,"/",num_inferences,flush=True)
            if self.unet.add_audio_layer:
                audio_embeds = torch.stack(whisper_chunks[start:stop])
                audio_embeds = audio_embeds.to(device, dtype=weight_dtype)
                if do_classifier_free_guidance:
                    null_audio_embeds = torch.zeros_like(audio_embeds)
                    audio_embeds = torch.cat([null_audio_embeds, audio_embeds])
            else:
                audio_embeds = None
            inference_faces = faces[start:stop] if stop <= source_count else faces[indices]
            latents = latent_template[:, :, :len(indices)].clone()
            ref_pixel_values, masked_pixel_values, masks = self.image_processor.prepare_masks_and_masked_images(
                inference_faces, affine_transform=False
            )

            # 7. Prepare mask latent variables
            mask_latents, masked_image_latents = self.prepare_mask_latents(
                masks,
                masked_pixel_values,
                height,
                width,
                weight_dtype,
                device,
                generator,
                do_classifier_free_guidance,
            )
            del inference_faces, masked_pixel_values

            # 8. Prepare image latents
            ref_latents = self.prepare_image_latents(
                ref_pixel_values,
                device,
                weight_dtype,
                generator,
                do_classifier_free_guidance,
            )

            # 9. Denoising loop
            num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
            with self.progress_bar(total=num_inference_steps) as progress_bar:
                for j, t in enumerate(timesteps):
                    # expand the latents if we are doing classifier free guidance
                    unet_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents

                    unet_input = self.scheduler.scale_model_input(unet_input, t)

                    # concat latents, mask, masked_image_latents in the channel dimension
                    unet_input = torch.cat([unet_input, mask_latents, masked_image_latents, ref_latents], dim=1)

                    # predict the noise residual
                    noise_pred = self.unet(unet_input, t, encoder_hidden_states=audio_embeds).sample

                    # perform guidance
                    if do_classifier_free_guidance:
                        noise_pred_uncond, noise_pred_audio = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_audio - noise_pred_uncond)

                    # compute the previous noisy sample x_t -> x_t-1
                    latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs).prev_sample

                    # call the callback, if provided
                    if j == len(timesteps) - 1 or ((j + 1) > num_warmup_steps and (j + 1) % self.scheduler.order == 0):
                        progress_bar.update()
                        if callback is not None and j % callback_steps == 0:
                            callback(j, t, latents)

            # Recover the pixel values
            decoded_latents = self.decode_latents(latents)
            decoded_latents = self.paste_surrounding_pixels_back(
                decoded_latents, ref_pixel_values, 1 - masks, device, weight_dtype
            )
            del ref_pixel_values, masks
            self.restore_batch(decoded_latents, video_frames, boxes, affine_matrices, indices,
                               synced_video_frames[start:stop], start, target_frames, edge_head, edge_tail)
            del decoded_latents

        if is_train:
            self.unet.train()
        return synced_video_frames
