# Modified for isolated ComfyUI inference. See PACKAGING.md.
# Adapted from https://github.com/TMElyralab/MuseTalk/blob/main/musetalk/whisper/audio2feature.py

from .whisper import load_model
from ..._offline_memory import check_allocation
import math
import numpy as np
import torch
import os
from pathlib import Path


class Audio2Feature:
    def __init__(
        self,
        model_path="checkpoints/whisper/tiny.pt",
        device=None,
        audio_embeds_cache_dir=None,
        num_frames=16,
        audio_feat_length=[2, 2],
    ):
        self.model = load_model(model_path, device)
        self.audio_embeds_cache_dir = audio_embeds_cache_dir
        if audio_embeds_cache_dir is not None and audio_embeds_cache_dir != "":
            Path(audio_embeds_cache_dir).mkdir(parents=True, exist_ok=True)
        self.num_frames = num_frames
        self.embedding_dim = self.model.dims.n_audio_state
        self.audio_feat_length = audio_feat_length

    def _slice_bytes(self, feature_array, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Whisper requires a positive frame rate")
        if (feature_array.ndim != 3 or min(feature_array.shape) <= 0
                or feature_array.shape[2] != self.embedding_dim):
            raise ValueError("Expected non-empty Whisper features [time, layers, state]")
        left, right = self.audio_feat_length
        if left < 0 or right < 0:
            raise ValueError("Whisper context lengths cannot be negative")
        itemsize = feature_array.element_size() if torch.is_tensor(feature_array) else feature_array.itemsize
        return 2 * (left + right + 1) * feature_array.shape[1] * self.embedding_dim * itemsize

    def _sliced_features(self, feature_array, fps, vid_idx=None):
        # All output windows stay live until the sampler consumes the list.
        # Budget them together, including the original loop's final boundary window.
        per_frame = self._slice_bytes(feature_array, fps)
        length = len(feature_array)
        step = 50.0 / fps
        count = 1 if vid_idx is not None else math.ceil((length + 1) / step) + 2
        check_allocation(count * per_frame, feature_array.device, "Whisper frame windows")
        left, right = self.audio_feat_length
        for i in range(count):
            frame = i if vid_idx is None else vid_idx
            center_idx = int(frame * 50 / fps)
            selected_idx = [min(length - 1, max(0, j))
                            for j in range(center_idx - left * 2, center_idx + (right + 1) * 2)]
            window = torch.cat([feature_array[j] for j in selected_idx], dim=0)
            yield window.reshape(-1, self.embedding_dim), selected_idx
            if int(i * step) > length:
                break

    def get_sliced_feature(self, feature_array, vid_idx, fps=25):
        return next(self._sliced_features(feature_array, fps, vid_idx))

    def get_sliced_feature_sparse(self, feature_array, vid_idx, fps=25):
        """
        Get sliced features based on a given index
        :param feature_array:
        :param start_idx: the start index of the feature
        :param audio_feat_length:
        :return:
        """
        # Repeated boundary rows can coexist with the concatenated result.
        check_allocation(2 * self._slice_bytes(feature_array, fps), "cpu", "Whisper sparse window")
        length = len(feature_array)
        selected_feature = []
        selected_idx = []

        for dt in range(-self.audio_feat_length[0], self.audio_feat_length[1] + 1):
            left_idx = int((vid_idx + dt) * 50 / fps)
            if left_idx < 1 or left_idx > length - 1:
                left_idx = max(0, left_idx)
                left_idx = min(length - 1, left_idx)

                x = feature_array[left_idx]
                x = x[np.newaxis, :, :]
                x = np.repeat(x, 2, axis=0)
                selected_feature.append(x)
                selected_idx.append(left_idx)
                selected_idx.append(left_idx)
            else:
                x = feature_array[left_idx - 1 : left_idx + 1]
                selected_feature.append(x)
                selected_idx.append(left_idx - 1)
                selected_idx.append(left_idx)
        selected_feature = np.concatenate(selected_feature, axis=0)
        selected_feature = selected_feature.reshape(-1, self.embedding_dim)  # 50*384
        selected_feature = torch.from_numpy(selected_feature)
        return selected_feature, selected_idx

    def feature2chunks(self, feature_array, fps):
        print(f"video in {fps} FPS, audio idx in 50FPS")
        return [window for window, _ in self._sliced_features(feature_array, fps)]

    def _audio2feat(self, audio_path: str):
        # get the sample rate of the audio
        result = self.model.transcribe(audio_path)
        embed_list = []
        for emb in result["segments"]:
            encoder_embeddings = emb["encoder_embeddings"]
            encoder_embeddings = encoder_embeddings.transpose(0, 2, 1, 3)
            encoder_embeddings = encoder_embeddings.squeeze(0)
            start_idx = int(emb["start"])
            end_idx = int(emb["end"])
            emb_end_idx = int((end_idx - start_idx) / 2)
            embed_list.append(encoder_embeddings[:emb_end_idx])
        if not embed_list or any(e.shape[1:] != embed_list[0].shape[1:] or e.dtype != embed_list[0].dtype
                                 for e in embed_list):
            raise ValueError("Expected matching Whisper feature segments")
        check_allocation(sum(e.nbytes for e in embed_list), "cpu", "Whisper segment concatenation")
        concatenated_array = torch.from_numpy(np.concatenate(embed_list, axis=0))
        return concatenated_array

    def audio2feat(self, audio):
        return self._audio2feat(audio)
