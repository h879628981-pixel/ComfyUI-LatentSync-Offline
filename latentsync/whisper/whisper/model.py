# Modified for isolated ComfyUI inference. See PACKAGING.md.
from dataclasses import dataclass
from typing import Dict
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn

from .transcribe import transcribe as transcribe_function
from ...._offline_memory import check_allocation



@dataclass
class ModelDimensions:
    n_mels: int
    n_audio_ctx: int
    n_audio_state: int
    n_audio_head: int
    n_audio_layer: int
    n_vocab: int
    n_text_ctx: int
    n_text_state: int
    n_text_head: int
    n_text_layer: int


class LayerNorm(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).type(x.dtype)


class Linear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        return F.linear(
            x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype)
        )


class Conv1d(nn.Conv1d):
    def _conv_forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor]) -> Tensor:
        return super()._conv_forward(
            x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype)
        )


def sinusoids(length, channels, max_timescale=10000):
    """Returns sinusoids for positional embedding"""
    if length <= 0 or channels < 4 or channels % 2:
        raise ValueError("Invalid Whisper positional embedding dimensions")
    # Time grid, sine/cosine halves and the concatenated matrix on the default device.
    itemsize = max(4, torch.get_default_dtype().itemsize)
    check_allocation(3 * length * channels * itemsize + 8 * (length + channels),
                     torch.get_default_device(), "Whisper positional encoding")
    log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


def _guard_group(x, batch, length, width, blocks, include_embeddings, *, keys=None, vocab=0):
    """Budget one inference segment, reusing the same workspace across attention blocks."""
    keys = length if keys is None else keys
    heads = blocks[0].attn.n_head if blocks else 1
    if min(batch, length, width, keys, heads) <= 0 or width % heads:
        raise ValueError("Invalid Whisper attention dimensions")
    # Account for FP32 softmax, score copies, projections, residuals, MLP and weight casts.
    itemsize = max(4, x.element_size())
    scores = batch * heads * length * keys
    hidden = batch * (length + keys) * width
    work = (4 * scores + 12 * hidden + 4 * width * width) * itemsize
    if vocab:
        # The optional text decoder casts the vocabulary table and returns FP32 logits.
        work += (vocab * width + 2 * batch * length * vocab) * itemsize
    # Intermediate CPU copies coexist with np.stack's destination.
    host = 2 * batch * (len(blocks) + 1) * length * width * x.element_size() if include_embeddings else 0
    if x.device.type == "cpu":
        work += host
    elif host:
        check_allocation(host, "cpu", "Whisper layer embeddings")
    check_allocation(work, x.device, "Whisper attention workspace")


class MultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.query = Linear(n_state, n_state)
        self.key = Linear(n_state, n_state, bias=False)
        self.value = Linear(n_state, n_state)
        self.out = Linear(n_state, n_state)

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        kv_cache: Optional[dict] = None,
    ):
        q = self.query(x)

        if kv_cache is None or xa is None:
            # hooks, if installed (i.e. kv_cache is not None), will prepend the cached kv tensors;
            # otherwise, perform key/value projections for self- or cross-attention as usual.
            k = self.key(x if xa is None else xa)
            v = self.value(x if xa is None else xa)
        else:
            # for cross-attention, calculate keys and values once and reuse in subsequent calls.
            k = kv_cache.get(self.key, self.key(xa))
            v = kv_cache.get(self.value, self.value(xa))

        wv = self.qkv_attention(q, k, v, mask)
        return self.out(wv)

    def qkv_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor] = None):
        n_batch, n_ctx, n_state = q.shape
        scale = (n_state // self.n_head) ** -0.25
        q = q.view(*q.shape[:2], self.n_head, -1).permute(0, 2, 1, 3) * scale
        k = k.view(*k.shape[:2], self.n_head, -1).permute(0, 2, 3, 1) * scale
        v = v.view(*v.shape[:2], self.n_head, -1).permute(0, 2, 1, 3)

        qk = q @ k
        if mask is not None:
            qk = qk + mask[:n_ctx, :n_ctx]

        w = F.softmax(qk.float(), dim=-1).to(q.dtype)
        return (w @ v).permute(0, 2, 1, 3).flatten(start_dim=2)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, cross_attention: bool = False):
        super().__init__()

        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = LayerNorm(n_state)

        self.cross_attn = MultiHeadAttention(n_state, n_head) if cross_attention else None
        self.cross_attn_ln = LayerNorm(n_state) if cross_attention else None

        n_mlp = n_state * 4
        self.mlp = nn.Sequential(Linear(n_state, n_mlp), nn.GELU(), Linear(n_mlp, n_state))
        self.mlp_ln = LayerNorm(n_state)

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        kv_cache: Optional[dict] = None,
    ):
        x = x + self.attn(self.attn_ln(x), mask=mask, kv_cache=kv_cache)
        if self.cross_attn:
            x = x + self.cross_attn(self.cross_attn_ln(x), xa, kv_cache=kv_cache)
        x = x + self.mlp(self.mlp_ln(x))
        return x


class AudioEncoder(nn.Module):
    def __init__(self, n_mels: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()
        self.conv1 = Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))

        self.blocks: Iterable[ResidualAttentionBlock] = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)]
        )
        self.ln_post = LayerNorm(n_state)

    def forward(self, x: Tensor, include_embeddings: bool = False):
        """
        x : torch.Tensor, shape = (batch_size, n_mels, n_ctx)
            the mel spectrogram of the audio
        include_embeddings: bool
            whether to include intermediate steps in the output
        """
        length, width = self.positional_embedding.shape
        if x.ndim != 3 or x.shape[1] != self.conv1.in_channels or (x.shape[2] + 1) // 2 != length:
            raise ValueError("Invalid Whisper mel segment dimensions")
        _guard_group(x, x.shape[0], length, width, self.blocks, include_embeddings)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)

        assert x.shape[1:] == self.positional_embedding.shape, "incorrect audio shape"
        x = (x + self.positional_embedding).to(x.dtype)

        if include_embeddings:
            embeddings = [x.cpu().detach().numpy()]

        for block in self.blocks:
            x = block(x)
            if include_embeddings:
                embeddings.append(x.cpu().detach().numpy())

        x = self.ln_post(x)

        if include_embeddings:
            embeddings = np.stack(embeddings, axis=1)
            return x, embeddings
        else:
            return x


class TextDecoder(nn.Module):
    def __init__(self, n_vocab: int, n_ctx: int, n_state: int, n_head: int, n_layer: int):
        super().__init__()

        if min(n_vocab, n_ctx, n_state, n_head) <= 0 or n_layer < 0 or n_state % n_head:
            raise ValueError("Invalid Whisper decoder dimensions")
        # Embeddings, causal mask, two attention layers per block, MLP and norms.
        elements = (n_vocab + n_ctx + 2) * n_state + n_ctx * n_ctx
        elements += n_layer * (16 * n_state * n_state + 17 * n_state)
        check_allocation(elements * torch.get_default_dtype().itemsize, torch.get_default_device(),
                         "Whisper decoder parameters")
        self.token_embedding = nn.Embedding(n_vocab, n_state)
        self.positional_embedding = nn.Parameter(torch.empty(n_ctx, n_state))

        self.blocks: Iterable[ResidualAttentionBlock] = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head, cross_attention=True) for _ in range(n_layer)]
        )
        self.ln = LayerNorm(n_state)

        mask = torch.empty(n_ctx, n_ctx).fill_(-np.inf).triu_(1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: Tensor, xa: Tensor, kv_cache: Optional[dict] = None, include_embeddings: bool = False):
        """
        x : torch.LongTensor, shape = (batch_size, <= n_ctx)
            the text tokens
        xa : torch.Tensor, shape = (batch_size, n_mels, n_audio_ctx)
            the encoded audio features to be attended on
        include_embeddings : bool
            Whether to include intermediate values in the output to this function
        """
        offset = next(iter(kv_cache.values())).shape[1] if kv_cache else 0
        context, width = self.positional_embedding.shape
        if (x.ndim != 2 or xa.ndim != 3 or xa.shape[-1] != width or x.shape[0] != xa.shape[0]
                or offset + x.shape[1] > context):
            raise ValueError("Invalid Whisper token or audio context dimensions")
        _guard_group(xa, x.shape[0], x.shape[1], width, self.blocks, include_embeddings,
                     keys=max(offset + x.shape[1], xa.shape[1]), vocab=self.token_embedding.num_embeddings)
        x = self.token_embedding(x) + self.positional_embedding[offset : offset + x.shape[-1]]
        x = x.to(xa.dtype)

        if include_embeddings:
            embeddings = [x.cpu().detach().numpy()]

        for block in self.blocks:
            x = block(x, xa, mask=self.mask, kv_cache=kv_cache)
            if include_embeddings:
                embeddings.append(x.cpu().detach().numpy())

        x = self.ln(x)
        logits = (x @ torch.transpose(self.token_embedding.weight.to(x.dtype), 0, 1)).float()

        if include_embeddings:
            embeddings = np.stack(embeddings, axis=1)
            return logits, embeddings
        else:
            return logits


class Whisper(nn.Module):
    def __init__(self, dims: ModelDimensions):
        super().__init__()
        self.dims = dims
        self.encoder = AudioEncoder(
            self.dims.n_mels,
            self.dims.n_audio_ctx,
            self.dims.n_audio_state,
            self.dims.n_audio_head,
            self.dims.n_audio_layer,
        )
        self.decoder = TextDecoder(
            self.dims.n_vocab,
            self.dims.n_text_ctx,
            self.dims.n_text_state,
            self.dims.n_text_head,
            self.dims.n_text_layer,
        )

    def embed_audio(self, mel: torch.Tensor):
        return self.encoder.forward(mel)

    def logits(self, tokens: torch.Tensor, audio_features: torch.Tensor):
        return self.decoder.forward(tokens, audio_features)

    def forward(self, mel: torch.Tensor, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.decoder(tokens, self.encoder(mel))

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def is_multilingual(self):
        return self.dims.n_vocab == 51865

    def install_kv_cache_hooks(self, cache: Optional[dict] = None):
        """
        The `MultiHeadAttention` module optionally accepts `kv_cache` which stores the key and value
        tensors calculated for the previous positions. This method returns a dictionary that stores
        all caches, and the necessary hooks for the key and value projection modules that save the
        intermediate tensors to be reused during later calculations.

        Returns
        -------
        cache : Dict[nn.Module, torch.Tensor]
            A dictionary object mapping the key/value projection modules to its cache
        hooks : List[RemovableHandle]
            List of PyTorch RemovableHandle objects to stop the hooks to be called
        """
        cache = {**cache} if cache is not None else {}
        hooks = []

        def save_to_cache(module, _, output):
            if module not in cache or output.shape[1] > self.decoder.positional_embedding.shape[0]:
                cache[module] = output  # save as-is, for the first token or cross attention
            else:
                previous = cache[module]
                if (previous.shape[0] != output.shape[0] or previous.shape[2:] != output.shape[2:]
                        or previous.shape[1] + output.shape[1] > self.decoder.positional_embedding.shape[0]):
                    raise ValueError("Whisper key/value cache exceeds decoder context or has mismatched dimensions")
                size = (previous.numel() + output.numel()) * torch.promote_types(previous.dtype, output.dtype).itemsize
                check_allocation(size, output.device, "Whisper decoder cache growth")
                cache[module] = torch.cat([previous, output], dim=1).detach()
            return cache[module]

        def install_hooks(layer: nn.Module):
            if isinstance(layer, MultiHeadAttention):
                hooks.append(layer.key.register_forward_hook(save_to_cache))
                hooks.append(layer.value.register_forward_hook(save_to_cache))

        self.decoder.apply(install_hooks)
        return cache, hooks


    transcribe = transcribe_function
