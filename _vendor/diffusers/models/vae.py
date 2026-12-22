"""SD VAE ft-mse inference only, adapted from Diffusers 0.39.0.

Copyright 2026 The HuggingFace Team. Apache-2.0, see ../LICENSE.
The SD VAE graph is fixed to the local 1.6 checkpoint. Training, hub and
optional processor paths are omitted. Shape and key checks are strict.
"""
import json
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

from . import ModelMixin
from ..configuration_utils import ConfigMixin, register_to_config
from ...._offline_memory import check_allocation


def norm(width):
    return nn.GroupNorm(32, width, eps=1e-6)


def conv(a, b, **kw):
    return nn.Conv2d(a, b, kernel_size=3, padding=1, **kw)


class ResnetBlock2D(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.norm1, self.conv1 = norm(a), conv(a, b)
        self.norm2, self.conv2 = norm(b), conv(b, b)
        self.conv_shortcut = nn.Conv2d(a, b, 1) if a != b else None

    def forward(self, x):
        y = self.conv1(F.silu(self.norm1(x)))
        y = self.conv2(F.silu(self.norm2(y)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + y


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.group_norm = norm(width)
        self.to_q = nn.Linear(width, width)
        self.to_k = nn.Linear(width, width)
        self.to_v = nn.Linear(width, width)
        self.to_out = nn.ModuleList([nn.Linear(width, width)])

    def forward(self, x):
        n, c, h, w = x.shape
        seq = self.group_norm(x.reshape(n, c, h*w)).transpose(1, 2)
        q, k, v = (proj(seq).unsqueeze(1) for proj in (self.to_q, self.to_k, self.to_v))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        y = self.to_out[0](y.squeeze(1).to(q.dtype))
        return y.transpose(1, 2).reshape(n, c, h, w) + x


class Mid(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(width, width), ResnetBlock2D(width, width)])
        self.attentions = nn.ModuleList([Attention(width)])

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Resize(nn.Module):
    def __init__(self, c, down):
        super().__init__()
        self.down = down
        self.conv = nn.Conv2d(c, c, 3, stride=2) if down else conv(c, c)

    def forward(self, x):
        if self.down:
            return self.conv(F.pad(x, (0, 1, 0, 1)))
        check_allocation(x.numel()*x.element_size()*8, x.device, "SD VAE upsample and convolution")
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Level(nn.Module):
    def __init__(self, a, b, layers, down, resize):
        super().__init__()
        self.resnets = nn.ModuleList(ResnetBlock2D(b if i else a, b) for i in range(layers))
        if resize:
            setattr(self, "downsamplers" if down else "upsamplers", nn.ModuleList([Resize(b, down)]))

    def forward(self, x):
        for layer in self.resnets:
            x = layer(x)
        for resize in getattr(self, "downsamplers", ()) or getattr(self, "upsamplers", ()):
            x = resize(x)
        return x


class Stack(nn.Module):
    def __init__(self, widths, layers, down):
        super().__init__()
        self.down = down
        self.conv_in = conv(3 if down else 4, widths[0])
        if not down:
            self.mid_block = Mid(widths[0])
        levels = nn.ModuleList(Level(widths[max(i-1, 0)], width, layers, down, i != len(widths)-1)
                               for i, width in enumerate(widths))
        if down:
            self.down_blocks = levels
            self.mid_block = Mid(widths[-1])
        else:
            self.up_blocks = levels
        self.conv_norm_out = norm(widths[-1])
        self.conv_out = conv(widths[-1], 8 if down else 3)

    def forward(self, x):
        x = self.conv_in(x)
        if not self.down:
            x = self.mid_block(x)
        for layer in (self.down_blocks if self.down else self.up_blocks):
            x = layer(x)
        if self.down:
            x = self.mid_block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class Posterior:
    def __init__(self, stats):
        self.mean, logvar = stats.chunk(2, dim=1)
        self.logvar = logvar.clamp(-30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)

    def sample(self, generator=None):
        device = self.mean.device
        source = generator.device if generator is not None else device
        check_allocation(3*self.mean.numel()*self.mean.element_size(), device, "SD VAE posterior")
        noise = torch.randn(self.mean.shape, generator=generator, device=source, dtype=self.mean.dtype)
        return self.mean + self.std * noise.to(device)


def convert_state(state):
    # Old sd-vae-ft-mse names predate the to_q/to_k/to_v naming.
    def convert(name):
        for old, new in (("query", "to_q"), ("key", "to_k"), ("value", "to_v"), ("proj_attn", "to_out.0")):
            name = name.replace(".attentions.0." + old + ".", ".attentions.0." + new + ".")
        return name
    result = {convert(k): v for k, v in state.items()}
    if len(result) != len(state):
        raise ValueError("Ambiguous VAE attention names")
    return result


class AutoencoderKL(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(self, block_out_channels, layers_per_block, in_channels=3, out_channels=3, latent_channels=4,
                 act_fn="silu", norm_num_groups=32, sample_size=256, down_block_types=None, up_block_types=None,
                 scaling_factor=0.18215, shift_factor=0):
        super().__init__()
        n = len(block_out_channels)
        if ((in_channels, out_channels, latent_channels, act_fn, norm_num_groups) != (3, 3, 4, "silu", 32)
                or (down_block_types and list(down_block_types) != ["DownEncoderBlock2D"]*n)
                or (up_block_types and list(up_block_types) != ["UpDecoderBlock2D"]*n)):
            raise ValueError("Expected SD VAE ft-mse configuration")
        self.encoder = Stack(block_out_channels, layers_per_block, True)
        self.decoder = Stack(block_out_channels[::-1], layers_per_block+1, False)
        self.quant_conv = nn.Conv2d(8, 8, 1)
        self.post_quant_conv = nn.Conv2d(4, 4, 1)
        self.use_slicing = False

    @classmethod
    def from_pretrained(cls, directory, *, local_files_only, use_safetensors, torch_dtype):
        if not local_files_only or not use_safetensors:
            raise ValueError("Only local SD VAE safetensors are supported")
        root = Path(directory)
        cfg = json.loads((root/"config.json").read_bytes())
        if cfg.get("block_out_channels") != [128, 256, 512, 512] or cfg.get("layers_per_block") != 2:
            raise ValueError("Unexpected SD VAE ft-mse model dimensions")
        path = root/"diffusion_pytorch_model.safetensors"
        check_allocation(2*path.stat().st_size, "cpu", "SD VAE weights")
        with torch.device("meta"):
            model = cls.from_config(cfg)
        state = convert_state(load_file(str(path), device="cpu"))
        model.load_state_dict(state, strict=True, assign=True)
        return model.to(dtype=torch_dtype).eval()

    def enable_slicing(self):
        self.use_slicing = True

    def disable_slicing(self):
        self.use_slicing = False

    def encode(self, x):
        # The caller checks the complete 16-frame VAE working set before each call.
        if self.use_slicing and x.shape[0] > 1:
            check_allocation(x.numel()*x.element_size(), x.device, "VAE encode slices")
            features = torch.cat([self.encoder(t) for t in x.split(1)])
        else:
            features = self.encoder(x)
        return SimpleNamespace(latent_dist=Posterior(self.quant_conv(features)))

    def decode(self, z):
        def decode_one(x):
            return self.decoder(self.post_quant_conv(x))
        if self.use_slicing and z.shape[0] > 1:
            check_allocation(z.numel()*z.element_size()*64, z.device, "VAE decode slices")
            result = torch.cat([decode_one(t) for t in z.split(1)])
        else:
            result = decode_one(z)
        return SimpleNamespace(sample=result)
