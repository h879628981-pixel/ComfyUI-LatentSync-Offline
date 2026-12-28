# ComfyUI LatentSync 1.6 Offline · 0.3.4

给一段人物视频换上新配音，让画面中的嘴型跟随新台词。输入视频帧和一条音轨，输出原画幅的视频帧和这条配音。适合单人讲话、译制配音和台词重录。请使用获得授权的素材，分享时注明合成内容。

[English guide](#english-guide) · [上游项目与演示](https://github.com/ByteDance/LatentSync) · [论文](https://arxiv.org/abs/2412.09262) · [模型权重](https://huggingface.co/ByteDance/LatentSync-1.6) · [依赖与许可](PACKAGING.md)

> **从 GitHub 安装请先[准备原生库](#离线安装和权重)。** 仓库保留推理源码、配置、必要的小资源与许可。GitHub 的 Source code ZIP 与 `git clone` 都省略了约 427 MiB 的 OpenCV 和 ONNX Runtime 动态库。已有完整离线包的用户只需准备模型。

### 0.3.4 更新

对嘴节点增加可选的片头、片尾渐变。它们是这个封装新增的后处理参数。两个值默认都是 0，旧工作流无需补参数。渐变只混合同一时刻的原画面和人脸还原后的画面，不改变配音、帧数或推理步数。

### 0.3.3 更新

- 依赖放在节点自己的 `_vendor/` 下。Diffusers 和 InsightFace 仅保留本节点使用的推理代码，另有 OmegaConf、ANTLR、ffmpeg-python、OpenCV 和 ONNX Runtime GPU 的适配代码。DeepCache 继续随包提供。
- 每次采样单独启动一个工作进程加载 OpenCV 和 ONNX Runtime，检查检测和关键点模型的 CUDA 设备。采样结束或异常退出时回收工作进程。
- 沿用 0.3.2 的节点 ID、参数默认值、输出顺序和模型目录。旧工作流可直接复用。

## 第一次使用

在 ComfyUI 的 **LatentSync** 分类下添加 **LatentSync 1.6 加载** 和 **LatentSync 1.6 对嘴**。另备一个能输出 `VHS_VIDEOINFO` 的视频读取器、一个音频读取器和一个视频合成器。

| 从哪里接 | 接到哪里 | 注意事项 |
| --- | --- | --- |
| 加载节点的 `pipeline` | 对嘴的 `pipeline` | 保留 1.6 的默认模型选项 |
| 视频读取器的 RGB 帧 | 对嘴的 `images` | 读取时实际转换为 25 fps，保留原画幅 |
| 同一读取器的帧数和视频信息 | 对嘴的 `frame_count` 和 `video_info` | 帧数要等于解码出的图片数，填 0 不会自动推断 |
| 新配音的 `AUDIO` | 对嘴的 `audio` | 一条非空音轨，可含多个声道 |
| 对嘴输出的 `images` 和 `audio` | 视频合成器的画面与声音 | 按 25 fps 编码，避免接回原视频的声音 |

**先用一段 3.84 秒的配音试跑。** 在 25 fps 下，输出应为 96 帧。采样器四个输出按顺序为画面、实际输出帧数、传入的配音、更新后的视频信息。后续节点需要时长或帧数时，取对嘴节点的输出。

输出帧数按配音时长乘以 25 向上取整。视频更长时只取开头所需的帧，视频更短时按正序、倒序交替复用。比如只有 3 帧时，前 6 帧依次取 1、2、3、3、2、1。要保留原动作节奏，尽量让视频和配音等长。

## 怎样调参数

| 参数 | 节点默认值 | 建议起点与调整方法 |
| --- | --- | --- |
| `inference_steps` | 20 | 先跑 20 步。可选 1–50，增加步数会延长去噪时间 |
| `guidance_scale` | 1.5 | 范围 1.0–3.0。嘴型跟随不足时可小幅调高，脸部变形或抖动时调低 |
| `resolution` | 512 | 固定的人脸裁剪边长。处理后贴回原画面，输入视频无需缩成正方形 |
| `seed` | 1247 | 比较效果时固定种子，每次只改一个参数 |
| `enable_deepcache` | 关闭 | 加速时打开。对细节敏感时，保留一份关闭缓存的结果作对照 |
| `deepcache_interval` | 2 | 开启后可选 2 或 3。建议先试 3，若口部细节有变化，改为 2 或关闭 |
| `edge_head` | 0 | 从原画面逐渐过渡到对嘴画面的帧数。25 帧为 1 秒 |
| `edge_tail` | 0 | 从对嘴画面逐渐过渡回原画面的帧数。25 帧为 1 秒 |

两端分别设置非负整数。0 关闭这一端的渐变，1 只保留端点的原画面。每端最多覆盖成片全长，重叠时取较小的对嘴画面权重。例如 96 帧的成片设置两端各 25 帧，第 1 帧和第 96 帧为原画面，第 13 帧和第 84 帧各混合一半，第 25 到 72 帧保持完整对嘴效果。若台词从首帧开始，建议关闭片头渐变。

**建议先跑 20 步，引导强度设为 1.5，种子设为 1247，开启 DeepCache 并选择间隔 3。** 一次处理最多 16 帧，96 帧分成 6 组，每组独立去噪。DeepCache 在组内复用部分特征，组间清空缓存。

## 离线安装和权重

目标环境为 **Linux x86_64、CPython 3.12、NumPy 2、CUDA 13**。ComfyUI 需提供兼容的 PyTorch、torchvision、cuDNN 和[基础依赖](PACKAGING.md)。推理时不联网，不执行安装器。升级前先停止 ComfyUI，避免在旧目录上覆盖安装。

### 从 GitHub 源码准备

在联网的准备机上运行以下命令。下载只取两个指定的 Linux wheel，不会安装到 Python 环境。准备工具使用 Python 3.11 或更高版本，运行节点仍需 Python 3.12。

```bash
git clone https://github.com/h879628981-pixel/ComfyUI-LatentSync-Offline.git comfyui-latentsync-offline
cd comfyui-latentsync-offline
python -m pip download --only-binary=:all: --no-deps --dest .wheels \
  --platform manylinux_2_28_x86_64 --implementation cp --python-version 312 --abi cp312 \
  opencv-python-headless==5.0.0.93 onnxruntime-gpu==1.29.0
python -IB tools/prepare_native.py --wheel-dir .wheels
python -IB tools/prepare_native.py --check
```

工具校验[两个 wheel 的 SHA-256](_vendor/SOURCES.json)，只将[清单](tools/native.sha256)指定的 21 个文件写入 `_vendor/`。看到 `Verified 21 native libraries` 即可。已有对应 wheel 时，跳过下载，把 `.wheels` 换成存放它们的目录。重复执行会校验已存在的文件，遇到摘要不符会停止。

将准备好的目录放到 `ComfyUI/custom_nodes/comfyui-latentsync-offline/`，保留 `_vendor/` 中的动态库。无需复制 `.git/` 和 `.wheels/`。动态库由 Git 忽略，直接使用 `git archive` 会再次漏掉它们。

### 使用已备好的完整离线包

核对分发方提供的版本和摘要后解压到同名目录。目录第一层应包含 `__init__.py` 和 `_vendor/`，其中已有 `cv2/cv2.abi3.so`、`opencv_python_headless.libs/` 和 `onnxruntime/capi/` 下的动态库。此时可跳过上述源码准备步骤。

### 模型目录

将以下 6 个文件放在 ComfyUI 实际使用的模型目录中，保留大小写和子目录。调度器配置、人脸遮罩和 `stage2_512.yaml` 已随包提供。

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

主权重与 Whisper Tiny 来自 [LatentSync 1.6](https://huggingface.co/ByteDance/LatentSync-1.6)，其余文件见 [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) 和 [InsightFace](https://github.com/deepinsight/insightface)。使用前请分别核对权重的许可。升级旧版时先停止 ComfyUI，只保留一份插件，重启后原工作流仍可使用原节点 ID。

人脸模型使用只含上述两个 ONNX 文件的目录，带有 `manifest.json` 的模型包不受支持。请先阅读 [InsightFace 随附说明](_vendor/insightface/LICENSE)，按实际用途确认预训练模型授权。所有模型均需独立准备。

## 相对 ByteDance 原版的改动

基于 [ByteDance LatentSync 推理代码](https://github.com/ByteDance/LatentSync/tree/a229c3948406bc2cf6eaf4873e662e70c6a04746)。沿用 Whisper 语音特征、音频引导的扩散模型和 512 × 512 人脸处理流程。下表列出 ComfyUI 适配版改动。

| 环节 | 适配版的处理 |
| --- | --- |
| 读写音视频 | 将上游按文件路径运行的推理流程拆成 `LatentSyncLoader` 和 `LatentSyncSampler`。通过张量传递数据，读取和编码由工作流负责 |
| 音频对齐 | 根据原配音的采样点数计算目标帧数。只把推理用的副本混成 16 kHz 单声道，输出保留输入配音的采样率和声道 |
| 模型装卸 | 先在 CPU 构建 UNet、VAE、Whisper Tiny，再交给同一个 ComfyUI `ModelPatcher` 管理，支持统一加载和卸载 |
| 内存与显存 | 大块分配前检查可用资源。按索引复用原帧，每组处理完直接贴回预分配的输出缓冲区，减少长片反复拼接的开销 |
| 进度和中断 | 去噪时报告进度并检查取消请求。DeepCache 挂载失败时回滚，结束或中断时恢复原方法并清理缓存 |

## 常见问题

- **能看到节点，采样却报动态库缺失。** 注册节点时不会加载原生库。从 GitHub 安装的用户可先在插件目录运行 `python -IB tools/prepare_native.py --check`。如果校验通过，继续检查 Python 版本、CUDA 和 cuDNN。单独全局安装 OpenCV 或 ONNX Runtime 无法补齐私有路径。

- **嘴型在动，其他动作却像定格了。** 检查视频读取器是否只读了一帧。若该读取器用 `frame_limit=0` 表示读全片，就保持 0。对嘴节点的 `frame_count` 仍要连接实际帧数。
- **出现 `Expected 25 fps RGB`。** 检查解码后的帧率、RGB 三通道和帧数。裁剪或抽帧后也要同步更新元数据。
- **出现 `Face not detected` 或嘴型换了人。** 每帧选择符合条件的最大人脸，没有跨帧身份跟踪。请裁掉无脸镜头，避开长时间遮挡和多人交叉。
- **出现 `Missing local model`。** 按报错中的完整路径检查文件，尤其要确认 VAE 的配置和权重在同一目录。
- **长视频触发内存预检。** 节点没有额外的固定时长或整帧分辨率上限。读取器先解码输入，采样器仍会返回完整的 `IMAGE` 批次。仅 96 帧 1080p 的 RGB 浮点输出就约占 2.22 GiB，另需输入和编码空间。可先缩短素材或降低读取分辨率。显存紧张时也可尝试关闭 DeepCache。

## English guide

Two ComfyUI nodes for synchronizing a face in a video with an audio track using LatentSync 1.6. Use media you have permission to edit. Label synthetic results when you share them.

### Changes from upstream

This adapter takes the [ByteDance LatentSync inference pipeline](https://github.com/ByteDance/LatentSync/tree/a229c3948406bc2cf6eaf4873e662e70c6a04746) and connects it to ComfyUI. It accepts decoded tensors. Supply a separate video reader, audio reader and encoder in the workflow.

- `LatentSyncLoader` builds the UNet, VAE and Whisper Tiny on the CPU and registers them with one ComfyUI ModelPatcher. ComfyUI can load and offload all three together.
- `LatentSyncSampler` processes up to 16 frames at a time and writes restored frames into a single output buffer. It reuses source frames by index for longer audio.
- The bundled DeepCache helper clears its features between windows and restores the original methods after completion or interruption. No separate DeepCache wheel is required.

### Installation and model directory

Use Linux x86_64, CPython 3.12, NumPy 2 and CUDA 13 with the [host requirements](PACKAGING.md). Version 0.3.4 appends two optional edge controls to the 0.3.3 sampler. Each sampling job loads OpenCV and ONNX Runtime in its own worker and checks the CUDA device for both face models.

**GitHub clones and source archives omit the native libraries.** From the repository root, run the following on a connected preparation machine. Only the download step needs network access.

```bash
python -m pip download --only-binary=:all: --no-deps --dest .wheels \
  --platform manylinux_2_28_x86_64 --implementation cp --python-version 312 --abi cp312 \
  opencv-python-headless==5.0.0.93 onnxruntime-gpu==1.29.0
python -IB tools/prepare_native.py --wheel-dir .wheels
python -IB tools/prepare_native.py --check
```

The helper verifies the pinned wheels and restores 21 files under `_vendor/` without installing Python packages. You can supply an existing wheel directory instead. Transfer the prepared tree, including the ignored shared libraries, to `custom_nodes/comfyui-latentsync-offline/`. Leave out `.git/` and `.wheels/`. If you already have a complete offline bundle with those libraries, verify its digest and extract it to a clean directory instead.

Place the following files under the configured ComfyUI models directory before starting ComfyUI. The loader checks these exact paths and never downloads missing weights. The scheduler, UNet configuration and face mask ship with the package.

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

### Workflow

1. Connect the **LatentSync 1.6 Loader** output to the **LatentSync 1.6 Lip Sync** pipeline input.
2. Feed a 25 fps RGB IMAGE batch, its frame count and VHS_VIDEOINFO, plus a separate AUDIO track. A compatible video loader must supply the metadata. Keep a single face visible in each source frame.
3. Use 20 steps, guidance scale 1.5, 512 px face crops and a fixed seed for comparisons. For acceleration set `enable_deepcache=true` and `deepcache_interval=3`. DeepCache reuses features and can change fine details. Existing graphs retain the previous defaults of off and interval 2.
4. Connect the four outputs to your downstream workflow in the order IMAGE, frame count, original AUDIO and updated video metadata. Encode at 25 fps. The audio controls duration. Shorter video plays forward and backward to fill the target.

Optionally set `edge_head` and `edge_tail` in frames at 25 fps. Each defaults to zero (disabled). One frame keeps the outermost source frame. Longer fades blend linearly after restoration. Overlapping fades use the smaller generated-frame weight. Audio and frame count stay unchanged.

### Input requirements and memory

Feed 25 fps RGB frames and a single nonempty audio track with a positive sample rate. The model processes 512 × 512 face crops and restores them at the source frame size. The sampler downmixes and resamples a copy of the audio to 16 kHz, preserves the original audio for output and rounds the duration up to the next video frame. Whisper processes long audio in successive 30-second windows.

Version 0.3.1 removed the fixed duration, frame count, frame size, pixel count, sample rate and channel count ceilings. The input reader controls file size and decoding. The sampler sees only decoded data and checks available RAM and VRAM before large allocations. A compressed file can expand substantially before the sampler runs. The full float32 RGB output alone needs `frames × width × height × 12` bytes, about 2.23 GiB for 96 frames at 1080p.

For a dedicated sequential worker, ComfyUI's `--cache-classic` startup option discards results no longer used by the current graph while allowing unchanged inputs and loaded models to be reused. It affects every workflow in that process. The sampler does not change this setting. DeepCache only reuses features during denoising.

Run the included checks with `python -B -m unittest discover -s tests`. They require no checkpoints. See [packaging notes](PACKAGING.md) for the reference environment, test scope and attribution.
