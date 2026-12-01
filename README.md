<div align="center">

[![中文](https://img.shields.io/badge/语言-简体中文-red?style=for-the-badge)](./README.md)
[![English](https://img.shields.io/badge/Language-English-blue?style=for-the-badge)](./README.en.md)

</div>

# Element KandinskySR

适用于 ComfyUI 的一步式 x2 和 x4 图像超分辨率工具，由 [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) 强力驱动。单一 45 亿参数的 Kandinsky 5 Transformer 同时支持两种放大倍数；其文本塔（text tower）和交叉注意力机制已被预烘焙（pre-baked）进小型的时间步（per-timestep）表格中，因此**无需提示词，也无需文本编码器**。每个 1024 px 的输出图块通过 FLUX VAE 进行编码，一步修正后解码。

同一扩展还提供**独立的视频超分节点**，基于 [Kandinsky 6.0 VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers)（蒸馏 2 步 π-Flow-DX），支持 x2、x2.25 和 x4 视频放大。视频节点与图像节点完全分开，互不影响。

[![Kandinsky Lab](https://img.shields.io/badge/Kandinsky%20Lab-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/kandinskylab/kandinsky-image-sr)
[![Weights](https://img.shields.io/badge/ImageSR%202.0-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

<img width="1729" height="966" alt="image" src="https://github.com/user-attachments/assets/d541099c-a030-4967-834e-18dd90f90162" />

> [!IMPORTANT]  
> 虽然官方提供了 [Kandinsky ComfyUI 节点](https://github.com/kandinskylab/kandinsky-image-sr/tree/main/comfyui)，但它需要安装 `diffusers` 库，这经常会导致严重的依赖冲突，并破坏你 ComfyUI 环境中的其他节点。本仓库是独立的替代方案。
> 
> * **🚫 告别强依赖**：完全基于 ComfyUI 原生的 `torch` 和 attention 栈重写。**无需安装 `diffusers`。**
> * **⚡ 性能优化**：深度集成 ComfyUI 内存管理器，显存控制更安全；内置 1024px 无缝平铺，支持可选的 `torch.compile` 加速。
> * **🛠️ 更好的体验**：首次运行自动下载模型，支持通过 ComfyUI Manager 轻松安装。

## 功能特性

- **x2 和 x4 放大** - 支持任意尺寸的 `IMAGE` 输入；批次图像将逐张进行放大
- **自动下载模型** - 加载器会在首次运行时从 Hugging Face 获取检查点（权重）
- **零额外依赖** - Transformer 基于 ComfyUI 自身的 torch 和 attention 重新实现；无需 Diffusers
- **ComfyUI 内存管理** - 模型通过 ComfyUI 的模型管理器进行加载和卸载
- **无缝平铺** - 使用边界感知的汉宁窗（Hanning windows）混合 1024px 输出图块，与参考管线完全一致
- **创造力控制** - 支持模型为每种放大倍数预设的九种校准强度
- **可选的 torch.compile** - 经过短暂的首次编译后，Transformer 速度提升约 30%
- **视频超分** - 独立节点，x2 / x2.25 / x4；按 24 fps 对齐帧，按 `segment_frames` 分窗处理（默认 361 帧 / 15 秒一段）并做段间锚定，不截断、输出帧数保持不变；相邻图块用汉宁窗融合
- **尺度匹配的潜空间放大器** - 2x 和 2.25x 使用 `2x` 权重，4x 使用 `4x` 权重，加载器按需只载入一个

## 节点

| 节点 | 描述 |
|------|-------------|
| **Element_KandinskySR Model Loader** | 下载（如有需要）并加载 Transformer 和 FLUX VAE |
| **Element_KandinskySR Upscale** | 将图像放大 x2 或 x4 |
| **Element_KandinskySR Video Model Loader** | 下载（如有需要）并加载视频 SR DiT、3D KVAE 和潜空间放大器 |
| **Element_KandinskySR Video Upscale** | 将视频帧放大 x2、x2.25 或 x4 |

前两个图像节点归类在 `Element_KandinskySR` 类别下，两个视频节点归类在 `Element_KandinskySR/Video` 类别下。

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/supElement/ComfyUI_Element_KandinskySR.git
cd ComfyUI_Element_KandinskySR
pip install -r requirements.txt
```

或在 ComfyUI Manager 中搜索 `ComfyUI_Element_KandinskySR`。

## 模型文件与目录结构

首次执行时，**Element_KandinskySR Model Loader** 将自动从 [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) 下载两个必需的权重文件。

如果你更愿意手动管理模型，请确保文件放置在如下所示的精确目录结构中：

```text
📂 ComfyUI/
└── 📂 models/
    └── 📂 kandinsky_sr/
        └── 📂 Kandinsky-ImageSR-2.0/
            ├── 📂 transformer/
            │   └── 📄 diffusion_pytorch_model.safetensors (约 7.9 GB)
            └── 📂 vae/
                └── 📄 diffusion_pytorch_model.safetensors (约 160 MB)
```

**必需的文件：**
*   `.../transformer/diffusion_pytorch_model.safetensors` (7.9 GB)
*   `.../vae/diffusion_pytorch_model.safetensors` (160 MB)

> **手动安装注意事项：**
> 如果你已手动放置了文件，请将 **Element_KandinskySR Model Loader** 节点中的 `download_if_missing` 选项设置为 **`False`**（取消勾选），以防止节点尝试重新下载它们。

### 视频超分模型（Kandinsky 6.0 VSR 2.0）

**Element_KandinskySR Video Model Loader** 在首次执行时从 [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) 下载完整 Diffusers 捆绑包（合计约 17.4 GB）。这必须是一个完整捆绑包，三个组件及其 `config.json` 缺一不可；如果手动下载，请保持目录结构：

```text
📂 ComfyUI/
└── 📂 models/
    └── 📂 kandinsky_sr/
        └── 📂 Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/
            ├── 📄 model_index.json
            ├── 📂 transformer/
            │   ├── 📄 diffusion_pytorch_model.safetensors (约 3.2 GB)
            │   └── 📄 config.json
            ├── 📂 vae/
            │   ├── 📄 diffusion_pytorch_model.safetensors (约 7.0 GB)
            │   └── 📄 config.json
            ├── 📂 latent_upscaler/
            │   ├── 📄 diffusion_pytorch_model.safetensors (约 7.3 GB)
            │   └── 📄 config.json
            └── 📂 scheduler/
                └── 📄 scheduler_config.json
```

采样设置（π-Flow 网格、shift、起始噪声）在加载时从 `transformer/config.json` 和 `scheduler/scheduler_config.json` 读取，因此不要只保留权重文件。`latent_upscaler` 的 `2x` 和 `4x` 两个模型都在同一个权重文件里，加载器只实例化所选的那一个。

## 设置说明

- `upscale_factor`（放大倍数）：4 或 2。模型对两者均进行了训练。
- `creativity`（创造力）：（0 到 8，默认 4）：校准后的一步强度。较低的值更接近输入原图；较高的值会创造更多纹理。
- `overlap`（重叠度）：（默认 0.25）：图块重叠度。值越大，接缝越平滑，但速度越慢。
- `tile_batch_size`（图块批次大小）：（默认 1）：一起处理的图块数量。模型受计算限制，因此更大的批次只会增加显存占用。
- `precision`（精度）：`bf16` 与参考一致；`fp32` 会使内存翻倍。
- `attention`（注意力机制）：`auto` 遵循 ComfyUI 的注意力设置；`sdpa` 和 `sage` 强制使用指定的方式。
- `torch_compile`：需要 Triton（Windows 上为 `triton-windows`）。

模型是确定性的：没有噪声，因此没有随机种子（seed）。

### 视频超分设置说明

- `latent_upscaler`（加载器选项）：`2x` 用于 2x 和 2.25x，`4x` 用于 4x。两者不能同时加载；图像放大节点不使用它。
- `attention`（加载器选项）：默认 `auto`，遵循 ComfyUI 的注意力设置（全量、精确注意力，计算量随片段长度按平方增长）；`sdpa` 强制 PyTorch SDPA；`sage` 使用 SageAttention（需安装）；`nabla` 为检查点自带的稀疏 NABLA 注意力，361 帧级别长片段明显更省计算，首次运行会编译内核。全量注意力与 NABLA 的显存都随 token 数近似线性增长，所以显存差别不大；差别主要在耗时和“精确 vs 近似”上。
- `upscale_factor`（放大倍数）：`2`、`2.25` 或 `4`，默认 `2.25`。2.25x 会先在像素空间双线性放大 1.125 倍，再走 2x 图块流程。
- `seed`（随机种子）：起始退化噪声的种子；每个图块使用 `seed + 图块序号`，因此结果是随机的。
- `lq_noise_multiplier`（起始噪声倍率）：乘以检查点自带的 `lq_noise_scale`（本捆绑包为 0.7，ddpm）：起点 = √(1−s²)·latent + s·噪声，`s = 0.7 × 倍率`。1.0 为训练值（信号 0.71、噪声 0.70）；0.5 时 s=0.35（信号 0.94、噪声 0.35，噪声能量为 1/4），结果更贴近放大后的 latent、纹理更少更平滑，但偏离训练分布；0 为无噪声起点，seed 不再起作用；约 1.43 以上 s 被截断为 1（纯噪声起点），再增大没有变化。
- `shift`（时间偏移）：π-Flow 采样器的时间重参数化 `σ = shift·t/(1+(shift−1)·t)`，决定第二次 DiT 调用的噪声水平和策略网格的铺开方式。默认 `5.0`，与捆绑包 `scheduler_config.json` 一致；填其他值即覆盖。蒸馏策略按 5.0 训练，偏离会离开其时间网格，建议只做小幅试验（如 3–6）并同 seed 对比。
- `overlap`（重叠度）：默认 0.2，与参考一致；值越大接缝越平滑，但速度越慢。
- `tiles_batch_size`（图块批次大小）：默认 1；一起去噪的图块会拼成一个批次，每多一个图块显存近似翻倍（361 帧时单个图块约 7 GB）。
- `frame_rate`（帧率）：输入视频的帧率。高于 24 fps 会按固定步长抽帧到 24 fps，低于 24 fps 保留原帧率（会略微偏离训练分布）。输出帧率由节点的 `frame_rate` 输出给出。
- `segment_frames`（分段帧数）：默认 361（= `1 + 8×45`，24 fps 下 15 秒），取值 1、9、…、361（`1 + 8k` 网格，步进 8）。KVAE 的时间压缩因子为 4，片段帧数必须是 `1 + 8k`，所以步进为 8。超过该长度的视频会被切成多个窗口逐段跑完整流程（编码 → latent 放大 → DiT → 解码），不再截断；窗口越短，DiT 激活显存越低（随帧数近似线性），代价是每段固定的模型装卸开销与接缝数量增加。
- `context_frames`（段间锚定帧数）：默认 32（24 fps 下 1.3 秒），取值 0、8、…、352（步进 8）。除首段外，上一窗口末尾的**超分结果 latent** 会按相同的 latent 相位写进当前窗口开头的锚定区，在最后一步低噪声去噪前注入并锁定到输出，让新帧从上一段的超分画面继续，而不是从原视频冷启动；干净 latent 在高噪声阶段对蒸馏 SR 模型是分布外输入，会让接缝变糙，所以只在末步注入。窗口步长会对齐到 4 的倍数，实际重叠帧数是 `context_frames` 向上取到 `1 + 4k` 的值（默认 32 实际为 33 帧），每段新增帧数 = `segment_frames − 实际重叠帧数`。锚定区的输出不保留——该区间沿用上一窗口的画面，不做任何融合（两段渲染结果叠加交叉淡化会出现重影）；0 表示不锚定、段间硬切。
- 视频节点接收 `IMAGE` 帧批次，输出放大后的 `IMAGE` 帧和帧率，可直接接 `CreateVideo`；音频不经过本节点，直接从加载视频节点接到 `CreateVideo` / `SaveVideo`。

**分段与帧数**：整段视频先按 `frame_rate` 抽帧到 24 fps；抽帧后的帧数不是 `1 + 8k` 时，尾部复制最后一帧补齐（最多 7 帧），处理完再从输出裁掉补齐的帧，所以输出帧数等于抽帧后的帧数，不截断也不丢帧（输出帧率见 `frame_rate`）。补齐后按 `segment_frames` 切成多个窗口：每个窗口都是 `1 + 8k` 帧，末尾窗口向上对齐以保证正好结束在最后一帧。段间锚定见 `context_frames`。音频不经过本节点：输出时长与原视频一致，把加载视频节点的 audio 直接接到 `CreateVideo` / `SaveVideo` 即可。三套权重合计约 17.4 GB，节点按阶段依次把它们放上显卡（KVAE 编码 → latent upscaler → DiT 去噪 → KVAE 解码），峰值只算当前阶段的一个模型加激活，16 GB 显存可以运行；加载 `2x` 时会丢弃只供 4x 使用的主干，latent upscaler 常驻权重约 1.5 GB。KVAE 解码直接以权重精度 bf16 运行、不套 `autocast`（否则归一化会被提升为 fp32，之后每个卷积缓冲都跟着变 fp32，显存翻倍而对计算没有收益），并按单个 latent 帧分段；512x768 图块的解码峰值约 12 GB（含权重与显存缓存），512x768 图块加 5 个 latent 帧实测约 2.4 秒。

## 性能表现

在 RTX PRO 6000 Blackwell Max-Q 上测量（bf16，开启 `torch_compile`，模型已加载）：

| 输入尺寸 | 输出尺寸 | 图块数 | 耗时 |
|---|---|---|---|
| 256x256 | x4, 1024x1024 | 1 | 0.6 秒 |
| 512x512 | x2, 1024x1024 | 1 | 0.7 秒 |
| 512x512 | x4, 2048x2048 | 9 | 4.6 秒 |
| 600x400 | x4, 2400x1600 | 6 | 3.4 秒 |
| 1024x1024 | x2, 2048x2048 | 9 | 4.9 秒 |
| 1024x1024 | x4, 4096x4096 | 25 | 10 秒 |
| 2048x2048 | x2, 4096x4096 | 25 | 12 秒 |

- 每个图块的 Transformer 耗时约 0.2 秒，加上 0.25 秒的 VAE 编码和解码时间。如果未开启 `torch_compile`，Transformer 每个图块约需 0.28 秒。
- 当 `tile_batch_size` 为 1 时（7.9 GB 权重），峰值显存约为 11 GB。批次中每增加一个图块，显存占用增加约 2.5 GB。

## 许可证

MIT 许可证，与原版 Kandinsky ImageSR 2.0 代码和权重保持一致。捆绑的 VAE 来自 FLUX.1-schnell（Apache-2.0）。视频部分的 `kandinsky6_vsr/` 移植自官方 Kandinsky 6.0 VSR 的 ComfyUI 实现（MIT / Apache-2.0），视频权重为 MIT；完整声明见 `THIRD_PARTY_NOTICES.md`。
