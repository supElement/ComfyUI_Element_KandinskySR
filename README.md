<div align="center">

[![中文](https://img.shields.io/badge/语言-简体中文-red?style=for-the-badge)](./README.md)
[![English](https://img.shields.io/badge/Language-English-blue?style=for-the-badge)](./README.en.md)

</div>

# Element KandinskySR

适用于 ComfyUI 的 Kandinsky 超分节点集，图像与视频各一套独立节点，模型分开下载，互不依赖。

**图像超分**：一步式 x1 / x2 / x4，由 [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) 驱动。单一 45 亿参数的 Kandinsky 5 Transformer 同时支持这三种倍率（x1 为原分辨率精修）；其文本塔（text tower）和交叉注意力机制已被预烘焙（pre-baked）进小型的时间步（per-timestep）表格中，因此**无需提示词，也无需文本编码器**。每个输出图块（默认 1024 px，可通过 `tile_size` 调整）通过 FLUX VAE 进行编码，一步修正后解码。

**视频超分**：x2 / x2.25 / x4，由 [Kandinsky 6.0 VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers)（蒸馏 2 步 π-Flow-DX）驱动。任意长度的视频都会按 24 fps 对齐帧，再切成相互重叠的窗口逐段处理：段与段之间用锚定 latent 衔接，重叠区做交叉淡化；空间图块用汉宁窗融合。处理不截断视频，输出帧数等于抽帧后的帧数。

两者都是扩散式生成重建，并非逐像素插值放大：模型在放大时会重新生成高频细节，所以画面通常更自然，但在个别情况下会改动原片内容（例如细小物体或文字的形状）。如果希望结果更贴近原片，可以降低图像节点的 `creativity` 或视频节点的 `detail_strength`，并先用一小段素材试跑。

[![Kandinsky Lab](https://img.shields.io/badge/Kandinsky%20Lab-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/kandinskylab/kandinsky-image-sr)
[![Weights](https://img.shields.io/badge/ImageSR%202.0-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

---

<img width="1729" height="966" alt="image" src="https://github.com/user-attachments/assets/d541099c-a030-4967-834e-18dd90f90162" />
<img width="2233" height="741" alt="image" src="https://github.com/user-attachments/assets/76135367-08c9-4770-b1a1-9c7f7e98602a" />

---

> [!IMPORTANT]  
> 虽然官方提供了 [Kandinsky ComfyUI 节点](https://github.com/kandinskylab/kandinsky-image-sr/tree/main/comfyui)，但它需要安装 `diffusers` 库，这经常会导致严重的依赖冲突，并破坏你 ComfyUI 环境中的其他节点。本仓库是独立的替代方案。
> 
> * **🚫 告别强依赖**：完全基于 ComfyUI 原生的 `torch` 和 attention 栈重写。**无需安装 `diffusers`。**
> * **⚡ 性能优化**：深度集成 ComfyUI 内存管理器，显存控制更安全；内置可调尺寸的无缝平铺（默认 1024px），支持可选的 `torch.compile` 加速。
> * **🛠️ 更好的体验**：首次运行自动下载模型，支持通过 ComfyUI Manager 轻松安装。

---

## 功能特性

- **x1、x2 和 x4** - 支持任意尺寸的 `IMAGE` 输入；x1 在原分辨率下重绘细节，批次图像将逐张处理
- **无缝平铺** - 使用边界感知的汉宁窗（Hanning windows）混合输出图块（默认 1024px，可用 `tile_size` 调整）
- **创造力控制** - 支持模型为每种放大倍数预设的九种校准强度
- **可选的 torch.compile** - 经过短暂的首次编译后，Transformer 速度提升约 30%
- **视频超分** - 独立节点，x2 / x2.25 / x4；按 24 fps 对齐帧（高帧率抽帧、低帧率保留），按 `segment_frames` 分窗处理（默认 361 帧 / 15 秒一段）并做段间锚定与重叠区交叉淡化，不截断、输出帧数保持不变；相邻图块用汉宁窗融合
- **尺度匹配的潜空间放大器** - 2x 和 2.25x 使用 `2x` 权重，4x 使用 `4x` 权重，加载器按需只载入一个

## 节点

| 节点 | 描述 |
|------|-------------|
| **Element_KandinskySR Model Loader** | 下载（如有需要）并加载 Transformer 和 FLUX VAE |
| **Element_KandinskySR Upscale** | 将图像放大 x2 或 x4，或以 x1 原分辨率精修 |
| **Element_KandinskySR Video Model Loader** | 下载（如有需要）并加载视频 SR DiT、3D KVAE 和潜空间放大器 |
| **Element_KandinskySR Video Upscale** | 将视频帧放大 x2、x2.25 或 x4 |

> 前两个图像节点归类在 `Element_KandinskySR` 类别下，两个视频节点归类在 `Element_KandinskySR/Video` 类别下。

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/supElement/ComfyUI_Element_KandinskySR.git
cd ComfyUI_Element_KandinskySR
pip install -r requirements.txt
```

或在 ComfyUI Manager 中搜索 `ComfyUI_Element_KandinskySR`。

---

## 图像超分模型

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

## 视频超分模型

**Element_KandinskySR Video Model Loader** 在首次执行时从 [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) 只下载三个权重文件（合计约 17.4 GB）。模型的结构与采样配置（`transformer/config.json`、`vae/config.json`、`latent_upscaler/config.json`、`scheduler/scheduler_config.json`、`model_index.json`）已内置于扩展的 `kandinsky6_vsr/configs/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/` 目录，无需随模型下载。如果手动下载，只需保持权重的目录结构：

```text
📂 ComfyUI/
└── 📂 models/
    └── 📂 kandinsky_sr/
        └── 📂 Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/
            ├── 📂 transformer/
            │   └── 📄 diffusion_pytorch_model.safetensors (约 3.2 GB)
            ├── 📂 vae/
            │   └── 📄 diffusion_pytorch_model.safetensors (约 7.0 GB)
            └── 📂 latent_upscaler/
                └── 📄 diffusion_pytorch_model.safetensors (约 7.3 GB)
```

> 加载时优先读取模型目录中已有的 `config.json` / `scheduler_config.json`（兼容完整的 Diffusers 捆绑包）；缺失时自动回退到扩展内置的配置。`latent_upscaler` 的 `2x` 和 `4x` 两个模型都在同一个权重文件里，加载器只实例化所选的那一个。

---

## 图像超分设置说明

| 参数 | 默认值 / 取值 | 说明 |
|---|---|---|
| `upscale_factor`（放大倍数） | 默认 `4`；可选 `4`、`2`、`1` | 模型对三者均进行了训练。`1` 保持原分辨率，只重绘细节；每种倍率的校准强度不同，`creativity` 默认档 4 对应 timestep：x1 `0.05`、x2 `0.15`、x4 `0.244`。 |
| `creativity`（创造力） | 默认 `4`；范围 `0–8` | 校准后的一步强度。较低的值更接近输入原图；较高的值会创造更多纹理。 |
| `overlap`（重叠度） | 默认 `0.25`；范围 `0–0.75` | 图块重叠度。值越大，接缝越平滑，但速度越慢。 |
| `tile_batch_size`（图块批次大小） | 默认 `1` | 一起处理的图块数量。模型受计算限制，更大的批次只会增加显存（每多一个图块约多 2.5 GB）。 |
| `tile_size`（图块尺寸） | 默认 `1024`；范围 `256–2048`，UI 步进 `64` | 输出图块的边长（像素），必须是 16 的倍数。`1024` 是模型训练尺寸；更大的图块细节略好，但显存和耗时急剧增加（注意力开销随尺寸的四次方增长）；更小的图块省显存，但会偏离训练分布，质量可能略降。开启 `torch_compile` 后更换 `tile_size` 会触发一次重新编译。 |
| `precision`（精度） | 默认 `bf16`；可选 `fp32` | `bf16` 与参考一致；`fp32` 会使内存翻倍。 |
| `attention`（注意力机制） | 默认 `auto`；可选 `sdpa`、`sage` | `auto` 遵循 ComfyUI 的注意力设置；`sdpa` 和 `sage` 强制使用指定的方式。 |
| `torch_compile` | 默认禁用 | 需要 Triton（Windows 上为 `triton-windows`）。 |

> 模型是确定性的：没有噪声，因此没有随机种子（seed）。

## 视频超分设置说明

| 参数 | 默认值 / 取值 | 说明 |
|---|---|---|
| `latent_upscaler`（加载器选项） | 默认 `2x`；`2x` 用于 2x、2.25x，`4x` 用于 4x | 加载器只实例化所选的一个；图像放大节点不使用它。 |
| `attention`（加载器选项） | 默认 `auto`；可选 `sdpa`、`sage`、`nabla` | `auto` 遵循 ComfyUI 的注意力设置；其余为强制指定。`sage` 需安装 SageAttention。详见下方。 |
| `upscale_factor`（放大倍数） | 默认 `2.25`；可选 `2`、`2.25`、`4` | 2.25x 先在像素空间双线性放大 1.125 倍，再走 2x 图块流程。 |
| `seed`（随机种子） | 默认 `42` | 起始退化噪声的种子；同一 seed 结果可复现，换 seed 变化。 |
| `detail_strength`（重绘强度） | 默认 `1.0`；范围 `0–1.0` | DiT 结果与 latent 放大器输出的混合比例：`1.0` 为完整的 2 步重绘，越低越保留放大后的 latent（更平滑、更贴近原片），`0` 只输出 latent 放大器结果。详见下方。 |
| `shift`（时间偏移） | 默认 `5.0`（蒸馏训练值）；范围 `0.1–20` | π-Flow 时间重参数化 `σ = shift·t/(1+(shift−1)·t)`：数值越低，第二次 DiT 调用的噪声越低，结果越保守、越贴近原片（AI 味更少）；数值越高，重绘与纹理越多。详见下方。 |
| `overlap`（重叠度） | 默认 `0.2` | 与参考一致；值越大接缝越平滑，但速度越慢。 |
| `tiles_batch_size`（图块批次大小） | 默认 `1` | 一起去噪的图块拼成一个批次；每多一个图块约多 3 GB 显存（361 帧、2x/2.25x 量级）。 |
| `frame_rate`（帧率） | 默认 `24` | 高于 24 fps 按固定步长抽帧到 24 fps；低于 24 fps 保留原速率（略偏离训练分布）。输出帧率由节点的 `frame_rate` 输出给出。 |
| `segment_frames`（分段帧数） | 默认 `361`（`1 + 8×45`，24 fps 下 15 秒）；取值 `1、9、…、361`（步进 8） | 超过该长度的视频切成多个窗口逐段处理，不截断。详见下方。 |
| `context_frames`（段间重叠帧数） | 默认 `32`（24 fps 下 1.3 秒）；取值 `0、8、16、32`（步进 8）；实际重叠向上取整到 `1 + 4k`（默认 33 帧） | 重叠区的一半锚定到上一窗口的 SR latent，整个重叠区交叉淡化；`0` 表示不锚定、段间硬切。详见下方。 |

> **`detail_strength`**：在 latent 空间混合，`latent_out = w·DiT结果 + (1−w)·latent放大器输出`，之后只解码一次。`1.0` 为模型原来的 2 步输出；降低会更多保留 latent 放大器的结果，画面更平滑、更贴近输入原片；`0` 完全跳过 DiT 结果，此时 seed 不再起作用。这个 2 步蒸馏检查点没有可调的 denoise 步数（固定 2 次 DiT 前向），重绘强度可用本参数的混合比例控制，`shift` 也会改变第二次 DiT 调用的噪声水平（见下方）；退化起点固定为检查点训练值（`0.7`，ddpm）。
>
> **`shift`**：只改变第二次 DiT 调用与策略滚动的噪声水平（第一次调用始终 σ=1）。默认 `5.0` 是检查点的蒸馏训练值；降到 `3–4.5` 会明显更保守、AI 味更少，升到 `5` 以上则重绘更强、纹理更多。偏离 5.0 会离开蒸馏时的时间网格，属于经验性调节，建议同 seed 对比取合适的值。
>
> **`attention`**：`auto` 为全量、精确注意力，计算量随 token 数按平方增长；`nabla` 为检查点自带的稀疏注意力，在 361 帧级长片段明显更省计算，属于近似注意力，首次运行会编译内核。两者的显存都随 token 数近似线性增长，差别主要在耗时与「精确 vs 近似」。
>
> **帧数与音频**：整段视频先按 `frame_rate` 抽帧到 24 fps；抽帧后帧数不是 `1 + 8k` 时，尾部复制最后一帧补齐（最多 7 帧），处理完再从输出裁掉，所以输出帧数等于抽帧后的帧数，不截断也不丢帧。
>
> **显存**：16 GB 显存可以运行；加载 `2x` 时会释放只供 4x 使用的主干，latent upscaler 常驻权重约 1.5 GB。KVAE 只在编码/解码时把当前用到的半边搬到显卡，像素按 16 帧分块上卡，不会整段常驻显存；解码直接以权重精度 bf16 运行，并按单个 latent 帧分段；512x768 图块的解码峰值约 12 GB（含权重与显存缓存）。

---
## 许可证

MIT 许可证，与原版 Kandinsky ImageSR 2.0 代码和权重保持一致。捆绑的 VAE 来自 FLUX.1-schnell（Apache-2.0）。视频部分的 `kandinsky6_vsr/` 移植自官方 Kandinsky 6.0 VSR 的 ComfyUI 实现（MIT / Apache-2.0），视频权重为 MIT；完整声明见 `THIRD_PARTY_NOTICES.md`。
