<div align="center">

[![Chinese](https://img.shields.io/badge/语言-简体中文-red?style=for-the-badge)](./README.md)
[![English](https://img.shields.io/badge/Language-English-blue?style=for-the-badge)](./README.en.md)

</div>

# Element KandinskySR

A Kandinsky super-resolution node set for ComfyUI, with separate nodes for images and videos, models downloaded separately, and mutually independent.

**Image Super-Resolution**: One-step x1 / x2 / x4, driven by [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). A single 4.5 billion parameter Kandinsky 5 Transformer supports all three scales (x1 is refinement at original resolution); its text tower and cross-attention mechanism have been pre-baked into small per-timestep tables, so **no prompt words or text encoder are required**. Each output image block (default 1024 px, adjustable via `tile_size`) is encoded by FLUX VAE and decoded after one-step correction.

**Video Super-Resolution**: x2 / x2.25 / x4, driven by [Kandinsky 6.0 VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (distilled 2-step π-Flow-DX). Any length of video will be aligned to 24 fps frames, then cut into overlapping windows for segment-by-segment processing: segments are linked with anchored latent, overlapping areas are cross-faded; spatial blocks are blended using Hanning windows. Processing does not truncate the video, and the output frame count equals the frame count after decimation.

Both are diffusion-based reconstruction, not pixel-by-pixel interpolation enlargement: the model regenerates high-frequency details when zooming, so the output is usually more natural, but may alter the original content in some cases (e.g., shapes of small objects or text). If you want the result to be closer to the original, you can lower the image node's `creativity` or video node's `detail_strength` and test with a small segment first.

[![Kandinsky Lab](https://img.shields.io/badge/Kandinsky%20Lab-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/kandinskylab/kandinsky-image-sr)
[![Weights](https://img.shields.io/badge/ImageSR%202.0-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

---

<img width="1729" height="966" alt="image" src="https://github.com/user-attachments/assets/d541099c-a030-4967-834e-18dd90f90162" />
<img width="2233" height="741" alt="image" src="https://github.com/user-attachments/assets/76135367-08c9-4770-b1a1-9c7f7e98602a" />

---

> [!IMPORTANT]  
> Although the official [Kandinsky ComfyUI node](https://github.com/kandinskylab/kandinsky-image-sr/tree/main/comfyui) is provided, it requires installing `diffusers` library, which often causes severe dependency conflicts and breaks other nodes in your ComfyUI environment. This repository is an independent alternative.
> 
> * **🚫 No Strong Dependencies**: Completely rewritten based on ComfyUI's native `torch` and attention stack. **No `diffusers` installation required.**
> * **⚡ Performance Optimization**: Deeply integrated with ComfyUI memory manager, safer GPU memory control; built-in adjustable seamless tiling (default 1024px), supports optional `torch.compile` acceleration.
> * **🛠️ Better Experience**: Automatically downloads models on first run, supports easy installation via ComfyUI Manager.

---

## Features

- **x1, x2, and x4** - Supports arbitrary size `IMAGE` input; x1 redraws details at original resolution, batch images will be processed one by one
- **Seamless Tiling** - Uses boundary-aware Hanning windows to blend output blocks (default 1024px, adjustable via `tile_size`)
- **Creative Control** - Supports nine calibration strengths preset for each magnification level
- **Optional torch.compile** - After a brief first compilation, Transformer speed improves by about 30%
- **Video Super-Resolution** - Separate node, x2 / x2.25 / x4; aligns frames to 24 fps (high frame rate decimation, low frame rate preservation), processes by `segment_frames` windows (default 361 frames / 15 seconds per segment) with segment-to-segment anchoring and overlapping area cross-fading, no truncation, output frame count remains unchanged; adjacent blocks blended using Hanning windows
- **Scale-matched latent space amplifier** - 2x and 2.25x use `2x` weights, 4x uses `4x` weights, loader loads only one as needed

## Nodes

| Node | Description |
|------|-------------|
| **Element_KandinskySR Model Loader** | Download (if needed) and load Transformer and FLUX VAE |
| **Element_KandinskySR Upscale** | Enlarge image x2 or x4, or refine at x1 original resolution |
| **Element_KandinskySR Video Model Loader** | Download (if needed) and load video SR DiT, 3D KVAE, and latent space amplifier |
| **Element_KandinskySR Video Upscale** | Enlarge video frames x2, x2.25, or x4 |

> The first two image nodes are categorized under `Element_KandinskySR`, and the two video nodes are categorized under `Element_KandinskySR/Video`.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/supElement/ComfyUI_Element_KandinskySR.git
cd ComfyUI_Element_KandinskySR
pip install -r requirements.txt
```

Or search `ComfyUI_Element_KandinskySR` in ComfyUI Manager.
## Super-Resolution Image Model

On first execution, the **Element_KandinskySR Model Loader** will automatically download two required weight files from [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0).

If you prefer to manage the model manually, ensure the files are placed in the precise directory structure as shown below:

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

**Required files:**
*   `.../transformer/diffusion_pytorch_model.safetensors` (7.9 GB)
*   `.../vae/diffusion_pytorch_model.safetensors` (160 MB)

> **Manual installation notes:**
> If you have manually placed the files, set the `download_if_missing` option in the **Element_KandinskySR Model Loader** node to **`False`** (unchecked) to prevent the node from attempting to re-download them.

## Super-Resolution Video Model

The **Element_KandinskySR Video Model Loader** downloads only three weight files (totaling about 17.4 GB) from [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) on first execution. The model structure and sampling configuration (`transformer/config.json`, `vae/config.json`, `latent_upscaler/config.json`, `scheduler/scheduler_config.json`, `model_index.json`) are built into the extended `kandinsky6_vsr/configs/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/` directory and do not need to be downloaded with the model. If manually downloaded, maintain the weight directory structure:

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

> During loading, it prioritizes reading the existing `config.json` / `scheduler_config.json` in the model directory (compatible with the full Diffusers bundle); if missing, it automatically falls back to the built-in configuration. The `latent_upscaler` `2x` and `4x` models are in the same weight file, and the loader instantiates only the one selected.

---

## Super-Resolution Image Settings Explanation

| Parameter | Default / Values | Description |
|---|---|---|
| `upscale_factor` (Magnification Factor) | Default `4`; optional `4`, `2`, `1` | The model was trained on all three. `1` maintains the original resolution, only redrawing details; the calibration strength varies for each magnification rate, `creativity` default setting 4 corresponds to timestep: x1 `0.05`, x2 `0.15`, x4 `0.244`. |
| `creativity` (Creativity) | Default `4`; range `0–8` | One-step intensity after calibration. Lower values are closer to the input original; higher values create more texture. |
| `overlap` (Overlap) | Default `0.25`; range `0–0.75` | Tile overlap. The larger the value, the smoother the seams, but slower the speed. |
| `tile_batch_size` (Tile Batch Size) | Default `1` | Number of tiles processed together. The model is limited by computation, larger batches only increase memory (about 2.5 GB more per tile). |
| `tile_size` (Tile Size) | Default `1024`; range `256–2048`, UI step `64` | Side length of the output tile (pixels), must be a multiple of 16. `1024` is the model training size; larger tiles have slightly better details, but memory and time consumption increase sharply (attention cost grows with the fourth power of the size); smaller tiles save memory, but may deviate from the training distribution, potentially lowering quality. Changing `tile_size` after enabling `torch_compile` triggers a recompilation. |
| `precision` (Precision) | Default `bf16`; optional `fp32` | `bf16` matches the reference; `fp32` doubles the memory. |
| `attention` (Attention Mechanism) | Default `auto`; optional `sdpa`, `sage` | `auto` follows ComfyUI's attention settings; `sdpa` and `sage` force the use of the specified method. |
| `torch_compile` | Disabled by default | Requires Triton (Windows: `triton-windows`). |

> The model is deterministic: no noise, hence no random seed (seed).

## Super-Resolution Video Settings Explanation

| Parameter | Default / Values | Description |
|---|---|---|
| `latent_upscaler` (Loader Option) | Default `2x`; `2x` for 2x, 2.25x, `4x` for 4x | The loader instantiates only the one selected; not used by the image magnification node. |
| `attention` (Loader Option) | Default `auto`; optional `sdpa`, `sage`, `nabla` | `auto` follows ComfyUI's attention settings; others force the specified method. `sage` requires SageAttention installation. See below for details. |
| `upscale_factor` (Magnification Factor) | Default `2.25`; optional `2`, `2.25`, `4` | 2.25x first bilinearly upscales 1.125x in pixel space, then follows the 2x tile process. |
| `seed` (Random Seed) | Default `42` | Starting degradation noise seed; same seed results are reproducible, changing seed varies. |
| `detail_strength` (Redraw Strength) | Default `1.0`; range `0–1.0` | DiT result mixing ratio with latent amplifier output: `1.0` is the full 2-step redraw, lower values retain the amplified latent (smoother, closer to original), `0` outputs only the latent amplifier result. See below for details. |
| `shift` (Time Offset) | Default `5.0` (distilled training value); range `0.1–20` | π-Flow time reparameterization `σ = shift·t/(1+(shift−1)·t)`: lower values result in lower noise for the second DiT call, more conservative results, closer to the original (less AI-like); higher values result in more redraw and texture. See below for details. |
| `overlap` (Overlap) | Default `0.2` | Matches the reference; larger values produce smoother seams, but slower speed. |
| `tiles_batch_size` (Tile Batch Size) | Default `1` | Tiles for denoising are grouped into a batch; each additional tile adds about 3 GB of memory (361 frames, 2x/2.25x scale). |
| `frame_rate` (Frame Rate) | Default `24` | Rates above 24 fps are downsampled to 24 fps at fixed steps; rates below 24 fps retain the original rate (slightly deviates from the training distribution). Output frame rate is given by the node's `frame_rate` output. |
| `segment_frames` (Segment Frame Count) | Default `361` (`1 + 8×45`, 15 seconds at 24 fps); values `1、9、…、361` (step 8) | Video segments longer than this are processed in multiple windows without truncation. See below for details. |
| `context_frames` (Inter-Segment Overlap Frame Count) | Default `32` (1.3 seconds at 24 fps); values `0、8、16、32` (step 8); actual overlap is rounded up to `1 + 4k` (default 33 frames) | Half of the overlap anchors to the SR latent of the previous window, with the entire overlap cross-fading; `0` means no anchoring, hard cuts between segments. See below for details. |

> **`detail_strength`**: Mixing in latent space, `latent_out = w·DiT result + (1−w)·latent amplifier output`, then decoded once. `1.0` is the model's original 2-step output; lowering it retains more of the latent amplifier result, smoother, closer to the input original; `0` completely skips the DiT result, at which point the seed no longer affects the outcome. This 2-step distilled checkpoint has a fixed denoise step count (2 DiT forward passes), redraw strength is controlled by this parameter's mixing ratio, and `shift` also changes the noise level for the second DiT call (see below); the degradation start point is fixed to the checkpoint training value (`0.7`, ddpm).
>
> **`shift`**: Only changes the noise level for the second DiT call and strategy rolling (first call always σ=1). Default `5.0` is the distilled training value of the checkpoint; lowered to `3–4.5` results in significantly more conservative, less AI-like results, while raised above `5` results in stronger redraw and more texture. Deviating from 5.0 moves away from the distilled time grid, an empirical adjustment, it is recommended to compare with the same seed for appropriate values.
>
> **`attention`**: `auto` is full, precise attention, with computational cost growing with the square of tokens; `nabla` is the sparse attention built into the checkpoint, significantly more memory-efficient for long segments like 361 frames, an approximate attention that compiles kernels on first run. Both memory grow approximately linearly with tokens, the main difference being time consumption and "precise vs. approximate".
>
> **Frames and Audio**: The entire video is first downsampled to 24 fps according to `frame_rate`; if the frame count after downsampling is not `1 + 8k`, the last frame is copied at the end (up to 7 frames), and then trimmed after processing, so the output frame count equals the downsampled frame count, without truncation or loss of frames.
>
> **Memory**: 16 GB of VRAM can run it; loading `2x` releases the main branch used only for 4x. The latent upscaler's weight is about 1.5 GB. KVAE only moves the current half being used to the GPU during encoding/decoding, pixel-wise in 16-frame blocks, without holding the entire video in VRAM; decoding runs directly at weight precision bf16, and segmented by individual latent frames; decoding peak for 512x768 tiles is about 12 GB (including weights and memory cache).
## License

MIT License, consistent with the original Kandinsky ImageSR 2.0 code and weights. The bundled VAE is from FLUX.1-schnell (Apache-2.0). The video part `kandinsky6_vsr/` is ported from the official Kandinsky 6.0 VSR's ComfyUI implementation (MIT / Apache-2.0), video weights are MIT; full declaration see `THIRD_PARTY_NOTICES.md`.