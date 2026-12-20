<div align="center">

[![Chinese](https://img.shields.io/badge/语言-简体中文-red?style=for-the-badge)](./README.md)
[![English](https://img.shields.io/badge/Language-English-blue?style=for-the-badge)](./README.en.md)

</div>

# Element KandinskySR

A Kandinsky super-resolution node set for ComfyUI, with separate nodes for images and videos, models downloaded separately, and mutually independent.

**Image Super-Resolution**: One-step x1 / x2 / x4, driven by [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). A single 4.5 billion parameter Kandinsky 5 Transformer supports all three factors (x1 refines at the original resolution); its text tower and cross-attention mechanisms have been pre-baked into small per-timestep tables, so **no prompt words or text encoder are required**. Each output tile (1024 px by default, adjustable via `tile_size`) is encoded by FLUX VAE and decoded after one-step correction.

**Video Super-Resolution**: x2 / x2.25 / x4, driven by [Kandinsky 6.0 VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (distilled 2-step π-Flow-DX). Any length of video will be aligned to 24 fps frames, then cut into overlapping windows for segment-by-segment processing: segments are linked with anchored latent, overlapping areas are cross-faded; spatial image blocks are fused using Hanning windows. Processing does not truncate the video, and the output frame count equals the frame count after decimation.

Both are diffusion-based reconstruction, not pixel-by-pixel interpolation magnification: the model regenerates high-frequency details when magnifying, so the output is usually more natural, but may alter the original content in some cases (e.g., shapes of small objects or text). If you want the result to be closer to the original, you can lower the image node's `creativity` or video node's `detail_strength`, and first run a small segment of material.

[![Kandinsky Lab](https://img.shields.io/badge/Kandinsky%20Lab-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/kandinskylab/kandinsky-image-sr)
[![Weights](https://img.shields.io/badge/ImageSR%202.0-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

---

<img width="1729" height="966" alt="image" src="https://github.com/user-attachments/assets/d541099c-a030-4967-834e-18dd90f90162" />
<img width="2233" height="741" alt="image" src="https://github.com/user-attachments/assets/76135367-08c9-4770-b1a1-9c7f7e98602a" />

---

> [!IMPORTANT]  
> Although the official [Kandinsky ComfyUI node](https://github.com/kandinskylab/kandinsky-image-sr/tree/main/comfyui) is provided, it requires installing `diffusers` library, which often causes severe dependency conflicts and breaks other nodes in your ComfyUI environment. This repository is an independent alternative.
> 
> * **🚫 No Strong Dependencies**: Completely rewritten based on ComfyUI's native `torch` and attention stack. **No need to install `diffusers`.**
> * **⚡ Performance Optimization**: Deeply integrated with ComfyUI memory manager, safer GPU memory control; built-in seamless tiling with adjustable tile size (default 1024px), supports optional `torch.compile` acceleration.
> * **🛠️ Better Experience**: Automatically downloads models on first run, supports easy installation via ComfyUI Manager.

---

## Features

- **x1, x2 and x4** - Supports arbitrary size `IMAGE` input; x1 redraws detail at the original resolution; batched images are processed one by one
- **Seamless Tiling** - Mixes output image blocks (1024px by default, adjustable via `tile_size`) using boundary-aware Hanning windows
- **Creativity Control** - Supports nine calibration strengths preset for each magnification level
- **Optional torch.compile** - After a brief first compilation, Transformer speed improves by about 30%
- **Video Super-Resolution** - Separate node, x2 / x2.25 / x4; aligns frames to 24 fps (high frame rate decimation, low frame rate preservation), processes by `segment_frames` windows (default 361 frames / 15 seconds per segment) with inter-segment anchoring and overlapping area cross-fading, no truncation, output frame count remains unchanged; adjacent blocks fused using Hanning windows
- **Scale-Matched Latent Space Amplifier** - 2x and 2.25x use `2x` weights, 4x uses `4x` weights, loader loads only one as needed

## Nodes

| Node | Description |
|------|-------------|
| **Element_KandinskySR Model Loader** | Download (if needed) and load Transformer and FLUX VAE |
| **Element_KandinskySR Upscale** | Upscale images x2 or x4, or refine at the original resolution with x1 |
| **Element_KandinskySR Video Model Loader** | Download (if needed) and load video SR DiT, 3D KVAE, and latent space amplifier |
| **Element_KandinskySR Video Upscale** | Upscale video frames x2, x2.25, or x4 |

> The first two image nodes are categorized under `Element_KandinskySR`, and the two video nodes are categorized under `Element_KandinskySR/Video`.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/supElement/ComfyUI_Element_KandinskySR.git
cd ComfyUI_Element_KandinskySR
pip install -r requirements.txt
```

Or search `ComfyUI_Element_KandinskySR` in ComfyUI Manager.
## Image Super-Resolution Model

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

## Video Super-Resolution Model

The **Element_KandinskySR Video Model Loader** downloads only the three weight files from [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) on first execution (totaling about 17.4 GB). The model's architecture and sampling configs (`transformer/config.json`, `vae/config.json`, `latent_upscaler/config.json`, `scheduler/scheduler_config.json`, `model_index.json`) are shipped inside the extension at `kandinsky6_vsr/configs/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/`, so they do not need to be downloaded with the model. If downloading manually, only the weights are needed, in this layout:

```text
📂 ComfyUI/
└── 📂 models/
    └── 📂 kandinsky_sr/
        └── 📂 Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/
            ├── 📂 transformer/
            │   └── 📄 diffusion_pytorch_model.safetensors (~3.2 GB)
            ├── 📂 vae/
            │   └── 📄 diffusion_pytorch_model.safetensors (~7.0 GB)
            └── 📂 latent_upscaler/
                └── 📄 diffusion_pytorch_model.safetensors (~7.3 GB)
```

> At load time, any `config.json` / `scheduler_config.json` present in the model folder is used first (compatible with a full Diffusers bundle); when missing, the loader falls back to the configs bundled with the extension. `latent_upscaler`'s `2x` and `4x` models are in the same weight file, and the loader instantiates only the one selected.

---

## Image Super-Resolution Settings Explanation

| Parameter | Default / Values | Description |
|---|---|---|
| `upscale_factor` (Magnification Factor) | Default `4`; optional `4`, `2`, `1` | The model was trained on all three. `1` keeps the original resolution and only redraws detail; calibration differs per factor, and the default `creativity` level 4 maps to timestep x1 `0.05`, x2 `0.15`, x4 `0.244`. |
| `creativity` (Creativity) | Default `4`; range `0–8` | Calibration step strength. Lower values are closer to the input original; higher values create more texture. |
| `overlap` (Overlap) | Default `0.25`; range `0–0.75` | Tile overlap. The larger the value, the smoother the seams, but slower the speed. |
| `tile_batch_size` (Tile Batch Size) | Default `1` | Number of tiles processed together. The model is constrained by computation, and larger batches only increase VRAM (about 2.5 GB more per tile). |
| `tile_size` (Tile Size) | Default `1024`; range `256–2048`, UI step `64` | Output tile side in pixels; must be a multiple of 16. `1024` is the model's training size. Larger tiles score slightly higher but cost much more VRAM and time (attention cost grows with tile size to the fourth power); smaller tiles save VRAM but drift from the training distribution and may lose some quality. With `torch_compile` enabled, changing `tile_size` triggers a one-time recompile. |
| `precision` (Precision) | Default `bf16`; optional `fp32` | `bf16` matches the reference; `fp32` doubles the memory. |
| `attention` (Attention Mechanism) | Default `auto`; optional `sdpa`, `sage` | `auto` follows ComfyUI's attention settings; `sdpa` and `sage` enforce the specified method. |
| `torch_compile` | Disabled by default | Requires Triton (`triton-windows` on Windows). |

> The model is deterministic: no noise, so no random seed (seed).

## Video Super-Resolution Settings Explanation

| Parameter | Default / Values | Description |
|---|---|---|
| `latent_upscaler` (Loader Option) | Default `2x`; `2x` for 2x, 2.25x, `4x` for 4x | The loader instantiates only the one selected; the image upscaling node does not use it. |
| `attention` (Loader Option) | Default `auto`; optional `sdpa`, `sage`, `nabla` | `auto` follows ComfyUI's attention settings; the rest enforce the specified method. `sage` requires SageAttention installation. See below. |
| `upscale_factor` (Magnification Factor) | Default `2.25`; optional `2`, `2.25`, `4` | 2.25x first bilinearly upscales 1.125x in pixel space, then runs the 2x tile process. |
| `seed` (Random Seed) | Default `42` | Starting degradation noise seed; same seed results are reproducible, changing the seed varies. |
| `detail_strength` (Redraw Strength) | Default `1.0`; range `0–1.0` | DiT result mixing ratio with latent upscaler output: `1.0` is full 2-step redraw, lower values preserve more latent from upscaling (smoother, closer to original), `0` outputs only the latent upscaler result. See below. |
| `shift` (Time Offset) | Default `5.0` (distilled training value); range `0.1–20` | π-Flow time reparameterization `σ = shift·t/(1+(shift−1)·t)`: lower the value, the noise for the second DiT call is lower, the result is more conservative, closer to the original (less AI flavor); higher the value, more redraw and texture. See below. |
| `overlap` (Overlap) | Default `0.2` | Matches the reference; larger the value, smoother the seams, but slower the speed. |
| `tiles_batch_size` (Tile Batch Size) | Default `1` | Number of tiles forming a batch for denoising; each additional tile adds about 3 GB VRAM (361 frames, 2x/2.25x scale). |
| `frame_rate` (Frame Rate) | Default `24` | Above 24 fps frames are sampled at a fixed step to 24 fps; below 24 fps retains original rate (slightly deviates from training distribution). Output frame rate is given by the node's `frame_rate` output. |
| `segment_frames` (Segment Frame Count) | Default `361` (`1 + 8×45`, 15 seconds at 24 fps); values `1、9、…、361` (steps of 8) | Video longer than this length is split into multiple windows for segment-by-segment processing without truncation. See below. |
| `context_frames` (Overlap Frame Count Between Segments) | Default `32` (1.3 seconds at 24 fps); values `0、8、16、32` (steps of 8); actual overlap rounded up to `1 + 4k` (default 33 frames) | Half of the overlap anchors to the SR latent of the previous window, with the entire overlap cross-fading; `0` means no anchoring, hard cut between segments. See below. |

> **`detail_strength`**: Mixing in latent space, `latent_out = w·DiT result + (1−w)·latent upscaler output`, then decoded once. `1.0` is the model's original 2-step output; lowering it preserves more of the latent upscaler result, smoother, closer to the input original; `0` completely skips the DiT result, at which point the seed no longer affects the result. This 2-step distilled checkpoint has no tunable denoise steps (fixed 2 DiT forward passes), redraw strength can be controlled by this parameter's mixing ratio, and `shift` also changes the noise level for the second DiT call (see below); the degradation start is fixed to the checkpoint training value (`0.7`, ddpm).
>
> **`shift`**: Only changes the noise level for the second DiT call and strategy rolling (first call always σ=1). Default `5.0` is the checkpoint's distilled training value; lowered to `3–4.5` results in a significantly more conservative, less AI-flavored output, while raised above `5` results in stronger redraw and more texture. Deviating from 5.0 leaves the distilled time grid, this is an empirical adjustment, it's recommended to compare with the same seed for appropriate values.
>
> **`attention`**: `auto` is full, precise attention, computational cost grows quadratically with token count; `nabla` is sparse attention from the checkpoint, significantly more efficient computationally for 361-frame segments, this is approximate attention, the kernel will be compiled on first run. Both VRAM grow approximately linearly with token count, the main difference is in time consumption and "precise vs approximate".
>
> **Frames and Audio**: The entire video is first downsampled to 24 fps by `frame_rate`; after downsample, if the frame count is not `1 + 8k`, the last frame is copied at the end (up to 7 frames), then trimmed after processing, so the output frame count equals the downsampled frame count, no truncation or dropped frames.
>
> **VRAM**: 16 GB VRAM can run; loading `2x` releases the main branch for 4x use only, the latent upscaler weight is about 1.5 GB resident. KVAE only moves the current half being used to the GPU during encoding/decoding, pixels are chunked by 16 frames on card, does not hold the entire video in VRAM; decoding runs directly at weight precision bf16, and segments by individual latent frames; decoding peak for 512x768 tiles is about 12 GB (including weights and VRAM cache).
## License

MIT License, consistent with the original Kandinsky ImageSR 2.0 code and weights. The bundled VAE is from FLUX.1-schnell (Apache-2.0). The video part `kandinsky6_vsr/` is ported from the official Kandinsky 6.0 VSR's ComfyUI implementation (MIT / Apache-2.0), video weights are MIT; full statement see `THIRD_PARTY_NOTICES.md`.