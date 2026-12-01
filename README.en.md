<div align="center">

[![Chinese](https://img.shields.io/badge/语言-简体中文-red?style=for-the-badge)](./README.md)
[![English](https://img.shields.io/badge/Language-English-blue?style=for-the-badge)](./README.en.md)

</div>

# Element KandinskySR

A Kandinsky super-resolution node set for ComfyUI, with separate nodes for images and videos, models downloaded separately, and no mutual dependency.

**Image Super-Resolution**: One-step x2 / x4, driven by [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). A single 4.5 billion parameter Kandinsky 5 Transformer supports both magnification levels; its text tower and cross-attention mechanisms have been pre-baked into small per-timestep tables, so **no prompt words or text encoder are required**. Each 1024 px output tile is encoded by FLUX VAE and decoded after one-step correction.

**Video Super-Resolution**: x2 / x2.25 / x4, driven by [Kandinsky 6.0 VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (distilled 2-step π-Flow-DX). Any length of video will be aligned to 24 fps frames and then cut into overlapping windows for segment-by-segment processing: segments are linked with anchored latent, overlapping areas are cross-faded; spatial tiles are blended using Hanning windows. The processing does not truncate the video, and the output frame count equals the frame count after decimation.

Both are diffusion-based reconstruction, not pixel-by-pixel interpolation magnification: the model regenerates high-frequency details when magnifying, so the output is usually more natural, but in some cases, it may alter the original content (e.g., the shape of small objects or text). If you want the result to be closer to the original, you can lower the image node's `creativity` or the video node's `detail_strength` and run a small piece of material first.

[![Kandinsky Lab](https://img.shields.io/badge/Kandinsky%20Lab-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/kandinskylab/kandinsky-image-sr)
[![Weights](https://img.shields.io/badge/ImageSR%202.0-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

<img width="1729" height="966" alt="image" src="https://github.com/user-attachments/assets/d541099c-a030-4967-834e-18dd90f90162" />

> [!IMPORTANT]  
> Although the official [Kandinsky ComfyUI node](https://github.com/kandinskylab/kandinsky-image-sr/tree/main/comfyui) is provided, it requires installing `diffusers` library, which often causes serious dependency conflicts and breaks other nodes in your ComfyUI environment. This repository is an independent alternative.
> 
> * **🚫 No Strong Dependencies**: Completely rewritten based on ComfyUI's native `torch` and attention stack. **No `diffusers` installation required.**
> * **⚡ Performance Optimization**: Deeply integrated with ComfyUI memory manager, safer GPU memory control; built-in 1024px seamless tiling, supports optional `torch.compile` acceleration.
> * **🛠️ Better Experience**: Automatically downloads models on first run, supports easy installation via ComfyUI Manager.

---

## Features

- **x2 and x4 Magnification** - Supports arbitrary size `IMAGE` input; batched images will be upscaled one by one
- **Seamless Tiling** - Mixes 1024px output tiles using boundary-aware Hanning windows, completely consistent with the reference pipeline
- **Creativity Control** - Supports nine calibration strengths preset for each magnification level
- **Optional torch.compile** - After a brief first compilation, Transformer speed improves by about 30%
- **Video Super-Resolution** - Separate node, x2 / x2.25 / x4; aligns frames to 24 fps (high frame rate decimation, low frame rate preservation), processes by `segment_frames` windows (default 361 frames / 15 seconds per segment) with inter-segment anchoring and overlapping area cross-fading, no truncation, output frame count remains unchanged; adjacent tiles are blended using Hanning windows
- **Scale-Matched Latent Space Amplifier** - 2x and 2.25x use `2x` weights, 4x uses `4x` weights, loader loads only one as needed

## Nodes

| Node | Description |
|------|-------------|
| **Element_KandinskySR Model Loader** | Downloads (if needed) and loads Transformer and FLUX VAE |
| **Element_KandinskySR Upscale** | Upscales images x2 or x4 |
| **Element_KandinskySR Video Model Loader** | Downloads (if needed) and loads video SR DiT, 3D KVAE, and latent space amplifier |
| **Element_KandinskySR Video Upscale** | Upscales video frames x2, x2.25, or x4 |

> The first two image nodes are categorized under `Element_KandinskySR`, and the two video nodes are categorized under `Element_KandinskySR/Video`.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/supElement/ComfyUI_Element_KandinskySR.git
cd ComfyUI_Element_KandinskySR
pip install -r requirements.txt
```

Or search `ComfyUI_Element_KandinskySR` in ComfyUI Manager.

---

## Image Super-Resolution Model (Kandinsky-ImageSR-2.0)  

On first execution, **Element_KandinskySR Model Loader** will automatically download two required weight files from [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0).

If you prefer manual model management, ensure the files are placed in the exact directory structure shown below:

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

> **Manual Installation Notes:**
> If you have manually placed the files, set the `download_if_missing` option in the **Element_KandinskySR Model Loader** node to **`False`** (uncheck) to prevent the node from trying to re-download them.
## Video Super-Resolution Model (Kandinsky 6.0 VSR 2.0)

**Element_KandinskySR Video Model Loader** downloads the full Diffusers bundle from [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) upon first execution (totaling approximately 17.4 GB). This must be a complete bundle, with all three components and `config.json` intact; if downloading manually, maintain the directory structure:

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

> Sampling settings (π-Flow grid, shift, starting noise) are read from `transformer/config.json` and `scheduler/scheduler_config.json` upon loading, so don't just keep the weight files. `latent_upscaler`'s `2x` and `4x` models are in the same weight file; the loader instantiates only the one selected.

---

## Image Super-Resolution Settings Explanation

| Parameter | Default / Values | Description |
|---|---|---|
| `upscale_factor` (Magnification Factor) | Default `4`; optional `4`, `2` | The model was trained on both. |
| `creativity` (Creativity) | Default `4`; range `0–8` | Calibration step strength. Lower values are closer to the input original; higher values create more texture. |
| `overlap` (Overlap) | Default `0.25`; range `0–0.75` | Tile overlap. The larger the value, the smoother the seams, but slower the speed. |
| `tile_batch_size` (Tile Batch Size) | Default `1` | Number of tiles processed together. The model is constrained by computation, larger batches only increase VRAM (about 2.5 GB more per tile). |
| `precision` (Precision) | Default `bf16`; optional `fp32` | `bf16` matches the reference; `fp32` doubles memory. |
| `attention` (Attention Mechanism) | Default `auto`; optional `sdpa`, `sage` | `auto` follows ComfyUI's attention settings; `sdpa` and `sage` enforce the specified method. |
| `torch_compile` | Disabled by default | Requires Triton (Windows: `triton-windows`). |

> The model is deterministic: no noise, so no random seed (seed).

## Video Super-Resolution Settings Explanation

| Parameter | Default / Values | Description |
|---|---|---|
| `latent_upscaler` (Loader Option) | Default `2x`; `2x` for 2x, 2.25x, `4x` for 4x | The loader instantiates only the one selected; the image magnification node does not use it. |
| `attention` (Loader Option) | Default `auto`; optional `sdpa`, `sage`, `nabla` | `auto` follows ComfyUI's attention settings; the rest enforce the specified method. `sage` requires SageAttention installation. See below. |
| `upscale_factor` (Magnification Factor) | Default `2.25`; optional `2`, `2.25`, `4` | 2.25x first bilinearly upscales 1.125x in pixel space, then runs the 2x tile process. |
| `seed` (Random Seed) | Default `42` | Starting degradation noise seed; same seed results are reproducible, different seeds vary. |
| `detail_strength` (Redraw Strength) | Default `1.0`; range `0–1.0` | Mix of the DiT result and the latent upscaler output: `1.0` is the full 2-step redraw, lower keeps more of the upscaled latent (softer, closer to the source), `0` outputs the latent upscaler alone. See below. |
| `shift` (Time Offset) | Default `5.0` (distillation value); range `0.1–20` | π-Flow time reparameterization `σ = shift·t/(1+(shift−1)·t)`: lower values give the second DiT call less noise, so the result is more conservative and closer to the source (less AI look); higher values redraw more and add texture. See below. |
| `overlap` (Overlap) | Default `0.2` | Matches the reference; larger values result in smoother seams, but slower speed. |
| `tiles_batch_size` (Tile Batch Size) | Default `1` | Tiles processed together as one batch for denoising; each additional tile adds about 3 GB VRAM (361 frames, 2x/2.25x scale). |
| `frame_rate` (Frame Rate) | Default `24` | Above 24 fps frames are sampled at a fixed step to 24 fps; below 24 fps retains original rate (slightly deviates from training distribution). Output frame rate is given by the node's `frame_rate` output. |
| `segment_frames` (Segment Frame Count) | Default `361` (`1 + 8×45`, 15 seconds at 24 fps); values `1、9、…、361` (steps of 8) | Video longer than this is split into multiple windows and processed segment by segment without truncation. See below. |
| `context_frames` (Overlap Frame Count Between Segments) | Default `32` (1.3 seconds at 24 fps); values `0、8、16、32` (steps of 8); actual overlap rounded up to `1 + 4k` (default 33 frames) | Half of the overlap anchors to the SR latent of the previous window, with the entire overlap cross-fading; `0` means no anchoring, hard cut between segments. See below. |

> **`detail_strength`**: Blends in latent space, `latent_out = w·DiT + (1−w)·latent upscaler output`, then decodes once. `1.0` is the original 2-step output; lowering keeps more of the latent upscaler's result, which is smoother and closer to the input source; `0` skips the DiT result entirely and the seed no longer matters. The 2-step distilled checkpoint has no adjustable denoise steps (fixed 2 DiT calls), so the redraw strength is controlled by this mix; `shift` also changes the noise level of the second DiT call (see below). The degraded start is fixed at the checkpoint's training value (`0.7`, ddpm).
>
> **`shift`**: Only changes the noise level of the second DiT call and the policy rollout (the first call is always σ=1). The default `5.0` is the checkpoint's distillation value; lowering it to `3–4.5` is clearly more conservative and less AI-looking, while going above `5` redraws more and adds texture. Deviating from 5.0 leaves the distilled time grid, so treat it as an empirical control and compare with the same seed.
>
> **`attention`**: `auto` is full, exact attention, computation grows quadratically with token count; `nabla` is sparse attention from the checkpoint, significantly more efficient computationally for long segments (361 frames), approximate attention, first run compiles kernels. Both VRAM grow approximately linearly with token count, difference mainly in time vs "exact vs approximate".
>
> **Frames and Audio**: The entire video is first downsampled to 24 fps by `frame_rate`; if the frame count after downsampling is not `1 + 8k`, the last frame is copied at the end (up to 7 frames), trimmed after processing, so output frame count equals downsampled frame count, no truncation or dropped frames.
>
> **VRAM**: 16 GB VRAM can run; loading `2x` releases the main branch for 4x use, latent upscaler keeps weights about 1.5 GB. KVAE decoding runs directly at weight precision bf16, segmented by single latent frame; decoding peak for 512x768 tiles is about 12 GB (including weights and VRAM cache).
## License

MIT License, consistent with the original Kandinsky ImageSR 2.0 code and weights. The bundled VAE is from FLUX.1-schnell (Apache-2.0). The video part `kandinsky6_vsr/` is ported from the official Kandinsky 6.0 VSR's ComfyUI implementation (MIT / Apache-2.0), video weights are MIT; full statement see `THIRD_PARTY_NOTICES.md`.