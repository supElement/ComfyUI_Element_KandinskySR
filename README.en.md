<div align="center">

[![Chinese](https://img.shields.io/badge/语言-简体中文-red?style=for-the-badge)](./README.md)
[![English](https://img.shields.io/badge/Language-English-blue?style=for-the-badge)](./README.en.md)

</div>

# Element KandinskySR

A Kandinsky super-resolution node set for ComfyUI, with separate nodes for images and videos, models downloaded separately, and mutually independent.

**Image Super-Resolution**: One-step x2 / x4, driven by [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). A single 4.5 billion parameter Kandinsky 5 Transformer supports both magnification levels; its text tower and cross-attention mechanisms have been pre-baked into small per-timestep tables, so **no prompt words or text encoder are required**. Each 1024 px output image block is encoded by FLUX VAE and decoded after one-step correction.

**Video Super-Resolution**: x2 / x2.25 / x4, driven by [Kandinsky 6.0 VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (distilled 2-step π-Flow-DX). Any length of video will be aligned to 24 fps frames, then cut into overlapping windows for segment-by-segment processing: segments are linked with anchored latent, overlapping areas are cross-faded; spatial patches are fused using Hanning windows. Processing does not truncate the video, and the output frame count equals the frame count after decimation.

Both are diffusion-based reconstruction, not pixel-by-pixel interpolation magnification: the model regenerates high-frequency details when magnifying, so the output is usually more natural, but may alter the original content in some cases (e.g., shapes of small objects or text). If you want the result to be closer to the original, you can lower the image node's `creativity` or video node's `lq_noise_multiplier`, and first run a small segment of material.

[![Kandinsky Lab](https://img.shields.io/badge/Kandinsky%20Lab-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/kandinskylab/kandinsky-image-sr)
[![Weights](https://img.shields.io/badge/ImageSR%202.0-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

---

<img width="1729" height="966" alt="image" src="https://github.com/user-attachments/assets/d541099c-a030-4967-834e-18dd90f90162" />

<img width="2196" height="680" alt="image" src="https://github.com/user-attachments/assets/ef4a1acb-5c75-438f-9b29-4313174d422e" />

---

> [!IMPORTANT]  
> Although the official [Kandinsky ComfyUI node](https://github.com/kandinskylab/kandinsky-image-sr/tree/main/comfyui) is provided, it requires installing `diffusers` library, which often causes severe dependency conflicts and breaks other nodes in your ComfyUI environment. This repository is an independent alternative.
> 
> * **🚫 No Strong Dependencies**: Completely rewritten based on ComfyUI's native `torch` and attention stack. **No need to install `diffusers`.**
> * **⚡ Performance Optimization**: Deeply integrated with ComfyUI memory manager, safer GPU memory control; built-in 1024px seamless tiling, supports optional `torch.compile` acceleration.
> * **🛠️ Better Experience**: Automatically downloads models on first run, supports easy installation via ComfyUI Manager.

---

## Features

- **x2 and x4 Magnification** - Supports arbitrary size `IMAGE` input; batched images will be upscaled one by one
- **Seamless Tiling** - Mixes 1024px output patches using boundary-aware Hanning windows, completely consistent with reference pipeline
- **Creative Control** - Supports nine calibration strengths preset for each magnification level
- **Optional torch.compile** - After a brief first compilation, Transformer speed improves by about 30%
- **Video Super-Resolution** - Separate node, x2 / x2.25 / x4; aligns frames to 24 fps (high frame rate decimation, low frame rate preservation), processes by `segment_frames` windows (default 361 frames / 15 seconds per segment) with inter-segment anchoring and overlapping area cross-fading, no truncation, output frame count remains unchanged; adjacent patches fused using Hanning windows
- **Scale-Matched Latent Space Amplifier** - 2x and 2.25x use `2x` weights, 4x uses `4x` weights, loader loads only one as needed

## Nodes

| Node | Description |
|------|-------------|
| **Element_KandinskySR Model Loader** | Download (if needed) and load Transformer and FLUX VAE |
| **Element_KandinskySR Upscale** | Upscale images x2 or x4 |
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
## Image Super-Resolution Model (Kandinsky-ImageSR-2.0)  

On first execution, the **Element_KandinskySR Model Loader** will automatically download two required weight files from [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0).  

If you prefer to manage the model manually, ensure the files are placed in the exact directory structure shown below:  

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

**Required Files:**  
*   `.../transformer/diffusion_pytorch_model.safetensors` (7.9 GB)  
*   `.../vae/diffusion_pytorch_model.safetensors` (160 MB)  

> **Manual Installation Notes:**  
> If you have manually placed the files, set the `download_if_missing` option in the **Element_KandinskySR Model Loader** node to **`False`** (unchecked) to prevent the node from attempting to re-download them.  

## Video Super-Resolution Model (Kandinsky 6.0 VSR 2.0)  

The **Element_KandinskySR Video Model Loader** downloads the full Diffusers bundle from [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) on first execution (totaling approximately 17.4 GB). This must be a complete bundle, with all three components and their `config.json` intact; if manually downloaded, maintain the directory structure:  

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

> Sampling settings (π-Flow grid, shift, starting noise) are read from `transformer/config.json` and `scheduler/scheduler_config.json` upon loading, so do not retain only the weight files. `latent_upscaler`'s `2x` and `4x` models are in the same weight file, and the loader instantiates only the one selected.  

---  

## Image Super-Resolution Settings  

| Parameter | Default / Values | Description |  
|---|---|---|  
| `upscale_factor` (Magnification Factor) | Default `4`; Optional `4`, `2` | The model was trained on both. |  
| `creativity` (Creativity) | Default `4`; Range `0–8` | Calibration step strength. Lower values are closer to the input image; higher values create more texture. |  
| `overlap` (Overlap) | Default `0.25`; Range `0–0.75` | Tile overlap. Larger values result in smoother seams but slower speed. |  
| `tile_batch_size` (Tile Batch Size) | Default `1` | Number of tiles processed together. The model is constrained by computation, and larger batches only increase memory (Approx. 2.5 GB per additional tile). |  
| `precision` (Precision) | Default `bf16`; Optional `fp32` | `bf16` matches the reference; `fp32` doubles memory. |  
| `attention` (Attention Mechanism) | Default `auto`; Optional `sdpa`, `sage` | `auto` follows ComfyUI's attention settings; `sdpa` and `sage` enforce the specified method. |  
| `torch_compile` | Disabled by default | Requires Triton (Windows: `triton-windows`). |  

> The model is deterministic: no noise, so no random seed (seed).  

## Video Super-Resolution Settings  

| Parameter | Default / Values | Description |  
|---|---|---|  
| `latent_upscaler` (Loader Option) | Default `2x`; `2x` for 2x, 2.25x; `4x` for 4x | The loader instantiates only the one selected; not used by the image magnification node. |  
| `attention` (Loader Option) | Default `auto`; Optional `sdpa`, `sage`, `nabla` | `auto` follows ComfyUI's attention settings; others enforce the specified method. `sage` requires SageAttention installation. See below. |  
| `upscale_factor` (Magnification Factor) | Default `2.25`; Optional `2`, `2.25`, `4` | 2.25x first bilinearly upscales 1.125x in pixel space, then runs the 2x tile process. |  
| `seed` (Random Seed) | Default `42` | Starting degradation noise seed; same seed results are reproducible, changing the seed alters the output. |  
| `lq_noise_multiplier` (Starting Noise Scale) | Default `1.0` (Training Value); Range `0–1.4` | Scales the checkpoint's built-in `lq_noise_scale` (This bundle: `0.7`, ddpm). See below. |  
| `shift` (Time Offset) | Default `5.0`; Recommended `3–6` | π-Flow time reparameterization `σ = shift·t/(1+(shift−1)·t)`; default matches the bundle `scheduler_config.json`, other values override it. See below. |  
| `overlap` (Overlap) | Default `0.2` | Matches the reference; larger values result in smoother seams but slower speed. |  
| `tiles_batch_size` (Tile Batch Size) | Default `1` | Number of tiles processed together for denoising; each additional tile adds Approx. 3 GB of VRAM (361 frames, 2x/2.25x scale). |  
| `frame_rate` (Frame Rate) | Default `24` | Rates above 24 fps are fixed-step downsampled to 24 fps; rates below 24 fps retain the original rate (slightly deviates from training distribution). Output frame rate is provided by the node's `frame_rate` output. |  
| `segment_frames` (Segment Frame Count) | Default `361` (`1 + 8×45`, 15 seconds at 24 fps); Values `1、9、…、361` (Step 8) | Video segments longer than this are processed window-by-window without truncation. See below. |  
| `context_frames` (Inter-Segment Overlap Frames) | Default `32` (1.3 seconds at 24 fps); Values `0、8、16、32` (Step 8); Actual overlap rounded up to `1 + 4k` (Default 33 frames) | Half of the overlap anchors to the SR latent of the previous window, with full overlap cross-fading; `0` indicates no anchoring, hard cuts between segments. See below. |  

> **`lq_noise_multiplier`**: Start = √(1−s²)·latent + s·noise, `s = 0.7 × scale`. `1.0` is the training value (Signal 0.71, Noise 0.70); `0.5` has s = 0.35 (Signal 0.94, Noise 0.35, Noise energy 1/4), closer to the upscaled latent, less texture, smoother, but deviates from the training distribution; `0` is noise-free start, seed no longer affects the result; node limit `1.4` (s = 0.98).  
>
> **`shift`**: Determines the noise level and strategy grid spreading for the second DiT call; the distillation strategy was trained at 5.0, deviating will leave its time grid, suggest minor experiments within 3–6 with the same seed for comparison.  
>
> **`attention`**: `auto` is full, exact attention, computation scales quadratically with tokens; `nabla` is checkpoint's sparse attention, significantly more efficient at 361-frame segments, approximate attention, first run compiles kernels. Both VRAM grow approximately linearly with tokens, the main difference is computation time and "exact vs approximate".  
>
> **Frames and Audio**: The entire video is first downsampled to 24 fps by `frame_rate`; if the frame count after downsampling is not `1 + 8k`, the last frame is duplicated up to 7 frames to pad the tail, then cropped after processing, so the output frame count equals the downsampled frame count, no truncation or dropped frames.  
>
> **VRAM**: 16 GB VRAM is sufficient; loading `2x` releases the main branch for 4x use, the latent upscaler weight is about 1.5 GB resident. KVAE decoding runs directly at weight precision bf16, segmented by single latent frames; decoding peak for 512x768 tiles is Approx. 12 GB (including weights and cache).
## License

MIT License, consistent with the original Kandinsky ImageSR 2.0 code and weights. The bundled VAE is from FLUX.1-schnell (Apache-2.0). The video part `kandinsky6_vsr/` is ported from the official Kandinsky 6.0 VSR's ComfyUI implementation (MIT / Apache-2.0), video weights are MIT; full declaration see `THIRD_PARTY_NOTICES.md`.