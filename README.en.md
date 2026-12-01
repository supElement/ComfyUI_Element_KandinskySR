<div align="center">

[![Chinese](https://img.shields.io/badge/语言-简体中文-red?style=for-the-badge)](./README.md)
[![English](https://img.shields.io/badge/Language-English-blue?style=for-the-badge)](./README.en.md)

</div>

# Element KandinskySR

A one-step x2 and x4 image super-resolution tool for ComfyUI, driven powerfully by [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). The single 4.5 billion parameter Kandinsky 5 Transformer supports both magnification levels; its text tower and cross-attention mechanisms have been pre-baked into small per-timestep tables, so **no prompt words or text encoder are required**. Each 1024 px output tile is encoded by FLUX VAE and decoded after one-step correction.

The same extension also ships **dedicated video super-resolution nodes** built on [Kandinsky 6.0 VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (2-step distilled π-Flow-DX), supporting x2, x2.25 and x4 video upscaling. The video nodes are fully separate from the image nodes.

[![Kandinsky Lab](https://img.shields.io/badge/Kandinsky%20Lab-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/kandinskylab/kandinsky-image-sr)
[![Weights](https://img.shields.io/badge/ImageSR%202.0-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

<img width="1729" height="966" alt="image" src="https://github.com/user-attachments/assets/d541099c-a030-4967-834e-18dd90f90162" />

> [!IMPORTANT]  
> Although the official [Kandinsky ComfyUI node](https://github.com/kandinskylab/kandinsky-image-sr/tree/main/comfyui) is provided, it requires installing `diffusers` library, which often causes serious dependency conflicts and breaks other nodes in your ComfyUI environment. This repository is an independent alternative.
> 
> * **🚫 No strong dependencies**：Completely rewritten based on ComfyUI's native `torch` and attention stack. **No `diffusers` installation required.**
> * **⚡ Performance optimization**：Deeply integrated with ComfyUI memory manager, safer GPU memory control; built-in 1024px seamless tiling, supports optional `torch.compile` acceleration.
> * **🛠️ Better experience**：Downloads models automatically on first run, supports easy installation via ComfyUI Manager.

## Features

- **x2 and x4 magnification** - Supports arbitrary size `IMAGE` input; batch images are upscaled one by one
- **Automatic model download** - Loader fetches checkpoints (weights) from Hugging Face on first run
- **Zero additional dependencies** - Transformer is re-implemented based on ComfyUI's native torch and attention; no Diffusers required
- **ComfyUI memory management** - Models are loaded and unloaded via ComfyUI's model manager
- **Seamless tiling** - Uses boundary-aware Hanning windows to blend 1024px output tiles, matching the reference pipeline exactly
- **Creativity control** - Supports nine calibration strengths preset for each magnification level
- **Optional torch.compile** - After a brief first compilation, Transformer speed improves by about 30%
- **Video super-resolution** - Dedicated nodes for x2 / x2.25 / x4; frames are aligned to 24 fps, processed in `segment_frames`-sized windows (default 361 frames / 15 s) with inter-segment anchoring, and nothing is truncated (the frame count is preserved); tiles are blended with Hanning windows
- **Scale-matched latent upscaler** - `2x` for 2x/2.25x and `4x` for 4x; the loader instantiates only the selected one

## Nodes

| Node | Description |
|------|-------------|
| **Element_KandinskySR Model Loader** | Downloads (if needed) and loads Transformer and FLUX VAE |
| **Element_KandinskySR Upscale** | Upscales images x2 or x4 |
| **Element_KandinskySR Video Model Loader** | Downloads (if needed) and loads the video SR DiT, 3D KVAE and latent upscaler |
| **Element_KandinskySR Video Upscale** | Upscales video frames x2, x2.25 or x4 |

The two image nodes are categorized under `Element_KandinskySR`; the two video nodes under `Element_KandinskySR/Video`.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/supElement/ComfyUI_Element_KandinskySR.git
cd ComfyUI_Element_KandinskySR
pip install -r requirements.txt
```

Or search `ComfyUI_Element_KandinskySR` in ComfyUI Manager.

## Model files and directory structure

On first execution, **Element_KandinskySR Model Loader** will automatically download two required weight files from [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0).

If you prefer manual model management, ensure files are placed in the exact directory structure shown below:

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
> If you have manually placed the files, set the `download_if_missing` option in the **Element_KandinskySR Model Loader** node to **`False`** (uncheck), to prevent the node from trying to re-download them.

### Video model (Kandinsky 6.0 VSR 2.0)

On first execution, **Element_KandinskySR Video Model Loader** downloads the full Diffusers bundle from [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (about 17.4 GB in total). It must remain a complete bundle: all three components and their `config.json` files are required. For manual downloads, keep this layout:

```text
📂 ComfyUI/
└── 📂 models/
    └── 📂 kandinsky_sr/
        └── 📂 Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/
            ├── 📄 model_index.json
            ├── 📂 transformer/
            │   ├── 📄 diffusion_pytorch_model.safetensors (~3.2 GB)
            │   └── 📄 config.json
            ├── 📂 vae/
            │   ├── 📄 diffusion_pytorch_model.safetensors (~7.0 GB)
            │   └── 📄 config.json
            ├── 📂 latent_upscaler/
            │   ├── 📄 diffusion_pytorch_model.safetensors (~7.3 GB)
            │   └── 📄 config.json
            └── 📂 scheduler/
                └── 📄 scheduler_config.json
```

Sampling settings (π-Flow grid, shift, start noise) are read at load time from `transformer/config.json` and `scheduler/scheduler_config.json`, so do not keep the weights alone. Both the `2x` and `4x` models live in the same `latent_upscaler` weights file; the loader instantiates only the selected one.

## Setup Instructions

- `upscale_factor` (Magnification): 4 or 2. The model has been trained on both.
- `creativity` (Creativity): (0 to 8, default 4): The strength of one step after calibration. Lower values are closer to the input original; higher values create more texture.
- `overlap` (Overlap): (default 0.25): The overlap degree of tiles. The larger the value, the smoother the seams, but the slower the speed.
- `tile_batch_size` (Tile Batch Size): (default 1): The number of tiles processed together. The model is limited by computation, so larger batches only increase GPU memory usage.
- `precision` (Accuracy): `bf16` is consistent with the reference; `fp32` doubles the memory.
- `attention` (Attention Mechanism): `auto` follows ComfyUI's attention settings; `sdpa` and `sage` force the use of the specified method.
- `torch_compile`: Requires Triton (`triton-windows` on Windows).

The model is deterministic: no noise, so no random seed (seed).

### Video setup instructions

- `latent_upscaler` (loader widget): `2x` for 2x and 2.25x, `4x` for 4x. The two cannot be loaded at once; the image nodes do not use it.
- `attention` (loader widget): default `auto`, which follows ComfyUI's attention settings (dense, exact attention; cost grows quadratically with clip length); `sdpa` forces PyTorch SDPA; `sage` uses SageAttention when installed; `nabla` is the checkpoint's own sparse NABLA attention, much cheaper on 361-frame clips, and compiles its kernels on the first run. Dense attention and NABLA both keep VRAM roughly linear in tokens, so memory barely changes; the difference is time and exactness (NABLA approximates dense).
- `upscale_factor` (Magnification): `2`, `2.25` or `4`, default `2.25`. 2.25x first bilinearly pre-upscales the pixels by 1.125, then runs the x2 tile pipeline.
- `seed`: seed of the degraded start noise; each tile uses `seed + tile index`, so results are randomized.
- `lq_noise_multiplier`: multiplies the checkpoint's `lq_noise_scale` (0.7 ddpm in this bundle): start = √(1−s²)·latent + s·noise with `s = 0.7 × multiplier`. 1.0 is the trained value (signal 0.71, noise 0.70); at 0.5, s=0.35 (signal 0.94, noise 0.35, a quarter of the noise energy), so the result stays closer to the upscaled latent with less texture and smoother output, but away from the trained distribution; 0 removes the noise (seeds stop mattering); from about 1.43 the ddpm start is clamped to pure noise and larger values do nothing.
- `shift` (time shift): the π-Flow reparametrization `σ = shift·t/(1+(shift−1)·t)` sets the noise level of the second DiT call and how the policy grid spreads. The default `5.0` matches the bundle's `scheduler_config.json`; any other value overrides it. The distilled policy was trained at 5.0, so deviations leave its time grid — try small changes (e.g. 3–6) and compare with the same seed.
- `overlap` (Overlap): default 0.2, matching the reference; more overlap is smoother but slower.
- `tiles_batch_size` (Tile Batch Size): default 1; tiles denoised together form one batch, so each extra tile roughly doubles VRAM (about 7 GB for one 361-frame tile).
- `frame_rate`: source video frame rate. Above 24 fps is thinned to 24 fps by fixed stride; below 24 fps is kept at its native rate (mildly out of distribution). The node's `frame_rate` output gives the rate to save at.
- `segment_frames` (Segment frames): default 361 (= `1 + 8×45`, 15 s at 24 fps), values 1, 9, … 361 (the `1 + 8k` grid, step 8). The KVAE temporal factor is 4, so a clip length must be `1 + 8k`, hence the step of 8. Longer videos are split into windows and each runs the full pipeline (encode → latent upscale → DiT → decode) instead of being cut; a shorter window lowers DiT activation VRAM (roughly linear in frames), at the cost of the fixed per-window model load/unload overhead and more seams.
- `context_frames` (Anchor frames): default 32 (1.3 s at 24 fps), values 0, 8, … 352 (step 8). Every window but the first has the previous window's last **super-resolved latents** written into its head at the same latent phase; they enter the final low-noise step and are pinned there, so the new frames continue from the previous SR result instead of starting from the source (a clean latent at high sigma is out of distribution for this distilled SR checkpoint and roughens the seam, hence the final-step injection). The window stride is aligned to a multiple of 4, so the overlap is `context_frames` rounded up to `1 + 4k` (32 → 33 frames) and new frames per window = `segment_frames − overlap`. The anchor output is not kept — the previous window's frames stay there, with no blending (cross-fading two renders overlaps them and produces ghosting). 0 disables anchoring, i.e. hard cuts between windows.
- The video node takes an `IMAGE` frame batch and outputs upscaled `IMAGE` frames and the frame rate, ready for `CreateVideo`; audio does not go through this node — connect it from the video loader straight to `CreateVideo` / `SaveVideo`.

**Segmentation and frame count**: the whole clip is first thinned to 24 fps according to `frame_rate`; when the resulting frame count is not `1 + 8k`, the tail is padded by repeating the last frame (up to 7 frames) and those padded frames are dropped from the output, so the output keeps the frame count of the resampled clip — nothing is truncated or lost (the output rate is given by `frame_rate`). The padded clip is then split into windows of `segment_frames`: every window is `1 + 8k` frames, and the last one is ceil-aligned so it ends exactly on the last frame. Inter-segment anchoring is described under `context_frames`. Audio does not pass through this node: the output duration matches the source, so connect the video loader's audio directly to `CreateVideo` / `SaveVideo`. The three weight files total about 17.4 GB, but the node puts them on the card one stage at a time (KVAE encode → latent upscaler → DiT denoise → KVAE decode), so the peak is one model plus its activations and a 16 GB GPU can run it; loading `2x` drops the x4-only trunk so the latent upscaler keeps ~1.5 GB resident. The KVAE decode runs natively in the weight dtype (bf16) without `autocast` — under autocast the norm promotes to fp32 and every later conv buffer follows that dtype, doubling the decode peak for no gain in the convs — and decodes one latent frame per causal segment; a 512x768 tile peaks around 12 GB (weights and cached memory included) and decodes 5 latent frames in about 2.4 s.

## Performance

Measured on RTX PRO 6000 Blackwell Max-Q (bf16, `torch_compile` enabled, model loaded):

| Input Size | Output Size | Number of Tiles | Time |
|---|---|---|---|
| 256x256 | x4, 1024x1024 | 1 | 0.6 seconds |
| 512x512 | x2, 1024x1024 | 1 | 0.7 seconds |
| 512x512 | x4, 2048x2048 | 9 | 4.6 seconds |
| 600x400 | x4, 2400x1600 | 6 | 3.4 seconds |
| 1024x1024 | x2, 2048x2048 | 9 | 4.9 seconds |
| 1024x1024 | x4, 4096x4096 | 25 | 10 seconds |
| 2048x2048 | x2, 4096x4096 | 25 | 12 seconds |

- The Transformer time for each tile is about 0.2 seconds, plus 0.25 seconds for VAE encoding and decoding. If `torch_compile` is not enabled, the Transformer for each tile is about 0.28 seconds.
- When `tile_batch_size` is 1 (7.9 GB weights), the peak GPU memory is about 11 GB. For each additional tile in the batch, GPU memory usage increases by about 2.5 GB.

## License

MIT License, consistent with the original Kandinsky ImageSR 2.0 code and weights. The bundled VAE is from FLUX.1-schnell (Apache-2.0). The video part's `kandinsky6_vsr/` is ported from the official Kandinsky 6.0 VSR ComfyUI implementation (MIT / Apache-2.0); the video weights are MIT. See `THIRD_PARTY_NOTICES.md` for the full notices.