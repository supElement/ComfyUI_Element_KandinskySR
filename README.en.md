<div align="center">

[![Chinese](https://img.shields.io/badge/语言-简体中文-red?style=for-the-badge)](./README.md)
[![English](https://img.shields.io/badge/Language-English-blue?style=for-the-badge)](./README.en.md)

</div>

# Element KandinskySR

A one-step x2 and x4 image super-resolution tool for ComfyUI, driven powerfully by [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). The single 4.5 billion parameter Kandinsky 5 Transformer supports both magnification factors; its text tower and cross-attention mechanisms have been pre-baked into small per-timestep tables, so **no prompt words or text encoder are required**. Each 1024 px output tile is encoded by FLUX VAE and decoded after one-step correction.

The same extension also provides an **independent video super-resolution node**, based on [Kandinsky 6.0 VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (distilled 2-step π-Flow-DX), supporting x2, x2.25, and x4 video magnification. The video node and image node are completely separate and do not affect each other.

[![Kandinsky Lab](https://img.shields.io/badge/Kandinsky%20Lab-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/kandinskylab/kandinsky-image-sr)
[![Weights](https://img.shields.io/badge/ImageSR%202.0-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

<img width="1729" height="966" alt="image" src="https://github.com/user-attachments/assets/d541099c-a030-4967-834e-18dd90f90162" />

> [!IMPORTANT]  
> Although the official [Kandinsky ComfyUI node](https://github.com/kandinskylab/kandinsky-image-sr/tree/main/comfyui) is provided, it requires installing `diffusers` library, which often leads to serious dependency conflicts and breaks other nodes in your ComfyUI environment. This repository is an independent alternative.
> 
> * **🚫 No strong dependencies**：Completely rewritten based on ComfyUI native `torch` and attention stack. **No need to install `diffusers`.**
> * **⚡ Performance optimization**：Deeply integrated with ComfyUI memory manager, safer GPU memory control; built-in 1024px seamless tiling, supports optional `torch.compile` acceleration.
> * **🛠️ Better experience**：Downloads models automatically on first run, supports easy installation via ComfyUI Manager.

---

## Features

- **x2 and x4 magnification** - Supports arbitrary size `IMAGE` input; batched images will be upscaled one by one
- **Seamless tiling** - Mixes 1024px output tiles using boundary-aware Hanning windows, completely consistent with reference pipeline
- **Creative control** - Supports nine calibration strengths preset for each magnification factor
- **Optional torch.compile** - After a brief first compilation, Transformer speed improves by about 30%
- **Video super-resolution** - Independent node, x2 / x2.25 / x4; aligns frames to 24 fps, processes windows by `segment_frames` (default 361 frames / 15 seconds per segment) with inter-segment anchoring, no truncation, keeps output frame count unchanged; adjacent tiles are fused using Hanning windows
- **Scale-matched latent space amplifier** - 2x and 2.25x use `2x` weights, 4x uses `4x` weights, loader loads only one as needed

## Nodes

| Node | Description |
|------|-------------|
| **Element_KandinskySR Model Loader** | Downloads (if needed) and loads Transformer and FLUX VAE |
| **Element_KandinskySR Upscale** | Upscales image x2 or x4 |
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
## Video Super-Resolution Model (Kandinsky 6.0 VSR 2.0)

**Element_KandinskySR Video Model Loader** downloads the complete Diffusers package (approximately 17.4 GB) from [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) on the first execution. This must be a complete package, with all three components and `config.json` intact; if downloading manually, keep the directory structure:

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

> Sampling settings (π-Flow grid, shift, starting noise) are read from `transformer/config.json` and `scheduler/scheduler_config.json` upon loading, so don't just keep the weight files. `latent_upscaler`'s `2x` and `4x` models are in the same weight file, and the loader instantiates only the one selected.

---

## Image Super-Resolution Settings Explanation

| Parameter | Default / Range | Description |
|---|---|---|
| `upscale_factor` (Magnification Factor) | `2` | The model was trained on both. |
| `creativity` (Creativity) | `4`| Range `0–8`; calibration step strength. Lower values are closer to the input original; higher values create more texture. |
| `overlap` (Overlap) | `0.25` | Tile overlap. The larger the value, the smoother the seams, but slower the speed. |
| `tile_batch_size` (Tile Batch Size) | `1` | Number of tiles processed together. The model is constrained by computation, so larger batches only increase memory usage. |
| `precision` (Precision) | `bf16` | `bf16` matches the reference; `fp32` doubles memory. |
| `attention` (Attention Mechanism) | `auto` | `auto` follows ComfyUI's attention settings; `sdpa` and `sage` force the specified method. |
| `torch_compile` | Disabled | Requires Triton (`triton-windows` on Windows). |

> The model is deterministic: no noise, so no random seed (seed).

## Video Super-Resolution Settings Explanation

| Parameter | Default / Range | Description |
|---|---|---|
| `latent_upscaler` (Loader Option) | `2x` for 2x, 2.25x; `4x` for 4x | Both cannot be loaded simultaneously; the image magnification node does not use it. |
| `attention` (Loader Option) | Default `auto`; optional `sdpa`, `sage`, `nabla` | `auto` follows ComfyUI's attention settings, full, precise attention, computation increases quadratically with segment length; `sdpa` forces PyTorch SDPA; `sage` uses SageAttention (requires installation); `nabla` is the sparse NABLA attention from the checkpoint, 361-frame long segments are significantly more computationally efficient, and the kernel will be compiled on the first run. Full attention and NABLA's memory both grow approximately linearly with the number of tokens, so memory difference is negligible; the difference mainly lies in time consumption and "precise vs. approximate". |
| `upscale_factor` (Magnification Factor) | Default `2.25`; optional `2`, `2.25`, `4` | 2.25x first bilinearly upscales 1.125x in pixel space, then runs the 2x tile process. |
| `seed` (Random Seed) | — | Starting degradation noise seed; each tile uses `seed + tile index`, so the result is random. |
| `lq_noise_multiplier` (Starting Noise Multiplier) | `1.0` as training value | Multiplied by the checkpoint's native `lq_noise_scale` (0.7 in this package, ddpm): start = √(1−s²)·latent + s·noise, `s = 0.7 × multiplier`. `1.0` as training value (signal 0.71, noise 0.70); `0.5` s=0.35 (signal 0.94, noise 0.35, noise energy 1/4), result is closer to upscaled latent, less texture, smoother, but deviates from training distribution; `0` is a noise-free start, seed no longer affects; above `1.43` s is clipped to 1 (pure noise start), and increasing further has no effect. |
| `shift` (Time Offset) | Default `5.0`; suggest small experiments like `3–6` | π-Flow sampler's time reparameterization `σ = shift·t/(1+(shift−1)·t)`, determines the noise level for the second DiT call and the spreading of the strategy grid. Default matches the package `scheduler_config.json`; other values override it. The distillation strategy was trained with 5.0, deviating will leave its time grid, suggest only small experiments and compare with the same seed. |
| `overlap` (Overlap) | Default `0.2` | Matches the reference; the larger the value, the smoother the seams, but slower the speed. |
| `tiles_batch_size` (Tile Batch Size) | Default `1` | Tiles going through denoising are concatenated into a batch; each additional tile approximately doubles memory (about 7 GB per tile at 361 frames). |
| `frame_rate` (Frame Rate) | Input video's frame rate | Above 24 fps will downsample to 24 fps at fixed steps; below 24 fps retains the original frame rate (will slightly deviate from training distribution). Output frame rate is given by the node's `frame_rate` output. |
| `segment_frames` (Segment Frame Count) | Default `361` (= `1 + 8×45`, 15 seconds at 24 fps); values `1、9、…、361` (`1 + 8k`, step 8) | KVAE's time compression factor is 4, so segment frame count must be `1 + 8k`, hence step 8. Videos longer than this length will be split into multiple windows and processed in full (encode → latent upscaling → DiT → decode) segment by segment, no truncation; the shorter the window, the lower the DiT activation memory (approximate linear growth with frame count), at the cost of fixed model loading overhead and increased seam count per segment. |
| `context_frames` (Anchor Frame Count Between Segments) | Default `32` (1.3 seconds at 24 fps); values `0、8、…、352` (step 8); actual overlap frames rounded up to `1 + 4k`, default is 33 frames | Except for the first segment, the **super-resolution result latent** at the end of the previous window is written into the anchor area at the beginning of the current window with the same latent phase, injected and locked to the output in the final low-noise denoising step, so the new frame continues from the previous segment's super-resolution instead of cold-starting from the original video; clean latent is an out-of-distribution input for the distillation SR model, making seams rough, so it is only injected in the final step. Window steps align to multiples of 4; newly added frames per segment = `segment_frames − actual overlap frames`. The output of the anchor area is not retained, and the interval reuses the previous window's content without any blending (overlapping rendering results will cause ghosting if cross-faded); `0` means no anchoring, hard cut between segments. |

> **Segmentation and Frame Count**: The entire video is first downsampled to 24 fps by `frame_rate`; if the downsampled frame count is not `1 + 8k`, the last frame is duplicated at the end (up to 7 frames), processed, and then the duplicated frames are cropped from the output, so the output frame count equals the downsampled frame count, no truncation or dropped frames (output frame rate see `frame_rate`). After padding, it is cut into multiple windows by `segment_frames`: each window is `1 + 8k` frames, the last window is aligned upwards to ensure it ends exactly at the last frame. Anchor between segments see `context_frames`. Audio does not pass through this node: output duration matches the original video, just connect the audio from the video loading node directly to `CreateVideo` / `SaveVideo`. 16 GB of GPU memory can run it; loading `2x` discards the main branch only for 4x use, the latent upscaler's resident weights are about 1.5 GB. KVAE decoding runs directly at weight precision bf16 and segments by individual latent frame; decoding peak for 512x768 tiles is about 12 GB (including weights and memory cache).
## License

MIT License, consistent with the original Kandinsky ImageSR 2.0 code and weights. The bundled VAE is from FLUX.1-schnell (Apache-2.0). The video part `kandinsky6_vsr/` is ported from the official Kandinsky 6.0 VSR's ComfyUI implementation (MIT / Apache-2.0), video weights are MIT; full statement see `THIRD_PARTY_NOTICES.md`.