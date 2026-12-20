from comfy_api.latest import io

from .modules import (
    ATTENTION_MODES,
    LATENT_UPSCALER_SCALES,
    MAX_VSR_FRAMES,
    PRECISIONS,
    VIDEO_ATTENTION_MODES,
    VIDEO_SCALES,
    ensure_model_dir,
    load_kandinsky_sr,
    load_kandinsky_vsr,
    upscale_images,
    upscale_video,
)


KandinskySRModelIO = io.Custom("KANDINSKY_SR_MODEL")
KandinskyVSRModelIO = io.Custom("KANDINSKY_VSR_MODEL")


class ElementKandinskySRModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ElementKandinskySRModelLoader",
            display_name="Element_KandinskySR Model Loader",
            category="Element_KandinskySR",
            description="Load Kandinsky ImageSR 2.0 (transformer + FLUX VAE) from models/kandinsky_sr. Missing files download from Hugging Face only when this node executes.",
            search_aliases=["kandinsky", "super resolution", "image upscale", "sr", "upscaler"],
            inputs=[
                io.Boolean.Input(
                    "download_if_missing",
                    default=True,
                    tooltip="Download kandinskylab/Kandinsky-ImageSR-2.0 (8.1 GB) into models/kandinsky_sr when it is missing.",
                ),
                io.Combo.Input(
                    "precision",
                    options=list(PRECISIONS),
                    default="bf16",
                    tooltip="bf16 (7.9 GB VRAM) matches the reference. fp32 doubles memory for no visible gain.",
                ),
                io.Combo.Input(
                    "attention",
                    options=list(ATTENTION_MODES),
                    default="auto",
                    tooltip="auto: ComfyUI's attention setting. sdpa: PyTorch scaled_dot_product_attention. sage: SageAttention if installed.",
                ),
                io.Boolean.Input(
                    "torch_compile",
                    default=False,
                    tooltip="Compile the transformer blocks with torch.compile (needs Triton; triton-windows on Windows). About 20% faster per tile after a one-time compile of roughly a minute.",
                ),
            ],
            outputs=[KandinskySRModelIO.Output("model")],
        )

    @classmethod
    def execute(cls, download_if_missing, precision, attention, torch_compile):
        return io.NodeOutput(load_kandinsky_sr(ensure_model_dir(download_if_missing), precision, attention, torch_compile))


class ElementKandinskySRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ElementKandinskySRUpscale",
            display_name="Element_KandinskySR Upscale",
            category="Element_KandinskySR",
            description="One-step diffusion super-resolution, x1, x2 or x4. x1 refines the image at its original resolution. The image is processed in tile_size px output tiles blended with Hanning windows, so any size works. Batches are upscaled image by image.",
            search_aliases=["kandinsky", "super resolution", "image upscale", "sr", "x4", "x2", "x1"],
            inputs=[
                KandinskySRModelIO.Input("model"),
                io.Image.Input("images"),
                io.Combo.Input("upscale_factor", options=["4", "2", "1"], default="4"),
                io.Int.Input(
                    "creativity",
                    default=4,
                    min=0,
                    max=8,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="Calibrated strength 0..8. 4 is the model default; lower stays closer to the input, higher invents more detail.",
                ),
                io.Float.Input(
                    "overlap",
                    default=0.25,
                    min=0.0,
                    max=0.75,
                    step=0.05,
                    tooltip="Tile overlap. 0.25 is the reference; more overlap is smoother but slower.",
                ),
                io.Int.Input(
                    "tile_batch_size",
                    default=1,
                    min=1,
                    max=32,
                    tooltip="Tiles encoded, denoised and decoded together. The model is compute-bound, so 1 is as fast as larger batches; each extra tile adds about 2.5 GB of VRAM.",
                ),
                io.Int.Input(
                    "tile_size",
                    default=1024,
                    min=256,
                    max=2048,
                    step=64,
                    tooltip="Output tile side in pixels (multiple of 16; UI steps by 64). 1024 is the model's training size. Larger tiles use much more VRAM (attention cost grows with tile^4) and score slightly higher; smaller tiles save VRAM but drift from the training size.",
                ),
            ],
            outputs=[io.Image.Output("images")],
        )

    @classmethod
    def execute(cls, model, images, upscale_factor, creativity, overlap, tile_batch_size, tile_size=1024):
        return io.NodeOutput(upscale_images(model, images, int(upscale_factor), creativity, overlap, tile_batch_size, tile_size))


class ElementKandinskyVSRModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ElementKandinskyVSRModelLoader",
            display_name="Element_KandinskySR Video Model Loader",
            category="Element_KandinskySR/Video",
            description="Load Kandinsky 6.0 Video SR 2.0 (SR DiT + 3D KVAE + latent upscaler) from models/kandinsky_sr. Missing files download from Hugging Face only when this node executes.",
            search_aliases=["kandinsky", "video super resolution", "video upscale", "vsr", "sr"],
            inputs=[
                io.Boolean.Input(
                    "download_if_missing",
                    default=True,
                    tooltip="Download kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers (17.4 GB) into models/kandinsky_sr when it is missing.",
                ),
                io.Combo.Input(
                    "latent_upscaler",
                    options=list(LATENT_UPSCALER_SCALES),
                    default="2x",
                    tooltip="Latent upscaler to load: 2x for 2x/2.25x video, 4x for 4x video. Loading both at once would need about 7 GB of extra RAM.",
                ),
                io.Combo.Input(
                    "attention",
                    options=list(VIDEO_ATTENTION_MODES),
                    default="auto",
                    tooltip="auto: ComfyUI's attention setting (dense, exact; cost grows quadratically with clip length). sdpa: PyTorch scaled_dot_product_attention. sage: SageAttention if installed. nabla: sparse NABLA (the checkpoint's own config), much cheaper on 361-frame clips; first run compiles its kernels.",
                ),
            ],
            outputs=[KandinskyVSRModelIO.Output("model")],
        )

    @classmethod
    def execute(cls, download_if_missing, latent_upscaler, attention):
        return io.NodeOutput(load_kandinsky_vsr(download_if_missing, latent_upscaler, attention))


class ElementKandinskyVSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ElementKandinskyVSRUpscale",
            display_name="Element_KandinskySR Video Upscale",
            category="Element_KandinskySR/Video",
            description="Video super-resolution x2, x2.25 or x4 with Kandinsky 6.0 VSR 2.0. Feed an IMAGE frame batch; frames are thinned toward 24 fps and processed in anchored, overlapping windows of segment_frames frames, so clips of any length work. The output keeps the input frame count, so source audio can go straight to the video saver.",
            search_aliases=["kandinsky", "video super resolution", "video upscale", "vsr", "x4", "x2"],
            inputs=[
                KandinskyVSRModelIO.Input("model"),
                io.Image.Input("images"),
                io.Combo.Input("upscale_factor", options=list(VIDEO_SCALES), default="2.25"),
                io.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Noise of the degraded start. Each tile uses seed + its index.",
                ),
                io.Float.Input(
                    "detail_strength",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Mix of the 2-step DiT result and the latent upscaler's output, blended in latent space before the KVAE decode. 1.0 is the full DiT result (trained behaviour); lower keeps more of the plain latent upscaler, which is softer and closer to the source; 0 gives the latent upscaler alone, and the seed no longer matters.",
                ),
                io.Float.Input(
                    "shift",
                    default=5.0,
                    min=0.1,
                    max=20.0,
                    step=0.1,
                    tooltip="pi-Flow time shift: the noise level of the second DiT call (the first call is always sigma 1). 5.0 is the checkpoint's distillation value; lower (e.g. 3-4.5) is more conservative and less AI-looking, higher redraws more and adds texture. Deviating from 5.0 leaves the distilled time grid.",
                ),
                io.Float.Input(
                    "overlap",
                    default=0.2,
                    min=0.0,
                    max=0.95,
                    step=0.01,
                    tooltip="Tile overlap. 0.2 is the reference; more overlap is smoother but slower.",
                ),
                io.Int.Input(
                    "tiles_batch_size",
                    default=1,
                    min=1,
                    max=16,
                    tooltip="Tiles denoised together. Each extra tile adds about 3 GB of VRAM.",
                ),
                io.Float.Input(
                    "frame_rate",
                    default=24.0,
                    min=1.0,
                    max=240.0,
                    tooltip="Source frame rate. Above 24 fps is thinned to 24; below is kept and runs slightly out of distribution.",
                ),
                io.Int.Input(
                    "segment_frames",
                    default=MAX_VSR_FRAMES,
                    min=1,
                    max=MAX_VSR_FRAMES,
                    step=8,
                    tooltip="Frames per temporal window (1 + 8k: 1, 9, ... 361 = 15 s at 24 fps, the model's grid and longest window). Longer clips are split into windows instead of being cut. A shorter window cuts DiT VRAM, at the cost of more seams and model reloads.",
                ),
                io.Int.Input(
                    "context_frames",
                    default=32,
                    min=0,
                    max=352,
                    step=8,
                    tooltip="Overlap between adjacent windows, in source frames. The window stride is aligned to the 4-frame latent phase, so the real overlap is rounded up to 1 + 4k (8 gives 9 frames, 32 gives 33) and new frames per window = segment_frames - overlap. Half of the overlap is pinned to the previous window's SR latents at the final low-noise step and the overlap is crossfaded between the two results. 0 = hard cuts.",
                ),
            ],
            outputs=[io.Image.Output("images"), io.Float.Output("frame_rate")],
        )

    @classmethod
    def execute(
        cls,
        model,
        images,
        upscale_factor,
        seed,
        detail_strength,
        shift,
        overlap,
        tiles_batch_size,
        frame_rate,
        segment_frames,
        context_frames,
    ):
        frames, fps = upscale_video(
            model,
            images,
            upscale_factor,
            seed,
            detail_strength,
            shift,
            overlap,
            tiles_batch_size,
            frame_rate,
            segment_frames,
            context_frames,
        )
        return io.NodeOutput(frames, fps)
