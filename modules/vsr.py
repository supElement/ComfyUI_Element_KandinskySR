"""Kandinsky 6.0 Video SR 2.0 (VSR).

The SR DiT runs as a ComfyUI diffusion model; the KVAE and the latent upscaler
are plain modules moved onto the card for their stage only. One pass encodes a
window, upscales each latent tile, denoises it from the seeded degraded start
with the distilled pi-Flow policy, decodes and blends the tiles with Hann
windows. Clips longer than the window are split into overlapping windows: half
of the previous window's sampled latent tail is written into the head of the
next window at the matching latent phase, enters the final low-noise DiT call
and is pinned there, and the overlap is crossfaded from the previous window's
result to the new one, so only the new frames are copied. A tail short of
``1 + 8k`` frames is padded by
repeating the last frame and those padded frames are dropped from the result,
so the output keeps the input length.
"""

import contextlib
import logging

import comfy.model_management as mm
import comfy.sd
import comfy.utils
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from ..kandinsky6_vsr import sampling
from ..kandinsky6_vsr.bundle_sampling import attach_bundle_sampling
from ..kandinsky6_vsr.nabla import warmup as warmup_nabla
from ..kandinsky6_vsr.runtime.constants import MAX_NUM_FRAMES
from ..kandinsky6_vsr.runtime.core.algo.latent_upscaler import (
    latent_upscaler_for_scale,
    load_single_latent_upscaler,
    run_latent_upscaler,
)
from ..kandinsky6_vsr.runtime.core.algo.tiling_utils import TileGrid, extract_all_tiles, stitch_tiles_hanning
from ..kandinsky6_vsr.runtime.core.components.model.vae_io import cast_to_module_dtype, denormalize_to_uint8
from ..kandinsky6_vsr.runtime.core.components.video_kvae.cached_model import CachedCausalVAE
from ..kandinsky6_vsr.runtime.pipeline.diffusers_bundle import (
    COMPONENT_WEIGHTS,
    kvae_architecture,
    lu_bank_conf_from_component,
    read_component_config,
    resolve_component_config_dir,
)
from ..kandinsky6_vsr.runtime.pipeline.source_padding import SourcePadding, source_padding
from ..kandinsky6_vsr.runtime.pipeline.tile_grid import compute_tile_grid_even
from ..kandinsky6_vsr.runtime.pipeline.upscale_utils import (
    pre_upscale_size,
    pre_upscale_video,
    resolve_scale_request,
)
from ..kandinsky6_vsr.runtime.pipeline.video_io import (
    align_to_vae_stride,
    ceil_to_vae_stride,
    resample_to_target_fps,
)
from ..kandinsky6_vsr.sr_contract import ATTENTION_CONFIG, DIT_CONFIG, RESOLUTIONS, RUN_DEFAULTS, SR_COMMON, VAE
from .downloader import ensure_vsr_model_dir
from .sr import attention_fn


SPATIAL_FACTOR = int(VAE["spatial_factor"])
TEMPORAL_FACTOR = int(VAE["temporal_factor"])
VISUAL_SIZE = int(SR_COMMON["visual_size"])
VIDEO_SCALES = {"2": 2.0, "2.25": 2.25, "4": 4.0}
VIDEO_ATTENTION_MODES = ("auto", "sdpa", "sage", "nabla")
MAX_VSR_FRAMES = MAX_NUM_FRAMES
LATENT_UPSCALER_SCALES = ("2x", "4x")
LU_WEIGHTS = "latent_upscaler/" + COMPONENT_WEIGHTS

LOGGER = logging.getLogger(__name__)

_DIT_BYTES_PER_TOKEN = 96 * 1024

# Stage weights in ~0.05 s units (encode chunk, latent tile, DiT call, decode chunk).
_ENCODE_UNIT = 8
_UPSCALE_UNIT = 2
_SAMPLE_UNIT = 49
_DECODE_UNIT = 7

# The 2x entry stores a complete private second stage plus a full x4 trunk for
# joint training; at inference only the x2 path runs, so the trunk is released.
_X4_ONLY_MODULES = (
    "input_proj",
    "mid_output_head",
    "upsample_1",
    "upsample_2",
    "pre_blocks",
    "mid_blocks",
    "post_blocks",
    "output_proj",
)


class K6SRVAE:
    def __init__(self, module):
        self.module = module

    @property
    def scaling_factor(self):
        return float(self.module.config.scaling_factor)


class K6LatentUpscaler:
    def __init__(self, module):
        self.module = module


class KandinskyVSRModel:
    def __init__(self, patcher, vae, upscaler, attention="auto"):
        self.patcher = patcher
        self.vae = vae
        self.upscaler = upscaler
        self.attention = attention


def _weight_dtype(device):
    return torch.bfloat16 if mm.should_use_bf16(device) else torch.float32


def _autocast(device):
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def load_kandinsky_vsr(download_if_missing, latent_upscaler_scale="2x", attention="auto"):
    if attention not in VIDEO_ATTENTION_MODES:
        raise ValueError(f"attention must be one of {VIDEO_ATTENTION_MODES}, got {attention!r}.")
    bundle = ensure_vsr_model_dir(download_if_missing)
    weights = bundle / "transformer" / COMPONENT_WEIGHTS
    sr_model = comfy.sd.load_diffusion_model(str(weights), disable_dynamic=True)
    if getattr(sr_model.model.diffusion_model, "n_grid", None) is None:
        raise ValueError(
            f"{weights} is not a Kandinsky 6 SR diffusion model. Delete the bundle and let the loader "
            "download it again."
        )
    try:
        sampling.sampling_settings(sr_model)
    except ValueError:
        attach_bundle_sampling(sr_model, weights)
    return KandinskyVSRModel(
        sr_model, _load_kvae(bundle), _load_latent_upscaler(bundle, latent_upscaler_scale), attention
    )


def _load_kvae(bundle):
    vae_dir = bundle / "vae"
    config_dir = resolve_component_config_dir(vae_dir, "vae")
    component = read_component_config(config_dir)
    if (component.get("spatial_factor"), component.get("temporal_factor")) != (SPATIAL_FACTOR, TEMPORAL_FACTOR):
        raise ValueError("KVAE component must use the released spatial/temporal factors (16, 4).")
    architecture = kvae_architecture(config_dir)
    if any(params.get("z_channels") != int(DIT_CONFIG["in_visual_dim"]) for params in (architecture.encoder_params, architecture.decoder_params)):
        raise ValueError("KVAE component must use the released 64 latent channels.")
    config = OmegaConf.create(
        {
            "scaling_factor": architecture.scaling_factor,
            "encoder_params": architecture.encoder_params,
            "decoder_params": architecture.decoder_params,
        }
    )
    vae = CachedCausalVAE(encoder_conf=config.encoder_params, decoder_conf=config.decoder_params)
    vae.init_from_ckpt(str(vae_dir / COMPONENT_WEIGHTS))
    vae = vae.eval().requires_grad_(False).to(dtype=_weight_dtype(mm.get_torch_device()))
    vae.config = config
    return K6SRVAE(vae)


def _load_latent_upscaler(bundle, target_scale):
    lu_dir = bundle / "latent_upscaler"
    config_dir = resolve_component_config_dir(lu_dir, "latent_upscaler")
    bank = lu_bank_conf_from_component(config_dir, weights_dir=lu_dir)
    entries = [entry for entry in bank.latent_upscaler.models if str(entry.get("target_scale")) == target_scale]
    if len(entries) != 1:
        raise FileNotFoundError(f"Expected one latent-upscaler entry with target_scale={target_scale!r}, found {len(entries)}.")
    entry = OmegaConf.create(
        {
            "checkpoint": str(lu_dir / COMPONENT_WEIGHTS),
            "use_ema": bool(entries[0].get("use_ema", True)),
            "target_scale": str(entries[0].get("target_scale", "4x")),
            "model": entries[0]["model"],
            "state_prefix": entries[0].get("state_prefix"),
        }
    )
    upscaler = load_single_latent_upscaler(entry, device="cpu", vae_scaling_factor=1.0)
    if getattr(upscaler, "x2_tail_mode", None) == "private_full":
        # private_full duplicates every stage the x2 route touches, so the x4
        # trunk is dead weight: drop it instead of moving ~3 GB onto the card.
        for name in _X4_ONLY_MODULES:
            setattr(upscaler, name, None)
        kept = sum(parameter.numel() for parameter in upscaler.parameters()) * 2 / 2**30
        LOGGER.info("Kandinsky VSR: x2 latent upscaler keeps %.2f GiB, x4 trunk released", kept)
    return K6LatentUpscaler(upscaler)


def _closest_base(height, width):
    ratio = width / height if height else 1.0
    return min(RESOLUTIONS[VISUAL_SIZE], key=lambda hw: abs(hw[1] / hw[0] - ratio))


def _tile_geometry(height, width, scale, overlap):
    base_h, base_w = _closest_base(height, width)
    if base_h % scale or base_w % scale:
        raise ValueError(f"scale x{scale} does not divide the base resolution {base_h}x{base_w}")
    tile_hw = (base_h // scale, base_w // scale)
    grid = compute_tile_grid_even(height, width, tile_hw, overlap, SPATIAL_FACTOR)
    return (base_h, base_w), tile_hw, grid


def _latent_grid(pixel_grid):
    values = (pixel_grid.tile_h, pixel_grid.tile_w, *pixel_grid.tops, *pixel_grid.lefts)
    if any(value % SPATIAL_FACTOR for value in values):
        raise ValueError(f"Pixel tile grid {pixel_grid} is not aligned to the VAE stride {SPATIAL_FACTOR}.")
    return TileGrid(
        pixel_grid.tile_h // SPATIAL_FACTOR,
        pixel_grid.tile_w // SPATIAL_FACTOR,
        tuple(top // SPATIAL_FACTOR for top in pixel_grid.tops),
        tuple(left // SPATIAL_FACTOR for left in pixel_grid.lefts),
    )


def _dit_memory(frames, base_hw, tiles_batch_size):
    latent_frames = (frames - 1) // TEMPORAL_FACTOR + 1
    tokens = latent_frames * (base_hw[0] // SPATIAL_FACTOR) * (base_hw[1] // SPATIAL_FACTOR)
    return tiles_batch_size * tokens * _DIT_BYTES_PER_TOKEN


class _Progress:
    """One weighted total, two displays: the node bar in ComfyUI and a console tqdm bar."""

    def __init__(self, total, desc):
        self.total = int(total)
        self.value = 0
        self._node = comfy.utils.ProgressBar(self.total)
        self._tq = tqdm(total=self.total, desc=desc, unit="it", dynamic_ncols=True)

    def add(self, units):
        self.value += int(units)
        self._tq.update(int(units))
        self._node.update(int(units))

    def stage(self, text):
        self._tq.set_description(text, refresh=True)

    def close(self):
        self._tq.close()


def _encode_chunks(frames):
    """Segments the KVAE encode splits a window of ``frames`` into."""
    return 1 + max(0, (frames - 17 + 15) // 16)


def _segment_windows(total, segment, context):
    """Split ``[0, total)`` into ``(start, length)`` windows of ``1 + 8k`` frames.

    Every window but the last is ``segment`` long, and each one starts at most
    ``context`` frames before the previous window ends so that the head can hold
    the previous window's locked SR tail. With anchoring the stride is rounded
    down to a multiple of 4, the KVAE temporal phase, so every window starts on
    the same latent phase and the anchor latents land on the same frames; the
    head then measures ``context .. context + 3`` frames. The last window ends
    exactly on the clip end, so its length is the next ``1 + 8k`` frame count and
    it starts at most 7 frames earlier than the strided start.
    """
    if total <= segment:
        return [(0, total)]
    stride = max(1, segment - context)
    if context > 0 and stride >= TEMPORAL_FACTOR:
        stride -= stride % TEMPORAL_FACTOR
    windows = []
    start = 0
    while total - start > segment:
        windows.append((start, segment))
        start += stride
    length = ceil_to_vae_stride(total - start)
    windows.append((total - length, length))
    return windows


class _SRRun:
    """One run with the KVAE, the latent upscaler and the DiT taking turns on the card.

    ComfyUI's dynamic VRAM never evicts one dynamic model for another, so the
    three models keep their own plain handles and only the stage that runs holds
    the device: the KVAE encodes, the upscaler prepares every tile, the DiT
    samples every tile, and the KVAE decodes, each one loaded and released alone.
    The KVAE's halves are moved separately, so the idle decoder (~2.8 GiB bf16)
    stays on the host while the encoder (~0.5 GiB) runs and vice versa.
    """

    def __init__(self, sr_model, sr_vae, upscaler, dit_memory, progress):
        self.sr_model, self.sr_vae, self.upscaler = sr_model, sr_vae, upscaler
        self.dit_memory, self.progress = dit_memory, progress
        self.device = mm.get_torch_device()
        self.window = ""

    @contextlib.contextmanager
    def _on_device(self, *modules):
        for module in modules:
            module.to(self.device)
        try:
            yield
        finally:
            for module in modules:
                module.to("cpu")
            mm.soft_empty_cache()

    def _unload_dit(self):
        mm.unload_model_and_clones(self.sr_model)
        mm.soft_empty_cache()

    def _log_stage(self, stage):
        if not LOGGER.isEnabledFor(logging.DEBUG) or self.device.type != "cuda":
            return
        free, total = torch.cuda.mem_get_info(self.device)
        LOGGER.debug(
            "Kandinsky VSR %s: allocated %.2f GiB, reserved %.2f GiB, device free %.2f/%.2f GiB",
            stage,
            torch.cuda.memory_allocated(self.device) / 2**30,
            torch.cuda.memory_reserved(self.device) / 2**30,
            free / 2**30,
            total / 2**30,
        )

    def encode_video(self, video):
        self.progress.stage(f"Kandinsky VSR {self.window} encode")
        vae = self.sr_vae.module
        with self._on_device(vae.encoder):
            # Normalize and cast on the host: a full-clip fp32 copy would not fit
            # beside the VAE, and encode moves one chunk at a time on its own.
            pixels = cast_to_module_dtype(
                vae.encoder, vae.normalize_data(video.permute(1, 0, 2, 3).unsqueeze(0).float())
            )
            latent = vae.encode(pixels, progress=lambda: self.progress.add(_ENCODE_UNIT))[0]
            self._log_stage("encode")
            return latent.squeeze(0).permute(1, 0, 2, 3).float().cpu()

    def _upscale(self, tiles):
        module = self.upscaler.module
        out = []
        for tile in tiles:
            z = cast_to_module_dtype(module, tile.permute(1, 0, 2, 3).unsqueeze(0).to(self.device, torch.float32))
            with _autocast(self.device):
                upscaled = run_latent_upscaler(module, z * self.sr_vae.scaling_factor)
            out.append(upscaled.squeeze(0).permute(1, 2, 3, 0).float().cpu())
            self.progress.add(_UPSCALE_UNIT)
        return torch.cat(out, dim=0)

    def decode(self, latent, batch):
        vae = self.sr_vae.module
        decode_tile = vae.decode_fast if self.device.type == "cuda" else vae.decode
        dtype = next(vae.parameters()).dtype
        latent = latent.to(self.device)
        latent_frames = latent.shape[0] // batch
        # One latent frame (4 pixel frames) per causal segment: same output as the
        # default 4-frame split, but the peak activation fits beside the weights.
        split_list = [TEMPORAL_FACTOR] * latent_frames
        # Decode runs in the weight dtype, not under autocast: autocast promotes
        # the norm to fp32 and every later conv buffer follows that dtype, which
        # doubles the decode peak for no gain in the convs (they are bf16 anyway).
        latents = latent.reshape(batch, latent_frames, *latent.shape[1:]) / self.sr_vae.scaling_factor
        latents = latents.permute(0, 4, 1, 2, 3).to(dtype)
        tick = lambda: self.progress.add(_DECODE_UNIT)
        decoded = [
            denormalize_to_uint8(vae, decode_tile(latents[index : index + 1], split_list, tick).sample)
            for index in range(batch)
        ]
        return torch.cat(decoded, dim=0)

    def tiles(
        self,
        tile_inputs,
        *,
        seed,
        num_steps,
        tiles_batch_size,
        detail_strength=1.0,
        shift=None,
        anchor_in=None,
        anchor_spec=None,
        keep_anchor=0,
        keep_offset=None,
    ):
        dtype = self.sr_model.model.get_dtype_inference()
        diffusion_model = self.sr_model.model.diffusion_model
        options = self.sr_model.model_options.get("transformer_options", {})
        if not options.get("k6_vsr_disable_nabla", False):
            warmup_nabla(
                self.device,
                ATTENTION_CONFIG,
                heads=int(diffusion_model.num_heads),
                head_dim=int(diffusion_model.head_dim),
            )
        settings = sampling.sampling_settings(self.sr_model)
        noise_scale = float(settings["lq_noise_scale"])
        noise_type = str(settings["lq_noise_type"])
        if noise_type == "ddpm":
            # The ddpm start keeps the variance at 1 only while the scale is <= 1.
            noise_scale = min(noise_scale, 1.0)

        prepared = []
        self.progress.stage(f"Kandinsky VSR {self.window} latent upscale")
        with self._on_device(self.upscaler.module):
            for start in range(0, len(tile_inputs), tiles_batch_size):
                mm.throw_exception_if_processing_interrupted()
                chunk = tile_inputs[start : start + tiles_batch_size]
                prepared.append((self._upscale(chunk), len(chunk), start))
            self._log_stage("latent upscaler")

        anchors_out = [None] * len(tile_inputs) if keep_anchor > 0 else None
        latents = []
        self.progress.stage(f"Kandinsky VSR {self.window} DiT sampling")
        sample_tick = lambda n=1: self.progress.add(n * _SAMPLE_UNIT)
        for lq_latent, batch, start in prepared:
            mm.throw_exception_if_processing_interrupted()
            initial = sampling.degraded_start(
                lq_latent.to(device=self.device, dtype=dtype),
                seed=seed + start,
                noise_scale=noise_scale,
                noise_type=noise_type,
            )
            lock_mask = lock_values = None
            if anchor_in is not None and anchor_spec is not None and anchor_spec[1] > 0:
                position, count = anchor_spec
                frames = initial.shape[0] // batch
                lock_mask = torch.zeros(initial.shape[0], dtype=torch.bool, device=initial.device)
                lock_values = initial.clone()
                for item in range(batch):
                    begin = item * frames + position
                    lock_values[begin : begin + count] = anchor_in[start + item].to(initial.device, initial.dtype)
                    lock_mask[begin : begin + count] = True
            latent = sampling.sample(
                self.sr_model,
                initial,
                batch,
                num_steps,
                sample_tick,
                self.dit_memory,
                shift,
                lock_mask,
                lock_values,
            )
            if detail_strength < 1.0:
                # Mix the DiT result with the latent upscaler's own output: 0 keeps the upscaler alone.
                upscaled = lq_latent.to(latent.device, torch.float32)
                latent = latent.float() * detail_strength + upscaled * (1.0 - detail_strength)
            if anchors_out is not None:
                per_tile = latent.reshape(batch, -1, *latent.shape[1:])
                begin = per_tile.shape[1] - keep_anchor if keep_offset is None else keep_offset
                for item in range(batch):
                    anchors_out[start + item] = per_tile[item, begin : begin + keep_anchor].float().cpu()
            latents.append((latent.float().cpu(), batch))
        del prepared
        self._log_stage("DiT sampling")
        self._unload_dit()

        outputs = []
        self.progress.stage(f"Kandinsky VSR {self.window} KVAE decode")
        with self._on_device(self.sr_vae.module.decoder):
            self._log_stage("pre-decode")
            for latent, batch in latents:
                mm.throw_exception_if_processing_interrupted()
                outputs.extend(sample.cpu() for sample in self.decode(latent, batch))
            self._log_stage("decode")
        return outputs, anchors_out


def comfy_images_to_tchw_uint8(images, chunk_frames=16):
    # Frame chunks keep the float temporaries window-sized instead of clip-sized;
    # a whole-clip float copy of a long video is tens of GB of host RAM.
    frames, height, width = images.shape[0], images.shape[1], images.shape[2]
    out = torch.empty((frames, 3, height, width), dtype=torch.uint8)
    for start in range(0, frames, chunk_frames):
        rgb = images[start : start + chunk_frames, ..., :3].detach().cpu().float()
        out[start : start + rgb.shape[0]] = (
            (rgb * 255.0).round_().clamp_(0, 255).to(torch.uint8).permute(0, 3, 1, 2)
        )
    return out


def sr_frames_to_comfy_images(frames, chunk_frames=16):
    # Stitched output is [C, T, H, W]; the float IMAGE is 4x that uint8 buffer,
    # so fill it chunk by chunk instead of holding a second whole-clip copy.
    channels, total, height, width = frames.shape
    out = torch.empty((total, height, width, channels), dtype=torch.float32)
    frames = frames.detach().cpu()
    for start in range(0, total, chunk_frames):
        chunk = frames[:, start : start + chunk_frames].float().div_(255.0)
        out[start : start + chunk.shape[1]] = chunk.permute(1, 2, 3, 0)
    return out


def upscale_video(
    model,
    images,
    upscale_factor="2.25",
    seed=int(RUN_DEFAULTS["seed"]),
    detail_strength=1.0,
    shift=5.0,
    overlap=float(RUN_DEFAULTS["overlap"]),
    tiles_batch_size=1,
    frame_rate=float(SR_COMMON["fps"]),
    segment_frames=MAX_VSR_FRAMES,
    context_frames=32,
):
    if shift <= 0:
        raise ValueError("shift must be > 0.")
    scale = VIDEO_SCALES[str(upscale_factor)]
    sr_model = model.patcher.clone()
    options = sr_model.model_options.setdefault("transformer_options", {})
    options["k6_vsr_disable_nabla"] = model.attention != "nabla"
    options["_k6_vsr_attention"] = None if model.attention in ("nabla", "auto") else attention_fn(model.attention)

    video, fps = resample_to_target_fps(comfy_images_to_tchw_uint8(images), float(frame_rate))
    source_frames = video.shape[0]
    aligned_frames = ceil_to_vae_stride(source_frames)
    if aligned_frames > source_frames:
        tail = video[-1:].expand(aligned_frames - source_frames, *video.shape[1:])
        video = torch.cat((video, tail), dim=0)
    tiling_scale, pre_upscale = resolve_scale_request(scale)
    if latent_upscaler_for_scale(model.upscaler.module, tiling_scale) is None:
        raise ValueError(
            f"Select the x{tiling_scale} latent upscaler in the VSR model loader for a {upscale_factor}x run."
        )

    requested = int(segment_frames)
    segment = min(align_to_vae_stride(requested), MAX_VSR_FRAMES)
    if segment != requested:
        LOGGER.warning(
            "segment_frames must be 1 + 8k in [1, %d] (the VAE temporal stride); using %d instead of %d.",
            MAX_VSR_FRAMES, segment, requested,
        )
    requested_context = int(context_frames)
    context = min(max(requested_context, 0), segment - 1)
    if context != requested_context:
        LOGGER.warning(
            "context_frames must be in [0, segment_frames - 1]; using %d instead of %d.",
            context, requested_context,
        )
    frames = video.shape[0]
    windows = _segment_windows(frames, segment, context)

    height, width = video.shape[-2:]
    if pre_upscale != 1.0:
        height, width = pre_upscale_size(height, width, pre_upscale, SPATIAL_FACTOR)

    padding = source_padding(height, width, SPATIAL_FACTOR, lambda h, w: _tile_geometry(h, w, tiling_scale, overlap)[1])
    height, width = padding.padded_hw((height, width))
    base_hw, _, pixel_grid = _tile_geometry(height, width, tiling_scale, overlap)
    latent_grid = _latent_grid(pixel_grid)

    steps = sampling.steps_per_tile(sr_model, int(RUN_DEFAULTS["num_steps"]))
    batches = (pixel_grid.total_tiles + tiles_batch_size - 1) // tiles_batch_size
    total = 0
    for _, length in windows:
        total += _encode_chunks(length) * _ENCODE_UNIT
        total += pixel_grid.total_tiles * _UPSCALE_UNIT
        total += batches * steps * _SAMPLE_UNIT
        total += batches * ((length - 1) // TEMPORAL_FACTOR + 1) * _DECODE_UNIT
    progress = _Progress(total, "Kandinsky VSR")
    run = _SRRun(sr_model, model.vae, model.upscaler, _dit_memory(segment, base_hw, tiles_batch_size), progress)

    heads = [0]
    for index in range(1, len(windows)):
        previous_start, previous_length = windows[index - 1]
        heads.append(previous_start + previous_length - windows[index][0])
    if len(windows) > 1:
        pinned_frames = heads[1] // 2
        anchor_slots = -(-(pinned_frames - 1) // TEMPORAL_FACTOR) if pinned_frames > 1 else 0
        LOGGER.info(
            "Kandinsky VSR: %d frames split into %d windows of up to %d frames (%s).",
            source_frames,
            len(windows),
            segment,
            f"{heads[1]}-frame overlap, {anchor_slots * TEMPORAL_FACTOR}-frame anchor" if context else "hard cuts",
        )

    output = None
    anchors = None
    anchor_spec = None
    try:
        for index, (start, length) in enumerate(windows):
            mm.throw_exception_if_processing_interrupted()
            run.window = f"{index + 1}/{len(windows)}"
            LOGGER.info(
                "Kandinsky VSR: window %d/%d, frames %d..%d.", index + 1, len(windows), start, start + length - 1
            )
            keep_anchor = 0
            keep_offset = None
            next_spec = None
            if index + 1 < len(windows) and context > 0:
                # Window starts share the latent phase, so the previous tail latents
                # land exactly on next slots 1..q: slot 0 (1 frame) stays the next
                # window's own encode, and no new frame is pinned.
                latent_frames = (length - 1) // TEMPORAL_FACTOR + 1
                next_frames = (windows[index + 1][1] - 1) // TEMPORAL_FACTOR + 1
                overlap_frames = heads[index + 1]
                pinned = overlap_frames // 2
                keep_anchor = -(-(pinned - 1) // TEMPORAL_FACTOR) if pinned > 1 else 0
                keep_anchor = max(
                    0,
                    min(keep_anchor, (overlap_frames - 1) // TEMPORAL_FACTOR, latent_frames - 1, next_frames - 1),
                )
                if keep_anchor:
                    # The latents that align with the next window's slots 1..q sit
                    # (overlap - 1) / 4 before this window's end when q is short.
                    keep_offset = latent_frames - (overlap_frames - 1) // TEMPORAL_FACTOR
                    next_spec = (1, keep_anchor)
            window = video[start : start + length]
            if pre_upscale != 1.0:
                window = pre_upscale_video(window, pre_upscale, SPATIAL_FACTOR)
            window = padding.apply_to_video(window)
            lr_latent = run.encode_video(window)
            del window
            tile_inputs = extract_all_tiles(lr_latent, latent_grid)
            del lr_latent
            outputs, anchors = run.tiles(
                tile_inputs,
                seed=seed,
                num_steps=int(RUN_DEFAULTS["num_steps"]),
                tiles_batch_size=tiles_batch_size,
                detail_strength=detail_strength,
                shift=shift,
                anchor_in=anchors,
                anchor_spec=anchor_spec,
                keep_anchor=keep_anchor,
                keep_offset=keep_offset,
            )
            anchor_spec = next_spec
            del tile_inputs
            frames_out = stitch_tiles_hanning(outputs, pixel_grid, height, width, scale=tiling_scale)
            del outputs
            frames_out = padding.crop(frames_out.clamp(0, 255).to(torch.uint8), tiling_scale)
            if output is None:
                # Every frame is written by exactly one window below; skip the zero-fill.
                output = torch.empty((frames_out.shape[0], frames, *frames_out.shape[2:]), dtype=torch.uint8)
            # The head was pinned to the previous window's SR tail, so both copies
            # of the overlap are valid: crossfade from the previous result to this
            # window's and keep its new frames.
            head = min(max(0, heads[index]), length)
            for t in range(head):
                weight = t / (head - 1) if head > 1 else 1.0
                output[:, start + t] = (
                    output[:, start + t].float() * (1.0 - weight) + frames_out[:, t].float() * weight
                ).round_().clamp_(0, 255).to(torch.uint8)
            output[:, start + head : start + length] = frames_out[:, head:]
            del frames_out

        mm.throw_exception_if_processing_interrupted()
        del video
        return sr_frames_to_comfy_images(output[:, :source_frames]), float(fps)
    finally:
        progress.close()
