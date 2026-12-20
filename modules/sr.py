import json
import logging
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import comfy.model_management
import comfy.model_patcher
import comfy.sd
import comfy.utils
from comfy.ldm.modules import attention as comfy_attention

from .downloader import TRANSFORMER_FILE, VAE_FILE
from .transformer import KandinskySRTransformer


PRECISIONS = {"bf16": torch.bfloat16, "fp32": torch.float32}
ATTENTION_MODES = ("auto", "sdpa", "sage")
# Calibrated one-step timesteps for creativity 0..8 (level 4 = upstream default: x1 0.05, x2 0.15, x4 0.244).
CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
TRANSFORMER_CONFIG = Path(__file__).with_name("transformer_config.json")
VAE_SCALING = 0.3611  # upstream scales by scaling_factor only (no shift)
TILE = 1024  # default output tile (the model's training size); 128x128 latents
FP32_KEYS = ("modulation.", "time_embed_table", "visual_modulation_table", "xattn_bias_table")
# Activation memory per tile in a batch (4096 tokens, 2560 dim), measured with headroom.
ACTIVATION_BYTES_PER_TILE = 768 * 1024 * 1024


_SAGE_PROBES = {
    # sm89 dispatch of sageattn() lands on the FP8 PV kernel, which crashes in
    # some builds; the INT8-QK/FP16-PV kernel is the sm80 path and still works.
    "default": "sageattention.sageattn(q, q, q, is_causal=False, tensor_layout='HND', sm_scale=None, smooth_k=False)",
    "fp16_pv": (
        "sageattention.sageattn_qk_int8_pv_fp16_cuda("
        "q, q, q, is_causal=False, tensor_layout='HND', pv_accum_dtype='fp32')"
    ),
}
_SAGE_PROBE_TEMPLATE = """
import torch, sageattention
q = torch.zeros((1, 1, 64, 64), device="cuda", dtype=torch.float16)
{call}
torch.cuda.synchronize()
"""
_sage_probes = {}


def _sage_native_probe(variant):
    # A broken sageattention kernel aborts the process inside the CUDA launch,
    # which no Python try/except can intercept, so test it out of process once.
    if variant not in _sage_probes:
        import subprocess
        import sys

        code = _SAGE_PROBE_TEMPLATE.format(call=_SAGE_PROBES[variant])
        try:
            result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
            if result.returncode == 0:
                _sage_probes[variant] = (True, "")
            else:
                lines = (result.stderr or result.stdout).strip().splitlines()
                reason = next((line for line in lines if "Error" in line or "error" in line), lines[-1])
                _sage_probes[variant] = (False, reason)
        except Exception as exc:
            _sage_probes[variant] = (False, str(exc))
    return _sage_probes[variant]


def attention_sage_fp16_pv(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    """Comfy's HND/NHD contract on top of the sm89-safe INT8-QK/FP16-PV kernel."""
    if mask is not None:
        return comfy_attention.attention_pytorch(
            q, k, v, heads, mask=mask, attn_precision=attn_precision,
            skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs,
        )
    import sageattention

    batch = q.shape[0]
    if skip_reshape:
        dim_head = q.shape[-1]
        out = sageattention.sageattn_qk_int8_pv_fp16_cuda(
            q, k, v, is_causal=False, tensor_layout="HND", pv_accum_dtype="fp32"
        )
        if skip_output_reshape:
            return out
        return out.transpose(1, 2).reshape(batch, -1, heads * dim_head)
    dim_head = q.shape[-1] // heads
    out = sageattention.sageattn_qk_int8_pv_fp16_cuda(
        q.view(batch, -1, heads, dim_head), k.view(batch, -1, heads, dim_head),
        v.view(batch, -1, heads, dim_head),
        is_causal=False, tensor_layout="NHD", pv_accum_dtype="fp32",
    )
    if skip_output_reshape:
        return out.transpose(1, 2)
    return out.reshape(batch, -1, heads * dim_head)


def attention_fn(mode):
    if mode == "sdpa":
        return comfy_attention.attention_pytorch
    if mode == "sage":
        if not comfy_attention.SAGE_ATTENTION_IS_AVAILABLE:
            logging.warning("Kandinsky SR: sageattention is not installed, using PyTorch SDPA.")
            return comfy_attention.attention_pytorch
        ok, reason = _sage_native_probe("default")
        if ok:
            return comfy_attention.attention_sage
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) == (8, 9):
            ok, fp16_reason = _sage_native_probe("fp16_pv")
            if ok:
                logging.warning("Kandinsky SR: sageattention's sm89 FP8 kernel crashes (%s), using its FP16-PV kernel.", reason)
                return attention_sage_fp16_pv
            reason = fp16_reason
        logging.warning("Kandinsky SR: sageattention is unusable on this GPU/torch build (%s), using PyTorch SDPA.", reason)
        return comfy_attention.attention_pytorch
    return comfy_attention.optimized_attention


class KandinskySRModel:
    def __init__(self, patcher, vae, dtype):
        self.patcher = patcher
        self.vae = vae
        self.dtype = dtype


def load_kandinsky_sr(model_dir, precision="bf16", attention="auto", torch_compile=False):
    dtype = PRECISIONS[precision]
    config = json.loads(TRANSFORMER_CONFIG.read_text())
    offload = comfy.model_management.unet_offload_device()

    state_dict = load_file(str(model_dir / TRANSFORMER_FILE))
    for key, value in state_dict.items():
        keep_fp32 = any(part in key for part in FP32_KEYS)
        state_dict[key] = value.to(torch.float32 if keep_fp32 else dtype)

    with torch.device("meta"):
        transformer = KandinskySRTransformer(config, attention=attention_fn(attention), dtype=dtype)
    transformer.load_state_dict(state_dict, strict=True, assign=True)
    transformer = transformer.to(offload).eval().requires_grad_(False)
    del state_dict
    if torch_compile:
        # Compile each block in place (keeps state-dict keys); tiles are a fixed 4096 tokens.
        for block in transformer.visual_transformer_blocks:
            block.compile()

    patcher = comfy.model_patcher.ModelPatcher(
        transformer,
        load_device=comfy.model_management.get_torch_device(),
        offload_device=offload,
    )
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(model_dir / VAE_FILE)))
    return KandinskySRModel(patcher, vae, dtype)


def _tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def _window(size, top, bottom, left, right, device):
    ramp = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(size, device=device) / size)
    wy, wx = ramp.clone(), ramp.clone()
    half = size // 2
    if top:
        wy[:half] = 1.0
    if bottom:
        wy[half:] = 1.0
    if left:
        wx[:half] = 1.0
    if right:
        wx[half:] = 1.0
    return wy[:, None] * wx[None, :]


def _autocast(device, dtype):
    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def _sync_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def upscale_images(model, images, upscale_factor, creativity, overlap, tile_batch_size, tile_size=TILE):
    factor = int(upscale_factor)
    tile_size = int(tile_size)
    # The VAE downsamples by 8 and the transformer patchifies 2x2 latents, so the
    # output tile must be a multiple of 16 (this also makes it divisible by 1/2/4).
    if tile_size <= 0 or tile_size % 16 or tile_size % factor:
        raise ValueError(f"tile_size must be a positive multiple of 16 and divisible by the upscale factor, got {tile_size}")
    timestep = CREATIVITY_TIMESTEPS[factor][creativity]
    lq_tile = tile_size // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))

    batch, in_h, in_w = images.shape[:3]
    pad_h, pad_w = max(0, lq_tile - in_h), max(0, lq_tile - in_w)
    padded_h, padded_w = in_h + pad_h, in_w + pad_w
    tops = _tile_positions(padded_h, lq_tile, stride)
    lefts = _tile_positions(padded_w, lq_tile, stride)
    cells = [(r, c) for r in range(len(tops)) for c in range(len(lefts))]

    patcher, vae = model.patcher, model.vae
    device = patcher.load_device
    out = torch.empty(
        (batch, in_h * factor, in_w * factor, 3),
        dtype=comfy.model_management.intermediate_dtype(),
        device=comfy.model_management.intermediate_device(),
    )
    pbar = comfy.utils.ProgressBar(batch * len(cells))
    windows = {}

    for index in range(batch):
        image = images[index : index + 1, ..., :3].to(device=device, dtype=torch.float32).movedim(-1, 1)
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")
        acc = torch.zeros(1, 3, padded_h * factor, padded_w * factor, device=device)
        weight = torch.zeros(1, 1, padded_h * factor, padded_w * factor, device=device)

        chunks = [cells[i : i + tile_batch_size] for i in range(0, len(cells), tile_batch_size)]
        # Encode all tiles, then run the transformer, then decode, so small GPUs swap models
        # once per image instead of once per tile.
        timings = [time.perf_counter()]
        latents = []
        for chunk in chunks:
            crops = [image[:, :, tops[r] : tops[r] + lq_tile, lefts[c] : lefts[c] + lq_tile] for r, c in chunk]
            if factor != 1:
                crops = [F.interpolate(crop, size=(tile_size, tile_size), mode="bicubic", align_corners=False) for crop in crops]
            tiles = torch.cat(crops).clamp_(0, 1)
            latents.append(vae.encode(tiles.movedim(1, -1)).to(device=device, dtype=torch.float32) * VAE_SCALING)
            comfy.model_management.throw_exception_if_processing_interrupted()

        # Attention memory grows quadratically with the token count, which is
        # proportional to tile_size squared; scale the 1024 px estimate accordingly.
        memory_required = int(ACTIVATION_BYTES_PER_TILE * (tile_size / TILE) ** 4 * tile_batch_size)
        comfy.model_management.load_models_gpu([patcher], memory_required=memory_required)
        timings.append(_sync_time(device))
        for i, lq in enumerate(latents):
            with torch.inference_mode(), _autocast(device, model.dtype):
                prediction = patcher.model(lq, timestep).float()
            latents[i] = (lq - timestep * prediction) / VAE_SCALING
            pbar.update(len(chunks[i]))
            comfy.model_management.throw_exception_if_processing_interrupted()

        timings.append(_sync_time(device))
        for chunk, corrected in zip(chunks, latents):
            decoded = vae.decode(corrected).to(device=device, dtype=torch.float32).movedim(-1, 1)
            for i, (r, c) in enumerate(chunk):
                edges = (r == 0, r == len(tops) - 1, c == 0, c == len(lefts) - 1)
                win = windows.get(edges)
                if win is None:
                    win = windows[edges] = _window(tile_size, *edges, device=device)[None, None]
                y, x = tops[r] * factor, lefts[c] * factor
                acc[:, :, y : y + tile_size, x : x + tile_size] += decoded[i : i + 1] * win
                weight[:, :, y : y + tile_size, x : x + tile_size] += win
            comfy.model_management.throw_exception_if_processing_interrupted()

        timings.append(_sync_time(device))
        logging.info(
            "Kandinsky SR x%d %dx%d, tile %d, %d tiles: encode %.2fs, transformer %.2fs, decode %.2fs",
            factor, in_w, in_h, tile_size, len(cells), *(b - a for a, b in zip(timings, timings[1:])),
        )
        result = (acc / weight.clamp_min(1e-6))[:, :, : in_h * factor, : in_w * factor]
        out[index].copy_(result[0].movedim(0, -1).clamp_(0, 1))
    return out
