"""Memory-lean decode ops: pre-padded channels-last conv inputs and a banded
modulated norm.

A 1x1 conv commutes with nearest resizing, so the decoder's latent modulation
is gathered per voxel from the latent's resolution instead of being resized to
full resolution first. The norm itself still runs through the module (a layout
change is not bit-identical in its channel reduction), and the gather is done
in spatial bands so no full-resolution modulation tensor is ever materialised.
Pre-padded buffers let each conv take its halo and zero border for free; those
full-resolution intermediates are what made decode its memory peak.
"""

import torch
import torch.nn.functional as F


def padded_buffer(c, t, h, w, tp, ph, pw, dtype, device):
    """Contiguous buffer for a conv input: `tp` halo frames in front, zero
    spatial border `ph`/`pw`; returns the buffer and a view of its interior.

    The layout stays channels-first: cuDNN's bf16 3x3 conv rounds differently on
    large channel counts in channels-last, and the buffers must reproduce the
    module path bit for bit.
    """
    buf = torch.empty((1, c, t + tp, h + 2 * ph, w + 2 * pw), dtype=dtype, device=device)
    if ph:
        buf[:, :, :, :ph].zero_()
        buf[:, :, :, -ph:].zero_()
    if pw:
        buf[:, :, :, :, :pw].zero_()
        buf[:, :, :, :, -pw:].zero_()
    return buf, buf[:, :, tp:, ph:ph + h, pw:pw + w]


def conv_padded(conv, buf, residual=None):
    """Convolution over an already padded buffer; `residual` is an in-place add."""
    out = F.conv3d(buf, conv.weight, conv.bias, conv.stride, 0, conv.dilation)
    if residual is not None:
        out.add_(residual)
    return out


def _time_index(t, zt, first, device):
    """Latent frame each of the `t` output frames reads, as the reference's
    nearest resize maps them."""
    if zt == 1:
        return torch.zeros(t, dtype=torch.long, device=device)
    i = torch.arange(t, device=device)
    if first:
        return torch.where(i == 0, torch.zeros_like(i), 1 + (i - 1) * (zt - 1) // max(t - 1, 1))
    return i * zt // t


def norm_silu(x, norm_layer, proj_y, proj_b, first, out, act=F.silu):
    """Write the module's activation of its modulated norm of `x` into `out`.

    `proj_y`/`proj_b` are the latent's 1x1 projections at latent resolution;
    each voxel reads the projection of the latent frame/row/column nearest
    resizing would pick, gathered a band of rows at a time.
    """
    _, c, t, h, w = x.shape
    n = norm_layer(x.contiguous())
    zt, zh, zw = proj_y.shape[2:]
    ti = _time_index(t, zt, first, x.device)
    xi = torch.arange(w, device=x.device) * zw // w
    py = proj_y[:, :, ti][..., xi]
    pb = proj_b[:, :, ti][..., xi]
    step = max(1, (1 << 25) // (c * t * w))
    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        yi = torch.arange(y0, y1, device=x.device) * zh // h
        band = n[:, :, :, y0:y1] * py[:, :, :, yi]
        band += pb[:, :, :, yi]
        out[:, :, :, y0:y1].copy_(act(band))
    return out
