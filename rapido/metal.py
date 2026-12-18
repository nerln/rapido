# SPDX-License-Identifier: MIT
"""Metal accelerator for the Reader V3 depth stem (DepthFusion) on Apple GPUs, via torch.mps.compile_shader.

Project-owned code. Inference only, float32.

    fast = metal_stem(model.depth_fusion)   # snapshot of the stem weights
    z = fast(x)                             # x: mps float32 B,1,17,384,384 -> B,32,384,384 (same as stem(x))

Pipeline:
    conv1   Conv3d(1,16,3,pad 1,no bias)            -> custom kernel `conv1_stem`
                                                       (4 X positions x 4 filters per thread, row neighbours
                                                        loaded once and shifted in registers, float4 stores)
    norm1 + LeakyReLU                               -> Metal for a single patch
    conv2   Conv3d(16,16,3)                         -> native PyTorch (stem.features[3])
    norm2                                           -> statistics in Metal for batch 1
    LeakyReLU + attention 1x1 conv + softmax(depth)
      + weighted sum + amax + cat                   -> one fused kernel `depth_fuse`, one thread per pixel,
                                                       single pass over depth with online softmax

Inputs must use the original V3 checkpoint. Do not modify the weights after setup.
"""
import torch
from torch import nn

DEPTH = 17
SIZE = 384
CHANNELS = 16
SLOPE = 1e-2
FILTERS_PER_THREAD = 4
X_PER_THREAD = 4
GROUP = 256

_SOURCE = f"""
#include <metal_stdlib>
using namespace metal;

constant constexpr uint D   = {DEPTH};
constant constexpr uint H   = {SIZE};
constant constexpr uint W   = {SIZE};
constant constexpr uint C   = {CHANNELS};
constant constexpr uint HW  = H * W;
constant constexpr uint DHW = D * HW;
constant constexpr uint FPT = {FILTERS_PER_THREAD};   // filters per thread
constant constexpr uint NG  = C / FPT;                // filter groups
constant constexpr uint XG  = W / {X_PER_THREAD};     // 4-wide X groups per row
constant constexpr float SLOPE = {SLOPE!r}f;

// Conv3d(1 -> C, 3x3x3, padding 1, no bias). x: B,1,D,H,W. w: C*27 (C,1,3,3,3). out: B,C,D,H,W.
// Thread = 4 consecutive X positions x FPT filters. Index order: xg, g, y, z, b, so a SIMD group
// shares one filter group (uniform constant-memory weight reads) and neighbouring groups share input rows.
kernel void conv1_stem(device const float* x   [[buffer(0)]],
                       constant float*     w   [[buffer(1)]],
                       device float*       out [[buffer(2)]],
                       uint idx [[thread_position_in_grid]])
{{
    uint t = idx;
    const uint xg = t % XG; t /= XG;
    const uint g  = t % NG; t /= NG;
    const uint y  = t % H;  t /= H;
    const uint z  = t % D;
    const uint b  = t / D;
    const uint xq = xg * 4;

    float4 acc[FPT];
    for (uint f = 0; f < FPT; ++f) acc[f] = float4(0.0f);

    const device float* xb = x + b * DHW;
    for (int dz = -1; dz <= 1; ++dz) {{
        const int zi = int(z) + dz;
        if (zi < 0 || zi >= int(D)) continue;
        for (int dy = -1; dy <= 1; ++dy) {{
            const int yi = int(y) + dy;
            if (yi < 0 || yi >= int(H)) continue;
            const device float* row = xb + uint(zi) * HW + uint(yi) * W;
            const float4 c = *((const device float4*)(row + xq));
            float l = 0.0f, r = 0.0f;
            if (xq > 0)     l = row[xq - 1];
            if (xq + 4 < W) r = row[xq + 4];
            const float4 vl = float4(l, c.x, c.y, c.z);
            const float4 vr = float4(c.y, c.z, c.w, r);
            const uint k = uint(dz + 1) * 9 + uint(dy + 1) * 3;
            for (uint f = 0; f < FPT; ++f) {{
                constant float* wf = w + (g * FPT + f) * 27 + k;
                acc[f] = fma(float4(wf[0]), vl, acc[f]);
                acc[f] = fma(float4(wf[1]), c,  acc[f]);
                acc[f] = fma(float4(wf[2]), vr, acc[f]);
            }}
        }}
    }}

    device float* ob = out + (b * C + g * FPT) * DHW + z * HW + y * W + xq;
    for (uint f = 0; f < FPT; ++f)
        *((device float4*)(ob + f * DHW)) = acc[f];
}}

// f: B,C,D,H,W (InstanceNorm output, before LeakyReLU). wa: C attention weights + 1 bias.
// out: B,2C,H,W = [sum_z softmax_z(logit) * a, amax_z a], a = leaky(f), logit = wa.a + bias.
// One thread per pixel, single pass over depth with online (rescaled) softmax.
kernel void depth_fuse(device const float* f   [[buffer(0)]],
                       constant float*     wa  [[buffer(1)]],
                       device float*       out [[buffer(2)]],
                       constant float2* coeff [[buffer(3)]],
                       uint idx [[thread_position_in_grid]])
{{
    const uint b = idx / HW;
    const uint p = idx - b * HW;
    const device float* fb = f + b * (C * DHW) + p;

    float acc[C], mx[C];
    for (uint c = 0; c < C; ++c) {{ acc[c] = 0.0f; mx[c] = -INFINITY; }}
    float m = -INFINITY, s = 0.0f;
    const float bias = wa[C];

    for (uint z = 0; z < D; ++z) {{
        float v[C];
        float logit = bias;
        for (uint c = 0; c < C; ++c) {{
            float a = fma(fb[c * DHW + z * HW],coeff[c].x,coeff[c].y);
            a = a > 0.0f ? a : a * SLOPE;
            v[c] = a;
            logit = fma(wa[c], a, logit);
            mx[c] = max(mx[c], a);
        }}
        const float mn = max(m, logit);
        const float sc = precise::exp(m - mn);     // 0 on the first slice
        const float e  = precise::exp(logit - mn);
        s = fma(s, sc, e);
        for (uint c = 0; c < C; ++c) acc[c] = fma(acc[c], sc, e * v[c]);
        m = mn;
    }}

    const float inv = 1.0f / s;
    device float* ob = out + b * (2 * C * HW) + p;
    for (uint c = 0; c < C; ++c) {{
        ob[c * HW]       = acc[c] * inv;
        ob[(C + c) * HW] = mx[c];
    }}
}}
"""

_LIB = None


def _library():
    global _LIB
    if _LIB is None:
        if not hasattr(torch, "mps") or not hasattr(torch.mps, "compile_shader"):
            raise RuntimeError("torch.mps.compile_shader not available (needs PyTorch >= 2.6 with MPS)")
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS not available")
        _LIB = torch.mps.compile_shader(_SOURCE)
    return _LIB


def _check_conv(conv, cin, cout, kernel, bias):
    ok = (isinstance(conv, nn.Conv3d) and conv.in_channels == cin and conv.out_channels == cout
          and conv.kernel_size == (kernel,) * 3 and conv.stride == (1, 1, 1)
          and conv.dilation == (1, 1, 1) and conv.groups == 1 and conv.padding_mode == "zeros"
          and conv.padding == ((kernel - 1) // 2,) * 3 and (conv.bias is not None) == bias
          and conv.weight.dtype == torch.float32 and conv.weight.device.type == "mps")
    if not ok:
        raise ValueError(f"unsupported layer for metal_stem: {conv}")


def metal_stem(stem,fast_norm=True):
    """Return a callable equivalent to `stem` (DepthFusion) for mps float32 input B,1,17,384,384."""
    from .normalize import coefficients, norm
    feats = stem.features
    _check_conv(feats[0], 1, CHANNELS, 3, bias=False)
    _check_conv(feats[3], CHANNELS, CHANNELS, 3, bias=False)
    _check_conv(stem.attention_logits, CHANNELS, 1, 1, bias=True)
    for i in (2, 5):
        if not isinstance(feats[i], nn.LeakyReLU) or feats[i].negative_slope != SLOPE:
            raise ValueError(f"features[{i}] must be LeakyReLU({SLOPE})")
    for i in (1, 4):
        if (not isinstance(feats[i], nn.InstanceNorm3d) or feats[i].eps != 1e-5
                or not feats[i].affine or feats[i].track_running_stats or feats[i].num_features != 16):
            raise ValueError(f"features[{i}] must be InstanceNorm3d")

    lib = _library()
    with torch.no_grad():
        w1 = feats[0].weight.detach().reshape(-1).contiguous().clone()
        wa = torch.cat((stem.attention_logits.weight.detach().reshape(-1),
                        stem.attention_logits.bias.detach().reshape(-1))).contiguous()
    norm1, act1, conv2, norm2 = feats[1], feats[2], feats[3], feats[4]
    plane = SIZE * SIZE

    @torch.inference_mode()
    def run(x):
        if x.device.type != "mps" or x.dtype != torch.float32 or x.ndim != 5 \
                or tuple(x.shape[1:]) != (1, DEPTH, SIZE, SIZE):
            raise ValueError(f"expected mps float32 B,1,{DEPTH},{SIZE},{SIZE}, got "
                             f"{x.device} {x.dtype} {tuple(x.shape)}")
        batch = x.shape[0]
        if batch * CHANNELS * DEPTH * plane >= 2 ** 32:
            raise ValueError("batch too large for 32-bit indexing")
        x = x.contiguous()
        if x.storage_offset() % 4:                       # float4 loads need 16-byte alignment
            x = x.clone()

        a = torch.empty((batch, CHANNELS, DEPTH, SIZE, SIZE), device=x.device, dtype=torch.float32)
        lib.conv1_stem(x, w1, a,
                       threads=batch * DEPTH * SIZE * (CHANNELS // FILTERS_PER_THREAD) * (SIZE // X_PER_THREAD),
                       group_size=GROUP)
        if fast_norm and batch==1:
            a = conv2(norm(a,norm1)).contiguous()
            coeff = coefficients(a,norm2)
        else:
            a = norm2(conv2(act1(norm1(a)))).contiguous()
            coeff = a.new_tensor([[1.,0.]]*CHANNELS)

        out = torch.empty((batch, 2 * CHANNELS, SIZE, SIZE), device=x.device, dtype=torch.float32)
        lib.depth_fuse(a, wa, out, coeff, threads=batch * plane, group_size=GROUP)
        return out

    return run
