# SPDX-License-Identifier: MIT
"""Fixed-width inference kernels for NCDHW. Only raw contiguous float tensors."""
import torch
from functools import lru_cache

src=r"""
#include <metal_stdlib>
using namespace metal;
kernel void moments(device const float4 *x,device float2 *out,
    uint i [[thread_position_in_grid]],uint t [[thread_index_in_threadgroup]],
    uint g [[threadgroup_position_in_grid]]) {
    threadgroup float2 parts[8];
    float4 a=float4(0),b=float4(0);
    for(uint k=0;k<8;k++){
        uint j=g*2048+t+256*k;
        float4 v=x[j];a+=v;b+=v*v;
    }
    float2 s=simd_sum(float2(dot(a,float4(1)),dot(b,float4(1))));
    if((t&31)==0) parts[t>>5]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t<32){
        float2 r=simd_sum(t<8 ? parts[t] : float2(0));
        if(t==0) out[g]=r;
    }
}
kernel void affine(device const float2 *parts,device const float *w,device const float *bias,device float2 *out,uint i [[thread_position_in_grid]]) {
    float2 s=float2(0);
    for(uint k=0;k<306;k++)s+=parts[i*306+k];
    s=s/2506752.0f;
    float mul=w[i]*rsqrt(max(0.0f,s.y-s.x*s.x)+1.e-5f);
    out[i]=float2(mul,bias[i]-mul*s.x);
}
kernel void scale_act(device const float2 *coeff,device float4 *x,uint i [[thread_position_in_grid]]){
    float2 c=coeff[i/626688u];
    float4 y=x[i]*c.x+c.y;
    x[i]=max(y,y*0.01f);
}
"""
@lru_cache(1)
def shaders():
    return torch.mps.compile_shader(src)


def coefficients(x,m):
    if (x.shape != (1,16,17,384,384) or not x.is_contiguous() or x.dtype != torch.float32
            or x.device.type != "mps" or x.storage_offset() != 0):
        raise ValueError("expected contiguous MPS float32 V3 features with zero offset")
    lib=shaders()
    parts=x.new_empty((16*306,2))
    coeff=x.new_empty((16,2))
    lib.moments(x,parts,threads=16*306*256,group_size=256)
    lib.affine(parts,m.weight,m.bias,coeff,threads=16)
    return coeff


def norm(x,m):
    coeff=coefficients(x,m)
    shaders().scale_act(coeff,x,threads=x.numel()//4)
    return x
