import torch
from torch import Tensor, einsum, float32
from torch.nn import Module
# from einops import einsum
import math

from cs336_basics.linerar import Linear
from cs336_basics.multihead_attention import MultiHeadAttention
from cs336_basics.rmsnorm import RMSNorm

from cs336_basics.swi_glu import SwiGLU


class Transformer(Module):
    def __init__(self, d_model, num_heads, d_ff, theta, max_seq_len, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype
        self.rmsNorm1 = RMSNorm(d_model, device=device, dtype = dtype)
        self.rmsNorm2 = RMSNorm(d_model, device=device, dtype = dtype)
        self.mltAtn = MultiHeadAttention(d_model,num_heads, theta= theta,max_seq_len= max_seq_len, device=device, dtype=dtype)
        self.swiglu = SwiGLU(d_model, d_ff, device, dtype)

    def forward(self, x: Tensor, pos:Tensor=None):
        if self.device is not None:
            x = x.to(self.device)
        score = self.rmsNorm1.forward(x)
        score = self.mltAtn.forward(score, pos)
        score = x+ score
        out = self.rmsNorm2.forward(score)
        out = self.swiglu.forward(out)
        return out + score