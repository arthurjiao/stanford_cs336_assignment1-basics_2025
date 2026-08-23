import torch
from torch import Tensor, einsum, float32
from torch.nn import Module
# from einops import einsum
import math

from cs336_basics.linerar import Linear


class SwiGLU(Module):
    def __init__(self,d_model, d_ff = None,  device = None, dtype= None):
        super().__init__()
        self.dtype = dtype
        self.d_model = d_model
        self.device = device
        if d_ff is None:
            self.d_ff = int(8*d_model/3)
        else:
            self.d_ff = d_ff
        self.W1 = Linear(d_model,self.d_ff, device = device, dtype = dtype)
        self.W2 = Linear(self.d_ff,d_model, device = device, dtype = dtype)
        self.W3 = Linear(d_model,self.d_ff, device = device, dtype = dtype)



    def forward(self, x: Tensor):
        s = self.W1.forward(x)
        return self.W2.forward(s*torch.sigmoid(s)  * self.W3.forward(x))
    def silu(self, x):
        return x * torch.sigmoid(x)
