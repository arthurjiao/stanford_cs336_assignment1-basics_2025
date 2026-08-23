import torch
from torch import Tensor, einsum, float32
from torch.nn import Module
# from einops import einsum
import math

class RMSNorm(Module):
    def __init__(self,d_model, eps: float = 1e-5, device = None, dtype= None):
        super().__init__()
        self.dtype = dtype
        self.d_model = d_model
        self.device = device
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(d_model, dtype = float32))
        if self.device is not None:
            self.weight.data=self.weight.data.to(self.device)


    def forward(self, x: Tensor):
        if self.device is not None:
            x=x.to(self.device)
        RMS =torch.sqrt(torch.mean(torch.square(x), dim =-1, keepdim=True)+self.eps)

        out = x/RMS  * self.weight

        return out
