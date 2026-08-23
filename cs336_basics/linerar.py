import torch
from torch import Tensor
from torch.nn import Module
from einops import einsum
import math


class Linear(Module):
    def __init__(self, in_features, out_features, device = None, dtype= None):
        super().__init__()
        self.device = device
        params = torch.empty(out_features,in_features )
        if dtype is not None:
            params=params.to(dtype)
        if device is not None:
            params= params.to(device)

        std = math.sqrt(2/(in_features+ out_features))
        torch.nn.init.trunc_normal_(params, mean = 0, std =std, a=-3*std, b=3*std )
        self.W = torch.nn.Parameter(params)

    def forward(self, x: Tensor):
        if self.device is not None:
            x=x.to(self.device)
        return einsum(x, self.W, "... in, out in -> ... out")

